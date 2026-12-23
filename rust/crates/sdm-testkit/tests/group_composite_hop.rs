// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables whose path takes a hop of two columns: each return
//! names the order line it returns by `(order_id, line_no)`, the lines'
//! key. Asked for the colour of the line returned, and for the return's
//! reason with the channel of the line's order, on frames, DuckDB, SQLite
//! and the minimal non-SQL provider (`sdm_testkit::memory`): the refunds of
//! each group in the 30 days after a date.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::data::DataRequest;
use sdm_contract::names;
use sdm_testkit::case::{self, Case};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
#[path = "support/warehouse.rs"]
mod warehouse;

use groups::{ANCHOR_NS, DAY_NS, context_labels, frames, labelled, repository, text};
use warehouse::Warehouse;

/// Every route: frames, the memory provider, DuckDB and SQLite build the
/// membership rows; the memory provider declaring it answers groups in
/// full serves them, the hop of two columns named by its columns.
const SOURCES: [&str; 5] = ["frames", "duckdb", "sqlite", "memory", "memory_full"];

/// Orders, as `(order_id, channel)`.
const ORDERS: [(i64, &str); 3] = [(1, "web"), (2, "app"), (3, "web")];

/// Order lines, keyed by `(order_id, line_no)`, as `(order_id, line_no,
/// color)`.
const LINES: [(i64, i64, &str); 4] = [(1, 1, "red"), (1, 2, "blue"), (2, 1, "red"), (3, 1, "blue")];

/// Returns, as `(return_id, order_id, line_no, reason, refund, day)`, each
/// day counted from the anchor, 2024-03-01: 2023-12-12, 2024-01-21,
/// 2024-02-10, 2024-02-20, then 2024-03-06 and 2024-06-20, after it.
const RETURNS: [(i64, i64, i64, &str, f64, i64); 6] = [
    (100, 1, 2, "damaged", 5.0, -80),
    (101, 2, 1, "late", 7.0, -40),
    (102, 3, 1, "damaged", 9.0, -20),
    (103, 1, 1, "late", 11.0, -10),
    (104, 1, 2, "damaged", 13.0, 5),
    (105, 2, 1, "late", 15.0, 111),
];

/// Each group's refunds in the 30 days after a date.
const REFUNDS: &str = "PREDICT SUM(returns.refund, 0, 30, days) FOR EACH";

/// The colour of the line a return names, through the hop of two columns.
const COLOR: &str =
    "returns.(order_id, line_no) -> order_lines.(order_id, line_no) -> order_lines.color";

/// The order of the line a return names, a column of the lines' key
/// itself, through the hop of two columns.
const ORDER: &str =
    "returns.(order_id, line_no) -> order_lines.(order_id, line_no) -> order_lines.order_id";

/// The channel of the order of the line a return names: the hop of two
/// columns, then a hop of one.
const CHANNEL: &str = "returns.(order_id, line_no) -> order_lines.(order_id, line_no) -> \
                       order_lines.order_id -> orders.order_id -> orders.channel";

/// The statements making [`ORDERS`], [`LINES`] and [`RETURNS`].
fn tables() -> Vec<String> {
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let orders: Vec<String> = ORDERS
        .iter()
        .map(|(order, channel)| format!("({order}, '{channel}')"))
        .collect();
    let lines: Vec<String> = LINES
        .iter()
        .map(|(order, line, color)| format!("({order}, {line}, '{color}')"))
        .collect();
    let returns: Vec<String> = RETURNS
        .iter()
        .map(|(id, order, line, reason, refund, at)| {
            format!(
                "({id}, {order}, {line}, '{reason}', {refund:?}, {})",
                day(*at)
            )
        })
        .collect();
    vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE orders (order_id BIGINT, channel VARCHAR)".into(),
        format!("INSERT INTO orders VALUES {}", orders.join(", ")),
        "CREATE TABLE order_lines (order_id BIGINT, line_no BIGINT, color VARCHAR)".into(),
        format!("INSERT INTO order_lines VALUES {}", lines.join(", ")),
        "CREATE TABLE returns (return_id BIGINT, order_id BIGINT, line_no BIGINT, reason \
         VARCHAR, refund DOUBLE, returned_at TIMESTAMP)"
            .into(),
        format!("INSERT INTO returns VALUES {}", returns.join(", ")),
    ]
}

/// The link of `child`'s columns to `parent`'s, both `columns`.
fn link(child: &str, parent: &str, columns: &[&str]) -> Value {
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    let mut link: Vec<Value> = columns.iter().map(|c| at(child, c)).collect();
    link.extend(columns.iter().map(|c| at(parent, c)));
    json!(link)
}

/// A query asked for its groups: its text, its parts as `(table, column)`,
/// the groups as a frame's index column holds them, and its anchor.
struct Asked {
    query: String,
    parts: Vec<(String, String)>,
    index: ArrayRef,
    anchor_ns: i64,
}

impl Asked {
    /// Each colour of the lines returned, asked for `colors`.
    fn colors(colors: &[&str]) -> Asked {
        Asked {
            query: format!("{REFUNDS} {COLOR}"),
            parts: vec![("order_lines".into(), "color".into())],
            index: Arc::new(StringArray::from(colors.to_vec())),
            anchor_ns: ANCHOR_NS,
        }
    }

    /// Each order of the lines returned, a column of the lines' key, asked
    /// for `orders`.
    fn orders(orders: &[i64]) -> Asked {
        Asked {
            query: format!("{REFUNDS} {ORDER}"),
            parts: vec![("order_lines".into(), "order_id".into())],
            index: Arc::new(Int64Array::from(orders.to_vec())),
            anchor_ns: ANCHOR_NS,
        }
    }

    /// Each channel of the orders returned, the refunds in the 90 days after
    /// a date, asked for `channels` at `anchor_ns`: the demo's question.
    fn channels(channels: &[&str], anchor_ns: i64) -> Asked {
        Asked {
            query: format!("PREDICT SUM(returns.refund, 0, 90, days) FOR EACH {CHANNEL}"),
            parts: vec![("orders".into(), "channel".into())],
            index: Arc::new(StringArray::from(channels.to_vec())),
            anchor_ns,
        }
    }

    /// Each reason with the channel of the order returned, asked for
    /// `groups`.
    fn reasons_and_channels(groups: &[(&str, &str)]) -> Asked {
        let column = |at: usize| -> ArrayRef {
            Arc::new(StringArray::from(
                groups
                    .iter()
                    .map(|g| if at == 0 { g.0 } else { g.1 })
                    .collect::<Vec<_>>(),
            ))
        };
        let index = StructArray::from(vec![
            (
                Arc::new(Field::new("reason", DataType::Utf8, true)),
                column(0),
            ),
            (
                Arc::new(Field::new("channel", DataType::Utf8, true)),
                column(1),
            ),
        ]);
        Asked {
            query: format!("{REFUNDS} (returns.reason, {CHANNEL})"),
            parts: vec![
                ("returns".into(), "reason".into()),
                ("orders".into(), "channel".into()),
            ],
            index: Arc::new(index),
            anchor_ns: ANCHOR_NS,
        }
    }

    /// `base.binary`, its tables replaced by the shop's, its keys, dates
    /// and links declared, asked this query for its groups at the anchor,
    /// run until it is materialized.
    fn case(&self) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        given.input.setup = Some(tables());
        given.input.pql = self.query.clone();
        let core = given.core.as_mut().unwrap();
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": {
                "orders": {"value": ["order_id"]},
                "order_lines": {"value": ["order_id", "line_no"]},
                "returns": {"value": ["return_id"]}
            },
            "time_columns": {
                "orders": {"value": null},
                "order_lines": {"value": null},
                "returns": {"value": "returned_at"}
            },
            "relationships": [
                link("order_lines", "orders", &["order_id"]),
                link("returns", "order_lines", &["order_id", "line_no"])
            ]
        });
        let materialize = core.materialize.as_mut().unwrap();
        materialize.anchor_time =
            json!({"t": "ts", "v": self.anchor_ns.to_string(), "unit": "ns", "zone": null});
        let index = self.index.as_any();
        match (
            index.downcast_ref::<StringArray>(),
            index.downcast_ref::<Int64Array>(),
        ) {
            (Some(values), _) => {
                materialize.indices = values
                    .iter()
                    .map(|v| json!({"t": "utf8", "v": v.unwrap()}))
                    .collect();
            }
            (_, Some(values)) => {
                materialize.indices = values
                    .iter()
                    .map(|v| json!({"t": "i64", "v": v.unwrap().to_string()}))
                    .collect();
            }
            _ => {
                materialize.indices = Vec::new();
                materialize.tuples = Some(Arc::clone(&self.index));
            }
        }
        core.predict = None;
        given.until = case::Until::Materialize;
        given
    }

    /// The shop as frames, built in DuckDB as a source holds it, its keys,
    /// dates and links declared as [`Asked::case`] declares them.
    fn graph(&self) -> sdm_host::Attachment {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let connection = sdm_testkit::duck::open().unwrap();
        let given = self.case();
        let base = bases.get(&given.input.base).expect("the case's base");
        for statement in base.iter().chain(given.input.setup.iter().flatten()) {
            connection.execute_batch(statement).unwrap();
        }
        let held = Memory::from_duckdb(&connection).unwrap();
        let rows = |name: &str| {
            held.tables
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.rows.clone())
                .unwrap()
        };
        frames::Frames::new(vec![
            ("orders", rows("orders")),
            ("order_lines", rows("order_lines")),
            ("returns", rows("returns")),
        ])
        .graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "orders" => (json!(["order_id"]), Value::Null),
                    "order_lines" => (json!(["order_id", "line_no"]), Value::Null),
                    _ => (json!(["return_id"]), json!("returned_at")),
                };
                table["primary_key"] = key;
                table["time_column"] = time;
            }
            schema["links"] = json!([[
                {"table": "order_lines", "column": "order_id"},
                {"table": "orders", "column": "order_id"}
            ]]);
            let inference = schema.get_mut("inference").unwrap();
            inference["links"] = json!([]);
            inference["composite_links"] =
                json!([link("returns", "order_lines", &["order_id", "line_no"])]);
        })
    }

    /// The materialize call of this query at the anchor over frames.
    fn call(&self) -> Value {
        json!({"candidate_prediction": null, "query": self.query, "candidates": null,
            "anchor_time": {"t": "ts", "v": self.anchor_ns.to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null})
    }

    /// What a materialize of this query on `source` gave: its payload, and
    /// the requests it read the source with, none on frames.
    fn run(&self, source: &str) -> (Value, Vec<Value>) {
        if source == "frames" {
            let index = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "group",
                    self.index.data_type().clone(),
                    true,
                )])),
                vec![Arc::clone(&self.index)],
            )
            .unwrap();
            return (
                frames::payload(self.graph(), &self.call(), &index),
                Vec::new(),
            );
        }
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case();
        let observed = match source {
            "duckdb" => host::run(&given, &bases),
            "sqlite" => host::run_sqlite(&given, &bases, &repository()),
            "memory" => host::run_memory(&given, &bases, &layer::root()),
            "memory_full" => host::run_memory_over(
                &given,
                &groups::grouping_source(&given, &bases),
                &layer::root(),
            ),
            other => panic!("no source {other}"),
        }
        .unwrap();
        let materialized = observed
            .materialized
            .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
        (materialized["payload"].clone(), observed.fetches)
    }

    /// The labels operation's answer for this query at `anchor_ns` on
    /// `source`, as `(group, label)`, sorted: each group its parts' values
    /// joined by a space.
    fn labels(&self, source: &str, anchor_ns: i64) -> Vec<(String, f64)> {
        let call = json!({"query": self.query, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case();
        let rows = match source {
            "frames" => frames::labels(self.graph(), &call),
            "duckdb" => host::labels_on(&given, &bases, None, &call)
                .unwrap()
                .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}")),
            "sqlite" => host::labels_on(&given, &bases, Some(&repository()), &call)
                .unwrap()
                .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}")),
            "memory" | "memory_full" => {
                let memory = match source {
                    "memory" => host::memory_of(&given, &bases).unwrap(),
                    _ => groups::grouping_source(&given, &bases),
                };
                host::labels_on_memory(&given, &memory, &layer::root(), &call)
                    .unwrap()
                    .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}"))
            }
            other => panic!("no source {other}"),
        };
        let parts: Vec<&StringArray> = match rows.column(0).as_struct_opt() {
            Some(tuples) => tuples
                .columns()
                .iter()
                .map(|c| c.as_string::<i32>())
                .collect(),
            None => vec![rows.column(0).as_string::<i32>()],
        };
        let labels = rows.column(2);
        let label = |row: usize| match labels.data_type() {
            DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
            _ => labels.as_primitive::<Float64Type>().value(row),
        };
        let mut found: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| {
                let group: Vec<&str> = parts.iter().map(|p| p.value(row)).collect();
                (group.join(" "), label(row))
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    }

    /// A payload of this query, read back by its group's tables.
    fn read<'p>(&self, payload: &'p Value) -> Sent<'p> {
        Sent {
            payload,
            groups: names::group_table(&self.parts),
            members: names::member_table(&self.parts),
            parts: names::group_key_parts(&self.parts)
                .iter()
                .map(|part| names::group_attribute(part))
                .collect(),
        }
    }
}

/// A payload read back: its group's table, membership table and the
/// group's parts as the group's table holds them.
struct Sent<'p> {
    payload: &'p Value,
    groups: String,
    members: String,
    parts: Vec<String>,
}

impl Sent<'_> {
    /// The rows of `table` in the payload's `half`, each as its cells by
    /// column, with its example's anchor's day; none where none is sent.
    fn rows(&self, half: &str, table: &str) -> Vec<(String, BTreeMap<String, Value>)> {
        let anchors: BTreeMap<String, String> = cells(&self.payload[half]["instance_table"])
            .into_iter()
            .map(|row| {
                let anchor = row["__kumo_anchor_time"].as_str().unwrap()[..10].to_owned();
                (text(&row["instance_id"]), anchor)
            })
            .collect();
        let related = &self.payload[half]["related_tables"][table];
        if related.is_null() {
            return Vec::new();
        }
        cells(related)
            .into_iter()
            .map(|row| (anchors[&text(&row["instance_id"])].clone(), row))
            .collect()
    }

    /// The column `table` is keyed by in the payload, beside `instance_id`.
    fn key(&self, table: &str) -> String {
        let key = &self.payload["schema"]["related_tables"][table]["primary_key"];
        key[1].as_str().unwrap().to_owned()
    }

    /// Each group sent in the payload's `half`, by its example and key, as
    /// its parts' values joined by a space.
    fn shown(&self, half: &str) -> BTreeMap<(String, String), String> {
        let key = self.key(&self.groups);
        self.rows(half, &self.groups)
            .into_iter()
            .map(|(_, row)| {
                let parts: Vec<String> = self.parts.iter().map(|p| text(&row[p])).collect();
                (
                    (text(&row["instance_id"]), text(&row[&key])),
                    parts.join(" "),
                )
            })
            .collect()
    }

    /// The context examples, as `(group, anchor day, label)`, sorted.
    fn labels(&self) -> Vec<(String, String, f64)> {
        let shown = self.shown("context");
        let by_key: BTreeMap<&String, &String> = shown.iter().map(|((_, k), g)| (k, g)).collect();
        let mut labels: Vec<(String, String, f64)> = context_labels(self.payload)
            .into_iter()
            .map(|(key, day, label)| (by_key[&key].clone(), day, label))
            .collect();
        labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
        labels
    }

    /// The membership rows sent in the payload's `half`, as `(anchor day,
    /// the row's group, refund of the return it links, day it is dated)`,
    /// sorted: each link read as the payload writes it, in its example.
    fn members(&self, half: &str) -> Vec<(String, String, String, String)> {
        let groups = self.shown(half);
        let returns_key = self.key("returns");
        let refunds: BTreeMap<(String, String), String> = self
            .rows(half, "returns")
            .into_iter()
            .map(|(_, row)| {
                (
                    (text(&row["instance_id"]), text(&row[&returns_key])),
                    text(&row["refund"]),
                )
            })
            .collect();
        let mut members: Vec<(String, String, String, String)> = self
            .rows(half, &self.members)
            .into_iter()
            .map(|(anchor, row)| {
                let example = text(&row["instance_id"]);
                let group = &row[names::MEMBER_GROUP];
                let summed = &row[names::MEMBER_ROW];
                (
                    anchor,
                    groups[&(example.clone(), text(group))].clone(),
                    refunds[&(example, text(summed))].clone(),
                    row["returned_at"].as_str().unwrap()[..10].to_owned(),
                )
            })
            .collect();
        members.sort();
        members
    }
}

/// The rows of a payload table, each as its cells by column name.
fn cells(table: &Value) -> Vec<BTreeMap<String, Value>> {
    let columns: Vec<String> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            columns
                .iter()
                .cloned()
                .zip(row.as_array().unwrap().iter().cloned())
                .collect()
        })
        .collect()
}

/// Rows of `(anchor day, group, refund, day dated)`, as [`Sent::members`]
/// reads them.
fn membership(rows: &[(&str, &str, &str, &str)]) -> Vec<(String, String, String, String)> {
    rows.iter()
        .map(|(a, g, r, d)| {
            (
                (*a).to_owned(),
                (*g).to_owned(),
                (*r).to_owned(),
                (*d).to_owned(),
            )
        })
        .collect()
}

/// A group of one part through a hop of two columns, the colour of the
/// line returned, is labelled by its own returns, and each membership row
/// links a return to its group, none dated after its example.
///
/// Assumptions:
/// - Asked at 2024-03-01 for blue and red; the context's dates step back
///   by 30 days to the first return, 2023-12-12: 2024-01-31 and 2024-01-01.
/// - Counted by hand: blue holds returns 100 (line (1, 2), 5, 2023-12-12),
///   102 ((3, 1), 9, 2024-02-10) and 104 ((1, 2), 13, 2024-03-06); red 101
///   ((2, 1), 7, 2024-01-21) and 103 ((1, 1), 11, 2024-02-20). Blue is an
///   example at 2024-01-01 (no return in the 30 days after: 0) and at
///   2024-01-31 (102: 9); red at 2024-01-31 (103: 11). Return 104 is after
///   the anchor.
#[test]
fn a_group_through_a_hop_of_two_columns_is_labelled_by_its_own_rows() {
    let asked = Asked::colors(&["blue", "red"]);
    for source in SOURCES {
        let (payload, _) = asked.run(source);
        let read = asked.read(&payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("blue", "2024-01-01", 0.0),
                ("blue", "2024-01-31", 9.0),
                ("red", "2024-01-31", 11.0),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("context"),
            membership(&[
                ("2024-01-01", "blue", "5.0", "2023-12-12"),
                ("2024-01-31", "blue", "5.0", "2023-12-12"),
                ("2024-01-31", "red", "7.0", "2024-01-21"),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("predict"),
            membership(&[
                ("2024-03-01", "blue", "5.0", "2023-12-12"),
                ("2024-03-01", "blue", "9.0", "2024-02-10"),
                ("2024-03-01", "red", "11.0", "2024-02-20"),
                ("2024-03-01", "red", "7.0", "2024-01-21"),
            ]),
            "{source}"
        );
    }
}

/// A group of two parts, one through a hop of two columns then one of one
/// column, the return's reason and its order's channel, is labelled by its
/// own returns, and each membership row links a return to its group, none
/// dated after its example.
///
/// Assumptions:
/// - Asked at 2024-03-01 for (damaged, web), (late, app) and (late, web);
///   the context's dates as above.
/// - Counted by hand: (damaged, web) holds returns 100 (order 1, 5,
///   2023-12-12), 102 (order 3, 9, 2024-02-10) and 104 (order 1,
///   2024-03-06); (late, app) 101 (order 2, 7, 2024-01-21); (late, web) 103
///   (order 1, 11, 2024-02-20). (damaged, web) is an example at 2024-01-01
///   (0) and 2024-01-31 (102: 9); (late, app) at 2024-01-31 (0); (late,
///   web) at no context date.
#[test]
fn a_group_with_a_part_through_a_hop_of_two_columns_is_labelled_by_its_own_rows() {
    let asked =
        Asked::reasons_and_channels(&[("damaged", "web"), ("late", "app"), ("late", "web")]);
    for source in SOURCES {
        let (payload, _) = asked.run(source);
        let read = asked.read(&payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("damaged web", "2024-01-01", 0.0),
                ("damaged web", "2024-01-31", 9.0),
                ("late app", "2024-01-31", 0.0),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("context"),
            membership(&[
                ("2024-01-01", "damaged web", "5.0", "2023-12-12"),
                ("2024-01-31", "damaged web", "5.0", "2023-12-12"),
                ("2024-01-31", "late app", "7.0", "2024-01-21"),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("predict"),
            membership(&[
                ("2024-03-01", "damaged web", "5.0", "2023-12-12"),
                ("2024-03-01", "damaged web", "9.0", "2024-02-10"),
                ("2024-03-01", "late app", "7.0", "2024-01-21"),
                ("2024-03-01", "late web", "11.0", "2024-02-20"),
            ]),
            "{source}"
        );
    }
}

/// The reads DuckDB is sent for a group through a hop of two columns plan
/// for Postgres, Snowflake and Databricks given their namespace, each table
/// named under it; none reads a membership relation, as no SQL source reads
/// a hop of two columns, so the source builds no membership rows itself.
///
/// Assumptions:
/// - Both queries above, asked as above; the catalog reads are left out.
/// - The warehouses are given their namespaces ([`Warehouse::ALL`]).
#[test]
fn a_group_through_a_hop_of_two_columns_plans_on_every_warehouse() {
    let mut reads: Vec<DataRequest> = Vec::new();
    for asked in [
        Asked::colors(&["blue", "red"]),
        Asked::reasons_and_channels(&[("damaged", "web"), ("late", "app"), ("late", "web")]),
    ] {
        let (_, fetches) = asked.run("duckdb");
        reads.extend(
            fetches
                .iter()
                .filter(|fetch| fetch["request"]["request"] != "describe")
                .map(|fetch| serde_json::from_value(fetch["request"].clone()).unwrap()),
        );
    }
    let mut wrong: Vec<String> = Vec::new();
    for read in &reads {
        if serde_json::to_string(read)
            .unwrap()
            .contains("\"membership\"")
        {
            wrong.push(format!("{} reads a membership relation", read.name()));
        }
    }
    for warehouse in &Warehouse::ALL {
        for read in &reads {
            let at = format!("{} {}", warehouse.dialect, read.name());
            match warehouse.planned(read) {
                Err(message) => wrong.push(format!("{at}: refused, {message}")),
                Ok(text) => {
                    for table in warehouse.outside(&text, &["orders", "order_lines", "returns"]) {
                        wrong.push(format!("{at}: names {table} outside its namespace"));
                    }
                }
            }
        }
    }
    assert!(!reads.is_empty());
    let wrong: std::collections::BTreeSet<String> = wrong.into_iter().collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The labels operation at 2024-01-31 gives each group through a hop of two
/// columns its own returns' refunds, on every route.
///
/// Assumptions:
/// - Both queries above, at 2024-01-31: a group is labelled once its first
///   return is before that date.
/// - Counted by hand: blue 9 (return 102), red 11 (103); (damaged, web) 9
///   (102), (late, app) 0; (late, web) is not labelled, its first return
///   being 2024-02-20.
#[test]
fn the_labels_of_groups_through_a_hop_of_two_columns_are_their_own_rows() {
    let at = ANCHOR_NS - 30 * DAY_NS;
    let colors = Asked::colors(&["blue", "red"]);
    let reasons =
        Asked::reasons_and_channels(&[("damaged", "web"), ("late", "app"), ("late", "web")]);
    for source in SOURCES {
        assert_eq!(
            colors.labels(source, at),
            [("blue".to_owned(), 9.0), ("red".to_owned(), 11.0)],
            "{source}"
        );
        assert_eq!(
            reasons.labels(source, at),
            [
                ("damaged web".to_owned(), 9.0),
                ("late app".to_owned(), 0.0)
            ],
            "{source}"
        );
    }
}

/// A group of one part that is a column of the two-column key itself, the
/// order of the line returned, is labelled by its own returns, and each
/// membership row links a return to its group, none dated after its
/// example.
///
/// Assumptions:
/// - Asked at 2024-03-01 for orders 1, 2 and 3; the context's dates are
///   2024-01-31 and 2024-01-01.
/// - Counted by hand: order 1 holds returns 100 (5, 2023-12-12), 103 (11,
///   2024-02-20) and 104 (2024-03-06); order 2 101 (7, 2024-01-21) and 105
///   (2024-06-20); order 3 102 (9, 2024-02-10). Order 1 is an example at
///   2024-01-01 (0) and 2024-01-31 (103: 11); order 2 at 2024-01-31 (0);
///   order 3 at no context date.
#[test]
fn a_group_of_a_column_of_the_two_column_key_is_labelled_by_its_own_rows() {
    let asked = Asked::orders(&[1, 2, 3]);
    for source in SOURCES {
        let (payload, _) = asked.run(source);
        let read = asked.read(&payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("1", "2024-01-01", 0.0),
                ("1", "2024-01-31", 11.0),
                ("2", "2024-01-31", 0.0),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("context"),
            membership(&[
                ("2024-01-01", "1", "5.0", "2023-12-12"),
                ("2024-01-31", "1", "5.0", "2023-12-12"),
                ("2024-01-31", "2", "7.0", "2024-01-21"),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("predict"),
            membership(&[
                ("2024-03-01", "1", "11.0", "2024-02-20"),
                ("2024-03-01", "1", "5.0", "2023-12-12"),
                ("2024-03-01", "2", "7.0", "2024-01-21"),
                ("2024-03-01", "3", "9.0", "2024-02-10"),
            ]),
            "{source}"
        );
    }
}

/// The demo's question, a group of one part through the hop of two columns
/// and a hop of one, the channel of the order returned, over 90 days, is
/// labelled by its own returns, and each membership row links a return to
/// its group, none dated after its example.
///
/// Assumptions:
/// - Asked at 2024-06-01 for web and app; the context's date is 2024-03-03,
///   90 days before (2023-12-04, 90 days earlier still, precedes every
///   group's first return).
/// - Counted by hand: web holds returns 100 (5, 2023-12-12), 102 (9,
///   2024-02-10), 103 (11, 2024-02-20) and 104 (13, 2024-03-06); app 101
///   (7, 2024-01-21) and 105 (2024-06-20, after the anchor). At 2024-03-03
///   web is labelled 13 (104) and app 0.
#[test]
fn the_demo_s_group_through_a_hop_of_two_columns_is_labelled_by_its_own_rows() {
    let asked = Asked::channels(&["web", "app"], ANCHOR_NS + 92 * DAY_NS);
    for source in SOURCES {
        let (payload, _) = asked.run(source);
        let read = asked.read(&payload);
        assert_eq!(
            read.labels(),
            labelled(&[("app", "2024-03-03", 0.0), ("web", "2024-03-03", 13.0)]),
            "{source}"
        );
        assert_eq!(
            read.members("context"),
            membership(&[
                ("2024-03-03", "app", "7.0", "2024-01-21"),
                ("2024-03-03", "web", "11.0", "2024-02-20"),
                ("2024-03-03", "web", "5.0", "2023-12-12"),
                ("2024-03-03", "web", "9.0", "2024-02-10"),
            ]),
            "{source}"
        );
        assert_eq!(
            read.members("predict"),
            membership(&[
                ("2024-06-01", "app", "7.0", "2024-01-21"),
                ("2024-06-01", "web", "11.0", "2024-02-20"),
                ("2024-06-01", "web", "13.0", "2024-03-06"),
                ("2024-06-01", "web", "5.0", "2023-12-12"),
                ("2024-06-01", "web", "9.0", "2024-02-10"),
            ]),
            "{source}"
        );
    }
}
