// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A shop asked for a group across tables over its order lines: lines keyed
// by `(order_id, line_no)`, with no date of their own, each dated by its
// order through `order_id`; promotions through a join table of no key;
// returns naming a line by both its key's columns. Asked on frames and on
// a custom source, the minimal non-SQL provider (`sdm_testkit::memory`)
// answering the group in full: declaring the membership paths, and
// declaring none, so the run builds the membership rows from its own
// reads. Read back with the sales fixture's helpers (`sales`).

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::data::ProviderCapabilities;
use sdm_testkit::case::{self, Case};
use sdm_testkit::memory::{Memory, memberships};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

use crate::groups::frames::{self, Frames};
use crate::groups::{grouping_source, repository};
use crate::sales::{Read, Run};

/// Customers, as `(customer_id, gender)`.
pub const CUSTOMERS: [(i64, &str); 3] = [(1, "F"), (2, "M"), (3, "F")];

/// An order: `(order_id, customer_id, day ordered, day shipped)`, days
/// counted from the anchor, 2024-03-01.
pub type Order = (i64, i64, i64, i64);

/// Orders 9 to 11 before the anchor, 12 to 14 in the 30 days after it, 15
/// past them; each shipped two days after it was ordered, but order 11,
/// ordered on 2024-02-20 and shipped on 2024-03-07. The earliest, 100 days
/// before the anchor, puts the context's dates asked at 2024-03-31 at
/// 2023-12-02, 2024-01-01, 2024-01-31 and 2024-03-01.
pub const ORDERS: [Order; 7] = [
    (9, 1, -100, -98),
    (10, 1, -20, -18),
    (11, 2, -10, 6),
    (12, 1, 5, 7),
    (13, 3, 10, 12),
    (14, 2, 20, 22),
    (15, 1, 40, 42),
];

/// An order line: `(order_id, line_no, amount)`, none for an empty link
/// to its order.
pub type Line = (Option<i64>, i64, f64);

/// Order lines, keyed by `(order_id, line_no)`.
pub const LINES: [Line; 9] = [
    (Some(9), 1, 0.5),
    (Some(10), 1, 1.0),
    (Some(10), 2, 2.0),
    (Some(11), 1, 4.0),
    (Some(12), 1, 8.0),
    (Some(12), 2, 16.0),
    (Some(13), 1, 32.0),
    (Some(14), 1, 64.0),
    (Some(15), 1, 128.0),
];

/// Promotions, as `(promotion_id, name)`.
pub const PROMOTIONS: [(i64, &str); 2] = [(1, "spring"), (2, "summer")];

/// The promotions each order had, as `(order_id, promotion_id)`, a table
/// of no key: orders 10 and 12 had both.
pub const ORDER_PROMOTIONS: [(i64, i64); 9] = [
    (9, 1),
    (10, 1),
    (10, 2),
    (11, 2),
    (12, 1),
    (12, 2),
    (13, 1),
    (14, 2),
    (15, 1),
];

/// Returns, as `(return_id, order_id, line_no, refund, day)`, each naming
/// its line by both columns: of female customers' lines 100 (line (9, 1),
/// 2023-11-22), 102 ((10, 2), 2024-02-05) and 103 ((13, 1), 2024-03-16); of
/// male customers' 101 ((11, 1), 2024-02-25) and 104 ((14, 1),
/// 2024-03-26).
pub const RETURNS: [(i64, i64, i64, f64, i64); 5] = [
    (100, 9, 1, 5.0, -100),
    (101, 11, 1, 7.0, -5),
    (102, 10, 2, 9.0, -25),
    (103, 13, 1, 11.0, 15),
    (104, 14, 1, 13.0, 25),
];

/// The date an order line is counted by: its order's, through its link.
pub const ORDERED: &str = "order_lines.order_id -> orders.order_id -> orders.ordered_at";

/// The customer's gender of an order line, through its order.
pub const GENDER: &str = "order_lines.order_id -> orders.order_id -> orders.customer_id -> \
                          customers.customer_id -> customers.gender";

/// A promotion of an order line's order, down into the join table.
pub const PROMOTION: &str = "order_lines.order_id -> orders.order_id -> order_promotions.order_id -> \
     order_promotions.promotion_id";

/// The customer's gender of a return, through the line it names by both
/// columns.
pub const RETURNED_GENDER: &str = "returns.(order_id, line_no) -> order_lines.(order_id, \
                                   line_no) -> order_lines.order_id -> orders.order_id -> \
                                   orders.customer_id -> customers.customer_id -> \
                                   customers.gender";

/// The sources a question is asked on: frames; the custom source declaring
/// the membership paths; the same source declaring none of them.
pub const SOURCES: [&str; 3] = ["frames", "custom", "custom_scan"];

/// A question asked for its groups: its text, its parts, the groups as a
/// frame's index column holds them, and the shop's rows.
pub struct Asked {
    pub query: String,
    /// The group's parts, `(table, column)`, in the order written.
    parts: Vec<(String, String)>,
    index: ArrayRef,
    orders: Vec<Order>,
    lines: Vec<Line>,
    /// Whether the shop holds returns ([`RETURNS`]).
    returns: bool,
    /// Whether the source's keys are counted as it is described.
    keys_checked: bool,
}

impl Asked {
    /// Each gender's order lines' amounts in the 30 days after a date,
    /// counted by the order's date, asked for `genders`.
    pub fn genders(genders: &[&str]) -> Asked {
        Asked {
            query: format!(
                "PREDICT SUM(order_lines.amount, 0, 30, days ON {ORDERED}) FOR EACH {GENDER}"
            ),
            parts: vec![("customers".into(), "gender".into())],
            index: Arc::new(StringArray::from(genders.to_vec())),
            orders: ORDERS.to_vec(),
            lines: LINES.to_vec(),
            returns: false,
            keys_checked: true,
        }
    }

    /// Each gender and promotion's order lines' amounts, as
    /// [`Asked::genders`], asked for `groups`.
    pub fn genders_and_promotions(groups: &[(&str, i64)]) -> Asked {
        let genders: Vec<&str> = groups.iter().map(|g| g.0).collect();
        let promotions: Vec<i64> = groups.iter().map(|g| g.1).collect();
        let index = StructArray::from(vec![
            (
                Arc::new(Field::new("gender", DataType::Utf8, true)),
                Arc::new(StringArray::from(genders)) as ArrayRef,
            ),
            (
                Arc::new(Field::new("promotion_id", DataType::Int64, true)),
                Arc::new(Int64Array::from(promotions)) as ArrayRef,
            ),
        ]);
        Asked {
            query: format!(
                "PREDICT SUM(order_lines.amount, 0, 30, days ON {ORDERED}) FOR EACH ({GENDER}, \
                 {PROMOTION})"
            ),
            parts: vec![
                ("customers".into(), "gender".into()),
                ("order_promotions".into(), "promotion_id".into()),
            ],
            index: Arc::new(index),
            orders: ORDERS.to_vec(),
            lines: LINES.to_vec(),
            returns: false,
            keys_checked: true,
        }
    }

    /// Each gender's refunds in the 30 days after a date, through the line
    /// each return names by both columns, asked for `genders`.
    pub fn returned_genders(genders: &[&str]) -> Asked {
        Asked {
            query: format!("PREDICT SUM(returns.refund, 0, 30, days) FOR EACH {RETURNED_GENDER}"),
            returns: true,
            ..Asked::genders(genders)
        }
    }

    /// This question asked of the shop holding `order` too.
    pub fn with_order(mut self, order: Order) -> Asked {
        self.orders.push(order);
        self
    }

    /// This question asked of the shop holding `line` too.
    pub fn with_line(mut self, line: Line) -> Asked {
        self.lines.push(line);
        self
    }

    /// This question asked of a source whose keys are not counted as it is
    /// described.
    pub fn keys_unchecked(mut self) -> Asked {
        self.keys_checked = false;
        self
    }

    /// A payload of this question, read back by its group's tables.
    pub fn read<'p>(&self, payload: &'p Value) -> Read<'p> {
        Read::of(payload, &self.parts)
    }

    /// The groups as a frame's index batch holds them.
    fn index(&self) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "group",
                self.index.data_type().clone(),
                true,
            )])),
            vec![Arc::clone(&self.index)],
        )
        .unwrap()
    }

    /// The statements making the shop's tables.
    fn tables(&self) -> Vec<String> {
        let day = |at: i64| match at {
            // A date too far for the engine to hold.
            FAR => "TIMESTAMP '9999-01-01'".to_owned(),
            at => format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY"),
        };
        let rows = |rows: Vec<String>| rows.join(", ");
        let mut tables = vec![
            "DROP TABLE orders".to_owned(),
            "DROP TABLE users".to_owned(),
            "CREATE TABLE customers (customer_id BIGINT, gender VARCHAR)".to_owned(),
            format!(
                "INSERT INTO customers VALUES {}",
                rows(
                    CUSTOMERS
                        .iter()
                        .map(|(id, gender)| format!("({id}, '{gender}')"))
                        .collect()
                )
            ),
            "CREATE TABLE orders (order_id BIGINT, customer_id BIGINT, ordered_at TIMESTAMP, \
             shipped_at TIMESTAMP)"
                .to_owned(),
            format!(
                "INSERT INTO orders VALUES {}",
                rows(
                    self.orders
                        .iter()
                        .map(|(id, customer, ordered, shipped)| {
                            format!("({id}, {customer}, {}, {})", day(*ordered), day(*shipped))
                        })
                        .collect()
                )
            ),
            "CREATE TABLE order_lines (order_id BIGINT, line_no BIGINT, amount DOUBLE)".to_owned(),
            format!(
                "INSERT INTO order_lines VALUES {}",
                rows(
                    self.lines
                        .iter()
                        .map(|(order, line, amount)| {
                            let order = order.map_or("NULL".to_owned(), |o| o.to_string());
                            format!("({order}, {line}, {amount:?})")
                        })
                        .collect()
                )
            ),
            "CREATE TABLE promotions (promotion_id BIGINT, name VARCHAR)".to_owned(),
            format!(
                "INSERT INTO promotions VALUES {}",
                rows(
                    PROMOTIONS
                        .iter()
                        .map(|(id, name)| format!("({id}, '{name}')"))
                        .collect()
                )
            ),
            "CREATE TABLE order_promotions (order_id BIGINT, promotion_id BIGINT)".to_owned(),
            format!(
                "INSERT INTO order_promotions VALUES {}",
                rows(
                    ORDER_PROMOTIONS
                        .iter()
                        .map(|(order, promotion)| format!("({order}, {promotion})"))
                        .collect()
                )
            ),
        ];
        if self.returns {
            tables.push(
                "CREATE TABLE returns (return_id BIGINT, order_id BIGINT, line_no BIGINT, \
                 refund DOUBLE, returned_at TIMESTAMP)"
                    .to_owned(),
            );
            tables.push(format!(
                "INSERT INTO returns VALUES {}",
                rows(
                    RETURNS
                        .iter()
                        .map(|(id, order, line, refund, at)| {
                            format!("({id}, {order}, {line}, {refund:?}, {})", day(*at))
                        })
                        .collect()
                )
            ));
        }
        tables
    }

    /// The links, each `[child's columns..., parent's columns...]`: of one
    /// column each, and the returns' of two where the shop holds returns.
    fn links(&self, composite: bool) -> Vec<Value> {
        let mut links = vec![
            link("order_lines", "orders", &["order_id"]),
            link("orders", "customers", &["customer_id"]),
            link("order_promotions", "orders", &["order_id"]),
            link("order_promotions", "promotions", &["promotion_id"]),
        ];
        if self.returns && composite {
            links.push(link("returns", "order_lines", &["order_id", "line_no"]));
        }
        links
    }

    /// `base.binary`, its tables replaced by the shop's, its keys, dates
    /// and links declared, asked this question for its groups at
    /// `anchor_ns`, run until it is materialized.
    pub fn case(&self, anchor_ns: i64) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        given.input.setup = Some(self.tables());
        given.input.pql = self.query.clone();
        let core = given.core.as_mut().unwrap();
        let mut keys = json!({
            "customers": {"value": ["customer_id"]},
            "orders": {"value": ["order_id"]},
            "order_lines": {"value": ["order_id", "line_no"]},
            "promotions": {"value": ["promotion_id"]}
        });
        let mut times = json!({
            "customers": {"value": null},
            "orders": {"value": ["ordered_at", "shipped_at"]},
            "order_lines": {"value": null},
            "promotions": {"value": null},
            "order_promotions": {"value": null}
        });
        if self.returns {
            keys["returns"] = json!({"value": ["return_id"]});
            times["returns"] = json!({"value": "returned_at"});
        }
        core.describe_source.as_mut().unwrap().check_keys = self.keys_checked;
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": keys,
            "time_columns": times,
            "relationships": self.links(true)
        });
        let materialize = core.materialize.as_mut().unwrap();
        materialize.anchor_time =
            json!({"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null});
        match self.index.as_any().downcast_ref::<StringArray>() {
            Some(values) => {
                materialize.indices = values
                    .iter()
                    .map(|v| json!({"t": "utf8", "v": v.unwrap()}))
                    .collect();
            }
            None => {
                materialize.indices = Vec::new();
                materialize.tuples = Some(Arc::clone(&self.index));
            }
        }
        core.predict = None;
        given.until = case::Until::Materialize;
        given
    }

    /// The shop as frames, built in DuckDB as the custom source holds it,
    /// its keys, dates and links declared as [`Asked::case`] declares them.
    fn graph(&self, given: &Case, bases: &bases::Bases) -> sdm_host::Attachment {
        let held = grouping_source(given, bases);
        let mut names = vec![
            "customers",
            "orders",
            "order_lines",
            "promotions",
            "order_promotions",
        ];
        if self.returns {
            names.push("returns");
        }
        let rows = |name: &str| {
            held.tables
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.rows.clone())
                .unwrap()
        };
        let returns = self.returns;
        let links = self.links(false);
        let composite = self
            .links(true)
            .into_iter()
            .filter(|link| link.as_array().is_some_and(|l| l.len() > 2))
            .collect::<Vec<_>>();
        Frames::new(names.iter().map(|name| (*name, rows(name))).collect()).graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "customers" => (json!(["customer_id"]), Value::Null),
                    "orders" => (json!(["order_id"]), json!("ordered_at")),
                    "order_lines" => (json!(["order_id", "line_no"]), Value::Null),
                    "promotions" => (json!(["promotion_id"]), Value::Null),
                    "returns" if returns => (json!(["return_id"]), json!("returned_at")),
                    _ => (json!([]), Value::Null),
                };
                if table["name"] == "orders" {
                    table["later_time_columns"] = json!(["shipped_at"]);
                }
                table["primary_key"] = key;
                table["time_column"] = time;
            }
            schema["links"] = json!(links);
            if let Some(inference) = schema.get_mut("inference") {
                inference["links"] = json!([]);
                inference["composite_links"] = json!(composite);
            }
        })
    }

    /// The materialize call of this question at `anchor_ns` over frames.
    fn call(&self, anchor_ns: i64) -> Value {
        json!({"candidate_prediction": null, "query": self.query, "candidates": null,
            "anchor_time": {"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null})
    }

    /// A materialize of this question at `anchor_ns` on each of `sources`
    /// ([`SOURCES`]).
    pub fn runs(&self, anchor_ns: i64, sources: &[&'static str]) -> Vec<Run> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        sources
            .iter()
            .map(|&source| {
                let given = self.case(anchor_ns);
                if source == "frames" {
                    let (mut steps, warnings) = frames::steps_given(
                        self.graph(&given, &bases),
                        &self.call(anchor_ns),
                        &self.index(),
                        None,
                    );
                    return Run {
                        source,
                        payload: steps.remove(0),
                        steps,
                        warnings,
                        fetches: Vec::new(),
                        driver: None,
                    };
                }
                let observed =
                    host::run_memory_over(&given, &custom(&given, &bases, source), &layer::root())
                        .unwrap();
                let materialized = observed
                    .materialized
                    .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
                Run {
                    source,
                    payload: materialized["payload"].clone(),
                    steps: observed.forecast,
                    warnings: observed.warnings,
                    fetches: observed.fetches,
                    driver: observed.driver,
                }
            })
            .collect()
    }
}

impl Asked {
    /// The refusal of this question at `anchor_ns` on the custom source
    /// `source`, as `(code, fields)`.
    pub fn refused(&self, source: &str, anchor_ns: i64) -> (String, Value) {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case(anchor_ns);
        let observed =
            host::run_memory_over(&given, &custom(&given, &bases, source), &layer::root()).unwrap();
        let host::Answer::Error { code, fields, .. } = observed.answer else {
            panic!("{source}: not refused: {:?}", observed.answer)
        };
        (code, json!(fields))
    }

    /// The labels operation's answer for this question at `anchor_ns` on
    /// `source`, as `(group, label)`, sorted, each group its parts' values
    /// joined by a space; and the run, its requests a custom source's.
    pub fn labels(&self, source: &'static str, anchor_ns: i64) -> (Vec<(String, f64)>, Run) {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case(anchor_ns);
        let call = json!({"query": self.query, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": anchor_ns.to_string(), "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let (rows, warnings, fetches) = match source {
            "frames" => (
                frames::labels(self.graph(&given, &bases), &call),
                Vec::new(),
                Vec::new(),
            ),
            _ => {
                let memory = custom(&given, &bases, source);
                let (rows, observed) =
                    host::labels_observed_on_memory(&given, &memory, &layer::root(), &call)
                        .unwrap();
                let rows = rows.unwrap_or_else(|answer| panic!("{source}: {answer:?}"));
                (rows, observed.warnings, observed.fetches)
            }
        };
        let text = |array: &ArrayRef, row: usize| match array.data_type() {
            DataType::Int64 => array.as_primitive::<Int64Type>().value(row).to_string(),
            _ => array.as_string::<i32>().value(row).to_owned(),
        };
        let parts: Vec<ArrayRef> = match rows.column(0).as_struct_opt() {
            Some(tuples) => tuples.columns().to_vec(),
            None => vec![Arc::clone(rows.column(0))],
        };
        let labels = rows.column(2);
        let label = |row: usize| match labels.data_type() {
            DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
            _ => labels.as_primitive::<Float64Type>().value(row),
        };
        let mut found: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| {
                let group: Vec<String> = parts.iter().map(|p| text(p, row)).collect();
                (group.join(" "), label(row))
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        let run = Run {
            source,
            payload: Value::Null,
            steps: Vec::new(),
            warnings,
            fetches,
            driver: None,
        };
        (found, run)
    }
}

/// The day [`Asked::tables`] writes as 9999-01-01, too far for the engine
/// to hold.
pub const FAR: i64 = i64::MAX;

/// The link of `child`'s `columns` to `parent`'s columns of the same names.
fn link(child: &str, parent: &str, columns: &[&str]) -> Value {
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    let mut link: Vec<Value> = columns.iter().map(|c| at(child, c)).collect();
    link.extend(columns.iter().map(|c| at(parent, c)));
    json!(link)
}

/// The custom source holding `given`'s tables: declaring what the memory
/// provider declares where it answers a group in full (`custom`), or that
/// without the membership paths and derived times (`custom_scan`).
pub fn custom(given: &Case, bases: &bases::Bases, source: &str) -> Memory {
    let mut memory = grouping_source(given, bases);
    memory.declared = Some(match source {
        "custom" => memberships::capabilities(),
        "custom_scan" => scan_route(),
        other => panic!("no custom source {other}"),
    });
    memory
}

/// What the memory provider declares where it answers a group in full,
/// but the membership paths and derived times: the run reads the group's
/// rows itself wherever the membership relation would need either.
pub fn scan_route() -> ProviderCapabilities {
    ProviderCapabilities {
        group_member_paths: false,
        derived_times: false,
        ..memberships::capabilities()
    }
}

/// How a run read a group's membership rows.
#[derive(Debug, PartialEq)]
pub enum Route {
    /// Seeded reads of the membership relation only.
    Served,
    /// One scan of the whole relation, held in the run.
    OneScan,
    /// No read of the relation: built from the run's own reads.
    OwnReads,
}

/// The route `run` took, read from the requests it sent.
pub fn route(run: &Run) -> Route {
    let reads: Vec<&Value> = run
        .fetches
        .iter()
        .map(|fetch| &fetch["request"])
        .filter(|request| !request["table"]["membership"].is_null())
        .collect();
    let whole = reads
        .iter()
        .any(|r| r["seeds"].is_null() && r["limit"].is_null());
    let seeded = reads.iter().any(|r| !r["seeds"].is_null());
    match (whole, seeded) {
        (true, _) => Route::OneScan,
        (false, true) => Route::Served,
        (false, false) => Route::OwnReads,
    }
}

/// How many times `run` read the rows of `table` whole: a `scan` of every
/// column of its key, `key`, with no filter and no limit.
pub fn whole_scans(run: &Run, table: &str, key: &[&str]) -> usize {
    run.fetches
        .iter()
        .map(|fetch| &fetch["request"])
        .filter(|request| {
            request["request"] == "scan"
                && request["table"]["source"] == json!([table])
                && request["limit"].is_null()
                && request["filters"].as_array().is_none_or(Vec::is_empty)
                && key.iter().all(|column| {
                    request["columns"]
                        .as_array()
                        .is_some_and(|columns| columns.iter().any(|c| c == column))
                })
        })
        .count()
}

/// The first place where `sent` and `expected` differ, as its path and
/// both values; none where they are equal.
pub fn differs(sent: &Value, expected: &Value, path: &str) -> Option<String> {
    match (sent, expected) {
        (Value::Object(a), Value::Object(b)) => {
            let mut names: Vec<&String> = a.keys().chain(b.keys()).collect();
            names.sort();
            names.dedup();
            names.into_iter().find_map(|name| {
                let null = Value::Null;
                let (x, y) = (a.get(name).unwrap_or(&null), b.get(name).unwrap_or(&null));
                differs(x, y, &format!("{path}.{name}"))
            })
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .enumerate()
            .find_map(|(at, (x, y))| differs(x, y, &format!("{path}[{at}]"))),
        _ if sent == expected => None,
        _ => Some(format!("{path}: {sent} where {expected}")),
    }
}

/// Asserts the runs of [`SOURCES`] send alike at every step: the two
/// custom sources exactly the same payload, and each what frames send, as
/// both send it alike ([`Read::alike`]), keys aside ([`keys_aside`]).
pub fn sent_alike(asked: &Asked, runs: &[Run]) {
    sent_as(asked, runs, keys_aside);
}

/// [`sent_alike`], but against frames each table's column types are left
/// out, which frames and a source infer apart for a small table.
pub fn rows_sent_alike(asked: &Asked, runs: &[Run]) {
    sent_as(asked, runs, |mut alike| {
        alike.as_object_mut().unwrap().remove("tables");
        alike
    });
}

/// Asserts the two custom sources of `runs`, [`SOURCES`]' runs, send
/// exactly the same payload at every step, and each what frames send as
/// `view` reads [`Read::alike`].
fn sent_as(asked: &Asked, runs: &[Run], view: impl Fn(Value) -> Value) {
    let steps = |run: &Run| -> Value { run.payloads().into_iter().cloned().collect() };
    assert_eq!(
        differs(&steps(&runs[2]), &steps(&runs[1]), "steps"),
        None,
        "{} against {}: {}",
        runs[2].source,
        runs[1].source,
        asked.query
    );
    let alike = |run: &Run| -> Value {
        run.payloads()
            .into_iter()
            .map(|payload| view(asked.read(payload).alike()))
            .collect()
    };
    let frames = alike(&runs[0]);
    for run in &runs[1..] {
        assert_eq!(
            differs(&alike(run), &frames, "steps"),
            None,
            "{} against frames: {}",
            run.source,
            asked.query
        );
    }
}

/// `alike` without the types of the columns frames and a source type
/// apart, all of a line's key of two columns: a link to a line, from a
/// membership row or a return, the folded key's text on frames and a row
/// number on a source; and the part `line_no`, of the key and of the
/// returns' link, which a source sends as an identifier or a category.
fn keys_aside(mut alike: Value) -> Value {
    use sdm_contract::names;
    for (table, columns) in alike["tables"].as_object_mut().unwrap() {
        for (column, held) in columns.as_object_mut().unwrap() {
            let aside = column.starts_with(names::FOLDED_PREFIX)
                || column == "line_no"
                || (table.starts_with("__kumo_members_") && column == names::MEMBER_ROW);
            if let (true, Some(held)) = (aside, held.as_object_mut()) {
                held.remove("dtype");
                held.remove("stype");
            }
        }
    }
    alike
}

/// The warnings `run` gave of rows it left out or counted for no group, as
/// `{"code", "fields"}`, sorted.
pub fn said(run: &Run) -> Vec<Value> {
    let mut said: Vec<Value> = run
        .warnings
        .iter()
        .filter(|w| {
            w["code"].as_str().is_some_and(|code| {
                code.starts_with("UNLINKED_ROWS")
                    || code.starts_with("FRAME_ROWS")
                    || code.starts_with("TIME_")
                    || code.contains("UNDATED")
            })
        })
        .cloned()
        .collect();
    said.sort_by_key(Value::to_string);
    said
}
