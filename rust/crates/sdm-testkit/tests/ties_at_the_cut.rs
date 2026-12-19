// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A tie at the sampling cut: where a walk keeps fewer of a row's linked
//! rows than it has up to an example's date, every route keeps the same
//! ones, as a source does. The latest time comes first, compared to the
//! fraction of a second, then the smaller key; a table with no key is
//! ordered by its other columns in name order. Checked on frames, DuckDB,
//! SQLite and the non-SQL reference source, for an ordinary link, customer
//! to transactions.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_testkit::{bases, case, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{ANCHOR_NS, DAY_NS, frames, repository, text};

/// One millisecond, in nanoseconds.
const MS: i64 = 1_000_000;

const QUERY: &str = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cid";

/// A transaction of customer 1, as `(tid, amount, paid)`, `paid` in
/// milliseconds from the anchor, 2024-03-01.
type Paid = (i64, f64, i64);

/// Customer 1's transactions, in the table's order, asked for customer 1
/// at the anchor, each hop keeping `neighbors` rows linked to a row.
struct Ties {
    rows: Vec<Paid>,
    neighbors: &'static str,
    /// Whether `tid` is the transactions' key; else they have no key, and
    /// no `tid` column.
    keyed: bool,
}

impl Ties {
    /// `base.binary`, its tables replaced by these, run until materialized.
    fn case(&self) -> case::Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        let at = |ms: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({ms}) MILLISECOND");
        let rows: Vec<String> = self
            .rows
            .iter()
            .map(|&(tid, amount, paid)| match self.keyed {
                true => format!("({tid}, 1, {amount:?}, {})", at(paid)),
                false => format!("(1, {amount:?}, {})", at(paid)),
            })
            .collect();
        let tid = if self.keyed { "tid BIGINT, " } else { "" };
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            "CREATE TABLE customers (cid BIGINT, name VARCHAR)".into(),
            "INSERT INTO customers VALUES (1, 'ann')".into(),
            format!("CREATE TABLE transactions ({tid}cid BIGINT, amount DOUBLE, paid TIMESTAMP)"),
            format!("INSERT INTO transactions VALUES {}", rows.join(", ")),
        ]);
        given.input.pql = QUERY.into();
        given.input.materialize.num_neighbors = Some(case::AsWritten(self.neighbors.into()));
        let core = given.core.as_mut().unwrap();
        let mut keys = json!({"customers": {"value": ["cid"]}});
        if self.keyed {
            keys["transactions"] = json!({"value": ["tid"]});
        }
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": keys,
            "time_columns": {
                "customers": {"value": null},
                "transactions": {"value": "paid"}
            },
            "relationships": [[
                {"table": "transactions", "column": "cid"},
                {"table": "customers", "column": "cid"}
            ]]
        });
        let materialize = core.materialize.as_mut().unwrap();
        materialize.indices = vec![json!({"t": "i64", "v": "1"})];
        materialize.anchor_time =
            json!({"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null});
        core.predict = None;
        given.until = case::Until::Materialize;
        given
    }

    /// The same tables as frames.
    fn graph(&self) -> sdm_host::Attachment {
        let int = |name: &str| Field::new(name, DataType::Int64, true);
        let customers = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                int("cid"),
                Field::new("name", DataType::Utf8, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(arrow_array::StringArray::from(vec!["ann"])),
            ],
        )
        .unwrap();
        let mut fields = vec![
            int("cid"),
            Field::new("amount", DataType::Float64, true),
            Field::new(
                "paid",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1; self.rows.len()])),
            Arc::new(Float64Array::from(
                self.rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            )),
            Arc::new(TimestampNanosecondArray::from(
                self.rows
                    .iter()
                    .map(|r| ANCHOR_NS + r.2 * MS)
                    .collect::<Vec<_>>(),
            )),
        ];
        if self.keyed {
            fields.insert(0, int("tid"));
            columns.insert(
                0,
                Arc::new(Int64Array::from(
                    self.rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
            );
        }
        let transactions = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let keyed = self.keyed;
        frames::Frames::new(vec![
            ("customers", customers),
            ("transactions", transactions),
        ])
        .graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "customers" => (json!(["cid"]), Value::Null),
                    _ if keyed => (json!(["tid"]), json!("paid")),
                    _ => (json!([]), json!("paid")),
                };
                table["primary_key"] = key;
                table["time_column"] = time;
            }
            schema["links"] = json!([[
                {"table": "transactions", "column": "cid"},
                {"table": "customers", "column": "cid"}
            ]]);
            if let Some(inference) = schema.get_mut("inference") {
                inference["links"] = json!([]);
            }
        })
    }

    /// The payload on frames, DuckDB, SQLite and the non-SQL reference
    /// source, by name.
    fn payloads(&self) -> Vec<(&'static str, Value)> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case();
        let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
            "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null});
        let index = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("cid", DataType::Int64, true)])),
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        )
        .unwrap();
        let values =
            json!({"num_neighbors": serde_json::from_str::<Value>(self.neighbors).unwrap()});
        let (mut steps, _) = frames::steps_given(self.graph(), &call, &index, Some(&values));
        let mut payloads = vec![("frames", steps.remove(0))];
        for source in ["duckdb", "sqlite", "memory"] {
            let observed = match source {
                "duckdb" => host::run(&given, &bases),
                "sqlite" => host::run_sqlite(&given, &bases, &repository()),
                _ => host::run_memory(&given, &bases, &layer::root()),
            }
            .unwrap();
            let materialized = observed
                .materialized
                .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
            payloads.push((source, materialized["payload"].clone()));
        }
        payloads
    }
}

/// The transactions each example of `payload` holds, as `(half, anchor
/// day, their amounts sorted)`, sorted.
fn kept(payload: &Value) -> Vec<(String, String, Vec<String>)> {
    let cells = |table: &Value| -> Vec<serde_json::Map<String, Value>> {
        let columns = table["columns"].as_array().unwrap();
        table["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                columns
                    .iter()
                    .map(|c| c.as_str().unwrap().to_owned())
                    .zip(row.as_array().unwrap().iter().cloned())
                    .collect()
            })
            .collect()
    };
    let mut found = Vec::new();
    for half in ["context", "predict"] {
        let sent = &payload[half]["related_tables"]["transactions"];
        let rows = if sent.is_null() {
            Vec::new()
        } else {
            cells(sent)
        };
        for example in cells(&payload[half]["instance_table"]) {
            let anchor = example["__kumo_anchor_time"].as_str().unwrap()[..10].to_owned();
            let mut amounts: Vec<String> = rows
                .iter()
                .filter(|row| row["instance_id"] == example["instance_id"])
                .map(|row| text(&row["amount"]))
                .collect();
            amounts.sort();
            found.push((half.to_owned(), anchor, amounts));
        }
    }
    found.sort();
    found
}

/// Each example's kept transactions as [`kept`] gives them.
fn examples(rows: Vec<(&str, &str, Vec<&str>)>) -> Vec<(String, String, Vec<String>)> {
    rows.into_iter()
        .map(|(half, day, amounts)| {
            let amounts = amounts.into_iter().map(str::to_owned).collect();
            (half.to_owned(), day.to_owned(), amounts)
        })
        .collect()
}

/// On a tie of times at the cut, every route keeps the smaller keys.
///
/// Assumptions:
/// - Transactions 11 (1.0), 21 (8.0), 23 (2.0) and 22 (4.0), in that
///   order in the table: 11 forty days before the anchor, the others all
///   ten days before it, at one instant; two kept a hop.
/// - Counted by hand: at 2024-03-01 the three tied are the newest, and 21
///   and 22 are kept (8.0 and 4.0); keeping the later rows in the table's
///   order would keep 23 and 22. At 2024-01-31 only 11 is up to the date.
#[test]
fn an_exact_tie_keeps_the_smaller_keys_on_every_route() {
    let ties = Ties {
        rows: vec![
            (11, 1.0, -40 * DAY_NS / MS),
            (21, 8.0, -10 * DAY_NS / MS),
            (23, 2.0, -10 * DAY_NS / MS),
            (22, 4.0, -10 * DAY_NS / MS),
        ],
        neighbors: "[2]",
        keyed: true,
    };

    for (route, payload) in ties.payloads() {
        assert_eq!(
            kept(&payload),
            examples(vec![
                ("context", "2024-01-31", vec!["1.0"]),
                ("predict", "2024-03-01", vec!["4.0", "8.0"]),
            ]),
            "{route}"
        );
    }
}

/// Of two rows a fraction of a second apart, every route keeps the later,
/// and none keeps a row after the example's date, though it is in the
/// date's second.
///
/// Assumptions:
/// - Transactions 11 (1.0) forty days before the anchor; 34 (16.0), 32
///   (2.0) and 31 (4.0), in that order in the table, all in one second
///   five days before it, at 0.500 s, 0.750 s and 0.250 s; 33 (8.0) 0.500 s
///   after the anchor; one kept a hop.
/// - Counted by hand: at 2024-03-01, 32 is kept (2.0), the latest of the
///   second; keeping the later row in the table's order would keep 31, and
///   the first, 34. 33 is after the anchor and never kept. At 2024-01-31,
///   11.
#[test]
fn of_rows_a_fraction_of_a_second_apart_every_route_keeps_the_later() {
    let ties = Ties {
        rows: vec![
            (11, 1.0, -40 * DAY_NS / MS),
            (34, 16.0, -5 * DAY_NS / MS + 500),
            (32, 2.0, -5 * DAY_NS / MS + 750),
            (31, 4.0, -5 * DAY_NS / MS + 250),
            (33, 8.0, 500),
        ],
        neighbors: "[1]",
        keyed: true,
    };

    for (route, payload) in ties.payloads() {
        assert_eq!(
            kept(&payload),
            examples(vec![
                ("context", "2024-01-31", vec!["1.0"]),
                ("predict", "2024-03-01", vec!["2.0"]),
            ]),
            "{route}"
        );
    }
}

/// On a tie of times at the cut in a table with no key, every route keeps
/// the rows its other columns order first, in name order: by `amount`,
/// then `cid`.
///
/// Assumptions:
/// - Transactions with no key and no id column: 1.0 forty days before the
///   anchor; then 4.0, 8.0 and 2.0 in that order in the table, all ten
///   days before it at one instant; two kept a hop.
/// - Counted by hand: at 2024-03-01, 2.0 and 4.0 are kept; keeping the
///   later rows in the table's order would keep 8.0 and 2.0, the first
///   ones 4.0 and 8.0. At 2024-01-31, 1.0.
#[test]
fn a_table_with_no_key_breaks_a_tie_by_its_other_columns_on_every_route() {
    let ties = Ties {
        rows: vec![
            (0, 1.0, -40 * DAY_NS / MS),
            (0, 4.0, -10 * DAY_NS / MS),
            (0, 8.0, -10 * DAY_NS / MS),
            (0, 2.0, -10 * DAY_NS / MS),
        ],
        neighbors: "[2]",
        keyed: false,
    };

    for (route, payload) in ties.payloads() {
        assert_eq!(
            kept(&payload),
            examples(vec![
                ("context", "2024-01-31", vec!["1.0"]),
                ("predict", "2024-03-01", vec!["2.0", "4.0"]),
            ]),
            "{route}"
        );
    }
}
