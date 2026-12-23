// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each value of a date column, `FOR EACH
//! customers.cohort`: each date is one group, with the same group IDs and
//! the same labels on frames and DuckDB.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host};
use serde_json::{Value, json};

#[path = "support/context_examples.rs"]
mod context_examples;
use context_examples::context_examples;

// Its labels run is not used here.
#[path = "support/frame_graph.rs"]
#[allow(dead_code)]
mod frames;
use frames::Frames;

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Each cohort's spending in the 30 days after an anchor.
const QUERY: &str = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cohort";

/// The prediction's anchor, 2024-03-01, in nanoseconds.
const ANCHOR_NS: i64 = 1_709_251_200_000_000_000;
const DAY_NS: i64 = 86_400_000_000_000;

/// Customers, as `(cid, cohort)`, the cohort a date: three dates, so three
/// groups.
const CUSTOMERS: [(i64, &str); 5] = [
    (1, "2023-03-01"),
    (2, "2023-03-01"),
    (3, "2023-06-01"),
    (4, "2023-09-01"),
    (5, "2023-03-01"),
];

/// Each cohort's days since 1970-01-01, counted by hand.
const DAYS: [(&str, i32); 3] = [
    ("2023-03-01", 19_417),
    ("2023-06-01", 19_509),
    ("2023-09-01", 19_601),
];

/// Transactions, as `(tid, cid, amount, day)`, days counted from the
/// anchor, none on a window's edge: the earliest, 100 days before the
/// anchor, puts the context anchors 30, 60 and 90 days before it.
const TRANSACTIONS: [(i64, i64, f64, i64); 9] = [
    (1, 1, 1.0, -100),
    (2, 2, 2.0, -80),
    (3, 1, 4.0, -70),
    (4, 3, 8.0, -40),
    (5, 2, 16.0, -20),
    (6, 3, 32.0, -15),
    (7, 5, 64.0, -5),
    (8, 1, 128.0, 10),
    (9, 4, 256.0, -95),
];

/// The context examples, as `(cohort, anchor's day, label)`, counted by
/// hand from [`TRANSACTIONS`]. Anchors at days -90 (2023-12-02), -60
/// (2024-01-01) and -30 (2024-01-31); each label sums the 30 days after.
/// 2023-03-01 (customers 1, 2, 5): 6.0 (transactions 2 and 3), 0.0, 80.0
/// (5 and 7). 2023-06-01 (customer 3): 0.0, 8.0 (4), 32.0 (6).
/// 2023-09-01 (customer 4): 0.0 at each, its one transaction, day -95,
/// in no window. A cohort's group ID is its midnight's timestamp, as
/// frames write it.
const LABELS: [(&str, &str, f64); 9] = [
    ("2023-03-01", "2023-12-02", 6.0),
    ("2023-03-01", "2024-01-01", 0.0),
    ("2023-03-01", "2024-01-31", 80.0),
    ("2023-06-01", "2023-12-02", 0.0),
    ("2023-06-01", "2024-01-01", 8.0),
    ("2023-06-01", "2024-01-31", 32.0),
    ("2023-09-01", "2023-12-02", 0.0),
    ("2023-09-01", "2024-01-01", 0.0),
    ("2023-09-01", "2024-01-31", 0.0),
];

/// `base.binary`, its tables replaced by [`CUSTOMERS`], the cohort a
/// `DATE`, and [`TRANSACTIONS`], asked [`QUERY`] for 2023-03-01.
fn cohorts() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let customers: Vec<String> = CUSTOMERS
        .iter()
        .map(|(cid, cohort)| format!("({cid}, DATE '{cohort}')"))
        .collect();
    let transactions: Vec<String> = TRANSACTIONS
        .iter()
        .map(|(tid, cid, amount, at)| {
            format!("({tid}, {cid}, {amount:?}, TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY)")
        })
        .collect();
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE customers (cid BIGINT, cohort DATE)".into(),
        format!("INSERT INTO customers VALUES {}", customers.join(", ")),
        "CREATE TABLE transactions (tid BIGINT, cid BIGINT, amount DOUBLE, paid TIMESTAMP)".into(),
        format!(
            "INSERT INTO transactions VALUES {}",
            transactions.join(", ")
        ),
    ]);
    given.input.pql = QUERY.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"customers": {"value": ["cid"]}, "transactions": {"value": ["tid"]}},
        "time_columns": {"customers": {"value": null}, "transactions": {"value": "paid"}},
        "relationships": [[
            {"table": "transactions", "column": "cid"},
            {"table": "customers", "column": "cid"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices =
        vec![json!({"t": "date32", "v": DAYS[0].1.to_string()})];
    given
}

/// The payload of a materialize of [`QUERY`] for 2023-03-01 over the same
/// rows as frames, the cohort a `date32`.
fn frames_payload() -> Value {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let days = |cohort: &str| DAYS.iter().find(|(text, _)| *text == cohort).unwrap().1;
    let customers = batch(
        vec![
            Field::new("cid", DataType::Int64, true),
            Field::new("cohort", DataType::Date32, true),
        ],
        vec![
            ints(CUSTOMERS.iter().map(|c| c.0).collect()),
            Arc::new(Date32Array::from(
                CUSTOMERS.iter().map(|c| days(c.1)).collect::<Vec<_>>(),
            )),
        ],
    );
    let transactions = batch(
        vec![
            Field::new("tid", DataType::Int64, true),
            Field::new("cid", DataType::Int64, true),
            Field::new("amount", DataType::Float64, true),
            Field::new(
                "paid",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ],
        vec![
            ints(TRANSACTIONS.iter().map(|t| t.0).collect()),
            ints(TRANSACTIONS.iter().map(|t| t.1).collect()),
            Arc::new(Float64Array::from(
                TRANSACTIONS.iter().map(|t| t.2).collect::<Vec<_>>(),
            )),
            Arc::new(TimestampNanosecondArray::from(
                TRANSACTIONS
                    .iter()
                    .map(|t| ANCHOR_NS + t.3 * DAY_NS)
                    .collect::<Vec<_>>(),
            )),
        ],
    );
    let frames = Frames::new(vec![
        ("customers", customers),
        ("transactions", transactions),
    ]);
    let graph = frames.graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("cid", None),
                _ => ("tid", Some("paid")),
            };
            table["primary_key"] = json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        schema["links"] = json!([[
            {"table": "transactions", "column": "cid"},
            {"table": "customers", "column": "cid"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    });
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    let wanted = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "cohort",
            DataType::Date32,
            true,
        )])),
        vec![Arc::new(Date32Array::from(vec![DAYS[0].1])) as ArrayRef],
    )
    .unwrap();
    frames::payload(graph, &call, &wanted)
}

/// Each context example of `payload`, as `(group ID, anchor's day,
/// label)`, sorted.
fn examples(payload: &Value) -> Vec<(Value, String, f64)> {
    let mut found: Vec<(Value, String, f64)> = context_examples(&json!({ "payload": payload }))
        .into_iter()
        .map(|(group, anchor, label)| (group, anchor[..10].to_owned(), label))
        .collect();
    found.sort_by(|a, b| (a.0.to_string(), &a.1).cmp(&(b.0.to_string(), &b.1)));
    found
}

/// Each date of a date column is one group on DuckDB as on frames: the
/// same group IDs, each labelled with its customers' spending.
///
/// Assumptions:
/// - Customers have no time column, so each cohort is an example at each
///   of the three context anchors.
/// - Each label is counted by hand ([`LABELS`]).
#[test]
fn each_date_of_a_date_column_is_one_group_on_duckdb_as_on_frames() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = cohorts();
    let expected: Vec<(Value, String, f64)> = LABELS
        .iter()
        .map(|(cohort, day, label)| {
            (
                json!(format!("{cohort}T00:00:00.000000Z")),
                (*day).to_owned(),
                *label,
            )
        })
        .collect();
    let observed = host::run(&given, &bases).unwrap();
    let duckdb = observed
        .materialized
        .unwrap_or_else(|| panic!("duckdb: not materialized: {:?}", observed.answer));

    assert_eq!(examples(&frames_payload()), expected, "frames");
    assert_eq!(examples(&duckdb["payload"]), expected, "duckdb");
}
