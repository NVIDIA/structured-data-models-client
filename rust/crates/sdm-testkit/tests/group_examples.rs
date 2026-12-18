// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each value of a column, `FOR EACH customers.city`, on
//! frames, DuckDB, which builds the table of values itself, SQLite and the
//! minimal non-SQL provider (`sdm_testkit::memory`), whose values the run
//! groups: the table of the values holds only the value; a city is a past
//! example at an anchor only where one of its customers joined by then,
//! read from the customers' own time column, and at every anchor where
//! customers have no time column; no customer who joined after an
//! example's anchor is in its model input.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type, TimestampNanosecondType};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::names;
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/context_examples.rs"]
mod context_examples;
use context_examples::context_examples;

#[path = "support/frame_graph.rs"]
mod frames;
use frames::Frames;

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Each city's customers' spending in the 30 days after an anchor.
const QUERY: &str = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city";

/// The prediction's anchor, 2024-03-01, in nanoseconds.
const ANCHOR_NS: i64 = 1_709_251_200_000_000_000;
const DAY_NS: i64 = 86_400_000_000_000;

/// Customers, as `(cid, city, day joined)`, days counted from the anchor:
/// Lyon's one customer joins 45 days before it, between two context
/// anchors; Paris's customer 5 joins 10 days before it, after every
/// context anchor.
const CUSTOMERS: [(i64, &str, i64); 5] = [
    (1, "Paris", -200),
    (2, "Paris", -200),
    (3, "Lyon", -45),
    (4, "Nice", -200),
    (5, "Paris", -10),
];

/// Transactions, as `(tid, cid, amount, day)`, none on a window's edge:
/// the earliest, 100 days before the anchor, puts the context anchors 30,
/// 60 and 90 days before it.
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

/// The context examples where customers are dated by `joined`, as `(city,
/// anchor's day, label)`, worked out by hand from [`TRANSACTIONS`]: Paris
/// 6.0 at 2023-12-02 (transactions 2 and 3), 0.0 at 2024-01-01, 80.0 at
/// 2024-01-31 (5 and 7, customer 5's included: a city's customers are read
/// as they are now); Nice 0.0 at each, its one transaction, day -95, in no
/// window; Lyon only at 2024-01-31, 32.0 (transaction 6), as its customer
/// joined on day -45, after 2023-12-02 and 2024-01-01.
fn dated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon", "2024-01-31", 32.0),
        ("Nice", "2023-12-02", 0.0),
        ("Nice", "2024-01-01", 0.0),
        ("Nice", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 6.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 80.0),
    ])
}

/// [`dated_labels`] where customers have no time column: Lyon is an
/// example at every anchor too, 0.0 at 2023-12-02 and 8.0 at 2024-01-01
/// (transaction 4, day -40).
fn undated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon", "2023-12-02", 0.0),
        ("Lyon", "2024-01-01", 8.0),
        ("Lyon", "2024-01-31", 32.0),
        ("Nice", "2023-12-02", 0.0),
        ("Nice", "2024-01-01", 0.0),
        ("Nice", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 6.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 80.0),
    ])
}

fn labelled(rows: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    rows.iter()
        .map(|(city, day, label)| ((*city).to_owned(), (*day).to_owned(), *label))
        .collect()
}

/// `base.binary`, its tables replaced by [`CUSTOMERS`] and
/// [`TRANSACTIONS`], customers dated by `joined` where `dated`, asked
/// [`QUERY`] for Paris.
fn cities(dated: bool) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let customers: Vec<String> = CUSTOMERS
        .iter()
        .map(|(cid, city, joined)| format!("({cid}, '{city}', {})", day(*joined)))
        .collect();
    let transactions: Vec<String> = TRANSACTIONS
        .iter()
        .map(|(tid, cid, amount, at)| format!("({tid}, {cid}, {amount:?}, {})", day(*at)))
        .collect();
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE customers (cid BIGINT, city VARCHAR, joined TIMESTAMP)".into(),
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
        "time_columns": {
            "customers": {"value": if dated { json!("joined") } else { Value::Null }},
            "transactions": {"value": "paid"}
        },
        "relationships": [[
            {"table": "transactions", "column": "cid"},
            {"table": "customers", "column": "cid"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices = vec![json!({"t": "utf8", "v": "Paris"})];
    given
}

/// The same rows as frames, and the call to materialize [`QUERY`] over
/// them; customers are dated where their graph says so ([`graph_of`]).
fn frames_of() -> (Frames, Value) {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let days = |days: Vec<i64>| {
        Arc::new(TimestampNanosecondArray::from(
            days.into_iter()
                .map(|d| ANCHOR_NS + d * DAY_NS)
                .collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let time = || Field::new("", DataType::Timestamp(TimeUnit::Nanosecond, None), true);
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let customers = batch(
        vec![
            Field::new("cid", DataType::Int64, true),
            Field::new("city", DataType::Utf8, true),
            time().with_name("joined"),
        ],
        vec![
            ints(CUSTOMERS.iter().map(|c| c.0).collect()),
            Arc::new(StringArray::from(
                CUSTOMERS.iter().map(|c| c.1).collect::<Vec<_>>(),
            )),
            days(CUSTOMERS.iter().map(|c| c.2).collect()),
        ],
    );
    let transactions = batch(
        vec![
            Field::new("tid", DataType::Int64, true),
            Field::new("cid", DataType::Int64, true),
            Field::new("amount", DataType::Float64, true),
            time().with_name("paid"),
        ],
        vec![
            ints(TRANSACTIONS.iter().map(|t| t.0).collect()),
            ints(TRANSACTIONS.iter().map(|t| t.1).collect()),
            Arc::new(Float64Array::from(
                TRANSACTIONS.iter().map(|t| t.2).collect::<Vec<_>>(),
            )),
            days(TRANSACTIONS.iter().map(|t| t.3).collect()),
        ],
    );
    let frames = Frames::new(vec![
        ("customers", customers),
        ("transactions", transactions),
    ]);
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    (frames, call)
}

/// The frame graph of [`frames_of`]'s frames.
fn graph_of(frames: &Frames, dated: bool) -> sdm_host::Attachment {
    frames.graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("cid", dated.then_some("joined")),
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
    })
}

/// The payload a materialize of [`QUERY`] for Paris sends on each source,
/// customers dated where `dated`.
fn payloads(dated: bool) -> Vec<(&'static str, Value)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = cities(dated);
    let (frames, call) = frames_of();
    let paris = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("city", DataType::Utf8, true)])),
        vec![Arc::new(StringArray::from(vec!["Paris"])) as ArrayRef],
    )
    .unwrap();
    let mut payloads = vec![(
        "frames",
        frames::payload(graph_of(&frames, dated), &call, &paris),
    )];
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository()).unwrap(),
        ),
        (
            "memory",
            host::run_memory(&given, &bases, &layer::root()).unwrap(),
        ),
    ] {
        let materialized = observed
            .materialized
            .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
        payloads.push((source, materialized["payload"].clone()));
    }
    payloads
}

/// Each context example of `payload`, as `(city, anchor's day, label)`,
/// sorted.
fn city_labels(payload: &Value) -> Vec<(String, String, f64)> {
    let mut labels: Vec<(String, String, f64)> = context_examples(&json!({ "payload": payload }))
        .into_iter()
        .map(|(city, anchor, label)| {
            (
                city.as_str().unwrap().to_owned(),
                anchor[..10].to_owned(),
                label,
            )
        })
        .collect();
    labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    labels
}

/// The position of the column `name` among the columns of `rows`.
fn at(rows: &Value, name: &str) -> usize {
    let columns = rows["columns"].as_array().unwrap();
    columns
        .iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("no {name}: {columns:?}"))
}

/// Each row of `table` in the payload's `half` (`context` or `predict`):
/// the day of each of `columns` (the first ten characters of its text) and
/// its example's anchor's day, sorted.
fn dated_rows(
    payload: &Value,
    half: &str,
    table: &str,
    columns: &[&str],
) -> Vec<(Vec<String>, String)> {
    let examples = &payload[half]["instance_table"];
    let (id, anchor) = (
        at(examples, "instance_id"),
        at(examples, "__kumo_anchor_time"),
    );
    let anchors: Vec<(Value, String)> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row[id].clone(),
                row[anchor].as_str().unwrap()[..10].to_owned(),
            )
        })
        .collect();
    let rows = &payload[half]["related_tables"][table];
    let example = at(rows, "instance_id");
    let read: Vec<usize> = columns.iter().map(|c| at(rows, c)).collect();
    let mut found: Vec<(Vec<String>, String)> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let anchor = &anchors
                .iter()
                .find(|(id, _)| *id == row[example])
                .unwrap()
                .1;
            let values = read
                .iter()
                .map(|&at| row[at].as_str().unwrap().chars().take(10).collect())
                .collect();
            (values, anchor.clone())
        })
        .collect();
    found.sort();
    found
}

/// Each city's past examples and their labels are the same on every
/// source: a city is an example at an anchor only where one of its
/// customers joined by then, and each label sums its customers'
/// transactions in the 30 days after the anchor.
///
/// Assumptions:
/// - Customers are dated by `joined`; Lyon's one customer joined on day
///   -45, between the context anchors of days -60 and -30.
/// - Each label is counted by hand ([`dated_labels`]).
#[test]
fn a_city_is_an_example_only_once_one_of_its_customers_joined() {
    for (source, payload) in payloads(true) {
        assert_eq!(city_labels(&payload), dated_labels(), "{source}");
    }
}

/// Where customers have no time column, every city is an example at every
/// anchor, labelled as where they are dated.
///
/// Assumptions:
/// - The same rows as [`a_city_is_an_example_only_once_one_of_its_customers_joined`],
///   customers given no time column.
/// - Each label is counted by hand ([`undated_labels`]).
#[test]
fn every_city_is_an_example_at_every_anchor_where_customers_are_undated() {
    for (source, payload) in payloads(false) {
        assert_eq!(city_labels(&payload), undated_labels(), "{source}");
    }
}

/// The table of the cities sent to the model holds the city alone: no
/// count of its customers and no time of its own.
///
/// Assumptions:
/// - Customers are dated by `joined`, the case in which the table of
///   values had a time column before.
#[test]
fn the_table_of_cities_sent_to_the_model_holds_the_city_alone() {
    let name = names::value_table("customers", "city");
    for (source, payload) in payloads(true) {
        for half in ["context", "predict"] {
            let table = &payload[half]["related_tables"][&name];
            assert_eq!(
                table["columns"],
                json!(["instance_id", "city"]),
                "{source} {half}: {table}"
            );
        }
    }
}

/// No customer who joined after an example's anchor, and no transaction
/// after it, is in its model input: Paris's customer who joined on day
/// -10 is in the prediction's input only, and Lyon's, who joined on day
/// -45, in Lyon's example of 2024-01-31 only.
///
/// Assumptions:
/// - Customers are dated by `joined`; the context's anchors are days -90,
///   -60 and -30 (2023-12-02, 2024-01-01, 2024-01-31), the prediction's day
///   0 (2024-03-01).
/// - The payload sends each customer's city and join date, not its key.
#[test]
fn no_customer_who_joined_after_an_anchor_is_in_that_example_s_input() {
    for (source, payload) in payloads(true) {
        let context = dated_rows(&payload, "context", "customers", &["city", "joined"]);
        assert!(!context.is_empty(), "{source}");
        for (row, anchor) in &context {
            assert!(row[1] <= *anchor, "{source}: {row:?} at {anchor}");
        }
        assert!(
            context.iter().all(|(row, _)| row[1] != "2024-02-20"),
            "{source}: {context:?}"
        );
        let lyon: Vec<&String> = context
            .iter()
            .filter(|(row, _)| row[0] == "Lyon")
            .map(|(_, anchor)| anchor)
            .collect();
        assert!(!lyon.is_empty(), "{source}");
        assert!(
            lyon.iter().all(|anchor| *anchor == "2024-01-31"),
            "{source}: {lyon:?}"
        );
        let predicted = dated_rows(&payload, "predict", "customers", &["city", "joined"]);
        let paris = |joined: &str| {
            (
                vec![String::from("Paris"), String::from(joined)],
                String::from("2024-03-01"),
            )
        };
        assert_eq!(
            predicted,
            [
                paris("2023-08-14"),
                paris("2023-08-14"),
                paris("2024-02-20")
            ],
            "{source}"
        );
        for half in ["context", "predict"] {
            for (row, anchor) in dated_rows(&payload, half, "transactions", &["paid"]) {
                assert!(row[0] <= anchor, "{source} {half}: {row:?} at {anchor}");
            }
        }
    }
}

/// A source that groups the values itself is asked for the values alone,
/// and, for when each city drawn first has a customer, one more read: the
/// earliest join of each city's customers, by their own time column, one
/// row a city.
///
/// Assumptions:
/// - DuckDB builds the table of values itself; the three cities are drawn
///   in one draw.
#[test]
fn a_source_grouping_the_values_reads_each_city_s_first_customer_once() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&cities(true), &bases).unwrap();
    let requests: Vec<&Value> = observed.fetches.iter().map(|f| &f["request"]).collect();
    let grouped: Vec<&Value> = requests
        .iter()
        .filter_map(|r| r["table"].get("group"))
        .collect();
    assert!(!grouped.is_empty(), "{requests:?}");
    for group in grouped {
        assert_eq!(group["columns"], json!(["city"]), "{group}");
        let [side] = group["sides"].as_array().unwrap().as_slice() else {
            panic!("{group}")
        };
        assert_eq!(side["columns"], json!(["city"]), "{group}");
        assert_eq!(side.as_object().unwrap().len(), 2, "{group}");
    }
    let firsts: Vec<&&Value> = requests
        .iter()
        .filter(|r| {
            r["request"] == "neighbors"
                && r["table"]["source"].as_array().unwrap().last() == Some(&json!("customers"))
                && r["columns"] == json!(["joined"])
        })
        .collect();
    assert_eq!(firsts.len(), 1, "{requests:?}");
    assert_eq!(firsts[0]["per_seed"], json!(1));
}

/// The labels of each city at one anchor, on frames, take a city only
/// where one of its customers joined by then.
///
/// Assumptions:
/// - Customers are dated by `joined`; Lyon's customer joined on day -45.
/// - The labels are those of [`dated_labels`] at each anchor.
#[test]
fn the_labels_at_an_anchor_take_a_city_only_once_one_of_its_customers_joined() {
    let (frames, _) = frames_of();
    let graph = || graph_of(&frames, true);
    let at = |day: i64| {
        let call = json!({"query": QUERY, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": (ANCHOR_NS + day * DAY_NS).to_string(),
                "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let rows = frames::labels(graph(), &call);
        let cities = rows.column(0).as_string::<i32>();
        let (anchors, labels) = (rows.column(1), rows.column(2));
        let mut found: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| {
                let anchor = match anchors.data_type() {
                    DataType::Int64 => anchors.as_primitive::<Int64Type>().value(row),
                    _ => anchors.as_primitive::<TimestampNanosecondType>().value(row),
                };
                assert_eq!(anchor, ANCHOR_NS + day * DAY_NS);
                let label = match labels.data_type() {
                    DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
                    _ => labels.as_primitive::<Float64Type>().value(row),
                };
                (cities.value(row).to_owned(), label)
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    };
    assert_eq!(
        at(-60),
        [("Nice".to_owned(), 0.0), ("Paris".to_owned(), 0.0)]
    );
    assert_eq!(
        at(-30),
        [
            ("Lyon".to_owned(), 32.0),
            ("Nice".to_owned(), 0.0),
            ("Paris".to_owned(), 80.0)
        ]
    );
}
