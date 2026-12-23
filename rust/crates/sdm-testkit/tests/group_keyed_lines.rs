// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables over order lines, which are keyed by two columns
//! and have no date of their own, `ON` their order's date: the customer's
//! gender, two links up, and the promotions of the order, up to the order
//! and down into a table of the orders' promotions that has no key. Each
//! group is
//! labelled alike on frames, DuckDB and SQLite, and the model input holds
//! no row dated after its example.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::names;
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{dated_rows, frames, repository};

/// The anchor, 2024-03-01, in nanoseconds.
const ANCHOR_NS: i64 = 1_709_251_200_000_000_000;
const DAY_NS: i64 = 86_400_000_000_000;

/// Customers, as `(customer_id, gender)`.
const CUSTOMERS: [(i64, &str); 3] = [(1, "F"), (2, "M"), (3, "F")];

/// Orders, as `(order_id, customer_id, day)`, days counted from the
/// anchor: 9 to 11 before it, 12 to 14 in the 30 days after it, 15 past
/// them.
const ORDERS: [(i64, i64, i64); 7] = [
    (9, 1, -100),
    (10, 1, -20),
    (11, 2, -10),
    (12, 1, 5),
    (13, 3, 10),
    (14, 2, 20),
    (15, 1, 40),
];

/// Order lines, as `(order_id, line_no, expense)`, keyed by both.
const LINES: [(i64, i64, f64); 9] = [
    (9, 1, 0.5),
    (10, 1, 1.0),
    (10, 2, 2.0),
    (11, 1, 4.0),
    (12, 1, 8.0),
    (12, 2, 16.0),
    (13, 1, 32.0),
    (14, 1, 64.0),
    (15, 1, 128.0),
];

/// Promotions, as `(promotion_id, name)`.
const PROMOTIONS: [(i64, &str); 2] = [(1, "spring"), (2, "summer")];

/// The promotions each order had, as `(order_id, promotion_id)`, a table
/// with no key: orders 10 and 12 had both.
const ORDER_PROMOTIONS: [(i64, i64); 9] = [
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

/// Each (gender, promotion)'s order lines' expense in the 30 days after
/// an anchor, counted by the order's date.
const QUERY: &str = "PREDICT SUM(order_lines.expense, 0, 30, days ON order_lines.order_id -> \
                     orders.order_id -> orders.ordered) FOR EACH (order_lines.order_id -> \
                     orders.order_id -> orders.customer_id -> customers.customer_id -> \
                     customers.gender, order_lines.order_id -> orders.order_id -> \
                     order_promotions.order_id -> order_promotions.promotion_id)";

/// The links, the same on every source.
fn links() -> Value {
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    json!([
        [at("orders", "customer_id"), at("customers", "customer_id")],
        [at("order_lines", "order_id"), at("orders", "order_id")],
        [at("order_promotions", "order_id"), at("orders", "order_id")],
        [
            at("order_promotions", "promotion_id"),
            at("promotions", "promotion_id")
        ]
    ])
}

/// The shop as a case: `base.binary`, its tables replaced by these, asked
/// [`QUERY`] for (F, 1) at the anchor.
fn case() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let rows = |rows: Vec<String>| rows.join(", ");
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE customers (customer_id BIGINT, gender VARCHAR)".into(),
        format!(
            "INSERT INTO customers VALUES {}",
            rows(
                CUSTOMERS
                    .iter()
                    .map(|(id, gender)| format!("({id}, '{gender}')"))
                    .collect()
            )
        ),
        "CREATE TABLE orders (order_id BIGINT, customer_id BIGINT, ordered TIMESTAMP)".into(),
        format!(
            "INSERT INTO orders VALUES {}",
            rows(
                ORDERS
                    .iter()
                    .map(|(id, customer, at)| format!("({id}, {customer}, {})", day(*at)))
                    .collect()
            )
        ),
        "CREATE TABLE order_lines (order_id BIGINT, line_no BIGINT, expense DOUBLE)".into(),
        format!(
            "INSERT INTO order_lines VALUES {}",
            rows(
                LINES
                    .iter()
                    .map(|(order, line, expense)| format!("({order}, {line}, {expense:?})"))
                    .collect()
            )
        ),
        "CREATE TABLE promotions (promotion_id BIGINT, name VARCHAR)".into(),
        format!(
            "INSERT INTO promotions VALUES {}",
            rows(
                PROMOTIONS
                    .iter()
                    .map(|(id, name)| format!("({id}, '{name}')"))
                    .collect()
            )
        ),
        "CREATE TABLE order_promotions (order_id BIGINT, promotion_id BIGINT)".into(),
        format!(
            "INSERT INTO order_promotions VALUES {}",
            rows(
                ORDER_PROMOTIONS
                    .iter()
                    .map(|(order, promotion)| format!("({order}, {promotion})"))
                    .collect()
            )
        ),
    ]);
    given.input.pql = QUERY.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "customers": {"value": ["customer_id"]},
            "orders": {"value": ["order_id"]},
            "order_lines": {"value": ["order_id", "line_no"]},
            "promotions": {"value": ["promotion_id"]}
        },
        "time_columns": {
            "customers": {"value": null},
            "orders": {"value": "ordered"},
            "order_lines": {"value": null},
            "promotions": {"value": null},
            "order_promotions": {"value": null}
        },
        "relationships": links()
    });
    let materialize = core.materialize.as_mut().unwrap();
    materialize.anchor_time =
        json!({"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null});
    materialize.indices = Vec::new();
    materialize.tuples = Some(Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("gender", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["F"])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("promotion_id", DataType::Int64, true)),
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
        ),
    ])));
    core.predict = None;
    given.until = case::Until::Materialize;
    given
}

/// The same tables as frames, keyed, dated and linked as [`case`] says.
fn graph() -> sdm_host::Attachment {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let int = |name: &str| Field::new(name, DataType::Int64, true);
    let customers = batch(
        vec![
            int("customer_id"),
            Field::new("gender", DataType::Utf8, true),
        ],
        vec![
            ints(CUSTOMERS.iter().map(|c| c.0).collect()),
            Arc::new(StringArray::from(
                CUSTOMERS.iter().map(|c| c.1).collect::<Vec<_>>(),
            )),
        ],
    );
    let orders = batch(
        vec![
            int("order_id"),
            int("customer_id"),
            Field::new(
                "ordered",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ],
        vec![
            ints(ORDERS.iter().map(|o| o.0).collect()),
            ints(ORDERS.iter().map(|o| o.1).collect()),
            Arc::new(TimestampNanosecondArray::from(
                ORDERS
                    .iter()
                    .map(|o| ANCHOR_NS + o.2 * DAY_NS)
                    .collect::<Vec<_>>(),
            )),
        ],
    );
    let lines = batch(
        vec![
            int("order_id"),
            int("line_no"),
            Field::new("expense", DataType::Float64, true),
        ],
        vec![
            ints(LINES.iter().map(|l| l.0).collect()),
            ints(LINES.iter().map(|l| l.1).collect()),
            Arc::new(Float64Array::from(
                LINES.iter().map(|l| l.2).collect::<Vec<_>>(),
            )),
        ],
    );
    let promotions = batch(
        vec![
            int("promotion_id"),
            Field::new("name", DataType::Utf8, true),
        ],
        vec![
            ints(PROMOTIONS.iter().map(|p| p.0).collect()),
            Arc::new(StringArray::from(
                PROMOTIONS.iter().map(|p| p.1).collect::<Vec<_>>(),
            )),
        ],
    );
    let order_promotions = batch(
        vec![int("order_id"), int("promotion_id")],
        vec![
            ints(ORDER_PROMOTIONS.iter().map(|p| p.0).collect()),
            ints(ORDER_PROMOTIONS.iter().map(|p| p.1).collect()),
        ],
    );
    frames::Frames::new(vec![
        ("customers", customers),
        ("orders", orders),
        ("order_lines", lines),
        ("promotions", promotions),
        ("order_promotions", order_promotions),
    ])
    .graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => (json!(["customer_id"]), Value::Null),
                "orders" => (json!(["order_id"]), json!("ordered")),
                "order_lines" => (json!(["order_id", "line_no"]), Value::Null),
                "promotions" => (json!(["promotion_id"]), Value::Null),
                _ => (json!([]), Value::Null),
            };
            table["primary_key"] = key;
            table["time_column"] = time;
        }
        schema["links"] = links();
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// The labels' rows as `(gender promotion, label)`, sorted.
fn labelled(source: &str, rows: &RecordBatch) -> Vec<(String, f64)> {
    let group = rows.column(0).as_struct_opt().unwrap_or_else(|| {
        panic!(
            "{source}: the group is not a tuple: {:?}",
            rows.column(0).data_type()
        )
    });
    let (gender, promotion) = (
        group.column(0).as_string::<i32>(),
        group.column(1).as_primitive::<Int64Type>(),
    );
    let target = rows.column(2).as_primitive::<Float32Type>();
    let mut found: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            (
                format!("{} {}", gender.value(row), promotion.value(row)),
                f64::from(target.value(row)),
            )
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// The groups at the anchor and their labels, counted by hand: a group
/// exists once one of its lines' orders is dated by the anchor, (F, 1) by
/// order 9, (F, 2) by order 10, (M, 2) by order 11; (M, 1) never. Over
/// the 30 days after the anchor: (F, 1) orders 12 (8 + 16) and 13 (32),
/// 56; (F, 2) order 12, 24; (M, 2) order 14, 64. Order 15 is past the
/// window.
fn hand_labels() -> Vec<(String, f64)> {
    [("F 1", 56.0), ("F 2", 24.0), ("M 2", 64.0)]
        .iter()
        .map(|(group, label)| ((*group).to_owned(), *label))
        .collect()
}

/// Each (gender, promotion) is labelled alike on frames, DuckDB and SQLite
/// on the labels route, as counted by hand.
///
/// Assumptions:
/// - The labels are asked at 2024-03-01; each label is counted by hand
///   ([`hand_labels`]).
/// - `order_promotions` is declared with no key, and none of its columns
///   is unique, so none is found.
#[test]
fn each_gender_and_promotion_of_keyed_lines_is_labelled_alike_on_every_source() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let call = json!({"query": QUERY, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let on = |sqlite: Option<&std::path::Path>| {
        host::labels_on(&case(), &bases, sqlite, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("not labelled: {answer:?}"))
    };
    let found = [
        (
            "frames",
            labelled("frames", &frames::labels(graph(), &call)),
        ),
        ("duckdb", labelled("duckdb", &on(None))),
        ("sqlite", labelled("sqlite", &on(Some(&repository())))),
    ];
    for (source, labels) in found {
        assert_eq!(labels, hand_labels(), "{source}");
    }
}

/// The group's parts as the payload names its tables.
fn parts() -> Vec<(String, String)> {
    vec![
        ("customers".into(), "gender".into()),
        ("order_promotions".into(), "promotion_id".into()),
    ]
}

/// Each dated row of `payload`'s `half` as `(table, day, its example's
/// anchor's day)`: an order by its date, and an order line and a member of
/// the group by the date of their order, sent beside them.
fn dated(payload: &Value, half: &str) -> Vec<(String, String, String)> {
    let members = names::member_table(&parts());
    let mut found = Vec::new();
    for table in ["orders", "order_lines", members.as_str()] {
        let columns = payload[half]["related_tables"][table]["columns"]
            .as_array()
            .unwrap_or_else(|| panic!("{half}: no {table}"));
        let date = columns
            .iter()
            .filter_map(Value::as_str)
            .find(|c| *c == "ordered" || c.starts_with("__kumo_time_"))
            .unwrap_or_else(|| panic!("{half}: {table} sends no date: {columns:?}"));
        for (days, anchor) in dated_rows(payload, half, table, &[date]) {
            found.push((table.to_owned(), days[0].clone(), anchor));
        }
    }
    found
}

/// The model input of each example holds no order, order line or member
/// of the group dated after its anchor, on frames, DuckDB and SQLite.
///
/// Assumptions:
/// - (F, 1) is asked at 2024-03-01; orders 12 to 15, and their lines, are
///   dated after it; order 9 dates the data from 2023-11-22, so the past
///   examples are at 2023-12-02, 2024-01-01 and 2024-01-31.
#[test]
fn the_model_input_holds_no_row_after_its_example_s_anchor() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = case();
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    let tuples = given
        .core
        .as_ref()
        .unwrap()
        .materialize
        .as_ref()
        .unwrap()
        .tuples
        .clone();
    let tuples = tuples.unwrap();
    let wanted = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "group",
            tuples.data_type().clone(),
            true,
        )])),
        vec![tuples],
    )
    .unwrap();
    let mut payloads = vec![("frames", frames::payload(graph(), &call, &wanted))];
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository()).unwrap(),
        ),
    ] {
        let materialized = observed
            .materialized
            .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
        payloads.push((source, materialized["payload"].clone()));
    }
    for (source, payload) in &payloads {
        for half in ["context", "predict"] {
            let rows = dated(payload, half);
            assert!(!rows.is_empty(), "{source} {half}: no dated row");
            for (table, day, anchor) in rows {
                assert!(
                    day <= anchor,
                    "{source} {half}: {table} of {day} at {anchor}"
                );
            }
        }
    }
}
