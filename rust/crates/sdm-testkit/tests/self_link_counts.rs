// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Aggregations through a link of a table to itself, employees to their
//! manager: each manager's reports are the rows whose `manager_id` is the
//! manager's key, counted and summed alike on frames, DuckDB and SQLite.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host};
use serde_json::json;

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;

fn repository() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// The anchor, 2024-03-01, in nanoseconds.
const ANCHOR_NS: i64 = 1_709_251_200_000_000_000;
const DAY_NS: i64 = 86_400_000_000_000;

/// Employees, as `(employee_id, manager_id, day hired)`, days counted from
/// the anchor. By the anchor, 1 has two reports (2, 3; 5 is hired after
/// it), 2 has two (4, and 7, hired on the anchor's day), 3 has one (8),
/// and 4, 6, 7 and 8 have none.
const EMPLOYEES: [(i64, Option<i64>, i64); 8] = [
    (1, None, -100),
    (2, Some(1), -90),
    (3, Some(1), -80),
    (4, Some(2), -10),
    (5, Some(1), 10),
    (6, None, -50),
    (7, Some(2), 0),
    (8, Some(3), -5),
];

/// Orders, as `(order_id, employee_id, amount, day)`: order 7, 40 days
/// after the anchor, is past every window; order 9, before the anchor,
/// dates the data from day -60.
const ORDERS: [(i64, i64, f64, i64); 8] = [
    (1, 1, 1000.0, 5),
    (2, 2, 10.0, 5),
    (3, 3, 20.0, 10),
    (4, 4, 40.0, 15),
    (5, 7, 80.0, 20),
    (6, 8, 160.0, 25),
    (7, 2, 320.0, 40),
    (9, 6, 5.0, -60),
];

/// Each manager's reports' orders in the 30 days after the anchor, for the
/// managers with at least two reports hired by then.
const QUERY: &str = "PREDICT SUM(employees.manager_id -> employees.employee_id -> \
                     orders.employee_id -> orders.amount, 0, 30, days) FOR EACH \
                     employees.employee_id WHERE COUNT(employees.manager_id -> employees.*, \
                     -INF, 0) >= 2";

/// The shop as a case: `base.binary`, its tables replaced by [`EMPLOYEES`]
/// and [`ORDERS`].
fn case() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let employees: Vec<String> = EMPLOYEES
        .iter()
        .map(|(id, manager, hired)| {
            let manager = manager.map_or("NULL".to_owned(), |m| m.to_string());
            format!("({id}, {manager}, {})", day(*hired))
        })
        .collect();
    let orders: Vec<String> = ORDERS
        .iter()
        .map(|(id, employee, amount, at)| format!("({id}, {employee}, {amount:?}, {})", day(*at)))
        .collect();
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE employees (employee_id BIGINT, manager_id BIGINT, hired TIMESTAMP)".into(),
        format!("INSERT INTO employees VALUES {}", employees.join(", ")),
        "CREATE TABLE orders (order_id BIGINT, employee_id BIGINT, amount DOUBLE, \
         ordered TIMESTAMP)"
            .into(),
        format!("INSERT INTO orders VALUES {}", orders.join(", ")),
    ]);
    given.input.pql = QUERY.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "employees": {"value": ["employee_id"]},
            "orders": {"value": ["order_id"]}
        },
        "time_columns": {"employees": {"value": "hired"}, "orders": {"value": "ordered"}},
        "relationships": [
            [{"table": "employees", "column": "manager_id"},
             {"table": "employees", "column": "employee_id"}],
            [{"table": "orders", "column": "employee_id"},
             {"table": "employees", "column": "employee_id"}]
        ]
    });
    given
}

/// The same tables as frames, keyed, dated and linked as [`case`] says.
fn graph() -> sdm_host::Attachment {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let days = |days: Vec<i64>| {
        Arc::new(TimestampNanosecondArray::from(
            days.into_iter()
                .map(|d| ANCHOR_NS + d * DAY_NS)
                .collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let time = |name: &str| Field::new(name, DataType::Timestamp(TimeUnit::Nanosecond, None), true);
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let employees = batch(
        vec![
            Field::new("employee_id", DataType::Int64, true),
            Field::new("manager_id", DataType::Int64, true),
            time("hired"),
        ],
        vec![
            ints(EMPLOYEES.iter().map(|e| e.0).collect()),
            Arc::new(Int64Array::from(
                EMPLOYEES.iter().map(|e| e.1).collect::<Vec<_>>(),
            )),
            days(EMPLOYEES.iter().map(|e| e.2).collect()),
        ],
    );
    let orders = batch(
        vec![
            Field::new("order_id", DataType::Int64, true),
            Field::new("employee_id", DataType::Int64, true),
            Field::new("amount", DataType::Float64, true),
            time("ordered"),
        ],
        vec![
            ints(ORDERS.iter().map(|o| o.0).collect()),
            ints(ORDERS.iter().map(|o| o.1).collect()),
            Arc::new(Float64Array::from(
                ORDERS.iter().map(|o| o.2).collect::<Vec<_>>(),
            )),
            days(ORDERS.iter().map(|o| o.3).collect()),
        ],
    );
    Frames::new(vec![("employees", employees), ("orders", orders)]).graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "employees" => ("employee_id", "hired"),
                _ => ("order_id", "ordered"),
            };
            table["primary_key"] = json!([key]);
            table["time_column"] = json!(time);
        }
        schema["links"] = json!([
            [{"table": "employees", "column": "manager_id"},
             {"table": "employees", "column": "employee_id"}],
            [{"table": "orders", "column": "employee_id"},
             {"table": "employees", "column": "employee_id"}]
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// The labels' rows as `(employee_id, label)`, sorted.
fn labelled(rows: &RecordBatch) -> Vec<(i64, f64)> {
    let entity = rows.column(0).as_primitive::<Int64Type>();
    let target = rows.column(2).as_primitive::<Float32Type>();
    let mut found: Vec<(i64, f64)> = (0..rows.num_rows())
        .map(|row| (entity.value(row), f64::from(target.value(row))))
        .collect();
    found.sort_by_key(|(entity, _)| *entity);
    found
}

/// The labels of [`QUERY`] at the anchor on each source.
fn labels() -> Vec<(&'static str, Vec<(i64, f64)>)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let call = json!({"query": QUERY, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let on = |sqlite: Option<&std::path::Path>| {
        host::labels_on(&case(), &bases, sqlite, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("not labelled: {answer:?}"))
    };
    vec![
        ("frames", labelled(&frames::labels(graph(), &call))),
        ("duckdb", labelled(&on(None))),
        ("sqlite", labelled(&on(Some(&repository())))),
    ]
}

/// A manager's reports are counted, and their orders summed, from the
/// rows whose `manager_id` is the manager's key: the manager's own row is
/// none of them, and a report hired after the anchor is not counted.
///
/// Assumptions:
/// - Counted by hand from [`EMPLOYEES`]: by the anchor, 1 and 2 have two
///   reports each, 3 has one, every other employee none, so only 1 and 2
///   pass `>= 2`.
/// - Summed by hand from [`ORDERS`] over the 30 days after the anchor: 1's
///   reports' orders 2 and 3, 10 + 20 = 30 (order 7 is past the window);
///   2's reports' orders 4 and 5, 40 + 80 = 120.
#[test]
fn a_manager_s_reports_are_counted_and_summed_alike_on_every_source() {
    for (source, found) in labels() {
        assert_eq!(found, vec![(1, 30.0), (2, 120.0)], "{source}");
    }
}
