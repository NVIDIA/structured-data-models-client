// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A date outside the years 1677 to 2262 in a table's time column reads as
//! an empty date, alike in frames, on DuckDB, on SQLite and on the minimal
//! non-SQL provider in both its forms: a far first date leaves its row out,
//! also where a window counts by a later date or a route walks through it;
//! a far later date is empty on its row, which stays.

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_schema::DataType;
use sdm_contract::data::FallbackLimits;
use sdm_testkit::case::Case;
use sdm_testkit::memory::Memory;
use sdm_testkit::{host, layer};
use serde_json::{Value, json};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;
#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

/// Each store's orders shipped in the 30 days after an anchor.
const SHIPPED: &str = "PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON \
     orders.shipped_at) FOR EACH stores.store_id";

/// Each store's orders placed in the 30 days after an anchor.
const ORDERED: &str = "PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON \
     orders.ordered_at) FOR EACH stores.store_id";

/// Each store's lines made in the 30 days after an anchor, through their
/// orders.
const THROUGH: &str = "PREDICT COUNT(orders.store_id -> orders.order_id -> lines.order_id -> \
     lines.*, 0, 30, days) FOR EACH stores.store_id";

/// Lines 0, 1 and 2, of orders 0, 2 and 1, made on 2024-03-06, 03-07 and
/// 03-08; lines 3 and 4, of orders 4 and 5, made on 2024-01-02 and 01-03.
const LINES: &str = "CREATE TABLE lines AS SELECT * FROM (VALUES (0::BIGINT, 0::BIGINT, \
     TIMESTAMP '2024-03-06'), (1, 2, TIMESTAMP '2024-03-07'), (2, 1, TIMESTAMP '2024-03-08'), \
     (3, 4, TIMESTAMP '2024-01-02'), (4, 5, TIMESTAMP '2024-01-03')) t(line_id, order_id, made_at)";

/// 2024-03-01 and 2024-04-01, nanoseconds since the epoch, as text.
const MARCH: &str = "1709251200000000000";
const APRIL: &str = "1711929600000000000";

/// Every route the shop is asked on.
const ROUTES: [&str; 5] = [
    "duckdb",
    "sqlite",
    "custom pushed",
    "custom scans",
    "frames",
];

/// Stores 1 and 2; orders dated by `ordered_at`, then by `shipped_at`:
/// order 0 of store 1, placed 2024-03-03 and shipped 03-05; order 1 of
/// store 2, placed 03-04 and shipped 03-06; order 2 of store 1, placed
/// 2400-01-01 and shipped 2024-03-10; order 3 of store 2, placed
/// 2024-03-05 and shipped 2400-01-01; orders 4 and 5, of stores 1 and 2,
/// placed 2024-01-01 and 01-02 and shipped a day later.
fn setup() -> Vec<String> {
    vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)".into(),
        "CREATE TABLE orders AS SELECT * FROM (VALUES (0::BIGINT, 1::BIGINT, TIMESTAMP \
         '2024-03-03', TIMESTAMP '2024-03-05'), (1, 2, TIMESTAMP '2024-03-04', TIMESTAMP \
         '2024-03-06'), (2, 1, TIMESTAMP '2400-01-01', TIMESTAMP '2024-03-10'), (3, 2, \
         TIMESTAMP '2024-03-05', TIMESTAMP '2400-01-01'), (4, 1, TIMESTAMP '2024-01-01', \
         TIMESTAMP '2024-01-02'), (5, 2, TIMESTAMP '2024-01-02', TIMESTAMP '2024-01-03')) \
         t(order_id, store_id, ordered_at, shipped_at)"
            .into(),
    ]
}

/// `pql` over [`setup`] for stores 1 and 2 at `anchor`, keys checked; with
/// [`LINES`] where `pql` reads lines.
fn case(pql: &str, anchor: &str) -> Case {
    let lines = pql.contains("lines.");
    let mut given = asked(
        pql,
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})],
        anchor,
    );
    let mut setup = setup();
    setup.extend(lines.then(|| LINES.to_owned()));
    given.input.setup = Some(setup);
    let source = &mut given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source;
    *source = json!({
        "tables": [],
        "primary_keys": {"stores": {"value": ["store_id"]}, "orders": {"value": ["order_id"]}},
        "time_columns": {"stores": {"value": null},
            "orders": {"value": ["ordered_at", "shipped_at"]}},
        "relationships": links(lines),
    });
    if lines {
        source["primary_keys"]["lines"] = json!({"value": ["line_id"]});
        source["time_columns"]["lines"] = json!({"value": ["made_at"]});
    }
    given
}

/// Each order's store; and each line's order, where `lines`.
fn links(lines: bool) -> Value {
    let mut links = vec![json!([
        {"table": "orders", "column": "store_id"},
        {"table": "stores", "column": "store_id"}
    ])];
    if lines {
        links.push(json!([
            {"table": "lines", "column": "order_id"},
            {"table": "orders", "column": "order_id"}
        ]));
    }
    Value::Array(links)
}

/// The shop in the minimal non-SQL provider: answering what it declares
/// itself (`pushed`), or reading by scans alone.
fn memory(given: &Case, pushed: bool) -> Memory {
    let mut memory = host::memory_of(given, &shop()).unwrap();
    if !pushed {
        let mut declared = Memory::capabilities();
        declared.optional = Default::default();
        declared.fallback = Some(FallbackLimits {
            max_rows: 1_000_000,
            max_bytes: 1 << 30,
        });
        memory.declared = Some(declared);
    }
    memory
}

/// The shop as frames, read from the database the other routes read.
fn graph(given: &Case) -> (sdm_host::Attachment, Vec<Value>) {
    let memory = memory(given, true);
    let lines = given.input.pql.contains("lines.");
    let tables: Vec<(&'static str, RecordBatch)> = ["stores", "orders", "lines"]
        .into_iter()
        .filter(|name| lines || *name != "lines")
        .map(|name| {
            let rows = memory.tables.iter().find(|t| t.name == name).unwrap();
            (name, rows.rows.clone())
        })
        .collect();
    Frames::new(tables).graph_warned(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            if table["name"] == "stores" {
                table["primary_key"] = json!(["store_id"]);
                table["time_column"] = Value::Null;
            } else if table["name"] == "lines" {
                table["primary_key"] = json!(["line_id"]);
                table["time_column"] = json!("made_at");
            } else {
                table["primary_key"] = json!(["order_id"]);
                table["time_column"] = json!("ordered_at");
                table["later_time_columns"] = json!(["shipped_at"]);
            }
        }
        schema["links"] = links(lines);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// The labels of `pql` at [`MARCH`] on `on`: each store's count.
fn labels(pql: &str, on: &str) -> Vec<(i64, f64)> {
    let given = case(pql, MARCH);
    let call = json!({"query": pql, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": MARCH, "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let rows = match on {
        "frames" => {
            frames::labels_warned(graph(&given).0, &call)
                .unwrap_or_else(|error| panic!("frames: no labels: {error:?}"))
                .0
        }
        source => match source {
            "duckdb" => host::labels_observed_on(&given, &shop(), None, &call),
            "sqlite" => host::labels_observed_on(&given, &shop(), Some(&repository()), &call),
            custom => host::labels_observed_on_memory(
                &given,
                &memory(&given, custom == "custom pushed"),
                &layer::root(),
                &call,
            ),
        }
        .unwrap()
        .0
        .unwrap_or_else(|answer| panic!("{on}: no labels: {answer:?}")),
    };
    let (stores, counts) = (rows.column(0), rows.column(2));
    let store = |row: usize| match stores.data_type() {
        DataType::Int64 => stores.as_primitive::<Int64Type>().value(row),
        _ => stores.as_string::<i32>().value(row).parse().unwrap(),
    };
    let count = |row: usize| match counts.data_type() {
        DataType::Float32 => f64::from(counts.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => counts.as_primitive::<Float64Type>().value(row),
        other => panic!("{on}: a count as {other}"),
    };
    let mut labels: Vec<(i64, f64)> = (0..rows.num_rows())
        .map(|row| (store(row), count(row)))
        .collect();
    labels.sort_by_key(|label| label.0);
    labels
}

/// The fields of each warning that a far later date was read as empty.
fn read_empty(warnings: &[Value]) -> Vec<Value> {
    warnings
        .iter()
        .filter(|w| w["fields"]["column"]["v"] == "orders.shipped_at")
        .map(|w| w["fields"].clone())
        .collect()
}

/// A row whose first date is far is left out, also where a window counts
/// by a later date; a far later date never enters a window by it: on
/// every route.
///
/// Assumptions:
/// - [`setup`]; the window covers the 30 days after 2024-03-01.
/// - By hand, by `shipped_at`: store 1 order 0 (03-05), order 2 left out,
///   placed in 2400; store 2 order 1 (03-06), order 3 shipped in 2400.
///   So 1 and 1.
#[test]
fn a_window_on_a_later_date_counts_no_far_date() {
    assert_eq!(
        ROUTES.map(|on| (on, labels(SHIPPED, on))),
        ROUTES.map(|on| (on, vec![(1, 1.0), (2, 1.0)]))
    );
}

/// A row whose later date is far stays, counted by a window on its first
/// date: on every route.
///
/// Assumptions:
/// - [`setup`]; the window covers the 30 days after 2024-03-01.
/// - By hand, by `ordered_at`: store 1 order 0 (03-03), order 2 left out;
///   store 2 orders 1 (03-04) and 3 (03-05). So 1 and 2.
#[test]
fn a_window_on_the_first_date_counts_a_row_whose_later_date_is_far() {
    assert_eq!(
        ROUTES.map(|on| (on, labels(ORDERED, on))),
        ROUTES.map(|on| (on, vec![(1, 1.0), (2, 2.0)]))
    );
}

/// A line reached through an order whose first date is far is not
/// counted: the order is left out of the path, as an order with no date
/// is, on every route.
///
/// Assumptions:
/// - [`setup`] and [`LINES`]; the lines' window covers the 30 days after
///   2024-03-01.
/// - By hand: line 0 of order 0 (store 1, made 03-06) and line 2 of order 1
///   (store 2, made 03-08) are counted; line 1 of order 2, placed in 2400,
///   is not; lines 3 and 4, made in January, are before the window. So 1
///   and 1; with order 2 kept, store 1 would count 2.
#[test]
fn a_row_reached_through_a_far_first_date_is_not_reached() {
    assert_eq!(
        ROUTES.map(|on| (on, labels(THROUGH, on))),
        ROUTES.map(|on| (on, vec![(1, 1.0), (2, 1.0)]))
    );
}

/// The model input of [`SHIPPED`] for stores 1 and 2 at [`APRIL`] on `on`:
/// each order sent as `(ordered_at, shipped_at)`, sorted, and the
/// warnings the run gave.
fn sent_orders(on: &str) -> (Vec<(Value, Value)>, Vec<Value>) {
    let given = case(SHIPPED, APRIL);
    let (payload, warnings) = if on == "frames" {
        let call = json!({"candidate_prediction": null, "query": SHIPPED, "candidates": null,
            "anchor_time": {"t": "ts", "v": APRIL, "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null});
        let indices = RecordBatch::try_from_iter([(
            "store_id",
            std::sync::Arc::new(arrow_array::Int64Array::from(vec![1, 2])) as arrow_array::ArrayRef,
        )])
        .unwrap();
        let (graph, mut said) = graph(&given);
        let (payload, warnings) = frames::payload_warned(graph, &call, &indices);
        said.extend(warnings);
        (payload, said)
    } else {
        let observed = match on {
            "duckdb" => host::run(&given, &shop()),
            "sqlite" => host::run_sqlite(&given, &shop(), &repository()),
            custom => host::run_memory_over(
                &given,
                &memory(&given, custom == "custom pushed"),
                &layer::root(),
            ),
        }
        .unwrap();
        let payload = observed
            .materialized
            .unwrap_or_else(|| panic!("{on}: not materialized: {:?}", observed.answer))["payload"]
            .clone();
        (payload, observed.warnings)
    };
    let orders = &payload["predict"]["related_tables"]["orders"];
    let columns: Vec<&str> = orders["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    let at = |name: &str| columns.iter().position(|c| *c == name).unwrap();
    let (ordered, shipped) = (at("ordered_at"), at("shipped_at"));
    let mut sent: Vec<(Value, Value)> = orders["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row[ordered].clone(), row[shipped].clone()))
        .collect();
    sent.sort_by_key(|(ordered, _)| ordered.to_string());
    (sent, warnings)
}

/// The model input holds a row whose later date is far with that date
/// empty, said once, and no row whose first date is far: on every route.
///
/// Assumptions:
/// - [`setup`], predicted at 2024-04-01 for stores 1 and 2: orders 0, 1,
///   3, 4 and 5 were placed before; order 2, placed in 2400, is left out.
/// - Order 3's shipping date is far, one value of `orders.shipped_at`;
///   the others' are before the anchor.
#[test]
fn the_model_input_holds_a_far_later_date_as_empty() {
    for on in ROUTES {
        let (sent, warnings) = sent_orders(on);
        assert_eq!(
            sent,
            [
                (
                    json!("2024-01-01T00:00:00.000000Z"),
                    json!("2024-01-02T00:00:00.000000Z")
                ),
                (
                    json!("2024-01-02T00:00:00.000000Z"),
                    json!("2024-01-03T00:00:00.000000Z")
                ),
                (
                    json!("2024-03-03T00:00:00.000000Z"),
                    json!("2024-03-05T00:00:00.000000Z")
                ),
                (
                    json!("2024-03-04T00:00:00.000000Z"),
                    json!("2024-03-06T00:00:00.000000Z")
                ),
                (json!("2024-03-05T00:00:00.000000Z"), Value::Null),
            ],
            "{on}"
        );
        assert_eq!(
            read_empty(&warnings),
            [json!({
                "table": {"t": "utf8", "v": "orders"},
                "column": {"t": "utf8", "v": "orders.shipped_at"},
                "rows": {"t": "u64", "v": "1"},
            })],
            "{on}"
        );
    }
}
