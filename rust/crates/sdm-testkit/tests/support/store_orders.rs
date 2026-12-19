// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Stores 1 and 2 and orders 0 to 9: order `i` of store `i % 2 + 1`,
// ordered on 2024-03-01 plus `i` days, so the latest on 2024-03-10. Held
// as frames, and as the shop's tables on a source.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, TimestampNanosecondArray};
use sdm_testkit::case::Case;
use serde_json::{Value, json};

#[path = "frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
pub mod frames;
use frames::Frames;

#[path = "shop_case.rs"]
#[allow(dead_code, reason = "the shop helper serves several test files")]
pub mod shop_case;

/// 2024-03-01, the first order's day, in nanoseconds since the epoch.
pub const MARCH_1: i64 = 1_709_251_200_000_000_000;
pub const DAY: i64 = 86_400_000_000_000;
/// 2024-03-10, the latest order's day.
pub const LATEST: i64 = MARCH_1 + 9 * DAY;

/// The orders' link to their store, as the contract pairs it.
fn links() -> Value {
    json!([[
        {"table": "orders", "column": "store_id"},
        {"table": "stores", "column": "store_id"}
    ]])
}

/// The stores and orders as frames: their graph.
pub fn graph() -> sdm_host::Attachment {
    let stores = RecordBatch::try_from_iter([(
        "store_id",
        Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
    )])
    .unwrap();
    let orders = RecordBatch::try_from_iter([
        (
            "order_id",
            Arc::new(Int64Array::from_iter_values(0..10)) as ArrayRef,
        ),
        (
            "store_id",
            Arc::new(Int64Array::from_iter_values((0..10).map(|i| i % 2 + 1))) as ArrayRef,
        ),
        (
            "ordered_at",
            Arc::new(TimestampNanosecondArray::from_iter_values(
                (0..10).map(|i| MARCH_1 + i * DAY),
            )) as ArrayRef,
        ),
    ])
    .unwrap();
    Frames::new(vec![("stores", stores), ("orders", orders)]).graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = if table["name"] == "stores" {
                ("store_id", Value::Null)
            } else {
                ("order_id", json!("ordered_at"))
            };
            table["primary_key"] = json!([key]);
            table["time_column"] = time;
        }
        schema["links"] = links();
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// The shop asked `pql` for stores 1 and 2, its tables replaced by the
/// same stores and orders.
pub fn case(pql: &str) -> Case {
    let mut given = shop_case::asked(
        pql,
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})],
        &LATEST.to_string(),
    );
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)".into(),
        "CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 2 + 1)::BIGINT AS store_id, \
         TIMESTAMP '2024-03-01' + INTERVAL (i) DAY AS ordered_at FROM range(0, 10) t(i)"
            .into(),
    ]);
    let spec = given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap();
    spec.source = json!({
        "tables": [],
        "primary_keys": {"stores": {"value": ["store_id"]}, "orders": {"value": ["order_id"]}},
        "time_columns": {"stores": {"value": null}, "orders": {"value": ["ordered_at"]}},
        "relationships": links()
    });
    given
}
