// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Labels at an anchor after the data, or whose window ends after the
//! data's latest time: said as `materialize` says such an anchor
//! (`ANCHOR_AFTER_DATA`), on every source.

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type, TimestampNanosecondType};
use arrow_schema::DataType;
use sdm_testkit::{host, layer};
use serde_json::{Value, json};

#[path = "support/store_orders.rs"]
mod store_orders;
use store_orders::shop_case::{repository, shop};
use store_orders::{DAY, LATEST, MARCH_1, frames};

/// Each store's orders in the 7 days after an anchor.
const ORDERS: &str = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH stores.store_id";

/// Store 1's orders in the 3 days after an anchor, for 2 steps.
const FORECAST: &str =
    "PREDICT COUNT(orders.*, 0, 3, days) FORECAST 2 TIMEFRAMES FOR stores.store_id = 1";

/// Frames, DuckDB, SQLite and the minimal non-SQL provider.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// A label: its store, its anchor and its count.
type Label = (i64, i64, f64);

/// The times a warning names: each field's name and nanoseconds since the
/// epoch.
type Times = Vec<(String, i64)>;

/// Each label among `rows`, in store and anchor order.
fn rows_of(rows: &RecordBatch) -> Vec<Label> {
    let stores = rows.column(0).as_primitive::<Int64Type>();
    let anchors = rows.column(1).as_primitive::<TimestampNanosecondType>();
    let targets = rows.column(2);
    let target = |row: usize| match targets.data_type() {
        DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => targets.as_primitive::<Float64Type>().value(row),
        other => panic!("a count as {other}"),
    };
    let mut labels: Vec<Label> = (0..rows.num_rows())
        .map(|row| (stores.value(row), anchors.value(row), target(row)))
        .collect();
    labels.sort_by_key(|label| (label.0, label.1));
    labels
}

/// The times each `ANCHOR_AFTER_DATA` warning among `warnings` names.
fn after_data(warnings: &[Value]) -> Vec<Times> {
    warnings
        .iter()
        .filter(|w| w["code"] == "ANCHOR_AFTER_DATA")
        .map(|w| {
            w["fields"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, time)| (name.clone(), time["v"].as_str().unwrap().parse().unwrap()))
                .collect()
        })
        .collect()
}

/// The labels of `pql` at `anchor` (nanoseconds since the epoch) on `on`,
/// one of [`SOURCES`]: [`rows_of`] them, and [`after_data`] of the
/// warnings the run gave.
fn labelled(pql: &str, on: &str, anchor: i64) -> (Vec<Label>, Vec<Times>) {
    let call = json!({"query": pql, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": anchor.to_string(), "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let given = store_orders::case(pql);
    let (rows, warnings) = match on {
        "frames" => frames::labels_warned(store_orders::graph(), &call).unwrap(),
        "memory" => {
            let (rows, observed) =
                host::labels_observed_memory(&given, &shop(), &layer::root(), &call).unwrap();
            (rows.unwrap(), observed.warnings)
        }
        _ => {
            let sqlite = (on == "sqlite").then(repository);
            let (rows, observed) =
                host::labels_observed_on(&given, &shop(), sqlite.as_deref(), &call).unwrap();
            (rows.unwrap(), observed.warnings)
        }
    };
    (rows_of(&rows), after_data(&warnings))
}

/// What the warning of a window ending after the data names: the anchor,
/// the window's end and the latest order's day.
fn window(anchor: i64, end: i64) -> Times {
    vec![
        ("anchor".to_owned(), anchor),
        ("end".to_owned(), end),
        ("latest".to_owned(), LATEST),
    ]
}

/// Labels at an anchor more than a day after the data's latest time count
/// nothing and say the anchor is after the data, naming the anchor and the
/// latest time, as `materialize` names them, on every source.
///
/// Assumptions:
/// - [`store_orders`]: the latest order on 2024-03-10; labelled at
///   2024-04-01.
/// - By hand: no order falls in the 7 days after 2024-04-01, so both stores
///   count 0.
#[test]
fn labels_after_the_data_say_the_anchor_is_after_it_on_every_source() {
    let april = MARCH_1 + 31 * DAY;
    for on in SOURCES {
        let (labels, said) = labelled(ORDERS, on, april);
        assert_eq!(labels, [(1, april, 0.0), (2, april, 0.0)], "{on}");
        assert_eq!(
            said,
            [vec![
                ("anchor".to_owned(), april),
                ("latest".to_owned(), LATEST)
            ]],
            "{on}"
        );
    }
}

/// Labels whose window ends after the data's latest time count only the
/// orders up to it and say so, naming the anchor, the window's end and the
/// latest time, on every source: also at an anchor less than a day after
/// the latest time, which `materialize` does not hold to be after the data.
///
/// Assumptions:
/// - [`store_orders`]: order `i` of store `i % 2 + 1` on 2024-03-01 plus
///   `i` days, the latest on 2024-03-10.
/// - By hand, a window holds the orders after its anchor, up to 7 days on:
///   at 2024-03-07, to 2024-03-14, orders 7, 8 and 9, so store 1 (order 8)
///   counts 1 and store 2 (orders 7 and 9) 2; at 2024-03-10 12:00, none.
#[test]
fn labels_whose_window_ends_after_the_data_say_so_on_every_source() {
    let march_7 = MARCH_1 + 6 * DAY;
    let half_past = LATEST + DAY / 2;
    for on in SOURCES {
        let (labels, said) = labelled(ORDERS, on, march_7);
        assert_eq!(labels, [(1, march_7, 1.0), (2, march_7, 2.0)], "{on}");
        assert_eq!(said, [window(march_7, march_7 + 7 * DAY)], "{on}");
        let (labels, said) = labelled(ORDERS, on, half_past);
        assert_eq!(labels, [(1, half_past, 0.0), (2, half_past, 0.0)], "{on}");
        assert_eq!(said, [window(half_past, half_past + 7 * DAY)], "{on}");
    }
}

/// Labels whose window ends at the data's latest time say nothing of it,
/// on every source.
///
/// Assumptions:
/// - [`store_orders`], labelled at 2024-03-03: the window ends on
///   2024-03-10, the latest order's day.
/// - By hand: orders 3 to 9 fall in the window, so store 1 (orders 4, 6
///   and 8) counts 3 and store 2 (orders 3, 5, 7 and 9) 4.
#[test]
fn labels_whose_window_ends_at_the_latest_time_say_nothing_on_every_source() {
    let march_3 = MARCH_1 + 2 * DAY;
    for on in SOURCES {
        let (labels, said) = labelled(ORDERS, on, march_3);
        assert_eq!(labels, [(1, march_3, 3.0), (2, march_3, 4.0)], "{on}");
        assert!(said.is_empty(), "{on}: {said:?}");
    }
}

/// A forecast's labels say so where the window of its last step ends after
/// the data, though its first step's ends inside it, on every source.
///
/// Assumptions:
/// - [`store_orders`], [`FORECAST`] at 2024-03-05: the first window ends on
///   2024-03-08, the second, from 2024-03-08, on 2024-03-11, a day after
///   the latest order.
/// - By hand: store 1's orders are 0, 2, 4, 6 and 8, on 2024-03-01, 03,
///   05, 07 and 09; the first window holds order 6, the second order 8.
#[test]
fn a_forecast_says_its_last_window_ends_after_the_data_on_every_source() {
    let march_5 = MARCH_1 + 4 * DAY;
    for on in SOURCES {
        let (labels, said) = labelled(FORECAST, on, march_5);
        assert_eq!(
            labels,
            [(1, march_5, 1.0), (1, march_5 + 3 * DAY, 1.0)],
            "{on}"
        );
        assert_eq!(said, [window(march_5, march_5 + 6 * DAY)], "{on}");
    }
}
