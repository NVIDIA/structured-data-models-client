// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A row whose first time column holds no date, on a source: left out of
//! every read, as frames leave it out of their graph, and said as frames
//! say it, also where a window counts by a later date of its table.

use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_schema::DataType;
use sdm_testkit::host::{self, Observed};
use serde_json::{Value, json};

#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

/// Each store's orders shipped in the 7 days after an anchor.
const SHIPPED: &str = "PREDICT COUNT(orders.store_id -> orders.*, 0, 7, days ON orders.shipped_at) FOR EACH \
     stores.store_id";

/// Each store's lines made in the 7 days after an anchor, through their
/// orders.
const THROUGH: &str = "PREDICT COUNT(orders.store_id -> orders.order_id -> lines.order_id -> \
     lines.*, 0, 7, days) FOR EACH stores.store_id";

/// What [`undated`]'s run is asked to warn of its orders.
const LEFT_OUT: &str = "[orders: 2 of 10 rows dropped (2 with no time)]";

/// Lines 0 to 19, line `j` of order `j % 10`, made on 2024-03-02 plus
/// `j % 10` days.
const LINES: &str = "CREATE TABLE lines AS SELECT j::BIGINT AS line_id, (j % 10)::BIGINT AS \
     order_id, TIMESTAMP '2024-03-02' + INTERVAL (j % 10) DAY AS created_at FROM range(0, 20) t(j)";

/// Stores 1 and 2; orders 0 to 9, order `i` of store `i % 2 + 1`, ordered
/// on 2024-03-01 plus `i` days and shipped a day later; but the orders
/// `missing` names hold no day ordered, and were shipped on 2024-03-05.
fn orders(missing: &str) -> Vec<String> {
    vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE stores AS SELECT i::BIGINT AS store_id FROM range(1, 3) t(i)".into(),
        format!(
            "CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 2 + 1)::BIGINT AS \
             store_id, CASE WHEN i IN ({missing}) THEN NULL ELSE TIMESTAMP '2024-03-01' + \
             INTERVAL (i) DAY END AS ordered_at, CASE WHEN i IN ({missing}) THEN TIMESTAMP \
             '2024-03-05' ELSE TIMESTAMP '2024-03-02' + INTERVAL (i) DAY END AS shipped_at FROM \
             range(0, 10) t(i)"
        ),
    ]
}

/// [`orders`] where orders 3 and 6 hold no day ordered.
fn undated() -> Vec<String> {
    orders("3, 6")
}

/// [`orders`] where every order holds its day ordered.
fn dated() -> Vec<String> {
    orders("NULL")
}

/// `pql` over `setup` at 2024-03-02 through `materialize`, for stores 1
/// and 2, keys checked where `checked`; the setup's lines declared where
/// it makes them ([`LINES`]).
fn case(pql: &str, setup: Vec<String>, checked: bool) -> sdm_testkit::case::Case {
    let lines = setup.iter().any(|statement| statement == LINES);
    let mut given = asked(
        pql,
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})],
        "1709337600000000000",
    );
    given.input.setup = Some(setup);
    let spec = given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap();
    spec.check_keys = checked;
    spec.source = json!({
        "tables": [],
        "primary_keys": {"stores": {"value": ["store_id"]}, "orders": {"value": ["order_id"]}},
        "time_columns": {"stores": {"value": null},
            "orders": {"value": ["ordered_at", "shipped_at"]}},
        "relationships": [[
            {"table": "orders", "column": "store_id"},
            {"table": "stores", "column": "store_id"}
        ]]
    });
    if lines {
        spec.source["primary_keys"]["lines"] = json!({"value": ["line_id"]});
        spec.source["time_columns"]["lines"] = json!({"value": ["created_at"]});
        spec.source["relationships"]
            .as_array_mut()
            .unwrap()
            .push(json!([
                {"table": "lines", "column": "order_id"},
                {"table": "orders", "column": "order_id"}
            ]));
    }
    given
}

/// The labels of [`SHIPPED`] over `setup` ([`labelled`]).
fn shipped(
    setup: Vec<String>,
    checked: bool,
    sqlite: Option<&Path>,
) -> (Vec<(i64, f64)>, Observed) {
    labelled(SHIPPED, setup, checked, sqlite)
}

/// The labels of `pql` over `setup` at 2024-03-02 ([`case`]), each store's
/// count, on DuckDB or, where `sqlite` names the repository, SQLite; and
/// what the host saw.
fn labelled(
    pql: &str,
    setup: Vec<String>,
    checked: bool,
    sqlite: Option<&Path>,
) -> (Vec<(i64, f64)>, Observed) {
    let given = case(pql, setup, checked);
    let call = json!({"query": pql, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": "1709337600000000000", "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let (rows, observed) = host::labels_observed_on(&given, &shop(), sqlite, &call).unwrap();
    let rows = rows.unwrap_or_else(|answer| panic!("no labels: {answer:?}"));
    let entities = rows.column(0).as_primitive::<Int64Type>();
    let targets = rows.column(2);
    let target = |row: usize| match targets.data_type() {
        DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => targets.as_primitive::<Float64Type>().value(row),
        other => panic!("a count as {other}"),
    };
    let mut labels: Vec<(i64, f64)> = (0..rows.num_rows())
        .map(|row| (entities.value(row), target(row)))
        .collect();
    labels.sort_by_key(|label| label.0);
    (labels, observed)
}

/// The summaries of the rows the run said it dropped.
fn dropped(observed: &Observed) -> Vec<&Value> {
    observed
        .warnings
        .iter()
        .filter(|w| w["code"] == "FRAME_SCHEMA")
        .map(|w| &w["fields"]["summary"]["v"])
        .collect()
}

/// The description's count of the orders with no date, where it holds one.
fn counted(observed: &Observed) -> Option<&Value> {
    observed.described.as_ref().unwrap()["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|table| table["name"] == "orders")
        .unwrap()
        .get("null_time_rows")
}

/// Each fetch's kind, in order.
fn kinds(observed: &Observed) -> Vec<&str> {
    observed
        .fetches
        .iter()
        .map(|f| f["request"]["request"].as_str().unwrap())
        .collect()
}

/// How many fetches counted the rows of `column` holding no value.
fn nulls_counted(observed: &Observed, column: &str) -> usize {
    observed
        .fetches
        .iter()
        .filter(|f| {
            f["request"]["request"] == "count_rows"
                && f["request"]["filters"] == json!([{"filter": "is_null", "column": column}])
        })
        .count()
}

/// A window counting by a later date of a table leaves out the rows whose
/// first date is missing, and the run says how many it left out, as frames
/// do, on DuckDB and SQLite.
///
/// Assumptions:
/// - [`undated`]; keys checked, so the schema counts 2 orders with no day
///   ordered; `ordered_at` is the orders' first time column, `shipped_at`
///   their later one.
/// - By hand, the orders shipped in the 7 days after 2024-03-02 are 1, 2,
///   4, 5 and 7 (shipped 03-03 to 03-09): store 1 orders 2 and 4, so 2;
///   store 2 orders 1, 5 and 7, so 3. Orders 3 (store 2) and 6 (store 1),
///   shipped 03-05 with no day ordered, would make 3 and 4.
#[test]
fn a_window_on_a_later_date_leaves_out_rows_with_no_first_date() {
    for sqlite in [None, Some(repository())] {
        let (labels, observed) = shipped(undated(), true, sqlite.as_deref());
        assert_eq!(counted(&observed), Some(&json!({"t": "u64", "v": "2"})));
        assert_eq!(labels, [(1, 2.0), (2, 3.0)], "sqlite: {}", sqlite.is_some());
        assert_eq!(dropped(&observed), [&json!(LEFT_OUT)]);
    }
}

/// A schema that counted no rows with no date (keys unchecked) still
/// leaves them out and says so, the orders read a step at a time: on
/// DuckDB once the run counted them, which it does once; on SQLite, whose
/// dates the run reads off their text, as such a time always is.
///
/// Assumptions:
/// - [`undated`] with keys unchecked; counted by hand as in
///   [`a_window_on_a_later_date_leaves_out_rows_with_no_first_date`].
#[test]
fn a_schema_that_counted_no_rows_with_no_date_still_leaves_them_out() {
    for (sqlite, counts) in [(None, 1), (Some(repository()), 0)] {
        let (labels, observed) = shipped(undated(), false, sqlite.as_deref());
        let on = if sqlite.is_some() { "sqlite" } else { "duckdb" };
        assert_eq!(counted(&observed), None, "{on}");
        assert_eq!(labels, [(1, 2.0), (2, 3.0)], "{on}");
        assert_eq!(dropped(&observed), [&json!(LEFT_OUT)], "{on}");
        assert_eq!(nulls_counted(&observed, "ordered_at"), counts, "{on}");
        assert!(!kinds(&observed).contains(&"path_totals"), "{on}");
    }
}

/// With no count in its schema, a window on a later date of a table whose
/// rows all hold a date is still summed by the source in one statement,
/// after one count of the rows with no date.
///
/// Assumptions:
/// - [`dated`] on DuckDB, keys unchecked; counted by hand as in
///   [`a_table_whose_rows_all_hold_a_date_is_read_as_before`].
#[test]
fn with_no_count_a_window_on_a_later_date_is_summed_after_one_count() {
    let (labels, observed) = shipped(dated(), false, None);
    assert_eq!(labels, [(1, 3.0), (2, 4.0)]);
    assert!(kinds(&observed).contains(&"path_totals"));
    assert_eq!(nulls_counted(&observed, "ordered_at"), 1);
    assert!(dropped(&observed).is_empty());
}

/// With no count in its schema, a route through a dated table whose rows
/// all hold a date is still summed by the source in one statement, after
/// one count of that table's rows with no date; the lines, windowed by
/// their own date, are not counted.
///
/// Assumptions:
/// - [`dated`] and [`LINES`] on DuckDB, keys unchecked.
/// - By hand, the lines made in the 7 days after 2024-03-02 are those of
///   orders 1 to 7, two each: store 1 orders 2, 4 and 6, so 6; store 2
///   orders 1, 3, 5 and 7, so 8.
#[test]
fn with_no_count_a_route_through_a_dated_table_is_summed_after_one_count() {
    let mut setup = dated();
    setup.push(LINES.into());
    let (labels, observed) = labelled(THROUGH, setup, false, None);
    assert_eq!(labels, [(1, 6.0), (2, 8.0)]);
    assert!(kinds(&observed).contains(&"path_totals"));
    assert_eq!(nulls_counted(&observed, "ordered_at"), 1);
    assert_eq!(nulls_counted(&observed, "created_at"), 0);
}

/// [`SHIPPED`] forecast for 3 timeframes over `setup` at 2024-04-01
/// through `materialize`, keys checked where `checked`, on DuckDB: what
/// the host saw.
fn forecast(setup: Vec<String>, checked: bool) -> Observed {
    let pql = SHIPPED.replace(" FOR EACH", " FORECAST 3 TIMEFRAMES FOR EACH");
    let mut given = case(&pql, setup, checked);
    given
        .core
        .as_mut()
        .unwrap()
        .materialize
        .as_mut()
        .unwrap()
        .anchor_time = json!({"t": "ts", "v": "1711929600000000000", "unit": "ns", "zone": null});
    let observed = host::run(&given, &shop()).unwrap();
    assert!(
        observed.materialized.is_some(),
        "not materialized: {:?}",
        observed.answer
    );
    observed
}

/// A forecast counts a table's rows with no date once for the run, though
/// each of its steps is summed by its own statement.
///
/// Assumptions:
/// - [`forecast`] over [`dated`], keys unchecked: three steps, each summed
///   in one statement.
#[test]
fn a_forecast_counts_the_rows_with_no_date_once() {
    let observed = forecast(dated(), false);
    let sums = kinds(&observed)
        .iter()
        .filter(|kind| **kind == "path_totals")
        .count();
    assert_eq!(sums, 3);
    assert_eq!(nulls_counted(&observed, "ordered_at"), 1);
}

/// A forecast says the rows with no date it leaves out once for the run,
/// however many steps read them.
///
/// Assumptions:
/// - [`forecast`] over [`undated`], keys checked: the schema counts 2.
#[test]
fn a_forecast_says_the_rows_with_no_date_once() {
    let observed = forecast(undated(), true);
    assert_eq!(dropped(&observed), [&json!(LEFT_OUT)]);
}

/// On SQLite, which compares times as stored text, a windowed read spells
/// its bounds as a stored value of the window's column, read of any row,
/// one with no date too.
///
/// Assumptions:
/// - [`orders`] where orders 0, 3 and 6 hold no day ordered, on SQLite,
///   keys checked; order 0 is the first row SQLite returns, its
///   `shipped_at` stored as `2024-03-05 00:00:00`.
/// - By hand, as in
///   [`a_window_on_a_later_date_leaves_out_rows_with_no_first_date`]:
///   order 0 (store 1) shipped 03-05 is left out too, so store 1 counts 2
///   and store 2 counts 3.
#[test]
fn a_window_spells_its_bounds_by_a_row_with_no_date_too() {
    let (labels, observed) = shipped(orders("0, 3, 6"), true, Some(&repository()));
    assert_eq!(labels, [(1, 2.0), (2, 3.0)]);
    assert_eq!(
        dropped(&observed),
        [&json!("[orders: 3 of 10 rows dropped (3 with no time)]")]
    );
    let spelled: Vec<&Value> = observed
        .fetches
        .iter()
        .filter(|f| f["request"]["request"] == "neighbors")
        .flat_map(|f| f["request"]["seeds"]["columns"].as_array().unwrap())
        .filter_map(|column| column["metadata"].get("sdm:stored_time"))
        .collect();
    assert_eq!(
        spelled,
        [&json!("2024-03-05 00:00:00"), &json!("2024-03-05 00:00:00")]
    );
}

/// A table whose rows all hold a date is read as before: the description
/// counts its rows with no date once, and the run asks nothing more.
///
/// Assumptions:
/// - [`dated`] on DuckDB, keys checked.
/// - By hand, the orders shipped in the 7 days after 2024-03-02 are 1 to
///   7: store 1 orders 2, 4 and 6, so 3; store 2 orders 1, 3, 5 and 7, so
///   4.
/// - The run's reads: the two catalogs read again, the three counts of the
///   orders the link leaves unlinked, the orders' dates, the stores, and
///   each store's total in one statement.
#[test]
fn a_table_whose_rows_all_hold_a_date_is_read_as_before() {
    let (labels, observed) = shipped(dated(), true, None);
    assert_eq!(counted(&observed), Some(&json!({"t": "u64", "v": "0"})));
    assert_eq!(labels, [(1, 3.0), (2, 4.0)]);
    assert!(dropped(&observed).is_empty());
    let described = [
        "describe",
        "describe",
        "describe",
        "preview",
        "describe",
        "describe",
        "preview",
        "describe",
        "describe",
        "key_counts",
        "count_rows",
    ];
    let run = [
        "describe",
        "describe",
        "count_rows",
        "count_rows",
        "count_rows",
        "time_bounds",
        "sample_entities",
        "path_totals",
    ];
    assert_eq!(kinds(&observed), [&described[..], &run[..]].concat());
}
