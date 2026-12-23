// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A row whose first time column holds no date, on a source: left out of
//! every read of it as a summed or linked row, as frames leave it out of
//! their graph, and said as frames say it, also where a window counts by a
//! later date of its table. An entity's own such row is still scored, as
//! before such rows were left out.

use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::DataType;
use sdm_testkit::host::{self, Observed};
use sdm_testkit::layer;
use serde_json::{Value, json};

#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;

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

/// The contract cases of an entity whose own date is empty: the shop's
/// users dated by `signup`, user 0's empty, asked for users 0 and 1 with
/// each user anchored at its own date.
const NO_SIGNUP: [&str; 2] = [
    "sample.anchor-entity.null-time.json",
    "sample.anchor-entity.null-time.prediction-time.json",
];

/// The contract case `name` of slice S1, run through `predict` on DuckDB
/// or, where `sqlite`, SQLite: what the host saw.
fn contract_run(name: &str, sqlite: bool) -> Observed {
    let path = repository().join("contract/cases/s1").join(name);
    let given = sdm_testkit::case::load(&[path]).unwrap().remove(0).case;
    if sqlite {
        host::run_sqlite(&given, &shop(), &repository()).unwrap()
    } else {
        host::run(&given, &shop()).unwrap()
    }
}

/// The rows of a payload's table `rows`, each as its column values by
/// name; none where the payload sends no such table.
fn rows_in(rows: &Value) -> Vec<serde_json::Map<String, Value>> {
    if rows.is_null() {
        return Vec::new();
    }
    let columns: Vec<&str> = rows["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| (*c).to_owned())
                .zip(row.as_array().unwrap().iter().cloned())
                .collect()
        })
        .collect()
}

/// A cell's value as text, a number's by its digits, a null as `null`.
fn text(cell: &Value) -> String {
    match cell {
        Value::String(text) => text.clone(),
        Value::Object(number) if number.contains_key("number") => {
            number["number"].as_str().unwrap().to_owned()
        }
        other => other.to_string(),
    }
}

/// An entity whose own date is empty is answered on a source, as before
/// rows with no date were left out: anchored at no time, with none of its
/// orders, beside an entity anchored at its own date and holding only the
/// orders up to it; and the run says no user row was dropped.
///
/// Assumptions:
/// - The two contract cases of [`NO_SIGNUP`], on DuckDB and SQLite; keys
///   are checked, so the schema counts user 0's row as holding no date.
/// - User 1 signed up on 2023-06-01 plus 20 days, 2023-06-21.
#[test]
fn an_entity_whose_own_date_is_empty_is_answered_on_a_source() {
    for name in NO_SIGNUP {
        for sqlite in [false, true] {
            let on = format!("{name} on {}", if sqlite { "sqlite" } else { "duckdb" });
            let observed = contract_run(name, sqlite);
            assert!(
                matches!(observed.answer, host::Answer::Predicted(_)),
                "{on}: {:?}",
                observed.answer
            );
            let predict = &observed.materialized.as_ref().unwrap()["payload"]["predict"];
            let instances = rows_in(&predict["instance_table"]);
            let anchored: Vec<(String, String)> = instances
                .iter()
                .map(|row| {
                    let anchor = text(&row["__kumo_anchor_time"]);
                    (
                        text(&row["__kumo_entity_ref_0"]),
                        anchor.chars().take(10).collect(),
                    )
                })
                .collect();
            assert_eq!(
                anchored,
                [
                    ("0".to_owned(), "null".to_owned()),
                    ("1".to_owned(), "2023-06-21".to_owned())
                ],
                "{on}"
            );
            let instance_of = |entity: &str| {
                instances
                    .iter()
                    .find(|row| text(&row["__kumo_entity_ref_0"]) == entity)
                    .map(|row| text(&row["instance_id"]))
                    .unwrap()
            };
            let orders = rows_in(&predict["related_tables"]["orders"]);
            assert!(
                orders
                    .iter()
                    .all(|row| text(&row["instance_id"]) != instance_of("0")),
                "{on}"
            );
            assert!(
                orders
                    .iter()
                    .filter(|row| text(&row["instance_id"]) == instance_of("1"))
                    .all(|row| text(&row["ts"]).as_str() <= "2023-06-21T00:00:00"),
                "{on}"
            );
            assert!(
                dropped(&observed)
                    .iter()
                    .all(|summary| !summary.as_str().unwrap_or_default().contains("users")),
                "{on}: {:?}",
                dropped(&observed)
            );
        }
    }
}

/// The shop of [`NO_SIGNUP`]'s cases, asked `pql` at `anchor` (an ISO
/// day; nanoseconds since the epoch in `ns`), keys checked, users dated by
/// `signup` and orders by `ts`, `more` run after the cases' setup and
/// `links` added to the orders' link to their user.
fn no_signup(
    pql: &str,
    anchor: (&str, &str),
    more: &[&str],
    links: &[Value],
) -> sdm_testkit::case::Case {
    let path = repository().join("contract/cases/s1").join(NO_SIGNUP[0]);
    let mut given = sdm_testkit::case::load(&[path]).unwrap().remove(0).case;
    given.input.pql = pql.into();
    given.input.materialize.anchor_time = Some(anchor.0.into());
    given
        .input
        .setup
        .as_mut()
        .unwrap()
        .extend(more.iter().map(|statement| (*statement).to_owned()));
    let core = given.core.as_mut().unwrap();
    core.materialize.as_mut().unwrap().anchor_time =
        json!({"t": "ts", "v": anchor.1, "unit": "ns", "zone": null});
    let mut relationships = vec![json!([
        {"table": "orders", "column": "user_id"},
        {"table": "users", "column": "user_id"}
    ])];
    relationships.extend(links.iter().cloned());
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"users": {"value": ["user_id"]}, "orders": {"value": ["order_id"]}},
        "time_columns": {"users": {"value": "signup"}, "orders": {"value": "ts"}},
        "relationships": relationships
    });
    given
}

/// A summed table's rows with no date are still left out of the labels and
/// counted, beside an entity table whose own empty date is not said
/// dropped: on DuckDB and SQLite.
///
/// Assumptions:
/// - [`no_signup`]'s shop, order 54's `ts` emptied; labelled at
///   2024-01-01, by which users 1 to 7 have signed up (user 7 on
///   2023-10-19); user 0, with no signup, is not drawn, as before.
/// - By hand, order `i` is user `i % 8`'s, on 2023-01-01 plus `7 * i`
///   days: the 30 days after 2024-01-01 hold orders 53 (user 5, 01-07), 54
///   (user 6, 01-14), 55 (user 7, 01-21) and 56 (user 0, 01-28). So users
///   5 and 7 count 1; user 6 counts 0, its order holding no date, 1 if
///   counted; users 1 to 4 count 0.
#[test]
fn a_summed_table_s_rows_with_no_date_are_still_left_out_and_counted() {
    let pql = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id";
    let given = no_signup(
        pql,
        ("2024-01-01T00:00:00", "1704067200000000000"),
        &["UPDATE orders SET ts = NULL WHERE order_id = 54"],
        &[],
    );
    let call = json!({"query": pql, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": "1704067200000000000", "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    for sqlite in [None, Some(repository())] {
        let on = if sqlite.is_some() { "sqlite" } else { "duckdb" };
        let (rows, observed) =
            host::labels_observed_on(&given, &shop(), sqlite.as_deref(), &call).unwrap();
        let rows = rows.unwrap_or_else(|answer| panic!("{on}: no labels: {answer:?}"));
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
        assert_eq!(
            labels,
            [
                (1, 0.0),
                (2, 0.0),
                (3, 0.0),
                (4, 0.0),
                (5, 1.0),
                (6, 0.0),
                (7, 1.0)
            ],
            "{on}"
        );
        assert_eq!(
            dropped(&observed),
            [&json!("[orders: 1 of 80 rows dropped (1 with no time)]")],
            "{on}"
        );
    }
}

/// Where the entity table is also summed, through a link of the users to
/// the user who referred them, a user whose own date is empty is still
/// scored as an entity, holds its own row, and is left out of its
/// referrer's rows; the run says no user row dropped: on DuckDB and
/// SQLite.
///
/// Assumptions:
/// - [`no_signup`]'s shop, users 0, 2 and 3 referred by user 1, asked for
///   users 0 and 1 at 2023-08-15; its context examples are at 2023-07-16,
///   by which users 1 (06-21) and 2 (07-11) have signed up.
/// - By hand: user 1's referred users signing up in the 30 days after
///   2023-07-16 are user 3 (07-31), so 1; user 0, with no date, adds
///   nothing; user 2 referred no one, so 0.
/// - Up to 2023-08-15, user 1's referred users are 2 and 3. User 0's rows
///   are its own, with no date, then its referrer, user 1, and user 1's
///   referred users up to the anchor, 2 and 3.
#[test]
fn a_user_with_no_date_is_scored_and_left_out_of_its_referrer_s_rows() {
    let given = no_signup(
        "PREDICT COUNT(users.referrer -> users.*, 0, 30, days) FOR EACH users.user_id",
        ("2023-08-15T00:00:00", "1692057600000000000"),
        &[
            "ALTER TABLE users ADD COLUMN referrer BIGINT",
            "UPDATE users SET referrer = 1 WHERE user_id IN (0, 2, 3)",
        ],
        &[json!([
            {"table": "users", "column": "referrer"},
            {"table": "users", "column": "user_id"}
        ])],
    );
    for sqlite in [false, true] {
        let on = if sqlite { "sqlite" } else { "duckdb" };
        let observed = if sqlite {
            host::run_sqlite(&given, &shop(), &repository()).unwrap()
        } else {
            host::run(&given, &shop()).unwrap()
        };
        assert!(
            matches!(observed.answer, host::Answer::Predicted(_)),
            "{on}: {:?}",
            observed.answer
        );
        let payload = &observed.materialized.as_ref().unwrap()["payload"];
        let mut context: Vec<(String, String, String)> =
            rows_in(&payload["context"]["instance_table"])
                .iter()
                .map(|row| {
                    (
                        text(&row["__kumo_entity_ref_0"]),
                        text(&row["__kumo_anchor_time"]).chars().take(10).collect(),
                        text(&row["TARGET"]),
                    )
                })
                .collect();
        context.sort();
        assert_eq!(
            context,
            [
                ("1".to_owned(), "2023-07-16".to_owned(), "1.0".to_owned()),
                ("2".to_owned(), "2023-07-16".to_owned(), "0.0".to_owned())
            ],
            "{on}"
        );
        let instances = rows_in(&payload["predict"]["instance_table"]);
        let instance_of = |entity: &str| {
            instances
                .iter()
                .find(|row| text(&row["__kumo_entity_ref_0"]) == entity)
                .map(|row| text(&row["instance_id"]))
                .unwrap_or_else(|| panic!("{on}: user {entity} not scored"))
        };
        let users = rows_in(&payload["predict"]["related_tables"]["users"]);
        let held = |entity: &str| {
            let mut held: Vec<(String, String)> = users
                .iter()
                .filter(|row| text(&row["instance_id"]) == instance_of(entity))
                .map(|row| {
                    let signup = text(&row["signup"]);
                    (text(&row["user_id"]), signup.chars().take(10).collect())
                })
                .collect();
            held.sort();
            held
        };
        let rows = |given: &[(&str, &str)]| -> Vec<(String, String)> {
            given
                .iter()
                .map(|(user, signup)| ((*user).to_owned(), (*signup).to_owned()))
                .collect()
        };
        assert_eq!(
            held("0"),
            rows(&[
                ("0", "null"),
                ("1", "2023-06-21"),
                ("2", "2023-07-11"),
                ("3", "2023-07-31")
            ]),
            "{on}"
        );
        assert_eq!(
            held("1"),
            rows(&[
                ("1", "2023-06-21"),
                ("2", "2023-07-11"),
                ("3", "2023-07-31")
            ]),
            "{on}"
        );
        assert!(
            dropped(&observed).is_empty(),
            "{on}: {:?}",
            dropped(&observed)
        );
    }
}

/// [`undated`]'s stores and orders as frames, orders dated by `ordered_at`
/// and later by `shipped_at`; and the warnings preparing them gave.
fn undated_frames() -> (sdm_host::Attachment, Vec<Value>) {
    let day = 86_400_000_000_000_i64;
    let march = 1_709_251_200_000_000_000_i64;
    let missing = |i: i64| i == 3 || i == 6;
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
            Arc::new(TimestampNanosecondArray::from_iter(
                (0..10).map(|i| (!missing(i)).then_some(march + i * day)),
            )) as ArrayRef,
        ),
        (
            "shipped_at",
            Arc::new(TimestampNanosecondArray::from_iter_values((0..10).map(
                |i| {
                    if missing(i) {
                        march + 4 * day
                    } else {
                        march + (i + 1) * day
                    }
                },
            ))) as ArrayRef,
        ),
    ])
    .unwrap();
    Frames::new(vec![("stores", stores), ("orders", orders)]).graph_warned(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            match table["name"].as_str().unwrap() {
                "stores" => {
                    table["primary_key"] = json!(["store_id"]);
                    table["time_column"] = Value::Null;
                }
                _ => {
                    table["primary_key"] = json!(["order_id"]);
                    table["time_column"] = json!("ordered_at");
                    table["later_time_columns"] = json!(["shipped_at"]);
                }
            }
        }
        schema["links"] = json!([[
            {"table": "orders", "column": "store_id"},
            {"table": "stores", "column": "store_id"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// The report of [`undated`]'s orders with no first date each source is
/// to give: frames, DuckDB and SQLite count them; the minimal non-SQL
/// provider counts no rows with no value, and says them uncounted.
fn undated_report(on: &str) -> Value {
    match on {
        "memory" => json!(["uncounted", "orders", "ordered_at"]),
        _ => json!(["dropped", LEFT_OUT]),
    }
}

/// The reports of rows with no date among `warnings`: a dropped-rows
/// summary, or the table and column of rows left out uncounted.
fn undated_reports(warnings: &[Value]) -> Vec<Value> {
    warnings
        .iter()
        .filter(|w| w["code"] == "FRAME_SCHEMA")
        .map(|w| match w["fields"].get("summary") {
            Some(summary) => json!(["dropped", summary["v"]]),
            None => json!([
                "uncounted",
                w["fields"]["table"]["v"],
                w["fields"]["column"]["v"]
            ]),
        })
        .collect()
}

/// The labels of [`SHIPPED`] over [`undated`] at 2024-03-02, keys checked,
/// in memory (`frames`), on DuckDB, SQLite or the minimal non-SQL provider
/// (`memory`): each store's count, and the reports of rows with no date.
fn shipped_on(on: &str) -> (Vec<(i64, f64)>, Vec<Value>) {
    let call = json!({"query": SHIPPED, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": "1709337600000000000", "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let given = case(SHIPPED, undated(), true);
    let (rows, warnings) = match on {
        "frames" => {
            // Frames say the rows they drop as their graph is prepared.
            let (graph, mut said) = undated_frames();
            let (rows, warnings) = frames::labels_warned(graph, &call).unwrap();
            said.extend(warnings);
            (rows, said)
        }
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
    (labels, undated_reports(&warnings))
}

/// A window on a later date of a table leaves out the rows whose first date
/// is empty on every source, as in memory, and each source reports them:
/// counted where it counts rows with no value, uncounted where not.
///
/// Assumptions:
/// - [`undated`], keys checked; labelled at 2024-03-02 in memory, on
///   DuckDB, on SQLite and on the minimal non-SQL provider, which declares
///   no count of rows with no value.
/// - By hand, as in
///   [`a_window_on_a_later_date_leaves_out_rows_with_no_first_date`]:
///   store 1 counts 2, store 2 counts 3; orders 3 and 6 would make 3 and 4.
#[test]
fn a_window_on_a_later_date_leaves_out_rows_with_no_first_date_on_every_source() {
    for on in ["frames", "duckdb", "sqlite", "memory"] {
        let (labels, reports) = shipped_on(on);
        assert_eq!(labels, [(1, 2.0), (2, 3.0)], "{on}");
        assert_eq!(reports, [undated_report(on)], "{on}");
    }
}

/// The model input of [`SHIPPED`] over [`undated`] materialized for stores
/// 1 and 2 at 2024-04-01, keys checked, in memory (`frames`), on DuckDB,
/// SQLite or the minimal non-SQL provider (`memory`): the payload, and the
/// reports of rows with no date.
fn shipped_input_on(on: &str) -> (Value, Vec<Value>) {
    let anchor = "1711929600000000000";
    let mut given = case(SHIPPED, undated(), true);
    given
        .core
        .as_mut()
        .unwrap()
        .materialize
        .as_mut()
        .unwrap()
        .anchor_time = json!({"t": "ts", "v": anchor, "unit": "ns", "zone": null});
    let (payload, warnings) = match on {
        "frames" => {
            let call = json!({"candidate_prediction": null, "query": SHIPPED,
                "candidates": null,
                "anchor_time": {"t": "ts", "v": anchor, "unit": "ns", "zone": null},
                "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
                "most_parts": null});
            let stores = RecordBatch::try_from_iter([(
                "store_id",
                Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
            )])
            .unwrap();
            let (graph, mut said) = undated_frames();
            let (payload, warnings) = frames::payload_warned(graph, &call, &stores);
            said.extend(warnings);
            (payload, said)
        }
        _ => {
            let observed = match on {
                "memory" => host::run_memory(&given, &shop(), &layer::root()),
                "sqlite" => host::run_sqlite(&given, &shop(), &repository()),
                _ => host::run(&given, &shop()),
            }
            .unwrap();
            let materialized = observed
                .materialized
                .clone()
                .unwrap_or_else(|| panic!("{on}: not materialized: {:?}", observed.answer));
            (materialized["payload"].clone(), observed.warnings)
        }
    };
    (payload, undated_reports(&warnings))
}

/// The model input holds no row whose first date is empty, on every source,
/// as in memory: neither among the context's rows nor among the predicted
/// stores'.
///
/// Assumptions:
/// - [`shipped_input_on`]: orders 3 and 6 hold no `ordered_at`.
/// - The payload sends each order's `ordered_at`, a column of the orders.
#[test]
fn the_model_input_holds_no_row_with_no_first_date_on_every_source() {
    for on in ["frames", "duckdb", "sqlite", "memory"] {
        let (payload, reports) = shipped_input_on(on);
        let mut sent = 0;
        for part in ["context", "predict"] {
            for row in rows_in(&payload[part]["related_tables"]["orders"]) {
                sent += 1;
                assert_ne!(row["ordered_at"], Value::Null, "{on} {part}: {row:?}");
            }
        }
        assert!(sent > 0, "{on}: no order sent");
        assert_eq!(reports, [undated_report(on)], "{on}");
    }
}

/// Each value and its label among `rows`, the values as text.
fn value_labels(rows: &RecordBatch) -> Vec<(String, f64)> {
    let values = rows.column(0);
    let targets = rows.column(2);
    let mut labels: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            let value = match values.data_type() {
                DataType::Int64 => values.as_primitive::<Int64Type>().value(row).to_string(),
                _ => values.as_string::<i32>().value(row).to_owned(),
            };
            let target = match targets.data_type() {
                DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
                _ => targets.as_primitive::<Float64Type>().value(row),
            };
            (value, target)
        })
        .collect();
    labels.sort_by(|a, b| a.0.cmp(&b.0));
    labels
}

/// A window on a later date leaves out the rows whose first date is empty
/// where the entity is a column's values too, whether the values are of
/// the summed table or of a table it links to, keys counted or not: on
/// DuckDB, on SQLite and on the minimal non-SQL provider.
///
/// Assumptions:
/// - [`undated`], store 1 in region `N` and store 2 in `S`; labelled at
///   2024-03-02. With keys not counted, DuckDB builds the orders' table of
///   store ids itself.
/// - By hand, as in
///   [`a_window_on_a_later_date_leaves_out_rows_with_no_first_date`]: store
///   (or region) 1 (`N`) counts 2, store 2 (`S`) 3.
#[test]
fn a_window_on_a_later_date_leaves_out_rows_with_no_first_date_for_each_value() {
    let by_store = "PREDICT COUNT(orders.*, 0, 7, days ON orders.shipped_at) FOR EACH \
                    orders.store_id";
    let by_region = "PREDICT COUNT(orders.store_id -> orders.*, 0, 7, days ON \
                     orders.shipped_at) FOR EACH stores.region";
    let mut regions = undated();
    regions.extend([
        "ALTER TABLE stores ADD COLUMN region VARCHAR".to_owned(),
        "UPDATE stores SET region = CASE WHEN store_id = 1 THEN 'N' ELSE 'S' END".to_owned(),
    ]);
    let asked = [
        (by_store, undated(), [("1", 2.0), ("2", 3.0)]),
        (by_region, regions, [("N", 2.0), ("S", 3.0)]),
    ];
    for (pql, setup, expected) in asked {
        let call = json!({"query": pql, "size": 100, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": "1709337600000000000", "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let expected: Vec<(String, f64)> = expected
            .iter()
            .map(|(v, l)| ((*v).to_owned(), *l))
            .collect();
        for checked in [true, false] {
            let given = case(pql, setup.clone(), checked);
            for on in ["duckdb", "sqlite", "memory"] {
                let (rows, _) = match on {
                    "memory" => {
                        host::labels_observed_memory(&given, &shop(), &layer::root(), &call)
                    }
                    "sqlite" => {
                        host::labels_observed_on(&given, &shop(), Some(&repository()), &call)
                    }
                    _ => host::labels_observed_on(&given, &shop(), None, &call),
                }
                .unwrap();
                assert_eq!(
                    value_labels(&rows.unwrap()),
                    expected,
                    "{pql} on {on}, keys counted: {checked}"
                );
            }
        }
    }
}
