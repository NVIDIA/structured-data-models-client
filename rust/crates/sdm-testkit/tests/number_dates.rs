// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole numbers read as dates on a host source that derives the dates
//! itself, declares no null test and may return rows its filters do not
//! hold for: a column of real dates is read, and labelled, as dates.

use std::path::PathBuf;

use sdm_contract::data::{FallbackLimits, FilterKind};
use sdm_testkit::case::{self, Case, Until};
use sdm_testkit::host;
use sdm_testkit::memory::Memory;
use serde_json::{Value, json};

#[path = "support/context_examples.rs"]
mod context_examples;
use context_examples::context_examples;

fn contract() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../contract")
}

/// The fallback limit of rows of [`source`].
const MAX_ROWS: u64 = 1_000_000;

/// Users 0 to 5; events 0 to 41, event `i` of user `i % 6`, in blocks of
/// six dated, from the anchor 2024-03-01, -30, 0, 1, 1, 30, 31 and 60
/// days, each date written as the number `YYYYMMDD` (20240131 to 20240430),
/// of amounts 10, 99, 2, -1, 5, 100 and 100; then `setup` run.
fn source_after(setup: &str) -> Memory {
    let connection = sdm_testkit::duck::open().unwrap();
    connection
        .execute_batch(
            "CREATE TABLE users AS SELECT i::BIGINT AS uid FROM range(0, 6) t(i);
             CREATE TABLE events AS SELECT i::BIGINT AS eid, (i % 6)::BIGINT AS uid,
               CAST(strftime(DATE '2024-03-01' + [-30, 0, 1, 1, 30, 31, 60][1 + i // 6]::INTEGER,
                 '%Y%m%d') AS BIGINT) AS date_id,
               [10, 99, 2, -1, 5, 100, 100][1 + i // 6]::DOUBLE AS amount
             FROM range(0, 42) t(i);",
        )
        .unwrap();
    connection.execute_batch(setup).unwrap();
    let mut memory = Memory::from_duckdb(&connection).unwrap();
    let mut declared = Memory::capabilities();
    declared.derived_times = true;
    // Every read but a scan made by the core's fallback, of scans.
    declared.optional = Default::default();
    declared.fallback = Some(FallbackLimits {
        max_rows: MAX_ROWS,
        max_bytes: 1 << 30,
    });
    declared.filters = [FilterKind::In, FilterKind::Compare].into_iter().collect();
    memory.declared = Some(declared);
    memory.over_returns = true;
    memory
}

/// [`source_after`] as it is built.
fn source() -> Memory {
    source_after("")
}

/// Each scan among `observed`'s requests that reads the column `numbers`
/// beside a not-null filter on it: the check's reads.
fn checks<'a>(observed: &'a host::Observed, numbers: &str) -> Vec<&'a Value> {
    observed
        .fetches
        .iter()
        .map(|fetch| &fetch["request"])
        .filter(|request| {
            request["request"] == "scan"
                && request["columns"] == json!([numbers])
                && request["filters"][0] == json!({"filter": "not_null", "column": numbers})
        })
        .collect()
}

/// `base.regression`'s `materialize` call for user 0 at 2024-03-01, its
/// schema users and events dated by `date_id`, asked the users' spending
/// in the 30 days after an anchor.
fn asked() -> Case {
    let path = contract().join("cases/s1/base.regression.json");
    let mut case = case::load(&[path]).unwrap().remove(0).case;
    case.input.pql = "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.uid".into();
    case.until = Until::Materialize;
    let core = case.core.as_mut().unwrap();
    core.predict = None;
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"users": {"value": ["uid"]}, "events": {"value": ["eid"]}},
        "time_columns": {"events": {"value": "date_id"}},
        "relationships": [[
            {"table": "events", "column": "uid"},
            {"table": "users", "column": "uid"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices = vec![json!({"t": "i64", "v": "0"})];
    case
}

/// A column of real dates written as numbers labels each user, on a source
/// that declares no null test and may return extra rows.
///
/// Assumptions:
/// - The source derives each date itself, declares the `in` and compare
///   filters alone, and returns the rows a value filter would leave out.
/// - By hand, each user's events in the 30 days after 2024-01-31 are the
///   one of 2024-03-01, of amount 99.
#[test]
fn whole_number_dates_label_each_user_on_a_source_without_a_null_test() {
    let observed = host::run_memory_over(&asked(), &source(), &sdm_testkit::layer::root()).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    let materialized = observed.materialized.as_ref().expect("materialized");
    let at_first: Vec<(Value, f64)> = context_examples(materialized)
        .into_iter()
        .filter(|(_, anchor, _)| anchor.starts_with("2024-01-31"))
        .map(|(user, _, label)| (user, label))
        .collect();
    assert!(!at_first.is_empty());
    assert!(
        at_first.iter().all(|(_, label)| *label == 99.0),
        "{at_first:?}"
    );
}

/// A number naming no date stops the run on a source that declares no null
/// test, found by one scan of the numbers within the source's fallback
/// limit of rows.
///
/// Assumptions:
/// - [`source`], event 40's date written 20240230, a day February does
///   not have.
/// - The source derives each date itself, so the core reads no number but
///   in the check.
#[test]
fn a_number_naming_no_date_stops_the_run_on_a_source_without_a_null_test() {
    let source = source_after("UPDATE events SET date_id = 20240230 WHERE eid = 40");
    let observed = host::run_memory_over(&asked(), &source, &sdm_testkit::layer::root()).unwrap();
    let host::Answer::Error { fields, .. } = &observed.answer else {
        panic!("not refused: {:?}", observed.answer)
    };
    let field = |name: &str| fields.get(name).map(String::as_str);
    assert_eq!(
        (field("column"), field("format"), field("example")),
        (Some("events.date_id"), Some("YYYYMMDD"), Some("20240230"))
    );
    let read = checks(&observed, "date_id");
    assert_eq!(read.len(), 1, "{read:?}");
    assert_eq!(
        read[0]["filters"],
        json!([{"filter": "not_null", "column": "date_id"}])
    );
    assert_eq!(read[0]["limit"], json!(MAX_ROWS));
}

/// `base.regression`'s `materialize` call on DuckDB, its orders' `ts`
/// held as the numbers `YYYYMMDD` of their dates and declared their time.
fn numbered_on_duckdb() -> Case {
    let path = contract().join("cases/s1/base.regression.json");
    let mut case = case::load(&[path]).unwrap().remove(0).case;
    case.until = Until::Materialize;
    case.input.setup = Some(vec![
        "CREATE OR REPLACE TABLE orders AS SELECT order_id, user_id, price, \
         CAST(strftime(ts, '%Y%m%d') AS BIGINT) AS ts FROM orders"
            .to_owned(),
    ]);
    let core = case.core.as_mut().unwrap();
    core.predict = None;
    core.describe_source.as_mut().unwrap().source["time_columns"] =
        json!({"orders": {"value": "ts"}});
    case
}

/// On a source that declares the null test, real dates written as numbers
/// are checked by one read the source filters itself, of at most one row,
/// and are not scanned.
///
/// Assumptions:
/// - DuckDB reads the numbers as dates itself and declares every filter.
/// - The check's read is the one naming the null test.
#[test]
fn a_source_with_a_null_test_is_asked_for_one_filtered_row() {
    let bases = sdm_testkit::bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&numbered_on_duckdb(), &bases).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    let read = checks(&observed, "ts");
    assert_eq!(read.len(), 1, "{read:?}");
    assert_eq!(read[0]["limit"], json!(1));
    assert_eq!(read[0]["filters"].as_array().unwrap().len(), 2);
    assert_eq!(read[0]["filters"][1]["filter"], json!("is_null"));
}
