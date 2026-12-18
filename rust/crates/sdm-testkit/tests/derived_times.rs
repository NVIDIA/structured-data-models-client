// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A table's derived time read by the source (`Relation::derived_time`),
//! executed on DuckDB through the built-in kit: whole numbers written
//! `YYYYMMDD`, integers and decimals of no fraction, each the date it
//! names and null where it names none, against the dates computed here
//! from the numbers; and a time read through two links, null where a link
//! is null or names no row, with no row read twice where a key repeats.

use std::collections::BTreeMap;

use duckdb::arrow::array::{Array, AsArray};
use duckdb::arrow::compute::concat_batches;
use duckdb::arrow::datatypes::{Date32Type, Int64Type, TimestampMicrosecondType};
use duckdb::arrow::record_batch::RecordBatch;
use sdm_contract::data::{DataRequest, DerivedTimeColumn, DerivedTimeStep, Relation, TimeReading};
use sdm_testkit::driver::DriverLog;
use sdm_testkit::duck;
use sdm_testkit::sql_source::SqlSource;

const TIME: &str = "__kumo_time";

/// Days from 1970-01-01 to a date of the proleptic Gregorian calendar.
fn days(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The date `value` names as `YYYYMMDD`, in days, or none.
fn named(value: i64) -> Option<i64> {
    let (year, month, day) = (value / 10_000, (value / 100) % 100, value % 100);
    if !(1..=9_999).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    (1..=last).contains(&day).then(|| days(year, month, day))
}

/// Numbers naming dates and not: each month's edges in years of every
/// leap rule, and numbers past either end.
fn numbers() -> Vec<i64> {
    let mut out = vec![
        -20_240_101,
        0,
        101,
        10_100,
        10_101,
        99_991_231,
        99_991_232,
        100_000_101,
        i64::from(i32::MAX),
    ];
    for year in [
        1, 4, 100, 400, 1_582, 1_900, 1_999, 2_000, 2_024, 2_100, 9_999,
    ] {
        for month in 0..=13 {
            for day in [0, 1, 28, 29, 30, 31, 32, 99] {
                out.push(year * 10_000 + month * 100 + day);
            }
        }
    }
    out
}

fn run(connection: &duckdb::Connection, request: &DataRequest) -> RecordBatch {
    let mut log = DriverLog::default();
    let fetched = SqlSource::of("duckdb")
        .answer(request, &BTreeMap::new(), &mut |fetch| {
            Ok(duck::run_plan(connection, fetch.plan, fetch.keys, &mut log))
        })
        .unwrap()
        .data()
        .unwrap();
    concat_batches(&fetched.schema, &fetched.batches).unwrap()
}

fn timed(table: &str, time: DerivedTimeColumn) -> Relation {
    let mut relation = Relation::named(table);
    relation.derived_time = Some(Box::new(time));
    relation
}

fn scan(table: Relation, columns: &[&str]) -> DataRequest {
    DataRequest::Scan {
        table,
        columns: columns.iter().map(|c| (*c).to_owned()).collect(),
        filters: Vec::new(),
        limit: None,
    }
}

#[test]
fn whole_numbers_read_as_the_dates_they_name_on_duckdb() {
    let connection = duck::open().unwrap();
    connection
        .execute_batch("CREATE TABLE facts (id BIGINT, n BIGINT, d DECIMAL(18, 0), i INTEGER)")
        .unwrap();
    let numbers = numbers();
    for (id, n) in numbers.iter().enumerate() {
        let small = i32::try_from(*n).map_or("NULL".to_owned(), |n| n.to_string());
        connection
            .execute_batch(&format!(
                "INSERT INTO facts VALUES ({id}, {n}, {n}, {small})"
            ))
            .unwrap();
    }
    connection
        .execute_batch("INSERT INTO facts VALUES (-1, NULL, NULL, NULL)")
        .unwrap();
    for column in ["n", "d", "i"] {
        let request = scan(
            timed(
                "facts",
                DerivedTimeColumn {
                    column: TIME.into(),
                    steps: Vec::new(),
                    read: column.into(),
                    reading: TimeReading::Yyyymmdd,
                },
            ),
            &["id", TIME],
        );
        let rows = run(&connection, &request);
        let ids = rows.column(0).as_primitive::<Int64Type>();
        let dates = rows.column(1).as_primitive::<Date32Type>();
        assert_eq!(rows.num_rows(), numbers.len() + 1, "{column}");
        for row in 0..rows.num_rows() {
            let id = ids.value(row);
            let expected = usize::try_from(id)
                .ok()
                .and_then(|id| {
                    let n = numbers[id];
                    (column != "i" || i32::try_from(n).is_ok()).then_some(n)
                })
                .and_then(named);
            let got = dates.is_valid(row).then(|| i64::from(dates.value(row)));
            assert_eq!(got, expected, "{column} of row {id}");
        }
    }
}

#[test]
fn a_time_through_links_is_the_last_table_s_on_duckdb() {
    let connection = duck::open().unwrap();
    connection
        .execute_batch(
            "CREATE TABLE items (item BIGINT, order_id BIGINT);
             CREATE TABLE orders (order_id BIGINT, day_id INTEGER);
             CREATE TABLE days (day_id BIGINT, stamp TIMESTAMP);
             INSERT INTO items VALUES (1, 10), (2, 10), (3, 11), (4, NULL), (5, 99), (6, 12);
             INSERT INTO orders VALUES (10, 20240301), (11, 20240302), (12, NULL);
             -- A key that repeats: its least time, and the item read once.
             INSERT INTO days VALUES (20240301, TIMESTAMP '2024-03-01 08:00:00'),
                 (20240302, TIMESTAMP '2024-03-02 09:00:00'),
                 (20240302, TIMESTAMP '2024-03-05 09:00:00');",
        )
        .unwrap();
    let request = scan(
        timed(
            "items",
            DerivedTimeColumn {
                column: TIME.into(),
                steps: vec![
                    DerivedTimeStep {
                        link: "order_id".into(),
                        table: Relation::named("orders"),
                        key: "order_id".into(),
                    },
                    DerivedTimeStep {
                        link: "day_id".into(),
                        table: Relation::named("days"),
                        key: "day_id".into(),
                    },
                ],
                read: "stamp".into(),
                reading: TimeReading::Time,
            },
        ),
        &["item", "order_id", TIME],
    );
    let rows = run(&connection, &request);
    let items = rows.column(0).as_primitive::<Int64Type>();
    let times = rows.column(2).as_primitive::<TimestampMicrosecondType>();
    let mut got: Vec<(i64, Option<i64>)> = (0..rows.num_rows())
        .map(|row| {
            (
                items.value(row),
                times
                    .is_valid(row)
                    .then(|| times.value(row) / 3_600_000_000),
            )
        })
        .collect();
    got.sort_unstable();
    let hours = |day: i64, hour: i64| Some(days(2024, 3, day) * 24 + hour);
    assert_eq!(
        got,
        [
            (1, hours(1, 8)),
            (2, hours(1, 8)),
            (3, hours(2, 9)),
            (4, None),
            (5, None),
            (6, None)
        ]
    );
}
