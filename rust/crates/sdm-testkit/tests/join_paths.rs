// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A join path in one statement (`path_rows`, `path_totals`), executed on
//! DuckDB and SQLite through the built-in kit, against each example's
//! answer computed here in Rust from the source rows, independently of the
//! statement: the route through a shared parent (`facts -> accounts ->
//! branches <- cards`, for each card), with a card whose branch is null
//! and one whose branch is not a row, both of which leave the card
//! unlabelled; a window with a start and one open to the past; a null
//! bound; and integers at both ends of 64 bits, whose sum wraps as the
//! client's own integer sum does.

use std::collections::BTreeMap;
use std::sync::Arc;

use duckdb::arrow::array::{ArrayRef, AsArray, Int64Array, TimestampNanosecondArray};
use duckdb::arrow::compute::{cast, concat_batches};
use duckdb::arrow::datatypes::{DataType, Field, Int64Type, Schema, TimeUnit};
use duckdb::arrow::record_batch::RecordBatch;
use sdm_contract::data::DataRequest;
use sdm_contract::data::{
    AttachmentId, BATCH_COLUMN, PATH_COUNT, PATH_GROUP, PATH_HIGH, PATH_LOW, PATH_VALUE,
};
use sdm_testkit::driver::DriverLog;
use sdm_testkit::duck::{self, Fetched};
use sdm_testkit::sql_source::SqlSource;
use serde_json::json;

const DAY: i64 = 86_400_000_000_000;

/// A fact: its key, account, day and quantity.
type Fact = (i64, Option<i64>, Option<i64>, Option<i64>);
/// An example: its card, and its window's start and end days.
type Example = (Option<i64>, Option<i64>, Option<i64>);
/// What an example's window holds, each row's day and quantity; none
/// where the example is unlabelled.
type Held = Option<Vec<(i64, Option<i64>)>>;

/// (card, branch): card 3's branch is null, card 4's names no branch.
const CARDS: [(i64, Option<i64>); 5] = [
    (1, Some(10)),
    (2, Some(10)),
    (3, None),
    (4, Some(99)),
    (5, Some(20)),
];
const BRANCHES: [i64; 2] = [10, 20];
/// (account, branch)
const ACCOUNTS: [(i64, Option<i64>); 4] = [
    (100, Some(10)),
    (101, Some(10)),
    (200, Some(20)),
    (300, None),
];
/// (fact, account, day, qty)
const FACTS: [Fact; 10] = [
    (1, Some(100), Some(1), Some(i64::MAX)),
    (2, Some(100), Some(2), Some(i64::MAX)),
    (3, Some(101), Some(2), Some(-7)),
    (4, Some(101), Some(5), Some(i64::MIN)),
    (5, Some(200), Some(3), Some(4)),
    (6, Some(200), Some(3), None),
    (7, Some(200), None, Some(9)),
    (8, Some(300), Some(1), Some(11)),
    (9, None, Some(1), Some(13)),
    (10, Some(100), Some(9), Some(-1)),
];
/// Each example: (card, start day, end day); the start none for a window
/// open to the past where asked.
const EXAMPLES: [Example; 8] = [
    (Some(1), Some(0), Some(5)),
    (Some(2), Some(1), Some(2)),
    (Some(1), Some(2), Some(9)),
    (Some(3), Some(0), Some(9)),
    (Some(4), Some(0), Some(9)),
    (Some(5), Some(0), Some(3)),
    (None, Some(0), Some(9)),
    (Some(2), Some(0), None),
];

fn statements() -> Vec<String> {
    let opt = |v: Option<i64>| v.map_or_else(|| "NULL".to_owned(), |v| v.to_string());
    let mut out = vec![
        "CREATE TABLE cards (card_id BIGINT, branch_id BIGINT)".to_owned(),
        "CREATE TABLE branches (branch_id BIGINT)".to_owned(),
        "CREATE TABLE accounts (account_id BIGINT, branch_id BIGINT)".to_owned(),
        "CREATE TABLE facts (fact_id BIGINT, account_id BIGINT, ts TIMESTAMP, qty BIGINT)"
            .to_owned(),
    ];
    for (card, branch) in CARDS {
        out.push(format!(
            "INSERT INTO cards VALUES ({card}, {})",
            opt(branch)
        ));
    }
    for branch in BRANCHES {
        out.push(format!("INSERT INTO branches VALUES ({branch})"));
    }
    for (account, branch) in ACCOUNTS {
        out.push(format!(
            "INSERT INTO accounts VALUES ({account}, {})",
            opt(branch)
        ));
    }
    for (fact, account, day, qty) in FACTS {
        let ts = day.map_or_else(
            || "NULL".to_owned(),
            |d| format!("'2024-01-{:02} 00:00:00'", d + 1),
        );
        out.push(format!(
            "INSERT INTO facts VALUES ({fact}, {}, {ts}, {})",
            opt(account),
            opt(qty)
        ));
    }
    out
}

/// Nanoseconds since the epoch of 2024-01-01 plus `day` days.
fn at(day: i64) -> i64 {
    1_704_067_200_000_000_000 + day * DAY
}

fn seeds(bounded: bool) -> RecordBatch {
    let times = |pick: fn(&Example) -> Option<i64>| {
        Arc::new(TimestampNanosecondArray::from(
            EXAMPLES.iter().map(|e| pick(e).map(at)).collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let ts = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let mut fields = vec![
        Field::new("key", DataType::Int64, true),
        Field::new("batch", DataType::Int64, false),
        Field::new("end", ts.clone(), true),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(
            EXAMPLES.iter().map(|e| e.0).collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from_iter_values(0..EXAMPLES.len() as i64)),
        times(|e| e.2),
    ];
    if bounded {
        fields.push(Field::new("start", ts, true));
        columns.push(times(|e| e.1));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

fn request(kind: serde_json::Value, bounded: bool) -> DataRequest {
    let timestamp = json!({"type": "timestamp", "unit": "ns", "zone": null});
    let mut columns = vec![
        json!({"name": "key", "nullable": true, "type": {"type": "int64"}}),
        json!({"name": "batch", "nullable": false, "type": {"type": "int64"}}),
        json!({"name": "end", "nullable": true, "type": timestamp}),
    ];
    if bounded {
        columns.push(json!({"name": "start", "nullable": true, "type": timestamp}));
    }
    let table = |name: &str| json!({"source": [name]});
    let mut value = json!({
        "path": {
            "seeds": {"attachment": 1, "columns": columns},
            "hops": [
                {"table": table("cards"), "key": "card_id", "column": "branch_id"},
                {"table": table("branches"), "key": "branch_id", "column": "branch_id"},
                {"table": table("accounts"), "key": "branch_id", "column": "account_id"}
            ],
            "climb": 2,
            "table": table("facts"),
            "key": "account_id",
            "window": {
                "column": "ts",
                "lower": if bounded { json!({"seed_column": "start", "inclusive": false}) } else { json!(null) },
                "upper": {"seed_column": "end", "inclusive": true}
            }
        }
    });
    for (k, v) in kind.as_object().unwrap() {
        value[k] = v.clone();
    }
    serde_json::from_value(value).unwrap()
}

/// What each example's window holds, computed from the source rows: none
/// where its card reaches no branch row, else the (day, qty) of the facts
/// of its branch's accounts after its start and not after its end.
fn expected(bounded: bool) -> Vec<Held> {
    EXAMPLES
        .iter()
        .map(|&(card, start, end)| {
            let branch = CARDS.iter().find(|c| Some(c.0) == card)?.1?;
            BRANCHES.contains(&branch).then_some(())?;
            let accounts: Vec<i64> = ACCOUNTS
                .iter()
                .filter(|a| a.1 == Some(branch))
                .map(|a| a.0)
                .collect();
            Some(
                FACTS
                    .iter()
                    .filter(|f| f.1.is_some_and(|a| accounts.contains(&a)))
                    .filter_map(|f| {
                        let day = f.2?;
                        let end = end?;
                        let after = if bounded { day > start? } else { true };
                        (after && day <= end).then_some((day, f.3))
                    })
                    .collect(),
            )
        })
        .collect()
}

type Runner<'a> = dyn FnMut(&DataRequest, &BTreeMap<AttachmentId, Fetched>) -> RecordBatch + 'a;

fn on_duckdb() -> Box<Runner<'static>> {
    let connection = duck::open().unwrap();
    for statement in statements() {
        connection.execute_batch(&statement).unwrap();
    }
    Box::new(move |request, keys| {
        let mut log = DriverLog::default();
        let fetched = SqlSource::of("duckdb")
            .answer(request, keys, &mut |fetch| {
                Ok(duck::run_plan(
                    &connection,
                    fetch.plan,
                    fetch.keys,
                    &mut log,
                ))
            })
            .unwrap()
            .data()
            .unwrap();
        concat_batches(&fetched.schema, &fetched.batches).unwrap()
    })
}

fn on_sqlite() -> Box<Runner<'static>> {
    let source = sdm_testkit::sqlite::Sqlite::in_memory().unwrap();
    for statement in statements() {
        // SQLite holds a time as its text.
        let text = statement.replace(" TIMESTAMP", " TEXT");
        source.connection().execute_batch(&text).unwrap();
    }
    Box::new(move |request, keys| {
        let mut log = DriverLog::default();
        let fetched = SqlSource::of("sqlite")
            .answer(request, keys, &mut |fetch| {
                Ok(source.run_plan(fetch.plan, fetch.keys, &mut log))
            })
            .unwrap()
            .data()
            .unwrap();
        concat_batches(&fetched.schema, &fetched.batches).unwrap()
    })
}

fn ints(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let column = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("{name}"));
    let column = cast(column, &DataType::Int64).unwrap();
    column.as_primitive::<Int64Type>().iter().collect()
}

fn keys(bounded: bool) -> BTreeMap<AttachmentId, Fetched> {
    let seeds = seeds(bounded);
    BTreeMap::from([(
        AttachmentId(1),
        Fetched {
            schema: seeds.schema(),
            batches: vec![seeds],
        },
    )])
}

/// Each aggregation's answer per example, from `path_totals`, as the
/// client reads it: (count, exact sum, least, greatest), none where the
/// example is unlabelled.
fn totals(
    run: &mut Runner<'_>,
    aggregation: &str,
    bounded: bool,
) -> Vec<Option<(i64, i128, Option<i64>)>> {
    let asked = request(
        json!({"request": "path_totals", "total": {"aggregation": aggregation, "column": "qty"}}),
        bounded,
    );
    let answer = run(&asked, &keys(bounded));
    let (batch, group, count, high, low, value) = (
        ints(&answer, BATCH_COLUMN),
        ints(&answer, PATH_GROUP),
        ints(&answer, PATH_COUNT),
        ints(&answer, PATH_HIGH),
        ints(&answer, PATH_LOW),
        ints(&answer, PATH_VALUE),
    );
    let mut out = vec![None; EXAMPLES.len()];
    for row in 0..answer.num_rows() {
        let example = usize::try_from(batch[row].unwrap()).unwrap();
        assert!(out[example].is_none(), "one row per example");
        out[example] = Some(group[row].map(|_| {
            (
                count[row].unwrap_or(0),
                i128::from(high[row].unwrap_or(0)) * (1 << 32) + i128::from(low[row].unwrap_or(0)),
                value[row],
            )
        }));
    }
    out.into_iter().map(Option::unwrap).collect()
}

fn check(run: &mut Runner<'_>, database: &str) {
    for bounded in [true, false] {
        let want = expected(bounded);
        let sums = totals(run, "sum", bounded);
        let mins = totals(run, "min", bounded);
        let maxes = totals(run, "max", bounded);
        let counts = totals(run, "count", bounded);
        for (example, rows) in want.iter().enumerate() {
            let at = format!("{database} bounded={bounded} example {example}");
            let Some(rows) = rows else {
                for got in [&sums, &mins, &maxes, &counts] {
                    assert_eq!(got[example], None, "{at}: unlabelled");
                }
                continue;
            };
            let values: Vec<i64> = rows.iter().filter_map(|r| r.1).collect();
            let sum: i128 = values.iter().map(|&v| i128::from(v)).sum();
            assert_eq!(
                counts[example].unwrap().0,
                values.len() as i64,
                "{at}: count"
            );
            assert_eq!(sums[example].unwrap().1, sum, "{at}: sum");
            assert_eq!(
                sum as i64,
                values.iter().fold(0_i64, |s, &v| s.wrapping_add(v)),
                "{at}: the sum wraps as the client's"
            );
            let (min, max) = (values.iter().min().copied(), values.iter().max().copied());
            assert_eq!(
                mins[example].unwrap().2.filter(|_| min.is_some()),
                min,
                "{at}: min"
            );
            assert_eq!(
                maxes[example].unwrap().2.filter(|_| max.is_some()),
                max,
                "{at}: max"
            );
        }
        // The rows: each group's rows within its examples' widest window,
        // and each example's group, none where it is unlabelled.
        let answer = run(
            &request(
                json!({"request": "path_rows", "columns": ["account_id", "ts", "qty"]}),
                bounded,
            ),
            &keys(bounded),
        );
        let (batch, group) = (ints(&answer, BATCH_COLUMN), ints(&answer, PATH_GROUP));
        let mut group_of = BTreeMap::new();
        for row in 0..answer.num_rows() {
            if let Some(example) = batch[row] {
                group_of.insert(example as usize, group[row]);
            }
        }
        for (example, rows) in want.iter().enumerate() {
            assert_eq!(
                group_of[&example].is_some(),
                rows.is_some(),
                "{database} bounded={bounded} example {example}: reached"
            );
        }
        // Cards 1 and 2 share branch 10, so one group.
        assert_eq!(
            group_of[&0], group_of[&1],
            "{database}: a shared parent is one group"
        );
        assert_ne!(
            group_of[&0], group_of[&5],
            "{database}: two branches are two groups"
        );
    }
}

#[test]
fn a_join_path_s_totals_and_rows_are_the_walk_s_on_duckdb() {
    check(&mut *on_duckdb(), "duckdb");
}

#[test]
fn a_join_path_s_totals_and_rows_are_the_walk_s_on_sqlite() {
    check(&mut *on_sqlite(), "sqlite");
}
