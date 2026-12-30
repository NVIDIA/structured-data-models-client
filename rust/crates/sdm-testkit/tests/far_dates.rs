// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A date outside the years 1677 to 2262, which the engine cannot hold, on
//! DuckDB's SQL, SQLite, the minimal non-SQL provider
//! (`sdm_testkit::memory`) and frames: its row is left out and said with
//! a count, and an entity asked for whose own date it is refused as frames
//! refuse it; a table left with no dated
//! row is refused saying so, the entity's as frames refuse it; and a date
//! read through links is said once,
//! by the rows dated through it, apart from the rows whose date is missing.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, TimestampMicrosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use sdm_testkit::case::Case;
use sdm_testkit::{host, layer};
use serde_json::{Value, json};

#[path = "support/frames.rs"]
mod frames;
#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

/// 2024-03-01, nanoseconds since the epoch, as text.
const ANCHOR: &str = "1709251200000000000";

/// Each user's spending over the 30 days after the anchor.
const SPENT: &str = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";

/// Each customer's sales over the 30 days after the anchor, each sale
/// dated by the `dates` row it names.
const DATED: &str = "PREDICT SUM(sales.amount, 0, 30, days ON sales.dkey -> dates.dkey -> \
                     dates.day) FOR EACH customers.cid";

/// The path [`DATED`] reads each sale's date through.
const ROUTE: &str = "sales.dkey -> dates.dkey -> dates.day";

/// `case` run on DuckDB, SQLite and the minimal non-SQL provider, each by
/// name.
fn on_sources(case: &Case) -> [(&'static str, host::Observed); 3] {
    let bases = shop();
    [
        ("duckdb", host::run(case, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(case, &bases, &repository()).unwrap(),
        ),
        (
            "custom",
            host::run_memory(case, &bases, &layer::root()).unwrap(),
        ),
    ]
}

/// The fields of each `TIME_VALUES_UNREAD` warning among `warnings`, in
/// a fixed order.
fn unread(warnings: &[Value]) -> Vec<Value> {
    let mut found: Vec<Value> = warnings
        .iter()
        .filter(|w| w["code"] == "TIME_VALUES_UNREAD")
        .map(|w| w["fields"].clone())
        .collect();
    found.sort_by_key(Value::to_string);
    found
}

/// The fields of the warning that `column` holds a date too far to hold
/// in `rows` rows of `table`, which were left out.
fn far(table: &str, column: &str, rows: u64) -> Value {
    json!({
        "table": {"t": "utf8", "v": table},
        "column": {"t": "utf8", "v": column},
        "rows": {"t": "u64", "v": rows.to_string()},
    })
}

/// The fields of the warning that `unread` of the 30 sales have no date
/// through [`ROUTE`].
fn missing(unread: u64) -> Value {
    json!({
        "table": {"t": "utf8", "v": "sales"},
        "column": {"t": "utf8", "v": "dkey -> dates.dkey -> dates.day"},
        "unread": {"t": "u64", "v": unread.to_string()},
        "rows": {"t": "u64", "v": "30"},
    })
}

/// The shop's `materialize` of `pql` for the users `indices` at
/// [`ANCHOR`], `setup` run on its base, its tables timed by `times`.
fn shop_with(setup: &[&str], times: Value, pql: &str, indices: &[i64]) -> Case {
    let indices = indices
        .iter()
        .map(|i| json!({"t": "i64", "v": i.to_string()}))
        .collect();
    let mut case = asked(pql, indices, ANCHOR);
    case.input.setup = Some(setup.iter().map(|s| (*s).to_owned()).collect());
    case.core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source["time_columns"] = times;
    case
}

/// The shop with every order placed on 9999-01-01.
fn all_far() -> Case {
    shop_with(
        &["UPDATE orders SET ts = TIMESTAMP '9999-01-01'"],
        json!({"orders": {"value": "ts"}}),
        SPENT,
        &[0, 1],
    )
}

/// The text fields of the refusal of a table with no dated row: the
/// table and what each row needs.
fn no_dated_orders() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("table".to_owned(), "orders".to_owned()),
        (
            "requirements".to_owned(),
            "primary key and time column pairs".to_owned(),
        ),
    ])
}

/// Microseconds since the epoch of 2022-06-01, 9999-01-01 and 2023-01-01,
/// and of a day.
const JUNE_2022: i64 = 1_654_041_600_000_000;
const YEAR_9999: i64 = 253_370_764_800_000_000;
const JANUARY_2023: i64 = 1_672_531_200_000_000;
const DAY: i64 = 86_400_000_000;

/// The text fields of a refusal, as the host reads them: each that is
/// text, by name.
fn text_fields(error: &CoreError) -> BTreeMap<String, String> {
    error
        .fields
        .iter()
        .filter_map(|(name, detail)| match detail {
            Detail::Scalar(Scalar::Utf8(text)) => Some((name.clone(), text.clone())),
            _ => None,
        })
        .collect()
}

/// The shop's users and orders as frames: users 0 to 7, user `i` joined
/// at `joined(i)`, microseconds since the epoch, or on no day; order `i` of
/// user `i % 8` on 2023-01-01 plus `7 * i` days, priced `10 + 1.5 * i`.
fn shop_frames(joined: impl Fn(i64) -> Option<i64>) -> [frames::Frame<'static>; 2] {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let micros =
        |values: Vec<Option<i64>>| Arc::new(TimestampMicrosecondArray::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let id = |name: &str| Field::new(name, DataType::Int64, true);
    let time =
        |name: &str| Field::new(name, DataType::Timestamp(TimeUnit::Microsecond, None), true);
    let users = batch(
        vec![id("user_id"), time("joined")],
        vec![ints((0..8).collect()), micros((0..8).map(joined).collect())],
    );
    let orders = batch(
        vec![
            id("order_id"),
            id("user_id"),
            Field::new("price", DataType::Float64, true),
            time("ts"),
        ],
        vec![
            ints((0..80).collect()),
            ints((0..80).map(|i| i % 8).collect()),
            Arc::new(Float64Array::from(
                (0..80)
                    .map(|i| 10.0 + 1.5 * f64::from(i))
                    .collect::<Vec<_>>(),
            )),
            micros((0..80).map(|i| Some(JANUARY_2023 + 7 * i * DAY)).collect()),
        ],
    );
    [
        frames::Frame {
            name: "users",
            rows: users,
            key: "user_id",
            time: Some("joined"),
        },
        frames::Frame {
            name: "orders",
            rows: orders,
            key: "order_id",
            time: Some("ts"),
        },
    ]
}

/// The shop's one link: each order to its user.
fn shop_links() -> Value {
    json!([[
        {"table": "orders", "column": "user_id"},
        {"table": "users", "column": "user_id"}
    ]])
}

/// The refusal `materialize` of [`SPENT`] for user 3 at [`ANCHOR`] gives
/// over [`shop_frames`], users joined on 2022-06-01, user 3 on 9999-01-01.
fn far_joined_on_frames() -> CoreError {
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "user_id",
            DataType::Int64,
            true,
        )])),
        vec![Arc::new(Int64Array::from(vec![3])) as ArrayRef],
    )
    .unwrap();
    let (_, outcome) = frames::materialize(
        &shop_frames(|i| Some(if i == 3 { YEAR_9999 } else { JUNE_2022 })),
        shop_links(),
        SPENT,
        &indices,
        json!({"t": "ts", "v": ANCHOR, "unit": "ns", "zone": null}),
    );
    outcome.expect_err("frames refuse user 3")
}

/// A user asked for whose own date is too far to hold is said left out,
/// then refused as frames refuse it: a row with no usable time.
///
/// Assumptions:
/// - Users joined on 2022-06-01, user 3 on 9999-01-01; `joined` is the
///   users' time, `ts` the orders'.
/// - User 3 alone is asked for, so no user is left to label.
/// - Hand count: 1 of the 8 users holds a far date.
/// - Frames end their refusal with the rows their graph left out; a source
///   builds no graph and says none.
#[test]
fn a_far_date_of_an_asked_entity_is_refused_as_frames_refuse_it() {
    let case = shop_with(
        &[
            "ALTER TABLE users ADD COLUMN joined TIMESTAMP",
            "UPDATE users SET joined = TIMESTAMP '2022-06-01'",
            "UPDATE users SET joined = TIMESTAMP '9999-01-01' WHERE user_id = 3",
        ],
        json!({"users": {"value": "joined"}, "orders": {"value": "ts"}}),
        SPENT,
        &[3],
    );
    let on_frames = far_joined_on_frames();
    assert_eq!(on_frames.sentence, Sentence::FrameTaskReferences);
    assert_eq!(
        on_frames.fields["missing_time_keys"],
        Detail::List(vec![Scalar::Int64(3)])
    );
    let mut expected = text_fields(&on_frames);
    expected.insert("detail".to_owned(), String::new());
    for (source, observed) in on_sources(&case) {
        let host::Answer::Error { code, fields, .. } = &observed.answer else {
            panic!("{source}: {:?}", observed.answer)
        };
        assert_eq!(code, "INVALID_REQUEST", "{source}");
        assert_eq!(fields, &expected, "{source}");
        assert_eq!(
            unread(&observed.warnings),
            [far("users", "users.joined", 1)],
            "{source}"
        );
    }
}

/// A table whose every date is too far to hold is refused as holding no
/// dated row, with or without an anchor, its rows said left out first.
///
/// Assumptions:
/// - Every order is placed on 9999-01-01; `ts` is the orders' time, and
///   the orders bound the data.
/// - Hand count: 80 of the 80 orders hold a far date.
#[test]
fn a_table_whose_every_date_is_far_is_refused_as_holding_no_dated_row() {
    for anchored in [true, false] {
        let mut case = all_far();
        if !anchored {
            case.core
                .as_mut()
                .unwrap()
                .materialize
                .as_mut()
                .unwrap()
                .anchor_time = Value::Null;
        }
        for (source, observed) in on_sources(&case) {
            let host::Answer::Error { code, fields, .. } = &observed.answer else {
                panic!("{source}, anchored {anchored}: {:?}", observed.answer)
            };
            assert_eq!(code, "INVALID_REQUEST", "{source}, anchored {anchored}");
            assert_eq!(fields, &no_dated_orders(), "{source}, anchored {anchored}");
            assert_eq!(
                unread(&observed.warnings),
                [far("orders", "orders.ts", 80)],
                "{source}, anchored {anchored}"
            );
        }
    }
}

/// The labels of a table whose every date is too far to hold are refused
/// as holding no dated row, with or without an anchor.
///
/// Assumptions:
/// - [`all_far`]'s orders, read through `labels_source` on the minimal
///   non-SQL provider, as the client's `labels` reads a source.
/// - Hand count: 80 of the 80 orders hold a far date.
#[test]
fn labels_of_a_table_whose_every_date_is_far_are_refused_as_holding_no_dated_row() {
    let anchored = json!({"t": "ts", "v": ANCHOR, "unit": "ns", "zone": null});
    for anchor in [anchored, Value::Null] {
        let call = json!({"query": SPENT, "size": 10, "max_iterations": 1,
            "anchor_time": anchor, "seed": null});
        let (warnings, outcome) =
            host::labels_memory(&all_far(), &shop(), &layer::root(), &call).unwrap();
        let Err(host::Answer::Error { code, fields, .. }) = &outcome else {
            panic!("anchor {anchor}: {outcome:?}")
        };
        assert_eq!(code, "INVALID_REQUEST", "anchor {anchor}");
        assert_eq!(fields, &no_dated_orders(), "anchor {anchor}");
        assert_eq!(
            unread(&warnings),
            [far("orders", "orders.ts", 80)],
            "anchor {anchor}"
        );
    }
}

/// The shop's users asked [`SPENT`] for users 0 and 1, every user joined
/// at `joined`, as SQL writes it.
fn users_joined_at(joined: &str) -> Case {
    shop_with(
        &[
            "ALTER TABLE users ADD COLUMN joined TIMESTAMP",
            &format!("UPDATE users SET joined = {joined}"),
        ],
        json!({"users": {"value": "joined"}, "orders": {"value": "ts"}}),
        SPENT,
        &[0, 1],
    )
}

/// Users none of whom joined on a usable day, each on no day or on one too
/// far to hold, are refused on every source as frames refuse them: no
/// valid row in the users' table, the far days said left out first.
///
/// Assumptions:
/// - `joined` is the users' time, `ts` the orders'; the orders' days are
///   usable, so the data's bounds are.
/// - Hand count: 8 of the 8 users have no usable time.
/// - This host reads a refusal's text fields only; the counts are checked
///   on frames.
#[test]
fn users_with_no_usable_day_are_refused_as_frames_refuse_them() {
    let count = |n: u64| Detail::Scalar(Scalar::UInt64(n));
    for (joined, day, far_rows) in [
        ("NULL", None, vec![]),
        (
            "TIMESTAMP '9999-01-01'",
            Some(YEAR_9999),
            vec![far("users", "users.joined", 8)],
        ),
    ] {
        let on_frames = frames::prepared(&shop_frames(|_| day), shop_links())
            .expect_err("frames refuse the users");
        assert_eq!(on_frames.sentence, Sentence::FrameNoValidRows, "{joined}");
        assert_eq!(on_frames.fields["input_rows"], count(8), "{joined}");
        assert_eq!(on_frames.fields["null_time_rows"], count(8), "{joined}");
        for (source, observed) in on_sources(&users_joined_at(joined)) {
            let host::Answer::Error { code, fields, .. } = &observed.answer else {
                panic!("{source}, {joined}: {:?}", observed.answer)
            };
            assert_eq!(code, "INVALID_REQUEST", "{source}, {joined}");
            assert_eq!(fields, &text_fields(&on_frames), "{source}, {joined}");
            assert_eq!(unread(&observed.warnings), far_rows, "{source}, {joined}");
        }
    }
}

/// Examples given with no anchor over a table whose every date is too far
/// to hold are refused as holding no dated row, as `materialize` refuses
/// them, its rows said left out first: no anchor is taken from dates the
/// engine cannot hold.
///
/// Assumptions:
/// - [`all_far`]'s orders, read on DuckDB through the examples route,
///   each user's spending given as its example's label, with no
///   `ANCHOR_TIMESTAMP`: the route takes its anchor from the data's times.
/// - Users have no time column; the orders are the one table with one.
/// - Hand count: 80 of the 80 orders hold a far date.
#[test]
fn examples_over_a_table_whose_every_date_is_far_are_refused_as_holding_no_dated_row() {
    use sdm_contract::examples::{ExampleCall, ExampleKind, RelationalTask};
    let call = ExampleCall {
        rows_per_call: None,
        task: RelationalTask {
            kind: ExampleKind::Regression,
            entity_table: "users".into(),
            link_target_table: None,
            step_size_ns: None,
            num_forecasts: None,
        },
        num_neighbors: None,
        random_seed: 7u128.into(),
    };
    let batch = |columns: Vec<(&str, ArrayRef)>| {
        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, values)| Field::new(*name, values.data_type().clone(), true))
            .collect();
        let arrays = columns.into_iter().map(|(_, values)| values).collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
    };
    let context = batch(vec![
        ("ENTITY", Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef),
        ("TARGET", Arc::new(Float64Array::from(vec![4.0, 6.0]))),
    ]);
    let predict = batch(vec![(
        "ENTITY",
        Arc::new(Int64Array::from(vec![2])) as ArrayRef,
    )]);
    let (warnings, outcome) =
        host::examples_on(&all_far(), &shop(), &call, &context, &predict).unwrap();
    let Err(host::Answer::Error { code, fields, .. }) = &outcome else {
        panic!("{outcome:?}")
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(fields, &no_dated_orders());
    assert_eq!(unread(&warnings), [far("orders", "orders.ts", 80)]);
}

/// The day of each `dates` row, by its key 0 to 9: 2024-01-01 plus the
/// key in days, key 4 on 9999-01-01 and key 7, where `with_missing`, on
/// none; as SQL writes it, and in microseconds since the epoch.
fn days(with_missing: bool) -> Vec<(String, Option<i64>)> {
    const DAY: i64 = 86_400_000_000;
    const JANUARY_FIRST: i64 = 1_704_067_200_000_000;
    const FAR: i64 = 253_370_764_800_000_000;
    (0..10)
        .map(|key| match key {
            4 => ("TIMESTAMP '9999-01-01'".to_owned(), Some(FAR)),
            7 if with_missing => ("NULL".to_owned(), None),
            _ => (
                format!("TIMESTAMP '2024-01-01' + INTERVAL ({key}) DAY"),
                Some(JANUARY_FIRST + key * DAY),
            ),
        })
        .collect()
}

/// `base.binary`'s call, its tables replaced by customers 1 to 3, the
/// dates of [`days`], and sales 0 to 29, sale `i` of customer `i % 3 + 1`
/// on date `i % 10`, each of amount 1; asked [`DATED`] for customers 1
/// and 2.
fn dated(with_missing: bool) -> Case {
    let rows: Vec<String> = days(with_missing)
        .into_iter()
        .enumerate()
        .map(|(key, (day, _))| format!("({key}, {day})"))
        .collect();
    let indices = vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    let mut case = asked(DATED, indices, ANCHOR);
    case.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE customers AS SELECT i::BIGINT AS cid FROM range(1, 4) t(i)".into(),
        "CREATE TABLE dates (dkey BIGINT, day TIMESTAMP)".into(),
        format!("INSERT INTO dates VALUES {}", rows.join(", ")),
        "CREATE TABLE sales AS SELECT i::BIGINT AS sid, (i % 3 + 1)::BIGINT AS cid, (i % \
         10)::BIGINT AS dkey, 1.0::DOUBLE AS amount FROM range(0, 30) t(i)"
            .into(),
    ]);
    case.core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source = json!({
        "tables": [],
        "primary_keys": {
            "customers": {"value": ["cid"]},
            "dates": {"value": ["dkey"]},
            "sales": {"value": ["sid"]}
        },
        "time_columns": {
            "customers": {"value": null},
            "dates": {"value": "day"},
            "sales": {"value": null}
        },
        "relationships": [
            [{"table": "sales", "column": "cid"}, {"table": "customers", "column": "cid"}],
            [{"table": "sales", "column": "dkey"}, {"table": "dates", "column": "dkey"}]
        ]
    });
    case
}

/// The warnings a `materialize` of [`dated`]'s call gives over the same
/// rows as frames, the dates' days in microseconds.
fn dated_on_frames(with_missing: bool) -> Vec<Value> {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let id = |name: &str| Field::new(name, DataType::Int64, true);
    let customers = batch(vec![id("cid")], vec![ints(vec![1, 2, 3])]);
    let day = Field::new(
        "day",
        DataType::Timestamp(TimeUnit::Microsecond, None),
        true,
    );
    let micros: Vec<Option<i64>> = days(with_missing).into_iter().map(|(_, at)| at).collect();
    let dates = batch(
        vec![id("dkey"), day],
        vec![
            ints((0..10).collect()),
            Arc::new(TimestampMicrosecondArray::from(micros)),
        ],
    );
    let sales = batch(
        vec![
            id("sid"),
            id("cid"),
            id("dkey"),
            Field::new("amount", DataType::Float64, true),
        ],
        vec![
            ints((0..30).collect()),
            ints((0..30).map(|i| i % 3 + 1).collect()),
            ints((0..30).map(|i| i % 10).collect()),
            Arc::new(Float64Array::from(vec![1.0; 30])),
        ],
    );
    let indices = batch(vec![id("cid")], vec![ints(vec![1, 2])]);
    let frame = |name, rows, key, time| frames::Frame {
        name,
        rows,
        key,
        time,
    };
    let (warnings, outcome) = frames::materialize(
        &[
            frame("customers", customers, "cid", None),
            frame("dates", dates, "dkey", Some("day")),
            frame("sales", sales, "sid", None),
        ],
        json!([
            [{"table": "sales", "column": "cid"}, {"table": "customers", "column": "cid"}],
            [{"table": "sales", "column": "dkey"}, {"table": "dates", "column": "dkey"}]
        ]),
        DATED,
        &indices,
        json!({"t": "ts", "v": ANCHOR, "unit": "ns", "zone": null}),
    );
    assert!(outcome.is_ok(), "frames: {outcome:?}");
    warnings
}

/// The warnings [`dated`]'s call gives on frames and on each source, by
/// source.
fn dated_everywhere(with_missing: bool) -> Vec<(&'static str, Vec<Value>)> {
    let mut runs = vec![("frames", dated_on_frames(with_missing))];
    for (source, observed) in on_sources(&dated(with_missing)) {
        assert_eq!(
            observed.answer.outcome().0,
            "success",
            "{source}: {:?}",
            observed.answer
        );
        runs.push((source, observed.warnings));
    }
    runs
}

/// A date too far to hold, read through links, is said once on every
/// source, by the sales dated through it, and not as a missing date.
///
/// Assumptions:
/// - [`dated`]'s tables; `day` is the dates' time; sales have no time of
///   their own and are dated through `dkey`.
/// - Hand count: sales 4, 14 and 24 name date 4, so 3 of the 30 sales.
/// - Frames also say the dates row itself, as the graph is prepared; that
///   step's warnings are not this run's.
#[test]
fn a_far_date_read_through_links_is_said_once_by_the_rows_dated_by_it() {
    for (source, warnings) in dated_everywhere(false) {
        assert_eq!(
            unread(&warnings),
            [far("sales", ROUTE, 3)],
            "{source}: {warnings:?}"
        );
    }
}

/// A date too far to hold and a missing one, both read through links, are
/// said apart on every source, each by the sales dated through it.
///
/// Assumptions:
/// - [`dated`]'s tables, date 7 with no day.
/// - Hand count: sales 4, 14 and 24 name date 4, the far one; sales 7, 17
///   and 27 name date 7, the missing one; so 3 and 3 of the 30 sales.
#[test]
fn a_far_and_a_missing_date_read_through_links_are_said_apart() {
    let mut expected = vec![far("sales", ROUTE, 3), missing(3)];
    expected.sort_by_key(Value::to_string);
    for (source, warnings) in dated_everywhere(true) {
        assert_eq!(unread(&warnings), expected, "{source}: {warnings:?}");
    }
}
