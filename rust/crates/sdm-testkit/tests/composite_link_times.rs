// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Links whose time is a date on the table linked to and a timestamp of
//! the same midnights on the table linking: of two columns,
//! `sales.(store_key, opened) -> budget.(store_key, opened)`, and of one,
//! `visits.day -> calendar.day`. Only the one row naming nothing is said
//! to link to nothing, on frames, DuckDB, and SQLite, which stores both as
//! text, each written its own way. Each visit counts for, and is sent
//! beside, the day it names.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float32Type, TimestampNanosecondType};
use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_testkit::case;
use sdm_testkit::host;
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{context_labels, frames, repository};

/// A day, in nanoseconds.
const DAY: i64 = 86_400_000_000_000;
/// 2024-01-01 and 2024-02-01, in days since 1970.
const JAN1: i32 = 19_723;
const FEB1: i32 = 19_754;
const QUERY: &str = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH budget.(store_key, opened)";

/// Sales to budgets by both columns.
fn link() -> Value {
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    json!([
        at("sales", "store_key"),
        at("sales", "opened"),
        at("budget", "store_key"),
        at("budget", "opened")
    ])
}

/// Budget (1, 2024-01-01), asked by a timestamp of its time part.
fn asked() -> ArrayRef {
    Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("store_key", DataType::Int64, true)),
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
        ),
        (
            Arc::new(Field::new(
                "opened",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            )),
            Arc::new(TimestampNanosecondArray::from(vec![i64::from(JAN1) * DAY])) as ArrayRef,
        ),
    ]))
}

/// Three budgets keyed by `(store_key, opened)`, `opened` a date, and five
/// sales naming them by both columns, `opened` a timestamp: sales 1 and 4
/// budget (1, 2024-01-01), sale 2 (1, 2024-02-01), sale 3 (2, 2024-01-01),
/// and sale 5 (2, 2024-02-01), which no budget is.
fn case() -> case::Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE budget (store_key BIGINT, opened DATE, note VARCHAR)".into(),
        "INSERT INTO budget VALUES (1, DATE '2024-01-01', 'a'), (1, DATE '2024-02-01', 'b'), \
         (2, DATE '2024-01-01', 'c')"
            .into(),
        "CREATE TABLE sales (sale_key BIGINT, store_key BIGINT, opened TIMESTAMP, amount \
         DOUBLE, sold_at TIMESTAMP)"
            .into(),
        "INSERT INTO sales VALUES (1, 1, TIMESTAMP '2024-01-01', 1.0, TIMESTAMP '2024-01-20'), \
         (2, 1, TIMESTAMP '2024-02-01', 2.0, TIMESTAMP '2024-02-10'), (3, 2, TIMESTAMP \
         '2024-01-01', 4.0, TIMESTAMP '2024-02-15'), (4, 1, TIMESTAMP '2024-01-01', 8.0, \
         TIMESTAMP '2023-12-01'), (5, 2, TIMESTAMP '2024-02-01', 16.0, TIMESTAMP \
         '2024-02-20')"
            .into(),
    ]);
    given.input.pql = QUERY.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "budget": {"value": ["store_key", "opened"]},
            "sales": {"value": ["sale_key"]}
        },
        "time_columns": {"budget": {"value": null}, "sales": {"value": "sold_at"}},
        "relationships": [link()]
    });
    let materialize = core.materialize.as_mut().unwrap();
    materialize.indices = vec![];
    materialize.tuples = Some(asked());
    core.predict = None;
    given.until = case::Until::Materialize;
    given
}

/// The same tables as frames: the budgets' `opened` a date, the sales' a
/// timestamp in nanoseconds.
fn graph() -> sdm_host::Attachment {
    let ints = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
    let budget = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("store_key", DataType::Int64, true),
            Field::new("opened", DataType::Date32, true),
            Field::new("note", DataType::Utf8, true),
        ])),
        vec![
            ints(vec![1, 1, 2]),
            Arc::new(Date32Array::from(vec![JAN1, FEB1, JAN1])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    )
    .unwrap();
    let day = |days: i32| i64::from(days) * DAY;
    let time = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let sales = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("sale_key", DataType::Int64, true),
            Field::new("store_key", DataType::Int64, true),
            Field::new("opened", time.clone(), true),
            Field::new("amount", DataType::Float64, true),
            Field::new("sold_at", time, true),
        ])),
        vec![
            ints(vec![1, 2, 3, 4, 5]),
            ints(vec![1, 1, 2, 1, 2]),
            Arc::new(TimestampNanosecondArray::from(vec![
                day(JAN1),
                day(FEB1),
                day(JAN1),
                day(JAN1),
                day(FEB1),
            ])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 4.0, 8.0, 16.0])),
            Arc::new(TimestampNanosecondArray::from(vec![
                day(JAN1 + 19),
                day(FEB1 + 9),
                day(FEB1 + 14),
                day(JAN1 - 31),
                day(FEB1 + 19),
            ])),
        ],
    )
    .unwrap();
    frames::Frames::new(vec![("budget", budget), ("sales", sales)]).graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            if table["name"] == "budget" {
                table["primary_key"] = json!(["store_key", "opened"]);
                table["time_column"] = Value::Null;
            } else {
                table["primary_key"] = json!(["sale_key"]);
                table["time_column"] = json!("sold_at");
            }
        }
        schema["links"] = json!([]);
        let inference = schema.get_mut("inference").unwrap();
        inference["links"] = json!([]);
        inference["composite_links"] = json!([link()]);
    })
}

/// The fields of each `UNLINKED_ROWS` warning among `warnings`.
fn unlinked(warnings: &[Value]) -> Vec<Value> {
    warnings
        .iter()
        .filter(|w| w["code"] == "UNLINKED_ROWS")
        .map(|w| w["fields"].clone())
        .collect()
}

/// The fields of the warning that `unmatched` rows of `source` name no
/// row of `target`, none empty.
fn unmatched(source: &str, target: &str, unmatched: u64) -> Value {
    json!({
        "source": {"t": "utf8", "v": source},
        "target": {"t": "utf8", "v": target},
        "missing": {"t": "u64", "v": "0"},
        "unmatched": {"t": "u64", "v": unmatched.to_string()},
    })
}

/// Each sale naming a budget by a timestamp of the date the budget holds
/// links to it; only sale 5, naming no budget, is said, on every source.
///
/// Assumptions:
/// - Each sale's `opened` is a budget's date at midnight; sale 5 names
///   (2, 2024-02-01), which no budget is.
/// - SQLite stores the date as `2024-01-01` and the timestamp as
///   `2024-01-01 00:00:00`; the run reads both as the same time.
/// - Hand count: 1 of the 5 sales names no budget.
#[test]
fn a_link_of_two_columns_to_a_date_says_only_the_sale_naming_no_budget() {
    let bases = sdm_testkit::bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let index = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "group",
            asked().data_type().clone(),
            true,
        )])),
        vec![asked()],
    )
    .unwrap();
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": {"t": "ts", "v": (19_783 * DAY).to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    let said = [unmatched(
        "sales.(store_key, opened)",
        "budget.(store_key, opened)",
        1,
    )];
    let (_, on_frames) = frames::payload_warned(graph(), &call, &index);
    assert_eq!(unlinked(&on_frames), said, "frames");
    for (source, observed) in [
        ("duckdb", host::run(&case(), &bases)),
        ("sqlite", host::run_sqlite(&case(), &bases, &repository())),
    ] {
        let observed = observed.unwrap();
        assert!(
            observed.materialized.is_some(),
            "{source}: not materialized: {:?}",
            observed.answer
        );
        assert_eq!(unlinked(&observed.warnings), said, "{source}");
    }
}

/// Each visit per day of the calendar's days, the calendar keyed by a date.
const VISITS: &str = "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH calendar.day";

/// Two calendar days keyed by `day`, a date, and four visits naming them
/// by `day`, a timestamp: visits 1 and 2 the day 2024-01-01, visit 3
/// 2024-02-01, and visit 4 2024-03-05, which no calendar day is; asked for
/// 2024-01-01 by `day`, as the source types the key.
fn calendar_case(day: Value) -> case::Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE calendar (day DATE, label VARCHAR)".into(),
        "INSERT INTO calendar VALUES (DATE '2024-01-01', 'new year'), (DATE '2024-02-01', \
         'february')"
            .into(),
        "CREATE TABLE visits (visit_id BIGINT, day TIMESTAMP, visited_at TIMESTAMP)".into(),
        "INSERT INTO visits VALUES (1, TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-02'), (2, \
         TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-20'), (3, TIMESTAMP '2024-02-01', TIMESTAMP \
         '2024-02-03'), (4, TIMESTAMP '2024-03-05', TIMESTAMP '2024-03-06')"
            .into(),
    ]);
    given.input.pql = VISITS.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "calendar": {"value": ["day"]},
            "visits": {"value": ["visit_id"]}
        },
        "time_columns": {"calendar": {"value": null}, "visits": {"value": "visited_at"}},
        "relationships": [[
            {"table": "visits", "column": "day"},
            {"table": "calendar", "column": "day"}
        ]]
    });
    let materialize = core.materialize.as_mut().unwrap();
    materialize.indices = vec![day];
    materialize.anchor_time = json!({"t": "ts", "v": (19_783 * DAY).to_string(), "unit": "ns",
        "zone": null});
    core.predict = None;
    given.until = case::Until::Materialize;
    given
}

/// The calendar and the visits as frames: `day` a date on the calendar and
/// a timestamp in nanoseconds on the visits.
fn calendar_graph() -> sdm_host::Attachment {
    let day = |days: i32| i64::from(days) * DAY;
    let time = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let calendar = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("day", DataType::Date32, true),
            Field::new("label", DataType::Utf8, true),
        ])),
        vec![
            Arc::new(Date32Array::from(vec![JAN1, FEB1])),
            Arc::new(StringArray::from(vec!["new year", "february"])),
        ],
    )
    .unwrap();
    let visits = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("visit_id", DataType::Int64, true),
            Field::new("day", time.clone(), true),
            Field::new("visited_at", time, true),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(TimestampNanosecondArray::from(vec![
                day(JAN1),
                day(JAN1),
                day(FEB1),
                day(FEB1 + 33),
            ])),
            Arc::new(TimestampNanosecondArray::from(vec![
                day(JAN1 + 1),
                day(JAN1 + 19),
                day(FEB1 + 2),
                day(FEB1 + 34),
            ])),
        ],
    )
    .unwrap();
    frames::Frames::new(vec![("calendar", calendar), ("visits", visits)]).graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            if table["name"] == "calendar" {
                table["primary_key"] = json!(["day"]);
                table["time_column"] = Value::Null;
            } else {
                table["primary_key"] = json!(["visit_id"]);
                table["time_column"] = json!("visited_at");
            }
        }
        schema["links"] = json!([[
            {"table": "visits", "column": "day"},
            {"table": "calendar", "column": "day"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// Calendar day 2024-01-01 as `source` takes it: a date, or on SQLite,
/// which holds the date key as its text, that text.
fn asked_day(source: &str) -> Value {
    match source {
        "sqlite" => json!({"t": "utf8", "v": "2024-01-01"}),
        _ => json!({"t": "date32", "v": JAN1.to_string()}),
    }
}

/// What `source` materializes for calendar day 2024-01-01 at 2024-03-01:
/// the payload and the warnings given.
fn calendar_materialized(source: &str) -> (Value, Vec<Value>) {
    if source == "frames" {
        let index = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("day", DataType::Date32, true)])),
            vec![Arc::new(Date32Array::from(vec![JAN1])) as ArrayRef],
        )
        .unwrap();
        let call = json!({"candidate_prediction": null, "query": VISITS, "candidates": null,
            "anchor_time": {"t": "ts", "v": (19_783 * DAY).to_string(), "unit": "ns",
                "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null});
        return frames::payload_warned(calendar_graph(), &call, &index);
    }
    let bases = sdm_testkit::bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let case = calendar_case(asked_day(source));
    let observed = match source {
        "duckdb" => host::run(&case, &bases),
        _ => host::run_sqlite(&case, &bases, &repository()),
    }
    .unwrap();
    match observed.materialized {
        Some(materialized) => (materialized["payload"].clone(), observed.warnings),
        None => panic!("{source}: not materialized: {:?}", observed.answer),
    }
}

/// The labels `source` gives each calendar day at 2024-01-10.
fn calendar_labels(source: &str) -> RecordBatch {
    let call = json!({"query": VISITS, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": (i64::from(JAN1 + 9) * DAY).to_string(), "unit": "ns",
            "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    if source == "frames" {
        return frames::labels(calendar_graph(), &call);
    }
    let bases = sdm_testkit::bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let held = repository();
    let sqlite = (source == "sqlite").then_some(held.as_path());
    host::labels_on(&calendar_case(asked_day(source)), &bases, sqlite, &call)
        .unwrap()
        .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}"))
}

/// Day `days` since 1970, one of the calendar's two, as text.
fn day_text(days: i32) -> String {
    match days {
        JAN1 => "2024-01-01".to_owned(),
        FEB1 => "2024-02-01".to_owned(),
        other => panic!("{other} is no calendar day"),
    }
}

/// Calendar day `days` as `source` sends it to the model: the date key
/// folded, its time as nanoseconds since 1970, or on SQLite its text.
fn sent_day(source: &str, days: i32) -> String {
    match source {
        "sqlite" => day_text(days),
        _ => format!("t{}", i64::from(days) * DAY),
    }
}

/// The cell of `column` of each row of `table`, a payload's table, sent
/// beside the example numbered `id`; none where the table or column is
/// not sent.
fn cells_of(table: &Value, id: &Value, column: &Value) -> Vec<Value> {
    let columns = table["columns"].as_array().cloned().unwrap_or_default();
    let (Some(number), Some(at)) = (
        columns.iter().position(|c| c == "instance_id"),
        columns.iter().position(|c| c == column),
    ) else {
        return Vec::new();
    };
    table["rows"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| &row[number] == id)
        .map(|row| row[at].clone())
        .collect()
}

/// Each example of `payload`, as `(part, entity, anchor's day)`, with
/// the visits sent beside it, each by whether it names the calendar day
/// sent beside it by the columns the payload links them by; sorted.
fn visits_beside(payload: &Value) -> Vec<((String, String, String), Vec<bool>)> {
    let link = payload["schema"]["relationships"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|link| link["source_table"] == "visits")
        .map(|link| {
            (
                link["source_columns"][0].clone(),
                link["target_columns"][0].clone(),
            )
        });
    let mut examples = Vec::new();
    for half in ["context", "predict"] {
        let sent = &payload[half];
        let (calendar, visits) = (
            &sent["related_tables"]["calendar"],
            &sent["related_tables"]["visits"],
        );
        let instances = &sent["instance_table"];
        let column = |name: &str| {
            instances["columns"]
                .as_array()
                .unwrap()
                .iter()
                .position(|c| c == name)
                .unwrap()
        };
        let (number, entity, anchor) = (
            column("instance_id"),
            column("__kumo_entity_ref_0"),
            column("__kumo_anchor_time"),
        );
        for instance in instances["rows"].as_array().unwrap() {
            let id = &instance[number];
            let linked = match &link {
                Some((from, to)) => {
                    let days = cells_of(calendar, id, to);
                    cells_of(visits, id, from)
                        .iter()
                        .map(|day| days.contains(day))
                        .collect()
                }
                None => vec![false; cells_of(visits, id, &json!("instance_id")).len()],
            };
            let example = (
                half.to_owned(),
                groups::text(&instance[entity]),
                instance[anchor].as_str().unwrap()[..10].to_owned(),
            );
            examples.push((example, linked));
        }
    }
    examples.sort();
    examples
}

/// Each visit naming a calendar day by a timestamp of its date links to
/// it; only visit 4, naming no day, is said, on every source.
///
/// Assumptions:
/// - Visits 1 to 3 name a calendar day at midnight; visit 4 names
///   2024-03-05, which no calendar day is.
/// - SQLite stores the date as `2024-01-01` and the timestamp as
///   `2024-01-01 00:00:00`; the run reads both as the same time.
/// - Hand count: 1 of the 4 visits names no calendar day.
#[test]
fn a_link_of_one_column_to_a_date_says_only_the_visit_naming_no_day() {
    let said = [unmatched("visits.day", "calendar.day", 1)];
    for source in ["frames", "duckdb", "sqlite"] {
        let (_, warnings) = calendar_materialized(source);
        assert_eq!(unlinked(&warnings), said, "{source}");
    }
}

/// Each visit naming a calendar day by a timestamp of its date counts for
/// that day in the context examples, on every source.
///
/// Assumptions:
/// - The prediction is at 2024-03-01; each day is an example at
///   2024-01-31, its label its visits in the 30 days after.
/// - Hand count: day 2024-02-01 has visit 3 (2024-02-03), 1.0; day
///   2024-01-01's visits 1 and 2 (2024-01-02, 2024-01-20) are before, 0.0.
/// - SQLite sends the day as its text; frames and DuckDB as the folded key.
#[test]
fn a_visit_naming_a_day_by_a_timestamp_counts_for_that_day() {
    for source in ["frames", "duckdb", "sqlite"] {
        let (payload, _) = calendar_materialized(source);

        assert_eq!(
            context_labels(&payload),
            [
                (sent_day(source, JAN1), "2024-01-31".to_owned(), 0.0),
                (sent_day(source, FEB1), "2024-01-31".to_owned(), 1.0)
            ],
            "{source}"
        );
    }
}

/// Each visit sent beside a calendar day names that day by the columns
/// the model links them by, on every source.
///
/// Assumptions:
/// - Each example is sent with the visits of its day up to its anchor.
/// - Hand count: day 2024-01-01 has visits 1 and 2 by 2024-01-31 and by
///   2024-03-01; day 2024-02-01 has none by 2024-01-31.
#[test]
fn each_visit_sent_beside_a_day_names_that_day() {
    for source in ["frames", "duckdb", "sqlite"] {
        let (payload, _) = calendar_materialized(source);
        let example = |half: &str, days: i32, anchor: &str| {
            (half.to_owned(), sent_day(source, days), anchor.to_owned())
        };
        let mut want = vec![
            (example("context", JAN1, "2024-01-31"), vec![true, true]),
            (example("context", FEB1, "2024-01-31"), vec![]),
            (example("predict", JAN1, "2024-03-01"), vec![true, true]),
        ];
        want.sort();

        assert_eq!(visits_beside(&payload), want, "{source}");
    }
}

/// The labels route counts each day's visits named by a timestamp of its
/// date, and gives each day back as the source holds it: a timestamp on
/// frames, a date on DuckDB, the text on SQLite.
///
/// Assumptions:
/// - The labels are at 2024-01-10, after the first visit, as the route
///   asks.
/// - Hand count, the 30 days after: day 2024-01-01 has visit 2
///   (2024-01-20), visit 1 (2024-01-02) being before, 1.0; day 2024-02-01
///   has visit 3 (2024-02-03), 1.0.
#[test]
fn the_labels_of_each_day_count_its_visits_named_by_a_timestamp() {
    for (source, held) in [
        ("frames", DataType::Timestamp(TimeUnit::Nanosecond, None)),
        ("duckdb", DataType::Date32),
        ("sqlite", DataType::Utf8),
    ] {
        let rows = calendar_labels(source);
        let entity = rows.column_by_name("ENTITY").unwrap();
        let day = |at: usize| match entity.data_type() {
            DataType::Utf8 => entity.as_string::<i32>().value(at).to_owned(),
            DataType::Date32 => day_text(entity.as_primitive::<Date32Type>().value(at)),
            _ => {
                let ns = entity.as_primitive::<TimestampNanosecondType>().value(at);
                day_text(i32::try_from(ns / DAY).unwrap())
            }
        };
        let target = rows
            .column_by_name("TARGET")
            .unwrap()
            .as_primitive::<Float32Type>();
        let labels: BTreeMap<String, f32> = (0..rows.num_rows())
            .map(|at| (day(at), target.value(at)))
            .collect();

        assert_eq!(entity.data_type(), &held, "{source}");
        assert_eq!(
            labels,
            BTreeMap::from([
                ("2024-01-01".to_owned(), 1.0),
                ("2024-02-01".to_owned(), 1.0)
            ]),
            "{source}"
        );
    }
}
