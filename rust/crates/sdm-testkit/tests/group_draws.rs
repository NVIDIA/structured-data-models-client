// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A context of fewer groups than the data holds, five of 30 segments
//! (`FOR EACH users.segment`) or of 30 combinations of a city and a segment
//! (`FOR EACH users.(city, segment)`), draws the same groups on frames, on
//! the minimal non-SQL provider, whose groups the run builds, on DuckDB,
//! which builds them itself, and on a source that builds them itself and
//! answers nothing but scans, as a source of the caller's own may.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_testkit::case::{self, Case, Written};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{at, frames, repository, scans_only, text};

/// Each segment's users' spending in the 30 days after an anchor.
const SEGMENTS: &str = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.segment";

/// Each city and segment's users' spending in the 30 days after an anchor.
const PAIRS: &str = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.(city, segment)";

/// The prediction's anchor, 2024-05-01, in nanoseconds.
const ANCHOR_NS: i64 = 1_714_521_600_000_000_000;

/// The context the call asks for: five examples.
const CONTEXT: u64 = 5;

/// `base.binary`, its tables replaced by users 1 to 60 and orders 0 to
/// 599, asked `query` for Lyon's segment `s01` with a context of
/// [`CONTEXT`]: user `k + 1` of segment `s{k % 30}`, of Paris where `k` is
/// even, else Lyon, joined `300 - k` days before 2024-01-01; order `i` of
/// user `i % 60 + 1`, of amount `i % 13`, placed `7 * i` hours after
/// 2024-01-01.
fn asked(query: &str) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE users AS SELECT (k + 1)::BIGINT AS user_id, 's' || lpad(CAST(k % 30 AS \
         VARCHAR), 2, '0') AS segment, CASE WHEN k % 2 = 0 THEN 'Paris' ELSE 'Lyon' END AS city, \
         TIMESTAMP '2024-01-01' - INTERVAL (300 - k) DAY AS joined FROM range(0, 60) t(k)"
            .into(),
        "CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 60 + 1)::BIGINT AS user_id, \
         CAST(i % 13 AS DOUBLE) AS amount, TIMESTAMP '2024-01-01' + INTERVAL (7 * i) HOUR AS \
         placed FROM range(0, 600) t(i)"
            .into(),
    ]);
    given.input.pql = query.into();
    given.input.materialize.num_context_samples = Some(Written(CONTEXT.to_string()));
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"users": {"value": ["user_id"]}, "orders": {"value": ["order_id"]}},
        "time_columns": {"users": {"value": "joined"}, "orders": {"value": "placed"}},
        "relationships": [[
            {"table": "orders", "column": "user_id"},
            {"table": "users", "column": "user_id"}
        ]]
    });
    let materialize = core.materialize.as_mut().unwrap();
    materialize.anchor_time = json!({"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns",
        "zone": null});
    if query == SEGMENTS {
        materialize.indices = vec![json!({"t": "utf8", "v": "s01"})];
    } else {
        // A tuple's prediction is not run: this host records no tuple among
        // a result's columns.
        materialize.indices = Vec::new();
        materialize.tuples = Some(lyon_s01());
        core.predict = None;
        given.until = case::Until::Materialize;
    }
    given
}

/// The combination `(Lyon, s01)` as a tuple of its two columns.
fn lyon_s01() -> ArrayRef {
    Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("city", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["Lyon"])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("segment", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec!["s01"])) as ArrayRef,
        ),
    ]))
}

/// The rows of [`asked`] held as frames, keyed, timed and linked as the
/// case's source is.
fn frames_graph() -> sdm_host::Attachment {
    let given = asked(SEGMENTS);
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let connection = sdm_testkit::duck::open().unwrap();
    let base = bases.get(&given.input.base).expect("the case's base");
    for statement in base.iter().chain(given.input.setup.iter().flatten()) {
        connection.execute_batch(statement).unwrap();
    }
    let held = Memory::from_duckdb(&connection).unwrap();
    let rows = |name: &str| {
        held.tables
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.rows.clone())
            .unwrap()
    };
    frames::Frames::new(vec![("users", rows("users")), ("orders", rows("orders"))]).graph(
        |schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "users" => ("user_id", "joined"),
                    _ => ("order_id", "placed"),
                };
                table["primary_key"] = json!([key]);
                table["time_column"] = json!(time);
            }
            schema["links"] = json!([[
                {"table": "orders", "column": "user_id"},
                {"table": "users", "column": "user_id"}
            ]]);
            if let Some(inference) = schema.get_mut("inference") {
                inference["links"] = json!([]);
            }
        },
    )
}

/// The payload of `query` over the same rows held as frames.
fn on_frames(query: &str) -> Value {
    let graph = frames_graph();
    let (column, index): (&str, ArrayRef) = if query == SEGMENTS {
        ("segment", Arc::new(StringArray::from(vec!["s01"])))
    } else {
        ("group", lyon_s01())
    };
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            column,
            index.data_type().clone(),
            true,
        )])),
        vec![index],
    )
    .unwrap();
    let call = json!({"candidate_prediction": null, "query": query, "candidates": null,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    frames::payload_given(
        graph,
        &call,
        &indices,
        Some(&json!({"num_context_samples": CONTEXT})),
    )
    .0
}

/// The groups the context of `payload` draws, each once, sorted: each
/// example's entity as [`text`] writes it.
fn drawn(payload: &Value) -> Vec<String> {
    let examples = &payload["context"]["instance_table"];
    let entity = at(examples, "__kumo_entity_ref_0");
    let mut groups: Vec<String> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| text(&row[entity]))
        .collect();
    groups.sort();
    groups.dedup();
    groups
}

/// The groups `query` draws on each source, by source, frames first.
fn drawn_everywhere(query: &str) -> Vec<(&'static str, Vec<String>)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = asked(query);
    let mut found = vec![("frames", drawn(&on_frames(query)))];
    for (source, observed) in [
        ("memory", host::run_memory(&given, &bases, &layer::root())),
        ("duckdb", host::run(&given, &bases)),
        ("scans", host::run_declaring(&given, &bases, &scans_only())),
    ] {
        let observed = observed.unwrap();
        let materialized = observed
            .materialized
            .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
        found.push((source, drawn(&materialized["payload"])));
    }
    found
}

/// Five of the 30 segments are drawn for the context, the same five on
/// every source: a source building the table of segments itself draws as
/// frames draw.
///
/// Assumptions:
/// - Users are dated by `joined`, all before the context's anchors.
/// - The groups drawn are not counted by hand: a seeded hash of each
///   group's rank picks them; frames' draw is the reference.
#[test]
fn a_context_of_five_of_thirty_segments_is_drawn_alike_on_every_source() {
    let found = drawn_everywhere(SEGMENTS);
    let frames = found[0].1.clone();
    assert_eq!(frames.len(), CONTEXT as usize, "{frames:?}");
    for (source, groups) in &found {
        assert_eq!(groups, &frames, "{source}");
    }
}

/// Five of the 30 combinations of a city and a segment are drawn for the
/// context, the same five on every source.
///
/// Assumptions:
/// - Each segment is held by users of one city only (segment `s{k % 30}`
///   and city by `k`'s parity), so there are 30 combinations.
/// - The groups drawn are not counted by hand: a seeded hash of each
///   group's rank picks them; frames' draw is the reference.
#[test]
fn a_context_of_five_of_thirty_combinations_is_drawn_alike_on_every_source() {
    let found = drawn_everywhere(PAIRS);
    let frames = found[0].1.clone();
    assert_eq!(frames.len(), CONTEXT as usize, "{frames:?}");
    for (source, groups) in &found {
        assert_eq!(groups, &frames, "{source}");
    }
}

/// The groups of `rows`, a labels operation's answer, each once, sorted:
/// one column's values, or each tuple as `city segment`.
fn labelled(rows: &RecordBatch) -> Vec<String> {
    let column = rows.column(0);
    let mut groups: Vec<String> = match column.data_type() {
        DataType::Struct(_) => {
            let tuples = column.as_struct();
            let (cities, segments) = (
                tuples.column(0).as_string::<i32>(),
                tuples.column(1).as_string::<i32>(),
            );
            (0..rows.num_rows())
                .map(|row| format!("{} {}", cities.value(row), segments.value(row)))
                .collect()
        }
        _ => {
            let values = column.as_string::<i32>();
            (0..rows.num_rows())
                .map(|row| values.value(row).to_owned())
                .collect()
        }
    };
    groups.sort();
    groups.dedup();
    groups
}

/// The groups `labels` of `query` gives for [`CONTEXT`] of them on each
/// source, by source, frames first.
fn labelled_everywhere(query: &str) -> Vec<(&'static str, Vec<String>)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = asked(query);
    let call = json!({"query": query, "size": CONTEXT, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let mut found = vec![("frames", labelled(&frames::labels(frames_graph(), &call)))];
    for (source, answer) in [
        (
            "memory",
            host::labels_on_memory(
                &given,
                &host::memory_of(&given, &bases).unwrap(),
                &layer::root(),
                &call,
            ),
        ),
        ("duckdb", host::labels_on(&given, &bases, None, &call)),
        (
            "sqlite",
            host::labels_on(&given, &bases, Some(&repository()), &call),
        ),
        (
            "scans",
            host::labels_declaring(&given, &bases, &scans_only(), &call),
        ),
    ] {
        let rows = answer
            .unwrap()
            .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}"));
        found.push((source, labelled(&rows)));
    }
    found
}

/// The labels of five of the 30 segments are those of the same five
/// segments on every source: a source building the table of segments
/// itself, or the run building it, draws as frames draw.
///
/// Assumptions:
/// - Users are dated by `joined`, all before the anchor; every segment has
///   a label, so each of the five drawn is labelled.
/// - The groups drawn are not counted by hand: frames' seeded permutation
///   of the segments picks them; frames' draw is the reference.
#[test]
fn labels_of_five_of_thirty_segments_are_drawn_alike_on_every_source() {
    let found = labelled_everywhere(SEGMENTS);
    let frames = found[0].1.clone();
    assert_eq!(frames.len(), CONTEXT as usize, "{frames:?}");
    for (source, groups) in &found {
        assert_eq!(groups, &frames, "{source}");
    }
}

/// The labels of five of the 30 combinations of a city and a segment are
/// those of the same five on every source.
///
/// Assumptions:
/// - Each segment is held by users of one city only, so there are 30
///   combinations, each labelled.
/// - The groups drawn are not counted by hand: frames' seeded permutation
///   of the combinations picks them; frames' draw is the reference.
#[test]
fn labels_of_five_of_thirty_combinations_are_drawn_alike_on_every_source() {
    let found = labelled_everywhere(PAIRS);
    let frames = found[0].1.clone();
    assert_eq!(frames.len(), CONTEXT as usize, "{frames:?}");
    for (source, groups) in &found {
        assert_eq!(groups, &frames, "{source}");
    }
}
