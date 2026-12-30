// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A window dated through a link, over facts that have no date and link to
//! their entity by a key of two columns: on the source route, a host that
//! answers describe and scan alone, and on the frames route, each example
//! gets the same label, counted by hand.

use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use serde_json::{Value, json};

#[path = "support/routes.rs"]
mod routes;
use routes::{Routes, ns, ts};

/// The days each `dates` row names, by its `date_id` from 1.
const DAYS: [&str; 6] = [
    "2024-01-05",
    "2024-01-25",
    "2024-02-10",
    "2024-02-20",
    "2024-03-10",
    "2024-03-20",
];

/// Each fact's entity, `p1_id`, by its `fid` from 0; fact `i` is dated by
/// `dates` row `i + 1`.
const ENTITIES: [i64; 6] = [1, 1, 2, 2, 1, 2];

const QUERY: &str = "PREDICT COUNT(facts.*, 0, 30, days ON facts.date_id -> dates.date_id -> \
                     dates.date) FOR EACH p1.p1_id";

/// The tables: dates; facts, with no date, each of a `dates` row and of an
/// entity by `(p1_id, part)`; and `p1`, keyed by `(p1_id, part)`.
fn tables() -> Vec<(&'static str, RecordBatch)> {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let id = |name: &str| Field::new(name, DataType::Int64, true);
    let dates = batch(
        vec![
            id("date_id"),
            Field::new(
                "date",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ],
        vec![
            ints((1..=6).collect()),
            Arc::new(TimestampNanosecondArray::from(
                DAYS.iter().map(|d| ns(d)).collect::<Vec<_>>(),
            )),
        ],
    );
    let facts = batch(
        vec![
            id("fid"),
            Field::new("value", DataType::Boolean, true),
            id("date_id"),
            id("p1_id"),
            id("part"),
        ],
        vec![
            ints((0..6).collect()),
            Arc::new(BooleanArray::from(
                (0..6).map(|i| i % 2 == 0).collect::<Vec<_>>(),
            )),
            ints((1..=6).collect()),
            ints(ENTITIES.to_vec()),
            ints(vec![1; 6]),
        ],
    );
    let p1 = batch(
        vec![id("p1_id"), id("part")],
        vec![ints(vec![1, 2]), ints(vec![1, 1])],
    );
    vec![("dates", dates), ("facts", facts), ("p1", p1)]
}

/// The keys, times and links the schema is given on both routes.
fn edits() -> Vec<Value> {
    let key = |table: &str, columns: &[&str]| json!({"edit": "primary_key", "table": table, "key": {"value": columns}});
    let link = |child: &str, column: &str, parent: &str| json!({"value": [{"table": child, "column": column}, {"table": parent, "column": column}]});
    let date = link("facts", "date_id", "dates");
    let pairs = json!({"value": [
        {"table": "facts", "column": "p1_id"},
        {"table": "facts", "column": "part"},
        {"table": "p1", "column": "p1_id"},
        {"table": "p1", "column": "part"}
    ]});
    vec![
        key("dates", &["date_id"]),
        key("facts", &["fid"]),
        // A link a name found to one column of `p1`'s key stops that key
        // being set: the links go first, the link of pairs after the key.
        json!({"edit": "relationships", "links": [date.clone()]}),
        key("p1", &["p1_id", "part"]),
        json!({"edit": "time_column", "table": "dates", "column": {"value": "date"}}),
        json!({"edit": "time_column", "table": "facts", "column": {"value": null}}),
        json!({"edit": "relationships", "links": [date, pairs]}),
    ]
}

/// The entities asked, `p1_id` 1 and 2, and the context anchor.
fn asked() -> (RecordBatch, Value) {
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "indices",
            DataType::Int64,
            true,
        )])),
        vec![Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef],
    )
    .unwrap();
    (
        indices,
        json!({"num_context_samples": null, "context_anchor_time": ts("2024-03-01")}),
    )
}

/// Each context example of `payload`, as `(entity, anchor, label)`, sorted.
fn labels(payload: &Value) -> Vec<(i64, i64, i64)> {
    let examples = &payload["context"]["instance_table"];
    let at = |name: &str| {
        examples["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == name)
            .unwrap()
    };
    let (entity, anchor, target) = (
        at("__kumo_entity_ref_0"),
        at("__kumo_anchor_time"),
        at("TARGET"),
    );
    let number = |cell: &Value| cell.as_f64().unwrap() as i64;
    let mut found: Vec<(i64, i64, i64)> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let day = row[anchor].as_str().unwrap();
            (number(&row[entity]), ns(&day[..10]), number(&row[target]))
        })
        .collect();
    found.sort_unstable();
    found
}

/// The count of `entity`'s facts dated after `anchor` and at most 30 days
/// after it, from [`DAYS`] and [`ENTITIES`].
fn counted(entity: i64, anchor: i64) -> i64 {
    let day = 86_400_000_000_000;
    ENTITIES
        .iter()
        .zip(DAYS)
        .filter(|(of, at)| **of == entity && ns(at) > anchor && ns(at) <= anchor + 30 * day)
        .count() as i64
}

/// The source route labels each example as the frames route does, each
/// label the count of its entity's facts by their linked date.
///
/// Assumptions:
/// - Facts have no date; each is dated by its `dates` row through `ON`, and
///   links to `p1` by `(p1_id, part)`, `p1`'s key.
/// - The context is anchored at 2024-03-01 and 2024-01-31; by hand, after
///   03-01 `p1` 1 has fact 4 (03-10) and `p1` 2 fact 5 (03-20), so 1 each;
///   after 01-31 `p1` 2 has facts 2 and 3 (02-10, 02-20), so 2, and `p1` 1
///   none. Every label is also counted from `DAYS` and `ENTITIES` here.
#[test]
fn a_date_through_a_link_labels_alike_on_a_source_and_on_frames() {
    let routes = Routes {
        tables: tables(),
        edits: edits(),
    };
    let (indices, values) = asked();
    let source = routes
        .on_the_source(QUERY, &indices, &values, "2024-04-01")
        .unwrap_or_else(|error| panic!("source route: {error:?}"));
    let on_the_source = labels(&source);
    assert_eq!(
        on_the_source,
        [
            (1, ns("2024-01-31"), 0),
            (1, ns("2024-03-01"), 1),
            (2, ns("2024-01-31"), 2),
            (2, ns("2024-03-01"), 1),
        ]
    );
    for &(entity, anchor, label) in &on_the_source {
        assert_eq!(label, counted(entity, anchor), "{entity} at {anchor}");
    }
    let frames = routes
        .on_frames(QUERY, &indices, &values, "2024-04-01")
        .unwrap_or_else(|error| panic!("frames route: {error:?}"));
    assert_eq!(on_the_source, labels(&frames));
}
