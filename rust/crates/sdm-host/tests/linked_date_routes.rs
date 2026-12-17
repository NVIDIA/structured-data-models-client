// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A window dated through a link, over facts that have no date and link to
//! their entity by a key of two columns: on the source route, a host that
//! answers describe and scan alone, and on the frames route, each example
//! gets the same label, counted by hand.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use arrow_select::filter::filter_record_batch;
use sdm_contract::data::{AttachmentId, DataRequest, DescribePart, ExpectedSchema, Filter};
use sdm_contract::facts::PlatformFacts;
use sdm_contract::ops::{
    HeldColumn, HeldSchema, HeldTable, Operation, OperationResult, SourceDescription, SourceFacts,
};
use sdm_contract::run::{FetchOutcome, FetchReply, StartRun};
use sdm_contract::{CONTRACT_VERSION, ControlMessage, CoreError, HostFacts, Scalar, Step, Unit};
use sdm_core::{ArrowData, Attachment};
use sdm_host::{Attachments, HostRun, Outgoing, default_root, encode, read};
use serde_json::{Value, json};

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

/// Nanoseconds since the epoch of a day's midnight, UTC.
fn ns(day: &str) -> i64 {
    let date: jiff::civil::Date = day.parse().unwrap();
    date.to_zoned(jiff::tz::TimeZone::UTC)
        .unwrap()
        .timestamp()
        .as_nanosecond() as i64
}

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

/// The keys, times, links and `p1.p1_id`'s meaning the source route gives
/// the schema; the frames route gives the links and that meaning.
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
        // `FOR EACH p1.p1_id` predicts for each value of one column of the
        // key, which names groups: its meaning declared an identifier.
        json!({"edit": "stype", "table": "p1", "column": "p1_id", "stype": {"value": "ID"}}),
        json!({"edit": "time_column", "table": "dates", "column": {"value": "date"}}),
        json!({"edit": "time_column", "table": "facts", "column": {"value": null}}),
        json!({"edit": "relationships", "links": [date, pairs]}),
    ]
}

/// The source: describe and scan only, every other request left to the
/// core's in-memory fallback.
fn answer(request: &DataRequest) -> RecordBatch {
    let all = tables();
    let rows = |name: &str| all.iter().find(|(n, _)| *n == name).unwrap().1.clone();
    match request {
        DataRequest::Describe { tables, part } => {
            let ExpectedSchema::Schema { fields, .. } = request.expected() else {
                panic!("no fixed schema")
            };
            let schema = Arc::new(Schema::new(
                fields.iter().map(|f| f.to_arrow()).collect::<Vec<_>>(),
            ));
            let names: Vec<String> = if tables.is_empty() {
                all.iter().map(|(n, _)| (*n).to_owned()).collect()
            } else {
                tables
                    .iter()
                    .map(|t| t.single().unwrap().to_owned())
                    .collect()
            };
            match part {
                DescribePart::Tables => RecordBatch::try_new(
                    schema,
                    vec![Arc::new(StringArray::from(names)) as ArrayRef],
                )
                .unwrap(),
                DescribePart::Columns => {
                    let fields = rows(&names[0]).schema().fields().clone();
                    let n = fields.len();
                    let spelled = |data_type: &DataType| match data_type {
                        DataType::Int64 => "Int(64, true)",
                        DataType::Boolean => "Bool",
                        DataType::Timestamp(TimeUnit::Nanosecond, None) => {
                            "Timestamp(NANOSECOND, null)"
                        }
                        other => panic!("no spelling for {other}"),
                    };
                    RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(StringArray::from_iter_values(
                                fields.iter().map(|f| f.name().clone()),
                            )) as ArrayRef,
                            Arc::new(StringArray::from_iter_values(
                                fields.iter().map(|f| spelled(f.data_type())),
                            )),
                            Arc::new(BooleanArray::from(vec![false; n])),
                            Arc::new(BooleanArray::from(vec![false; n])),
                        ],
                    )
                    .unwrap()
                }
                // No keys, foreign keys or namespace: the edits name them.
                _ => RecordBatch::new_empty(schema),
            }
        }
        DataRequest::Scan {
            table,
            columns,
            filters,
            limit,
        } => {
            let rows = rows(table.single().unwrap());
            let mut keep = vec![true; rows.num_rows()];
            for filter in filters {
                let Filter::NotNull { column } = filter else {
                    panic!("the source takes no {filter:?}")
                };
                let values = rows.column_by_name(column).unwrap();
                for (at, kept) in keep.iter_mut().enumerate() {
                    *kept &= !values.is_null(at);
                }
            }
            let mut left = limit.unwrap_or(u64::MAX);
            for kept in keep.iter_mut().filter(|kept| **kept) {
                *kept = left > 0;
                left = left.saturating_sub(1);
            }
            let at: Vec<usize> = columns
                .iter()
                .map(|c| rows.schema().index_of(c).unwrap())
                .collect();
            filter_record_batch(&rows.project(&at).unwrap(), &BooleanArray::from(keep)).unwrap()
        }
        other => panic!("the source answers no {}", other.name()),
    }
}

fn host_facts() -> HostFacts {
    HostFacts {
        now: Scalar::Timestamp {
            unit: Unit::Us,
            zone: Some("UTC".into()),
            value: 1_797_503_062_581_658,
        },
        local_zone: None,
        zone_roots: vec![],
        platform: PlatformFacts {
            os: "darwin".into(),
            strftime_pads_year: true,
        },
        date_literal_range: None,
        memory: None,
    }
}

/// A host provider that declares no optional request.
fn provider() -> Value {
    json!({"provider": "host", "capabilities": {"optional": [], "max_keys_per_request": null,
        "sampling": "seeded_stable", "max_seed": 9223372036854775807_i64,
        "text_times": "client_rules", "null_order": "last", "index_advice": null,
        "fallback": {"max_rows": 10000000, "max_bytes": 2147483648_i64}}})
}

fn bytes(value: &Value) -> Attachment {
    Attachment::Bytes(serde_json::to_vec(value).unwrap())
}

fn error_of(out: Outgoing) -> CoreError {
    match read(&out).unwrap() {
        ControlMessage::Error { error } => error,
        other => panic!("not an error: {other:?}"),
    }
}

/// Runs `operation` to its result, answering every fetch from the source.
fn run(
    operation: Value,
    attachments: Attachments,
) -> Result<(HostRun, OperationResult), CoreError> {
    let operation: Operation = serde_json::from_value(operation).unwrap();
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host_facts(),
        operation,
    })))
    .unwrap();
    let handle = HostRun::start(&default_root(), &message, attachments).map_err(error_of)?;
    loop {
        match read(&handle.next().map_err(error_of)?).unwrap() {
            ControlMessage::Step(Step::Done { result }) => return Ok((handle, result)),
            ControlMessage::Step(Step::Fetch { requests }) => {
                for step in requests {
                    let batch = answer(&step.request);
                    let reply = encode(&ControlMessage::FetchReply(FetchReply {
                        id: step.id,
                        outcome: FetchOutcome::Data {
                            data: AttachmentId(1),
                            continuation: None,
                        },
                    }))
                    .unwrap();
                    let data = ArrowData::new(batch.schema(), vec![batch]);
                    handle
                        .reply(
                            &reply,
                            BTreeMap::from([(AttachmentId(1), Attachment::Arrow(data))]),
                        )
                        .map_err(error_of)?;
                }
            }
            other => panic!("a step this host does not take: {other:?}"),
        }
    }
}

/// The bytes attachment `id` of a finished run, as JSON.
fn taken(handle: &HostRun, id: AttachmentId) -> Value {
    match handle.take_attachment(id).unwrap() {
        Some(Attachment::Bytes(bytes)) => serde_json::from_slice(&bytes).unwrap(),
        _ => panic!("no bytes attachment {id:?}"),
    }
}

/// `schema` with each of `edits` made, as a host holds it; `frames` edits
/// it as frames hold it.
fn edited(mut schema: Value, edits: Vec<Value>, frames: bool) -> Value {
    for edit in edits {
        let context = json!({"kind": "frames", "key_counts": {}});
        let (operation, attachments) = if frames {
            (
                json!({"op": "edit_schema", "schema": 1, "edit": 2, "context": 3}),
                BTreeMap::from([
                    (AttachmentId(1), bytes(&schema)),
                    (AttachmentId(2), bytes(&edit)),
                    (AttachmentId(3), bytes(&context)),
                ]),
            )
        } else {
            (
                json!({"op": "edit_schema", "schema": 1, "edit": 2}),
                BTreeMap::from([
                    (AttachmentId(1), bytes(&schema)),
                    (AttachmentId(2), bytes(&edit)),
                ]),
            )
        };
        let (handle, result) = run(operation, attachments).unwrap();
        let OperationResult::EditSchema(done) = result else {
            panic!("not edited: {edit}")
        };
        schema = taken(&handle, done.schema);
    }
    schema
}

/// A description as a host holds it, with every column's facts.
fn held_of(description: &SourceDescription) -> HeldSchema {
    HeldSchema {
        inference: description.inference.clone(),
        tables: description
            .tables
            .iter()
            .map(|table| HeldTable {
                calculated_columns: table.calculated_columns.clone(),
                name: table.name.clone(),
                source: table.source.clone(),
                columns: table
                    .columns
                    .iter()
                    .map(|column| HeldColumn {
                        name: column.name.clone(),
                        dtype: Some(column.dtype.wire_name().to_owned()),
                        stype: column.stype,
                        timestamp_format: column.timestamp_format.clone(),
                        stype_before_key: column.stype_before_key,
                        source: Some(SourceFacts {
                            relation: table.source.clone(),
                            dtype: column.dtype,
                            received: column.received.clone(),
                            nullable: column.nullable,
                            unique: column.unique,
                            declared_type: column.declared_type.clone(),
                            catalog: column.catalog.clone(),
                            exact_number: column.exact_number,
                        }),
                    })
                    .collect(),
                primary_key: table.primary_key.clone(),
                time_column: table.time_column.clone(),
                later_time_columns: table.later_time_columns.clone(),
                unique_columns: table.unique_columns.clone(),
                end_time_column: table.end_time_column.clone(),
                duplicate_keys: table.duplicate_keys.clone(),
            })
            .collect(),
        links: description.links.clone(),
    }
}

/// A time as the contract writes one, in nanoseconds.
fn ts(day: &str) -> Value {
    json!({"t": "ts", "v": ns(day).to_string(), "unit": "ns", "zone": null})
}

/// The entities asked, `p1_id` 1 and 2, and the context anchor.
fn asked() -> (Attachment, Value) {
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
        Attachment::Arrow(ArrowData::new(indices.schema(), vec![indices])),
        json!({"num_context_samples": null, "context_anchor_time": ts("2024-03-01")}),
    )
}

/// The payload the source route gives: described, edited, materialized.
fn on_the_source() -> Result<Value, CoreError> {
    let spec = json!({
        "tables": tables().iter().map(|(n, _)| json!({"name": n, "source": {"source": [n]}})).collect::<Vec<_>>(),
        "primary_keys": {},
        "time_columns": {},
    });
    let (handle, result) = run(
        json!({"op": "describe_source", "provider": provider(), "source": 1, "check_keys": true}),
        BTreeMap::from([(AttachmentId(1), bytes(&spec))]),
    )?;
    let OperationResult::DescribeSource(described) = result else {
        panic!("not described")
    };
    let description: SourceDescription =
        serde_json::from_value(taken(&handle, described.description)).unwrap();
    let held = edited(
        serde_json::to_value(held_of(&description)).unwrap(),
        edits(),
        false,
    );
    let (indices, values) = asked();
    let (handle, result) = run(
        json!({"op": "materialize", "provider": provider(), "schema": 1, "query": 2,
            "indices": 3, "anchor_time": ts("2024-04-01"), "seed": null, "unseeded": false,
            "anchor_entity": false, "values": 4, "options": []}),
        BTreeMap::from([
            (AttachmentId(1), bytes(&held)),
            (AttachmentId(2), bytes(&json!(QUERY))),
            (AttachmentId(3), indices),
            (AttachmentId(4), bytes(&values)),
        ]),
    )?;
    let OperationResult::Materialize(materialized) = result else {
        panic!("not materialized")
    };
    Ok(taken(&handle, materialized.state.payload))
}

/// The payload the frames route gives: described, edited, prepared,
/// materialized.
fn on_frames() -> Value {
    let frames = tables();
    let names: Vec<&str> = frames.iter().map(|(n, _)| *n).collect();
    let arrow =
        |rows: &RecordBatch| Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows.clone()]));
    let mut attached: Attachments = BTreeMap::from([(AttachmentId(1), bytes(&json!(names)))]);
    for (at, (_, rows)) in frames.iter().enumerate() {
        attached.insert(AttachmentId(2 + at as u32), arrow(rows));
    }
    let (handle, result) = run(
        json!({"op": "describe_frame_tables", "names": 1, "tables": [2, 3, 4]}),
        attached,
    )
    .unwrap();
    let OperationResult::DirectValue(value) = result else {
        panic!("the frames were not described")
    };
    // Frames are keyed and timed in the schema itself, as their key edit
    // reads observations no test gives.
    let mut schema = taken(&handle, value.value);
    for table in schema["tables"].as_array_mut().unwrap() {
        let (key, time) = match table["name"].as_str().unwrap() {
            "dates" => (json!(["date_id"]), json!("date")),
            "facts" => (json!(["fid"]), Value::Null),
            _ => (json!(["p1_id", "part"]), Value::Null),
        };
        table["primary_key"] = key;
        table["time_column"] = time;
    }
    let links = edits()
        .into_iter()
        .filter(|e| e["edit"] == "relationships" || e["edit"] == "stype")
        .collect();
    let schema = edited(schema, links, true);
    let mut attached: Attachments = BTreeMap::from([
        (AttachmentId(1), bytes(&schema)),
        (AttachmentId(2), bytes(&json!(names))),
    ]);
    for (at, (_, rows)) in frames.iter().enumerate() {
        attached.insert(AttachmentId(3 + at as u32), arrow(rows));
    }
    let (handle, result) = run(
        json!({"op": "prepare_frame_graph", "schema": 1, "names": 2, "tables": [3, 4, 5]}),
        attached,
    )
    .unwrap();
    let OperationResult::PreparedFrameGraph(prepared) = result else {
        panic!("the frame graph was not prepared")
    };
    let graph = handle.take_attachment(prepared.graph).unwrap().unwrap();
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": ts("2024-04-01"), "seed": null, "unseeded": false,
        "anchor_entity": false, "options": [], "most_parts": null});
    let (indices, values) = asked();
    let (handle, result) = run(
        json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3, "values": 4}),
        BTreeMap::from([
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), indices),
            (AttachmentId(4), bytes(&values)),
        ]),
    )
    .unwrap();
    let OperationResult::Materialize(materialized) = result else {
        panic!("not materialized")
    };
    taken(&handle, materialized.state.payload)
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
/// - `p1.p1_id` is declared an identifier: frames read it as a number, and
///   `FOR EACH p1.p1_id` asks for a column whose values name groups.
/// - The context is anchored at 2024-03-01 and 2024-01-31; by hand, after
///   03-01 `p1` 1 has fact 4 (03-10) and `p1` 2 fact 5 (03-20), so 1 each;
///   after 01-31 `p1` 2 has facts 2 and 3 (02-10, 02-20), so 2, and `p1` 1
///   none. Every label is also counted from `DAYS` and `ENTITIES` here.
#[test]
fn a_date_through_a_link_labels_alike_on_a_source_and_on_frames() {
    let source = on_the_source().unwrap_or_else(|error| panic!("source route: {error:?}"));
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
    assert_eq!(on_the_source, labels(&on_frames()));
}
