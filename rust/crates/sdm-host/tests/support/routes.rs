// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One question asked on the two routes a host takes: a source that answers
//! `describe` and `scan` alone, every other request left to the core's
//! in-memory fallback; and frames, described, prepared and materialized.
//! Each route's schema is its tables described, then edited.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Schema, TimeUnit};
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

/// Nanoseconds since the epoch of a day's midnight, UTC.
pub fn ns(day: &str) -> i64 {
    let date: jiff::civil::Date = day.parse().unwrap();
    date.to_zoned(jiff::tz::TimeZone::UTC)
        .unwrap()
        .timestamp()
        .as_nanosecond() as i64
}

/// A time as the contract writes one, in nanoseconds.
pub fn ts(day: &str) -> Value {
    json!({"t": "ts", "v": ns(day).to_string(), "unit": "ns", "zone": null})
}

/// Tables, and the edits each route makes to their schema.
pub struct Routes {
    pub tables: Vec<(&'static str, RecordBatch)>,
    /// The source route's edits, in order. Frames, which hold their keys
    /// and time columns in the schema itself, take those from these edits
    /// and make the others.
    pub edits: Vec<Value>,
}

impl Routes {
    /// The source: describe and scan only.
    fn answer(&self, request: &DataRequest) -> RecordBatch {
        let rows = |name: &str| {
            self.tables
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1
                .clone()
        };
        match request {
            DataRequest::Describe { tables, part } => {
                let ExpectedSchema::Schema { fields, .. } = request.expected() else {
                    panic!("no fixed schema")
                };
                let schema = Arc::new(Schema::new(
                    fields.iter().map(|f| f.to_arrow()).collect::<Vec<_>>(),
                ));
                let names: Vec<String> = if tables.is_empty() {
                    self.tables.iter().map(|(n, _)| (*n).to_owned()).collect()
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
                            DataType::Utf8 => "Utf8",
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

    /// Runs `operation` to its result, answering every fetch from the
    /// source.
    fn run(
        &self,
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
                        let batch = self.answer(&step.request);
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

    /// `schema` with each of `edits` made, as a host holds it; `frames`
    /// edits it as frames hold it.
    fn edited(&self, mut schema: Value, edits: Vec<Value>, frames: bool) -> Value {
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
            let (handle, result) = self.run(operation, attachments).unwrap();
            let OperationResult::EditSchema(done) = result else {
                panic!("not edited: {edit}")
            };
            schema = taken(&handle, done.schema);
        }
        schema
    }

    /// The schema the source route holds: described, then edited.
    pub fn source_schema(&self) -> Value {
        let spec = json!({
            "tables": self.tables.iter().map(|(n, _)| json!({"name": n, "source": {"source": [n]}})).collect::<Vec<_>>(),
            "primary_keys": {},
            "time_columns": {},
        });
        let (handle, result) = self
            .run(
                json!({"op": "describe_source", "provider": provider(), "source": 1, "check_keys": true}),
                BTreeMap::from([(AttachmentId(1), bytes(&spec))]),
            )
            .unwrap();
        let OperationResult::DescribeSource(described) = result else {
            panic!("not described")
        };
        let description: SourceDescription =
            serde_json::from_value(taken(&handle, described.description)).unwrap();
        self.edited(
            serde_json::to_value(held_of(&description)).unwrap(),
            self.edits.clone(),
            false,
        )
    }

    /// The schema frames hold: described, keyed and timed in the schema
    /// itself, as their key edit reads observations no test gives, then
    /// given the other edits.
    pub fn frames_schema(&self) -> Value {
        let names: Vec<&str> = self.tables.iter().map(|(n, _)| *n).collect();
        let mut attached: Attachments = BTreeMap::from([(AttachmentId(1), bytes(&json!(names)))]);
        for (at, (_, rows)) in self.tables.iter().enumerate() {
            attached.insert(AttachmentId(2 + at as u32), arrow(rows));
        }
        let tables: Vec<u32> = (0..self.tables.len() as u32).map(|at| 2 + at).collect();
        let (handle, result) = self
            .run(
                json!({"op": "describe_frame_tables", "names": 1, "tables": tables}),
                attached,
            )
            .unwrap();
        let OperationResult::DirectValue(value) = result else {
            panic!("the frames were not described")
        };
        let mut schema = taken(&handle, value.value);
        let set = |kind: &str, table: &Value, field: &str| {
            self.edits
                .iter()
                .find(|e| e["edit"] == kind && e["table"] == *table)
                .map_or(Value::Null, |e| e[field]["value"].clone())
        };
        for table in schema["tables"].as_array_mut().unwrap() {
            table["primary_key"] = set("primary_key", &table["name"], "key");
            table["time_column"] = set("time_column", &table["name"], "column");
        }
        let others = self
            .edits
            .iter()
            .filter(|e| e["edit"] != "primary_key" && e["edit"] != "time_column")
            .cloned()
            .collect();
        self.edited(schema, others, true)
    }

    /// The payload `query` materializes on the source route for `indices`,
    /// anchored at `anchor`, `values` the call's options.
    pub fn on_the_source(
        &self,
        query: &str,
        indices: &RecordBatch,
        values: &Value,
        anchor: &str,
    ) -> Result<Value, CoreError> {
        let held = self.source_schema();
        let (handle, result) = self.run(
            json!({"op": "materialize", "provider": provider(), "schema": 1, "query": 2,
                "indices": 3, "anchor_time": ts(anchor), "seed": null, "unseeded": false,
                "anchor_entity": false, "values": 4, "options": []}),
            BTreeMap::from([
                (AttachmentId(1), bytes(&held)),
                (AttachmentId(2), bytes(&json!(query))),
                (AttachmentId(3), arrow(indices)),
                (AttachmentId(4), bytes(values)),
            ]),
        )?;
        let OperationResult::Materialize(materialized) = result else {
            panic!("not materialized")
        };
        Ok(taken(&handle, materialized.state.payload))
    }

    /// The same on frames: described, edited, prepared, materialized.
    pub fn on_frames(
        &self,
        query: &str,
        indices: &RecordBatch,
        values: &Value,
        anchor: &str,
    ) -> Result<Value, CoreError> {
        let schema = self.frames_schema();
        let names: Vec<&str> = self.tables.iter().map(|(n, _)| *n).collect();
        let mut attached: Attachments = BTreeMap::from([
            (AttachmentId(1), bytes(&schema)),
            (AttachmentId(2), bytes(&json!(names))),
        ]);
        for (at, (_, rows)) in self.tables.iter().enumerate() {
            attached.insert(AttachmentId(3 + at as u32), arrow(rows));
        }
        let tables: Vec<u32> = (0..self.tables.len() as u32).map(|at| 3 + at).collect();
        let (handle, result) = self.run(
            json!({"op": "prepare_frame_graph", "schema": 1, "names": 2, "tables": tables}),
            attached,
        )?;
        let OperationResult::PreparedFrameGraph(prepared) = result else {
            panic!("the frame graph was not prepared")
        };
        let graph = handle.take_attachment(prepared.graph).unwrap().unwrap();
        let call = json!({"candidate_prediction": null, "query": query, "candidates": null,
            "anchor_time": ts(anchor), "seed": null, "unseeded": false,
            "anchor_entity": false, "options": [], "most_parts": null});
        let (handle, result) = self.run(
            json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3, "values": 4}),
            BTreeMap::from([
                (AttachmentId(1), graph),
                (AttachmentId(2), bytes(&call)),
                (AttachmentId(3), arrow(indices)),
                (AttachmentId(4), bytes(values)),
            ]),
        )?;
        let OperationResult::Materialize(materialized) = result else {
            panic!("not materialized")
        };
        Ok(taken(&handle, materialized.state.payload))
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

fn arrow(rows: &RecordBatch) -> Attachment {
    Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows.clone()]))
}

fn error_of(out: Outgoing) -> CoreError {
    match read(&out).unwrap() {
        ControlMessage::Error { error } => error,
        other => panic!("not an error: {other:?}"),
    }
}

/// The bytes attachment `id` of a finished run, as JSON.
fn taken(handle: &HostRun, id: AttachmentId) -> Value {
    match handle.take_attachment(id).unwrap() {
        Some(Attachment::Bytes(bytes)) => serde_json::from_slice(&bytes).unwrap(),
        _ => panic!("no bytes attachment {id:?}"),
    }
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
                null_time_rows: table.null_time_rows.clone(),
            })
            .collect(),
        links: description.links.clone(),
    }
}
