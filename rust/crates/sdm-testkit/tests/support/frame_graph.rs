// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs over in-memory frames through the host, as the tests read them.

use std::collections::BTreeMap;

use arrow_array::RecordBatch;
use sdm_contract::data::AttachmentId;
use sdm_contract::ops::{Operation, OperationResult};
use sdm_contract::run::StartRun;
use sdm_contract::{CONTRACT_VERSION, ControlMessage, CoreError, Step};
use sdm_host::{ArrowData, Attachment, Attachments, HostRun, default_root, encode, read};
use sdm_testkit::host;
use serde_json::{Value, json};

/// Tables handed to the host as frames.
pub struct Frames {
    tables: Vec<(&'static str, RecordBatch)>,
}

impl Frames {
    pub fn new(tables: Vec<(&'static str, RecordBatch)>) -> Frames {
        Frames { tables }
    }

    /// The frame graph of the tables, the schema the host describes them
    /// with given its keys, times and links by `shape`.
    pub fn graph(&self, shape: impl FnOnce(&mut Value)) -> Attachment {
        let names: Vec<&str> = self.tables.iter().map(|(name, _)| *name).collect();
        let mut attached: Attachments = BTreeMap::from([(AttachmentId(1), bytes(&json!(names)))]);
        for (at, (_, rows)) in self.tables.iter().enumerate() {
            attached.insert(AttachmentId(2 + at as u32), arrow(rows));
        }
        let tables: Vec<u32> = (0..self.tables.len() as u32).collect();
        let (handle, result) = run(
            json!({"op": "describe_frame_tables", "names": 1,
                "tables": tables.iter().map(|at| at + 2).collect::<Vec<_>>()}),
            attached,
        );
        let OperationResult::DirectValue(value) = result else {
            panic!("the frames were not described")
        };
        let mut schema = taken(&handle, value.value);
        shape(&mut schema);
        let mut attached: Attachments = BTreeMap::from([
            (AttachmentId(1), bytes(&schema)),
            (AttachmentId(2), bytes(&json!(names))),
        ]);
        for (at, (_, rows)) in self.tables.iter().enumerate() {
            attached.insert(AttachmentId(3 + at as u32), arrow(rows));
        }
        let (handle, result) = run(
            json!({"op": "prepare_frame_graph", "schema": 1, "names": 2,
                "tables": tables.iter().map(|at| at + 3).collect::<Vec<_>>()}),
            attached,
        );
        let OperationResult::PreparedFrameGraph(prepared) = result else {
            panic!("the frame graph was not prepared")
        };
        handle.take_attachment(prepared.graph).unwrap().unwrap()
    }
}

/// The payload of a materialize of `call` for the entities `indices` over
/// `graph`, each number as its text ([`host::numbers_as_text`]), as a
/// source's run records it.
pub fn payload(graph: Attachment, call: &Value, indices: &RecordBatch) -> Value {
    payload_warned(graph, call, indices).0
}

/// [`payload`], and the warnings the run gave, each as `{"code", "fields"}`.
pub fn payload_warned(
    graph: Attachment,
    call: &Value,
    indices: &RecordBatch,
) -> (Value, Vec<Value>) {
    payload_given(graph, call, indices, None)
}

/// [`payload_warned`], the call's option values `values` given where
/// they are, as [`refusal_given`] gives them.
pub fn payload_given(
    graph: Attachment,
    call: &Value,
    indices: &RecordBatch,
    values: Option<&Value>,
) -> (Value, Vec<Value>) {
    let (mut payloads, warnings) = steps_given(graph, call, indices, values);
    (payloads.remove(0), warnings)
}

/// [`payload_warned`] of each step of a forecast, in step order: one
/// payload where the query asks no forecast.
pub fn steps_warned(
    graph: Attachment,
    call: &Value,
    indices: &RecordBatch,
) -> (Vec<Value>, Vec<Value>) {
    steps_given(graph, call, indices, None)
}

/// [`steps_warned`], the call's option values `values` given where they
/// are.
fn steps_given(
    graph: Attachment,
    call: &Value,
    indices: &RecordBatch,
    values: Option<&Value>,
) -> (Vec<Value>, Vec<Value>) {
    let mut operation = json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3});
    let mut attachments = BTreeMap::from([
        (AttachmentId(1), graph),
        (AttachmentId(2), bytes(call)),
        (AttachmentId(3), arrow(indices)),
    ]);
    if let Some(values) = values {
        operation["values"] = json!(4);
        attachments.insert(AttachmentId(4), bytes(values));
    }
    let (handle, result) = run(operation, attachments);
    let OperationResult::Materialize(materialized) = result else {
        panic!("not materialized")
    };
    let mut warnings = Vec::new();
    if let Ok(Some(out)) = handle.take_warnings()
        && let Ok(ControlMessage::Warnings { warnings: given }) = read(&out)
    {
        warnings.extend(
            given
                .into_iter()
                .map(|w| json!({"code": w.code, "fields": w.fields})),
        );
    }
    let state = materialized.state;
    let later = state
        .forecast
        .into_iter()
        .flatten()
        .map(|step| step.payload);
    let payloads = std::iter::once(state.payload)
        .chain(later)
        .map(|payload| host::numbers_as_text(taken(&handle, payload)))
        .collect();
    (payloads, warnings)
}

/// The error a materialize of `call` for the entities `indices` over
/// `graph` ends with.
pub fn refusal(graph: Attachment, call: &Value, indices: &RecordBatch) -> CoreError {
    refusal_given(graph, call, indices, None)
}

/// [`refusal`], the model options `values` given where they are.
pub fn refusal_given(
    graph: Attachment,
    call: &Value,
    indices: &RecordBatch,
    values: Option<&Value>,
) -> CoreError {
    let mut operation = json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3});
    let mut attachments = BTreeMap::from([
        (AttachmentId(1), graph),
        (AttachmentId(2), bytes(call)),
        (AttachmentId(3), arrow(indices)),
    ]);
    if let Some(values) = values {
        operation["values"] = json!(4);
        attachments.insert(AttachmentId(4), bytes(values));
    }
    let operation: Operation = serde_json::from_value(operation).unwrap();
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation,
    })))
    .unwrap();
    let failed = match HostRun::start(&default_root(), &message, attachments) {
        Err(refused) => refused,
        Ok(handle) => handle.next().expect_err("the run was not refused"),
    };
    let ControlMessage::Error { error } = read(&failed).unwrap() else {
        panic!("a refused run sent no error")
    };
    error
}

/// The rows the labels operation gives for `call` over `graph`.
pub fn labels(graph: Attachment, call: &Value) -> RecordBatch {
    let (handle, result) = run(
        json!({"op": "labels_frames", "graph": 1, "input": 2}),
        BTreeMap::from([(AttachmentId(1), graph), (AttachmentId(2), bytes(call))]),
    );
    let OperationResult::Labels(rows) = result else {
        panic!("no labels")
    };
    let Ok(Some(Attachment::Arrow(data))) = handle.take_attachment(rows.data) else {
        panic!("the labels are not attached")
    };
    arrow_select::concat::concat_batches(&data.schema, &data.batches).unwrap()
}

/// Runs `operation` over frames to its result.
fn run(operation: Value, attachments: Attachments) -> (HostRun, OperationResult) {
    let operation: Operation = serde_json::from_value(operation).unwrap();
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation,
    })))
    .unwrap();
    let handle = HostRun::start(&default_root(), &message, attachments).unwrap();
    let next = handle.next().unwrap();
    let step = read(&next).unwrap();
    let ControlMessage::Step(Step::Done { result }) = step else {
        panic!("a frames run did not end: {step:?}")
    };
    (handle, result)
}

fn bytes(value: &Value) -> Attachment {
    Attachment::Bytes(serde_json::to_vec(value).unwrap())
}

fn arrow(rows: &RecordBatch) -> Attachment {
    Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows.clone()]))
}

fn taken(handle: &HostRun, id: AttachmentId) -> Value {
    match handle.take_attachment(id).unwrap() {
        Some(Attachment::Bytes(bytes)) => serde_json::from_slice(&bytes).unwrap(),
        _ => panic!("no bytes attachment {id:?}"),
    }
}
