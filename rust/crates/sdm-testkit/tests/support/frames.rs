// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `materialize` over tables held as frames, through the host as a
//! client calls it: the frames described, keyed and linked as given, their
//! graph prepared, then the query materialized.

use std::collections::BTreeMap;

use arrow_array::RecordBatch;
use sdm_contract::data::AttachmentId;
use sdm_contract::ops::{Operation, OperationResult};
use sdm_contract::run::StartRun;
use sdm_contract::{CONTRACT_VERSION, ControlMessage, CoreError, Step};
use sdm_host::{ArrowData, Attachment, Attachments, HostRun, default_root, encode, read};
use sdm_testkit::host;
use serde_json::{Value, json};

/// A table held as a frame: its name, its rows, its one key column and its
/// time column, if any.
pub struct Frame<'a> {
    pub name: &'a str,
    pub rows: RecordBatch,
    pub key: &'a str,
    pub time: Option<&'a str>,
}

fn arrow(rows: &RecordBatch) -> Attachment {
    Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows.clone()]))
}

fn bytes(value: &Value) -> Attachment {
    Attachment::Bytes(serde_json::to_vec(value).unwrap())
}

/// Runs `operation` to its result or its error, the warnings it gave added
/// to `warnings`.
pub fn run(
    operation: Value,
    attachments: Attachments,
    warnings: &mut Vec<Value>,
) -> (HostRun, Result<OperationResult, CoreError>) {
    let operation: Operation = serde_json::from_value(operation).unwrap();
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation,
    })))
    .unwrap();
    let handle = HostRun::start(&default_root(), &message, attachments).unwrap();
    let next = handle.next();
    if let Ok(Some(out)) = handle.take_warnings()
        && let Ok(ControlMessage::Warnings { warnings: given }) = read(&out)
    {
        warnings.extend(
            given
                .into_iter()
                .map(|w| json!({"code": w.code, "fields": w.fields})),
        );
    }
    let outcome = match next {
        Ok(out) => match read(&out).unwrap() {
            ControlMessage::Step(Step::Done { result }) => Ok(result),
            other => panic!("a frames run asked for more: {other:?}"),
        },
        Err(out) => match read(&out).unwrap() {
            ControlMessage::Error { error } => Err(error),
            other => panic!("a frames run failed with no error: {other:?}"),
        },
    };
    (handle, outcome)
}

/// The graph of `frames`, each keyed and timed as it says, linked by
/// `links` (the contract's pairs).
pub fn graph(frames: &[Frame<'_>], links: Value) -> Attachment {
    prepared(frames, links)
        .unwrap_or_else(|error| panic!("the frame graph was not prepared: {error:?}"))
}

/// [`graph`], or the core's refusal to prepare it.
pub fn prepared(frames: &[Frame<'_>], links: Value) -> Result<Attachment, CoreError> {
    let names: Vec<&str> = frames.iter().map(|f| f.name).collect();
    let tables = |first: u32| -> Vec<(AttachmentId, Attachment)> {
        frames
            .iter()
            .enumerate()
            .map(|(at, frame)| (AttachmentId(first + at as u32), arrow(&frame.rows)))
            .collect()
    };
    let ids = |first: u32| -> Vec<u32> { (0..frames.len() as u32).map(|at| first + at).collect() };
    let mut preparing = Vec::new();
    let mut attached: Attachments = BTreeMap::from([(AttachmentId(1), bytes(&json!(names)))]);
    attached.extend(tables(2));
    let (handle, described) = run(
        json!({"op": "describe_frame_tables", "names": 1, "tables": ids(2)}),
        attached,
        &mut preparing,
    );
    let Ok(OperationResult::DirectValue(value)) = described else {
        panic!("the frames were not described: {described:?}")
    };
    let Some(Attachment::Bytes(described)) = handle.take_attachment(value.value).unwrap() else {
        panic!("no description")
    };
    let mut schema: Value = serde_json::from_slice(&described).unwrap();
    for table in schema["tables"].as_array_mut().unwrap() {
        let frame = frames.iter().find(|f| table["name"] == f.name).unwrap();
        table["primary_key"] = json!([frame.key]);
        table["time_column"] = json!(frame.time);
    }
    schema["links"] = links;
    if let Some(inference) = schema.get_mut("inference") {
        inference["links"] = json!([]);
    }
    let mut attached: Attachments = BTreeMap::from([
        (AttachmentId(1), bytes(&schema)),
        (AttachmentId(2), bytes(&json!(names))),
    ]);
    attached.extend(tables(3));
    let (handle, prepared) = run(
        json!({"op": "prepare_frame_graph", "schema": 1, "names": 2, "tables": ids(3)}),
        attached,
        &mut preparing,
    );
    let OperationResult::PreparedFrameGraph(prepared) = prepared? else {
        panic!("the frame graph was not prepared")
    };
    Ok(handle.take_attachment(prepared.graph).unwrap().unwrap())
}

/// Materializes `query` over `frames`, each keyed and timed as it says,
/// linked by `links` (the contract's pairs), for the entities `indices`
/// holds, anchored at `anchor` (a `ts` scalar, or null): the warnings it
/// gave, each as `{"code", "fields"}`, and its result, or the core's error.
pub fn materialize(
    frames: &[Frame<'_>],
    links: Value,
    query: &str,
    indices: &RecordBatch,
    anchor: Value,
) -> (Vec<Value>, Result<OperationResult, CoreError>) {
    let graph = graph(frames, links);
    let call = json!({"candidate_prediction": null, "query": query, "candidates": null,
        "anchor_time": anchor, "seed": null, "unseeded": false, "anchor_entity": false,
        "options": [], "most_parts": null});
    let mut warnings = Vec::new();
    let (_, outcome) = run(
        json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3}),
        BTreeMap::from([
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), arrow(indices)),
        ]),
        &mut warnings,
    );
    (warnings, outcome)
}
