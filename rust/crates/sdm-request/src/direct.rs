// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-neutral direct shape guards and shared model preflight facts.

use sdm_contract::direct::{BoundDirectCall, ColumnFlags, DirectCallFacts, DirectShape, FrameKind};
use sdm_contract::ops::{DescribedTable, Dtype, Stype};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use std::collections::BTreeSet;

const TASKS: [&str; 7] = [
    "classification",
    "binary_classification",
    "multiclass_classification",
    "regression",
    "forecasting",
    "temporal_link_prediction",
    "ranking",
];

pub fn invalid(sentence: Sentence) -> CoreError {
    CoreError::new(sentence, "a direct request does not satisfy its contract")
}
pub fn texts(values: impl IntoIterator<Item = String>) -> Detail {
    Detail::List(values.into_iter().map(Scalar::Utf8).collect())
}

fn frame(kind: &FrameKind, parameter: &str) -> Result<(), CoreError> {
    let (native_type, hint) = match kind {
        FrameKind::Frame => return Ok(()),
        FrameKind::Dict => ("dict", "; wrap a single row with pd.DataFrame([row])"),
        FrameKind::Series => ("Series", "; wrap a single row with pd.DataFrame([row])"),
        FrameKind::Other { native_type } => {
            (native_type.as_str(), "; build one with pd.DataFrame(...)")
        }
    };
    Err(invalid(Sentence::DirectFrame)
        .with_field("parameter", Detail::text(parameter))
        .with_field("native_type", Detail::text(native_type))
        .with_field("hint", Detail::text(hint)))
}

/// Runs before any column data or schema is converted.
pub fn arguments(input: &DirectShape) -> Result<(), CoreError> {
    frame(&input.context_kind, "context")?;
    frame(&input.predict_kind, "predict")?;
    for (name, kind) in &input.related {
        frame(kind, &format!("related_tables[{name:?}]"))?;
    }
    if !input.related.is_empty() {
        let mut names: Vec<_> = input.related.iter().map(|(name, _)| name.clone()).collect();
        names.sort();
        return Err(invalid(Sentence::DirectRelated).with_field("tables", texts(names)));
    }
    if !input
        .task
        .as_deref()
        .is_some_and(|task| TASKS.contains(&task))
    {
        return Err(invalid(Sentence::DirectTask));
    }
    Ok(())
}

pub fn shape(input: &DirectShape) -> Result<(), CoreError> {
    arguments(input)?;
    if input.target_containers {
        return Err(
            invalid(Sentence::DirectMultilabel).with_field("target", Detail::text(&input.target))
        );
    }
    if input.context.rows == 0 {
        return Err(invalid(Sentence::DirectEmpty));
    }
    if !input.context.columns.contains(&input.target) {
        let mut columns = input.context.columns.clone();
        columns.sort();
        return Err(invalid(Sentence::DirectTargetMissing)
            .with_field("target", Detail::text(&input.target))
            .with_field("columns", texts(columns)));
    }
    if input.predict.columns.contains(&input.target) {
        return Err(
            invalid(Sentence::DirectTargetScored).with_field("target", Detail::text(&input.target))
        );
    }
    Ok(())
}

/// The schema inference boundary's ordinary string labels, checked in the core.
pub fn column_names(columns: &[String], table: &str) -> Result<(), CoreError> {
    let mut names = BTreeSet::new();
    let mut duplicate = BTreeSet::new();
    for name in columns {
        if !names.insert(name) {
            duplicate.insert(name.clone());
        }
    }
    if !duplicate.is_empty() {
        return Err(invalid(Sentence::DirectDuplicateColumns)
            .with_field("table", Detail::text(table))
            .with_field("columns", texts(duplicate)));
    }
    Ok(())
}

/// Resolve model/output/capability/task/capacity before inspecting scoring values.
pub fn bind(input: DirectCallFacts) -> Result<BoundDirectCall, CoreError> {
    crate::predict::bind_direct(input)
}

/// Validate the producer's typed decision against its original consumed facts.
pub fn bound(value: &BoundDirectCall) -> Result<(), CoreError> {
    if bind(value.facts.clone())? != *value {
        return Err(CoreError::protocol(
            Sentence::InvalidMessage,
            "bound direct call differs from its consumed facts",
        ));
    }
    Ok(())
}

/// Ordered pre-schema constructor checks over already-observed data.
pub fn population(shape: &DirectShape, known_targets: usize) -> Result<(), CoreError> {
    if known_targets == 0 {
        return Err(invalid(Sentence::DirectKnownTarget));
    }
    let extra: Vec<_> = shape
        .predict
        .columns
        .iter()
        .filter(|name| !shape.context.columns.contains(name))
        .cloned()
        .collect();
    if !extra.is_empty() {
        return Err(invalid(Sentence::DirectExtra).with_field("columns", texts(extra)));
    }
    Ok(())
}

/// Scoring compatibility and required features, after schema inference.
pub fn scored(
    shape: &DirectShape,
    table: &DescribedTable,
    flags: &[ColumnFlags],
    arriving: &[Dtype],
    scoring: &[arrow_array::RecordBatch],
    supports: fn(Stype, Dtype) -> bool,
) -> Result<(), CoreError> {
    for (at, (name, dtype)) in shape.predict.columns.iter().zip(arriving).enumerate() {
        scored_arrow_column(table, flags, name, *dtype, supports, scoring, at)?;
    }
    scored_complete(shape, table)
}

pub(crate) fn all_missing(scoring: &[arrow_array::RecordBatch], at: usize) -> bool {
    // An empty batch still declares a type. Only actual nulls may inherit one.
    scoring.iter().any(|batch| batch.num_rows() > 0)
        && scoring
            .iter()
            .all(|batch| batch.column(at).null_count() == batch.num_rows())
}

pub(crate) fn scored_arrow_column(
    table: &DescribedTable,
    flags: &[ColumnFlags],
    name: &str,
    dtype: Dtype,
    supports: fn(Stype, Dtype) -> bool,
    scoring: &[arrow_array::RecordBatch],
    at: usize,
) -> Result<(), CoreError> {
    if all_missing(scoring, at) {
        return Ok(());
    }
    scored_column(table, flags, name, Some(dtype), supports)?;
    if matches!(dtype, Dtype::Float | Dtype::Float32 | Dtype::Float64)
        && let Some(column) = table.columns.iter().find(|c| c.name == name)
        && (column.stype == Stype::Id || table.primary_key.iter().any(|key| key == name))
        && (column.received.to_arrow().is_integer()
            || matches!(
                column.dtype,
                Dtype::Int | Dtype::Byte | Dtype::Int16 | Dtype::Int32 | Dtype::Int64
            ))
    {
        for batch in scoring {
            sdm_engine::keys::check_integer_ids(
                batch.column(at),
                &arrow_schema::DataType::Int64,
                name,
            )?;
        }
    }
    Ok(())
}

pub fn scored_column(
    table: &DescribedTable,
    flags: &[ColumnFlags],
    name: &str,
    arriving: Option<Dtype>,
    supports: fn(Stype, Dtype) -> bool,
) -> Result<(), CoreError> {
    if let Some(dtype) = arriving
        && let Some(column) = table.columns.iter().find(|column| column.name == name)
    {
        let flags = flags.iter().find(|flags| flags.name == name);
        if flags.is_some_and(|flags| flags.untyped && !flags.stype_declared) {
            return Ok(());
        }
        let temporal = |d| matches!(d, Dtype::Time | Dtype::Date);
        let incompatible = !flags.is_some_and(|f| f.untyped)
            && ((column.dtype == Dtype::Bool) != (dtype == Dtype::Bool)
                || temporal(column.dtype) != temporal(dtype));
        if incompatible || !supports(column.stype, dtype) {
            let hint = match column.dtype {
                Dtype::Bool => {
                    "Convert the source values to booleans explicitly, preserving missing values."
                }
                Dtype::Time | Dtype::Date => {
                    "Specify the time and time zone before converting the values to timestamps."
                }
                _ if column.stype == Stype::Numerical && dtype == Dtype::String => {
                    "Convert the values to numbers before scoring."
                }
                _ => "Convert the scoring values to the training type before scoring.",
            };
            return Err(invalid(Sentence::DirectScored)
                .with_field("hint", Detail::text(hint))
                .with_field("arriving", Detail::text(dtype.wire_name()))
                .with_field("column", Detail::text(name))
                .with_field("dtype", Detail::text(column.dtype.wire_name()))
                .with_field("stype", Detail::text(stype_name(column.stype)))
                .with_field("table", Detail::text(&table.name)));
        }
    }
    Ok(())
}

pub fn scored_complete(shape: &DirectShape, table: &DescribedTable) -> Result<(), CoreError> {
    let missing: Vec<_> = shape
        .context
        .columns
        .iter()
        .filter(|name| {
            *name != &shape.target
                && !table.primary_key.contains(name)
                && !shape.predict.columns.contains(name)
        })
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(invalid(Sentence::DirectMissing).with_field("columns", texts(missing)));
    }
    Ok(())
}

pub fn stype_name(value: Stype) -> &'static str {
    match value {
        Stype::Numerical => "numerical",
        Stype::Categorical => "categorical",
        Stype::Multicategorical => "multicategorical",
        Stype::Id => "ID",
        Stype::Text => "text",
        Stype::Timestamp => "timestamp",
        Stype::Sequence => "sequence",
        Stype::Image => "image",
        Stype::Unsupported => "unsupported",
    }
}

/// Decide each guard only after the host reaches its native producer.
pub fn admission(
    input: sdm_contract::direct::schema::AdmissionObservation,
) -> Result<(), CoreError> {
    use sdm_contract::direct::schema::AdmissionObservation as A;
    let refusal = match input {
        A::SchemaColumns { missing } => missing.then_some(Sentence::DirectNativeSchemaColumns),
        A::TableEntryName { valid } => (!valid).then_some(Sentence::DirectNativeTableEntryName),
        A::NameKind { valid } => (!valid).then_some(Sentence::DirectNativeNameEmpty),
        A::NameCharacters { present } => {
            if present.len() != 4 {
                return Err(CoreError::protocol(
                    Sentence::InvalidMessage,
                    "four native invalid-name membership observations are required",
                ));
            }
            present
                .iter()
                .any(|value| *value)
                .then_some(Sentence::DirectNativeNameCharacters)
        }
        A::Frame {
            valid,
            row_hint,
            parameter,
            native_type,
        } => {
            if valid {
                return Ok(());
            }
            return Err(invalid(Sentence::DirectFrame)
                .with_field("parameter", Detail::text(parameter))
                .with_field("native_type", Detail::text(native_type))
                .with_field(
                    "hint",
                    Detail::text(if row_hint {
                        "; wrap a single row with pd.DataFrame([row])"
                    } else {
                        "; build one with pd.DataFrame(...)"
                    }),
                ));
        }
        A::Related { present } => present.then_some(Sentence::DirectNativeRelated),
        A::Task { accepted } => (!accepted).then_some(Sentence::DirectTask),
        A::TargetCells { containers } => containers.then_some(Sentence::DirectNativeMultilabel),
        A::ContextRows { empty } => empty.then_some(Sentence::DirectEmpty),
        A::ContextTarget { present } => (!present).then_some(Sentence::DirectNativeTargetMissing),
        A::PredictTarget { present } => present.then_some(Sentence::DirectNativeTargetScored),
        A::KnownTarget { present } => (!present).then_some(Sentence::DirectKnownTarget),
        A::ExtraColumns { present } => present.then_some(Sentence::DirectNativeExtra),
        A::DuplicateColumns { present } => {
            present.then_some(Sentence::DirectNativeDuplicateColumns)
        }
        A::ColumnTypes { non_strings } => non_strings.then_some(Sentence::DirectNativeColumnNames),
        A::MissingFeatures { present } => present.then_some(Sentence::DirectNativeMissing),
    };
    match refusal {
        Some(sentence) => Err(invalid(sentence)),
        None => Ok(()),
    }
}
