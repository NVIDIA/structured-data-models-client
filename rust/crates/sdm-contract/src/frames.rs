// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-less relational inputs. Graph state stays with its native owner;
//! task plans and sampled contexts never round-trip through the host.
use crate::Scalar;

/// Bounded Arrow history preparation, without schema inference or sampling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrepareTimeSeries {
    pub input: AttachmentId,
    pub table: AttachmentId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeSeriesOptions {
    pub history: String,
    pub timestamps: Option<String>,
    pub entity_key: Option<String>,
    pub step_ns: Option<i64>,
    pub anchor_ns: Option<i64>,
    pub forecasts: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeSeriesPrepared {
    pub entity: AttachmentId,
    pub target: AttachmentId,
    pub key: String,
    pub step_ns: i64,
    pub anchor_ns: Option<i64>,
    pub forecasts: u32,
}

use crate::data::AttachmentId;
use crate::ops::{GivenCandidate, Seed};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Infer and assemble Arrow-native tables without language-specific observations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeFrameTables {
    pub names: AttachmentId,
    pub tables: Vec<AttachmentId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrepareFrameGraph {
    pub schema: AttachmentId,
    /// Ordered table names, as JSON. Exactly one name per Arrow attachment.
    pub names: AttachmentId,
    pub tables: Vec<AttachmentId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MaterializeFrames {
    pub graph: AttachmentId,
    /// FrameCall encoded as JSON bytes.
    pub input: AttachmentId,
    /// Omitted when the PQL names the entities to score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indices: Option<AttachmentId>,
    /// Optional typed keys eligible to supply labelled context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_indices: Option<AttachmentId>,
    /// Existing model-option JSON, decoded by the common bounded reader.
    pub values: Option<AttachmentId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_prediction: Option<crate::ops::CandidatePrediction>,
    pub query: crate::question::Question,
    pub candidates: Option<Vec<GivenCandidate>>,
    pub anchor_time: Option<Scalar>,
    pub seed: Option<Seed>,
    #[serde(default)]
    pub unseeded: bool,
    #[serde(default)]
    pub anchor_entity: bool,
    #[serde(default)]
    pub options: Vec<String>,
    pub most_parts: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreparedFrameGraph {
    pub graph: AttachmentId,
    pub sanitization: Vec<TableSanitizationReport>,
}

/// Inferred frame columns plus observed time populations and caller overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssembleFrameSchema {
    pub schema: crate::ops::HeldSchema,
    pub times: Vec<crate::direct::schema::SchemaObservation>,
    pub key_counts: std::collections::BTreeMap<String, FrameKeyCount>,
    #[serde(default)]
    pub primary_keys: std::collections::BTreeMap<String, crate::ops::Given<Option<Vec<String>>>>,
    #[serde(default)]
    pub time_columns:
        std::collections::BTreeMap<String, crate::ops::Given<Option<crate::ops::TimeColumns>>>,
    #[serde(default)]
    pub unique_columns: std::collections::BTreeMap<String, crate::ops::Given<Option<Vec<String>>>>,
    pub relationships: Option<Vec<Vec<crate::ops::ColumnRef>>>,
    /// What the host read of each table's rows that the schema's advice
    /// needs, by table name: a table with none read gets no advice.
    #[serde(default)]
    pub observed: std::collections::BTreeMap<String, FrameObservations>,
}

/// What a host read of one frame's rows for the advice given as its schema
/// is assembled. The core decides which advice applies.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameObservations {
    /// Each column another table also holds, counted as a key of that one
    /// column. Only those columns: a name no other table holds links nothing.
    #[serde(default)]
    pub shared: std::collections::BTreeMap<String, FrameKeyCount>,
    /// The text columns whose every value reads as a date, of a frame that
    /// holds rows.
    #[serde(default)]
    pub dates_as_text: Vec<String>,
    /// Columns with no non-null value in any row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub empty: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameKeyCount {
    pub rows: u64,
    pub distinct: u64,
    pub missing: u64,
    pub missing_columns: Vec<String>,
    pub example: Option<Vec<Scalar>>,
}

/// Exclusive row exclusions observed during in-memory graph preparation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TableSanitizationReport {
    pub table: String,
    pub input_rows: u64,
    pub output_rows: u64,
    pub null_primary_key_rows: u64,
    pub duplicate_primary_key_rows: u64,
    pub null_time_rows: u64,
}
