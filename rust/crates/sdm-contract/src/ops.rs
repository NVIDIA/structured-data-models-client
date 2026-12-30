// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operations: typed requests and their results, not functions looked up by
//! name.
//!
//! Requests cover schema operations, materialization, prediction, sessions and
//! result processing through an explicitly versioned protocol.
//!
//! # Input-sized fields
//!
//! The control cap bounds a message's envelope only. A field
//! whose size grows with what the user hands in (query text, a
//! [`HeldSchema`], a [`SourceDescription`], the tables a source is
//! described by) travels as a bytes attachment holding the UTF-8 JSON of the
//! same serde type, which the message names by [`AttachmentId`]; the field's
//! documentation names the type. No inline field grows with column, table or
//! row count.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::data::{AttachmentId, ProviderChoice, Relation};
use crate::error::{Detail, Sentence};
use crate::scalar::Scalar;
#[cfg(feature = "test-ops")]
use crate::test_ops::{TestOperation, TestResult};
use crate::types::ColumnType;

/// One operation's request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    AnalyzeColumns(crate::columns::AnalyzeColumns),
    LabelsFrames(crate::labels::LabelsFrames),
    LabelsSource(crate::labels::LabelsSource),
    StaticRangeLabels(crate::static_range::StaticRangeLabels),
    AddSqlColumn(crate::sql_column::SqlColumn),
    RebindSource(crate::rebind::RebindSource),
    MaterializeExamples(crate::examples::MaterializeExamples),
    FrameSession(crate::frame_session::FrameSessionOperation),
    DescribeFrameTables(crate::frames::DescribeFrameTables),
    PrepareFrameGraph(crate::frames::PrepareFrameGraph),
    MaterializeFrames(crate::frames::MaterializeFrames),
    ValidateQuery(ValidateQuery),
    TabularArrow(crate::tabular_arrow::ArrowTabular),
    ReadResultItems(crate::result::ReadResultItems),
    ReadRequestSplit(crate::split::ReadRequestSplit),
    MergeResults(crate::result::MergeResults),
    FeatureImportance(crate::direct::DirectInput),
    PrepareTimeSeries(crate::frames::PrepareTimeSeries),
    PlanResultMerge(crate::direct::DirectInput),
    PrepareTabularFit(crate::session::SessionFitInput),
    AcceptTabularSession(crate::session::SessionAcceptInput),
    CheckTabularSessionQuestion(crate::direct::DirectInput),
    CheckTabularSessionReply(crate::direct::DirectInput),
    PrepareTabularScore(crate::session::SessionScoreInput),
    SendTabularSession(crate::session::SessionSendInput),
    CountTabularSessionOverlap(crate::session::SessionOverlapInput),
    CloseTabularSession(crate::direct::DirectInput),
    ExpandTabularKeys(crate::direct::DirectInput),
    FilterTabularRows(crate::direct::DirectInput),
    DecideTabularContext(crate::direct::DirectInput),
    SampleTabularRows(crate::direct::DirectInput),
    ObserveTabularMembership(crate::direct::DirectInput),
    DecideTabularTask(crate::direct::DirectInput),
    OrderSampledTabularRows(crate::direct::DirectInput),
    SelectTabularRows(crate::direct::DirectInput),
    CheckDirectShape(crate::direct::DirectInput),
    CheckDirectCell(crate::direct::DirectInput),
    CheckColumn(crate::direct::DirectInput),
    CheckDirectOption(crate::direct::DirectInput),
    CheckDirectResponseField(crate::direct::DirectInput),
    RestoreDirectResponse(crate::direct::DirectInput),
    ObserveDirectOutputs(crate::direct::DirectInput),
    LayoutNativeDirect(crate::direct::DirectInput),
    ObserveDirectDtype(crate::direct::DirectInput),
    ObserveDirectSchema(crate::direct::DirectInput),
    AssembleFrameSchema(crate::direct::DirectInput),
    CheckDirectPreparation(crate::direct::DirectInput),
    ResolveDirectDtype(crate::direct::DirectInput),
    ResolveObservedTabular(crate::direct::DirectInput),
    InspectObservedKeys(crate::direct::DirectFrames),
    EncodeDirectColumn(crate::direct::DirectColumnInput),
    EncodeTabularTable(crate::direct::DirectColumnInput),
    InferDirectColumn(crate::direct::DirectColumnInput),
    InferDirectTimeStart(crate::direct::DirectColumnInput),
    BindDirect(crate::direct::DirectInput),
    CheckDirectRows(crate::direct::DirectInput),
    InterpretDirectJson(crate::direct::DirectInput),
    SelectDirectMember(crate::direct::DirectInput),
    AttributeDirectRow(crate::direct::DirectInput),
    PrepareDirect(crate::direct::DirectFrames),
    InspectDirectPair(crate::direct::DirectFrames),
    ResolveTabular(crate::direct::DirectFrames),
    EncodeTabular(crate::direct::DirectFrames),
    DecodeDirectResponse(crate::direct::DecodeDirectResponseInput),
    LayoutDirect(crate::direct::LayoutDirect),

    DescribeSource(DescribeSource),
    EditSchema(EditSchema),
    Materialize(Materialize),
    Predict(Predict),
    /// Operations only tests reach, built only with the `test-ops` feature,
    /// which a shipped build leaves off; not part of the contract's schema.
    #[cfg(feature = "test-ops")]
    #[schemars(skip)]
    Test(TestOperation),
}

/// What an attachment a message names holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AttachmentKind {
    FrameGraph,
    /// Bytes, such as the UTF-8 JSON of an input-sized field or a model
    /// body.
    Bytes,
    /// Arrow data.
    Arrow,
}

impl Operation {
    /// The operation's name, as the contract spells it.
    pub fn name(&self) -> &'static str {
        match self {
            Operation::AnalyzeColumns(_) => "analyze_columns",
            Operation::PrepareTimeSeries(_) => "prepare_time_series",
            Operation::LabelsFrames(_) => "labels_frames",
            Operation::LabelsSource(_) => "labels_source",
            Operation::StaticRangeLabels(_) => "static_range_labels",
            Operation::AddSqlColumn(_) => "add_sql_column",
            Operation::RebindSource(_) => "rebind_source",
            Operation::MaterializeExamples(_) => "materialize_examples",
            Operation::TabularArrow(_) => "tabular_arrow",
            Operation::FeatureImportance(_) => "feature_importance",
            Operation::PlanResultMerge(_) => "plan_result_merge",
            Operation::ReadResultItems(_) => "read_result_items",
            Operation::ReadRequestSplit(_) => "read_request_split",
            Operation::MergeResults(_) => "merge_results",
            Operation::ValidateQuery(_) => "validate_query",
            Operation::FrameSession(_) => "frame_session",
            Operation::DescribeFrameTables(_) => "describe_frame_tables",
            Operation::PrepareFrameGraph(_) => "prepare_frame_graph",
            Operation::MaterializeFrames(_) => "materialize_frames",
            Operation::PrepareTabularFit(_) => "prepare_tabular_fit",
            Operation::AcceptTabularSession(_) => "accept_tabular_session",
            Operation::CheckTabularSessionQuestion(_) => "check_tabular_session_question",
            Operation::CheckTabularSessionReply(_) => "check_tabular_session_reply",
            Operation::PrepareTabularScore(_) => "prepare_tabular_score",
            Operation::SendTabularSession(_) => "send_tabular_session",
            Operation::CountTabularSessionOverlap(_) => "count_tabular_session_overlap",
            Operation::CloseTabularSession(_) => "close_tabular_session",
            Operation::ExpandTabularKeys(_) => "expand_tabular_keys",
            Operation::FilterTabularRows(_) => "filter_tabular_rows",
            Operation::DecideTabularContext(_) => "decide_tabular_context",
            Operation::SampleTabularRows(_) => "sample_tabular_rows",
            Operation::ObserveTabularMembership(_) => "observe_tabular_membership",
            Operation::DecideTabularTask(_) => "decide_tabular_task",
            Operation::OrderSampledTabularRows(_) => "order_sampled_tabular_rows",
            Operation::SelectTabularRows(_) => "select_tabular_rows",
            Operation::CheckDirectShape(_) => "check_direct_shape",
            Operation::CheckDirectCell(_) => "check_direct_cell",
            Operation::CheckColumn(_) => "check_column",
            Operation::CheckDirectOption(_) => "check_direct_option",
            Operation::CheckDirectResponseField(_) => "check_direct_response_field",
            Operation::RestoreDirectResponse(_) => "restore_direct_response",
            Operation::ObserveDirectOutputs(_) => "observe_direct_outputs",
            Operation::LayoutNativeDirect(_) => "layout_native_direct",
            Operation::ObserveDirectDtype(_) => "observe_direct_dtype",
            Operation::ObserveDirectSchema(_) => "observe_direct_schema",
            Operation::AssembleFrameSchema(_) => "assemble_frame_schema",
            Operation::CheckDirectPreparation(_) => "check_direct_preparation",
            Operation::ResolveDirectDtype(_) => "resolve_direct_dtype",
            Operation::ResolveObservedTabular(_) => "resolve_observed_tabular",
            Operation::InspectObservedKeys(_) => "inspect_observed_keys",
            Operation::EncodeDirectColumn(_) => "encode_direct_column",
            Operation::EncodeTabularTable(_) => "encode_tabular_table",
            Operation::InferDirectColumn(_) => "infer_direct_column",
            Operation::InferDirectTimeStart(_) => "infer_direct_time_start",
            Operation::BindDirect(_) => "bind_direct",
            Operation::CheckDirectRows(_) => "check_direct_rows",
            Operation::InterpretDirectJson(_) => "interpret_direct_json",
            Operation::SelectDirectMember(_) => "select_direct_member",
            Operation::AttributeDirectRow(_) => "attribute_direct_row",
            Operation::PrepareDirect(_) => "prepare_direct",
            Operation::InspectDirectPair(_) => "inspect_direct_pair",
            Operation::ResolveTabular(_) => "resolve_tabular",
            Operation::EncodeTabular(_) => "encode_tabular",
            Operation::DecodeDirectResponse(_) => "decode_direct_response",
            Operation::LayoutDirect(_) => "layout_direct",

            Operation::DescribeSource(_) => "describe_source",
            Operation::EditSchema(_) => "edit_schema",
            Operation::Materialize(_) => "materialize",
            Operation::Predict(_) => "predict",
            #[cfg(feature = "test-ops")]
            Operation::Test(_) => "test",
        }
    }

    /// The attachments a `start` of this operation names, with the kind
    /// each must be, in the order the operation's fields name them.
    pub fn attachments(&self) -> Vec<(AttachmentId, AttachmentKind)> {
        use AttachmentKind::{Arrow, Bytes};
        match self {
            Operation::AnalyzeColumns(v) => v.payloads.iter().map(|id| (*id, Bytes)).collect(),
            Operation::PrepareTimeSeries(v) => vec![(v.input, Bytes), (v.table, Arrow)],
            Operation::ReadResultItems(v) => vec![(v.input, Bytes), (v.table, Arrow)],
            Operation::ReadRequestSplit(v) => v.payloads.iter().map(|id| (*id, Bytes)).collect(),
            Operation::MergeResults(v) => {
                let mut named = vec![(v.input, Bytes)];
                named.extend(v.tables.iter().map(|id| (*id, Arrow)));
                named
            }
            Operation::TabularArrow(v) => {
                use crate::tabular_arrow::ArrowTabular::*;
                match v {
                    Describe { input, table } | Materialize { input, table } => {
                        vec![(*input, Bytes), (*table, Arrow)]
                    }
                    MaterializePredict {
                        input,
                        table,
                        predict,
                    } => vec![(*input, Bytes), (*table, Arrow), (*predict, Arrow)],
                    Prepare {
                        input,
                        context,
                        predict,
                    }
                    | Predict {
                        input,
                        context,
                        predict,
                    }
                    | Fit {
                        input,
                        context,
                        predict,
                    } => vec![(*input, Bytes), (*context, Arrow), (*predict, Arrow)],
                    Score { input, predict } => vec![(*input, Bytes), (*predict, Arrow)],
                    Close { input } => vec![(*input, Bytes)],
                }
            }
            Operation::FrameSession(v) => {
                use crate::frame_session::FrameSessionOperation as F;
                match v {
                    F::Fit { input, payloads } => std::iter::once((*input, Bytes))
                        .chain(payloads.iter().map(|id| (*id, Bytes)))
                        .collect(),
                    F::Predict {
                        input,
                        payloads,
                        pinned,
                    } => std::iter::once((*input, Bytes))
                        .chain(payloads.iter().map(|id| (*id, Bytes)))
                        .chain(std::iter::once((*pinned, Bytes)))
                        .collect(),
                    F::Close { input } => vec![(*input, Bytes)],
                }
            }
            Operation::DescribeFrameTables(v) => {
                let mut ids = vec![(v.names, Bytes)];
                ids.extend(v.tables.iter().map(|id| (*id, Arrow)));
                ids
            }
            Operation::LabelsFrames(v) => {
                vec![(v.graph, AttachmentKind::FrameGraph), (v.input, Bytes)]
            }
            Operation::LabelsSource(v) => vec![(v.schema, Bytes), (v.input, Bytes)],
            Operation::StaticRangeLabels(v) => {
                let source = match &v.source {
                    crate::examples::ExampleSource::Frames { graph } => {
                        (*graph, AttachmentKind::FrameGraph)
                    }
                    crate::examples::ExampleSource::Sql { schema, .. } => (*schema, Bytes),
                };
                vec![source, (v.input, Bytes)]
            }
            Operation::MaterializeExamples(v) => {
                let mut parts = vec![(v.input, Bytes), (v.context, Arrow), (v.predict, Arrow)];
                match &v.source {
                    crate::examples::ExampleSource::Frames { graph } => {
                        parts.push((*graph, AttachmentKind::FrameGraph))
                    }
                    crate::examples::ExampleSource::Sql { schema, .. } => {
                        parts.push((*schema, Bytes))
                    }
                }
                if let Some(id) = v.inference {
                    parts.push((id, Bytes));
                }
                parts
            }
            Operation::AddSqlColumn(v) => vec![(v.schema, Bytes), (v.input, Bytes)],
            Operation::RebindSource(v) => vec![(v.schema, Bytes)],
            Operation::PrepareFrameGraph(v) => {
                let mut ids = vec![(v.schema, Bytes), (v.names, Bytes)];
                ids.extend(v.tables.iter().map(|id| (*id, Arrow)));
                ids
            }
            Operation::MaterializeFrames(v) => {
                let mut ids = vec![(v.graph, AttachmentKind::FrameGraph), (v.input, Bytes)];
                ids.extend(v.indices.map(|id| (id, Arrow)));
                ids.extend(v.values.map(|id| (id, Bytes)));
                ids.extend(v.context_indices.map(|id| (id, Arrow)));
                ids
            }
            Operation::EncodeDirectColumn(v)
            | Operation::EncodeTabularTable(v)
            | Operation::InferDirectColumn(v)
            | Operation::InferDirectTimeStart(v) => vec![(v.input, Bytes), (v.values, Arrow)],
            Operation::PrepareTabularFit(v) => {
                vec![(v.input, Bytes), (v.context, Bytes), (v.holdout, Bytes)]
            }
            Operation::AcceptTabularSession(v) => {
                vec![(v.input, Bytes), (v.observed, Bytes)]
            }
            Operation::PrepareTabularScore(v) => {
                vec![(v.input, Bytes), (v.predict, Bytes)]
            }
            Operation::SendTabularSession(v) => {
                vec![(v.input, Bytes), (v.payload, Bytes)]
            }
            Operation::CountTabularSessionOverlap(v) => {
                vec![(v.input, Bytes), (v.predict, Bytes), (v.pinned_keys, Bytes)]
            }
            Operation::CheckTabularSessionQuestion(v)
            | Operation::CheckTabularSessionReply(v)
            | Operation::CloseTabularSession(v)
            | Operation::ExpandTabularKeys(v)
            | Operation::FilterTabularRows(v)
            | Operation::DecideTabularContext(v)
            | Operation::SampleTabularRows(v)
            | Operation::ObserveTabularMembership(v)
            | Operation::DecideTabularTask(v)
            | Operation::OrderSampledTabularRows(v)
            | Operation::SelectTabularRows(v)
            | Operation::CheckDirectShape(v)
            | Operation::CheckDirectCell(v)
            | Operation::FeatureImportance(v)
            | Operation::PlanResultMerge(v)
            | Operation::CheckColumn(v)
            | Operation::CheckDirectOption(v)
            | Operation::CheckDirectResponseField(v)
            | Operation::RestoreDirectResponse(v)
            | Operation::ObserveDirectOutputs(v)
            | Operation::ObserveDirectDtype(v)
            | Operation::ObserveDirectSchema(v)
            | Operation::AssembleFrameSchema(v)
            | Operation::CheckDirectPreparation(v)
            | Operation::ResolveDirectDtype(v)
            | Operation::ResolveObservedTabular(v)
            | Operation::BindDirect(v)
            | Operation::CheckDirectRows(v)
            | Operation::InterpretDirectJson(v)
            | Operation::SelectDirectMember(v)
            | Operation::AttributeDirectRow(v) => vec![(v.input, Bytes)],
            Operation::PrepareDirect(v)
            | Operation::InspectObservedKeys(v)
            | Operation::InspectDirectPair(v)
            | Operation::ResolveTabular(v)
            | Operation::EncodeTabular(v) => {
                vec![(v.input, Bytes), (v.context, Arrow), (v.predict, Arrow)]
            }
            Operation::LayoutNativeDirect(v) => vec![(v.input, Bytes)],
            Operation::DecodeDirectResponse(v) => {
                vec![(v.input, Bytes), (v.payload, Bytes), (v.response, Bytes)]
            }
            Operation::LayoutDirect(v) => {
                vec![(v.input, Bytes), (v.payload, Bytes), (v.response, Bytes)]
            }
            Operation::ValidateQuery(v) => vec![(v.query, Bytes), (v.schema, Bytes)],
            Operation::DescribeSource(d) => vec![(d.source, Bytes)],
            Operation::EditSchema(e) => {
                let mut attachments = vec![(e.schema, Bytes), (e.edit, Bytes)];
                attachments.extend(e.context.map(|id| (id, Bytes)));
                attachments.extend(e.frame.map(|id| (id, Arrow)));
                attachments
            }
            Operation::Materialize(m) => {
                let mut named = vec![(m.schema, Bytes), (m.query, Bytes)];
                named.extend(m.indices.map(|id| (id, Arrow)));
                named.extend(m.context_indices.map(|id| (id, Arrow)));
                named.extend(m.candidates.map(|id| (id, Bytes)));
                named.extend(m.sampler_state.as_ref().map(|s| (s.memo, Bytes)));
                named.extend(m.values.map(|id| (id, Bytes)));
                named
            }
            Operation::Predict(p) => {
                let mut named = Vec::new();
                if let Some(direct) = &p.direct {
                    named.push((direct.input, Bytes));
                    named.extend(direct.payload.map(|id| (id, Bytes)));
                }
                if let Some(state) = &p.state {
                    named.push((state.payload, Bytes));
                    named.push((state.query, Bytes));
                    for step in state.forecast.iter().flatten() {
                        named.push((step.payload, Bytes));
                        named.push((step.query, Bytes));
                    }
                    for batch in state.batches.iter().flatten() {
                        named.push((batch.payload, Bytes));
                    }
                    for part in state.ranking.iter().flat_map(|r| &r.parts) {
                        named.push((part.payload, Bytes));
                        named.push((part.query, Bytes));
                    }
                }
                if let Some(held) = &p.held {
                    named.push((held.payload, Bytes));
                    named.push((held.query, Bytes));
                    for call in held.batches.iter().flatten() {
                        named.push((call.payload, Bytes));
                    }
                    if let Some(ranking) = &held.ranking {
                        named.push((ranking.candidates, Bytes));
                    }
                    let parts = held.forecast.iter().flatten();
                    for part in parts.chain(held.ranking.iter().flat_map(|r| &r.parts)) {
                        named.push((part.payload, Bytes));
                        named.push((part.query, Bytes));
                    }
                }
                named
            }
            #[cfg(feature = "test-ops")]
            Operation::Test(t) => t.attachments(),
        }
    }
}

/// One operation's result, the payload of the run's last step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum OperationResult {
    Labels(crate::labels::LabelRows),
    ResultItems(crate::result::ResultItems),
    RequestSplit(crate::split::RequestSplit),
    PreparedFrameGraph(crate::frames::PreparedFrameGraph),
    DirectValue(crate::direct::DirectValue),
    DecodedDirectResponse(crate::direct::DecodedDirectResponse),
    /// The host must retain native response owners for this reply.
    NativeDirectResponse,
    PreparedDirectCall(crate::direct::native_response::PreparedDirectCall),
    ValidateQuery(QueryValidation),
    DescribeSource(DescribedSource),
    EditSchema(SchemaEdited),
    Materialize(Materialized),
    Predict(Predicted),
    #[cfg(feature = "test-ops")]
    #[schemars(skip)]
    Test(TestResult),
}

/// A standalone column's declared meaning checked without a fabricated schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckColumn {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_format: Option<String>,
    pub name: String,
    pub dtype: Option<String>,
    pub stype: Given<String>,
    /// Declarations check the public semantic-type whitelist before dtype compatibility.
    /// Consistency checks only inspect compatibility, preserving incomplete declarations.
    pub validate_stype: bool,
}

// --- validate_query -------------------------------------------------------------

/// Validate a predictive query against a schema, for a profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidateQuery {
    /// Include the public query description for an explicit validation.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preview: bool,
    /// The query: a bytes attachment of a JSON [`crate::question::Question`].
    pub query: AttachmentId,
    /// A bytes attachment of a [`HeldSchema`] as JSON: the schema the
    /// host holds, as it sends `materialize` and `edit_schema`, which the
    /// core reads as the query's graph (`sdm_schema::graph::from_held`).
    pub schema: AttachmentId,
    pub profile: ProfileSpec,
}

/// A column a schema left out of its table, whose values have no scalar
/// form (a list, binary or a duration).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LeftOutColumn {
    pub table: String,
    pub column: String,
    /// The column's data type, as the contract names it.
    pub dtype: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColumnRef {
    pub table: String,
    pub column: String,
}

/// PQL's data types.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Dtype {
    Bool,
    Int,
    Byte,
    Int16,
    Int32,
    Int64,
    Float,
    Float32,
    Float64,
    String,
    Binary,
    Date,
    Time,
    Timedelta,
    Floatlist,
    Intlist,
    Stringlist,
    Unsupported,
}

impl Dtype {
    /// The data type's name on the client's wire, as a host's schema
    /// names a column's data type (`int64`, `string`, `timestamp[us]`):
    /// a date and a time are both `timestamp[us]`.
    pub fn wire_name(self) -> &'static str {
        match self {
            Dtype::Bool => "bool",
            Dtype::Int | Dtype::Int64 => "int64",
            Dtype::Byte | Dtype::Int16 | Dtype::Int32 => "int32",
            Dtype::Float | Dtype::Float64 => "float64",
            Dtype::Float32 => "float32",
            Dtype::String => "string",
            Dtype::Date | Dtype::Time => "timestamp[us]",
            Dtype::Binary => "binary",
            Dtype::Timedelta => "timedelta",
            Dtype::Floatlist => "floatlist",
            Dtype::Intlist => "intlist",
            Dtype::Stringlist => "stringlist",
            Dtype::Unsupported => "unsupported",
        }
    }
}

/// PQL's semantic types.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
pub enum Stype {
    #[serde(rename = "numerical")]
    Numerical,
    #[serde(rename = "categorical")]
    Categorical,
    #[serde(rename = "multicategorical")]
    Multicategorical,
    #[serde(rename = "ID")]
    Id,
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "timestamp")]
    Timestamp,
    #[serde(rename = "sequence")]
    Sequence,
    #[serde(rename = "image")]
    Image,
    #[serde(rename = "unsupported")]
    Unsupported,
}

/// A named profile, optionally naming the model in diagnostics and
/// changing named capabilities, as the language's `Profile.named` and
/// `Capabilities.also` do. The profiles themselves are the core's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileSpec {
    pub name: ProfileName,
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capabilities: BTreeMap<Capability, bool>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ProfileName {
    FineTuning,
    Relational,
    Tabular,
    Timeseries,
    Anomaly,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Relationships,
    MultipleTables,
    Temporal,
    Static,
    EntityFilters,
    Counterfactuals,
    DerivedTargets,
    LinkPrediction,
    Forecasting,
    KeyColumnsInFilters,
    TimestampColumnsInFilters,
}

/// A query's validation: accepted, or refused with PQL's diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryValidation {
    pub accepted: bool,
    pub diagnostics: Vec<PqlDiagnostic>,
    /// What the core resolved of an accepted query (contract v28),
    /// which a host reads instead of resolving the query again: its facts
    /// and its text as the core writes it back. Absent for a refused query
    /// and from a core that does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<QueryFacts>,
}

/// One PQL diagnostic: its code and where in the query text it points.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PqlDiagnostic {
    pub code: String,
    pub message: String,
    pub severity: Severity,
    pub span: Option<Span>,
    /// How to resolve the refusal in the caller's schema, where the core can
    /// say: a note ([`crate::Code::Note`]) each host words. Left out, none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remedy: Option<PqlRemedy>,
    /// Why the query is refused, where an error's code fits a
    /// [`crate::RefusalReason`]. Left out for a warning and any other code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_reason: Option<crate::RefusalReason>,
}

/// A remedy of a query's refusal: its sentence, a note's, and the fields its
/// template names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PqlRemedy {
    pub sentence: crate::Sentence,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, crate::Detail>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
}

/// Where in the query text a diagnostic or node is, as PQL counts it: rows
/// from 1, columns from 0 in code points, from the first character of the
/// first token to the first character of the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Span {
    #[serde(deserialize_with = "row")]
    #[schemars(range(min = 1))]
    pub start_row: u32,
    pub start_col: u32,
    #[serde(deserialize_with = "row")]
    #[schemars(range(min = 1))]
    pub end_row: u32,
    pub end_col: u32,
}

/// A row, which PQL counts from 1.
fn row<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    let row = u32::deserialize(deserializer)?;
    if row == 0 {
        return Err(serde::de::Error::custom("rows count from 1"));
    }
    Ok(row)
}

// --- describe_source --------------------------------------------------------------

/// Describe the tables of a source: types, keys and time columns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeSource {
    pub provider: ProviderChoice,
    /// A bytes attachment of a [`SourceSpec`] as JSON.
    pub source: AttachmentId,
    /// Whether to count duplicate keys.
    pub check_keys: bool,
}

/// A table's time columns as the caller declares them: one name, or a list
/// whose first says when a row is known and whose others are blanked
/// while after an example's cut-off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum TimeColumns {
    One(String),
    Several(Vec<String>),
}

impl TimeColumns {
    /// The names, the first one first.
    pub fn names(&self) -> &[String] {
        match self {
            TimeColumns::One(name) => std::slice::from_ref(name),
            TimeColumns::Several(names) => names,
        }
    }
}

/// Column decisions are local to schema construction. Purpose text never enters a model request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ColumnPermission {
    Secret,
    Exclude,
    Key(String),
    Feature(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Sensitivity {
    Secret,
    Personal,
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputPolicy {
    /// Roles already approved for a held schema during refinement.
    #[serde(default)]
    pub reviewed: InputRoles,
    #[serde(default)]
    pub permissions: BTreeMap<String, BTreeMap<String, ColumnPermission>>,
    #[serde(default)]
    pub sensitivity: BTreeMap<String, BTreeMap<String, Sensitivity>>,
}

impl InputPolicy {
    pub fn is_empty(&self) -> bool {
        self.reviewed.is_empty() && self.permissions.is_empty() && self.sensitivity.is_empty()
    }
}

/// The tables a source is described by, and what the caller declared of
/// them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    #[serde(default, skip_serializing_if = "InputPolicy::is_empty")]
    pub input_policy: InputPolicy,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub timestamp_formats: BTreeMap<String, BTreeMap<String, String>>,
    /// The tables to describe, in order, each by the name the schema gives
    /// it and the name the source holds it under; empty, every table the
    /// source lists, each under its own name.
    pub tables: Vec<NamedTable>,
    /// Declared primary keys, by the schema's name of the table: each its
    /// columns in order (an empty list refused), `null` giving the table no
    /// key, or `unreadable` for a value the host could not write as an
    /// ordered sequence of names (the conformance rule on [`Given`]), which
    /// the core refuses.
    pub primary_keys: BTreeMap<String, Given<Option<Vec<String>>>>,
    /// Declared time columns, by the schema's name of the table: a name or
    /// a list of names ([`TimeColumns`]), `null` saying the table has none,
    /// as the caller's `None` does, or `unreadable` for a value that is not
    /// a name.
    pub time_columns: BTreeMap<String, Given<Option<TimeColumns>>>,
    /// Columns declared unique, by the schema's name of the table: a list
    /// of names, or `null` saying the table has none; a relationship may
    /// point at one.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unique_columns: BTreeMap<String, Given<Option<Vec<String>>>>,
    /// The relationships given, each `[foreign key, referenced key]` by the
    /// schema's names, or for a link of several columns its `n` foreign
    /// columns, then the `n` columns they point at, pair `i` aligned. They
    /// replace the declared and inferred links of one column; an empty list
    /// says there are none. A link of several columns the source declares
    /// stays beside them. Left out, they are the source's declared foreign
    /// keys and the links inferred by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relationships: Option<Vec<Vec<ColumnRef>>>,
}

/// A table named for the schema: the name a query uses, and the relation
/// of the source it reads, which a host naming a table
/// by a string gives as one part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedTable {
    pub name: String,
    pub source: Relation,
    /// The columns the schema keeps of the table (contract v28), as a
    /// schema built column by column names them: only these are read and
    /// described, as the reference reads only the columns a schema
    /// describes (`_copy_for_one_gather`). Left out, every column the
    /// source holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<Vec<String>>,
}

/// `describe_source`'s result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribedSource {
    /// A bytes attachment of a [`SourceDescription`] as JSON.
    pub description: AttachmentId,
    /// What a semantic model's conversion notes of the schema it gave
    /// (contract v28): each measure as the predictive query it is,
    /// each time column taken in place of the view's own, each parameter
    /// read as its default, in order (`Schema.conversion_notes`). Given at
    /// describe only. Left out, none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<ViewNote>,
}

/// A note of a semantic model's conversion ([`DescribedSource::notes`]):
/// its sentence, a note's ([`crate::Code::Note`]), the fields its template
/// names, and what it is about, so a host shows it only while the schema
/// still holds that: the table it names, and the time column it says was
/// taken, as the old client drops a note of a table not taken or of a
/// time column the table no longer has (`CL/schema.py:1401-1433`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewNote {
    pub sentence: Sentence,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Detail>,
    /// The schema's table the note is about; none for a note of the whole
    /// view (a parameter's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    /// The time column the note says was taken, of `table`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_column: Option<String>,
}

impl ViewNote {
    /// Whether the note's sentence is a note's ([`crate::Code::Note`]).
    pub fn is_note(&self) -> bool {
        self.sentence.code() == crate::Code::Note
    }
}

/// The described schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceDescription {
    /// Engine-recorded inference choices; absent on older saved schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference: Option<SchemaInference>,
    pub tables: Vec<DescribedTable>,
    /// The relationships, each `[foreign key, referenced key]`, once: in a
    /// description `describe_source` answers, the declared foreign keys and
    /// the links inferred by name that can join, in that order (decision
    /// E55); in `materialize`'s schema, the host's.
    pub links: Vec<Vec<ColumnRef>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribedTable {
    /// Explicit caller projections; source-owned columns remain independently checked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calculated_columns: Vec<crate::sql_column::CalculatedColumn>,
    pub name: String,
    /// The relation of the source this table reads: its
    /// own name, one part, unless the caller named it otherwise (decision
    /// E59).
    pub source: Relation,
    pub columns: Vec<DescribedColumn>,
    pub primary_key: Vec<String>,
    pub time_column: Option<String>,
    /// The table's other declared time columns, in order, each blanked on a
    /// row while after its example's cut-off.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub later_time_columns: Vec<String>,
    /// The columns declared unique, in order: a relationship may point at
    /// one as at the key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unique_columns: Vec<String>,
    /// Optional exclusive end of sampled entity validity. Null cells mean no end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time_column: Option<String>,
    /// The column inference took as the time column, when the table's
    /// time column is now another or none: a lone stamp of the last edit a
    /// link then refused, or the column inference took where
    /// the caller named another. `None` when the time column
    /// is inference's, or inference took none. The host's schema was
    /// ordered by it first, as the reference's was; `materialize` does not
    /// read it.
    pub time_column_inferred: Option<String>,
    /// Rows sharing a key value, when keys were checked: a `u64` scalar.
    pub duplicate_keys: Option<Scalar>,
    /// Rows holding no value of the time column, when keys were checked: a
    /// `u64` scalar. Absent where not counted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_time_rows: Option<Scalar>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribedColumn {
    pub name: String,
    /// The type the provider handed over, after admission.
    #[serde(
        serialize_with = "crate::types::checked_column_type",
        deserialize_with = "crate::types::strict_column_type"
    )]
    pub received: ColumnType,
    pub dtype: Dtype,
    /// What the column means in the schema as it stands: `ID` for a column
    /// the schema joins on, its primary key or a link's foreign key
    ///.
    pub stype: Stype,
    /// What the column meant before the schema's joining on it made it an
    /// identifier, given back when the schema stops joining on it; `None`
    /// when joining on it changed nothing, or it is not joined on. In a
    /// description `describe_source` answers, the core's; in `materialize`'s
    /// schema, what the host holds, from which the core marks the columns
    /// joined on again.
    pub stype_before_key: Option<Stype>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_format: Option<String>,
    /// Whether the column may hold no value, as the catalog declares it:
    /// neither declared `NOT NULL` nor part of the declared primary key.
    pub nullable: bool,
    /// Whether the catalog declares a primary or unique key of this one
    /// column, which the source refuses to repeat.
    pub unique: bool,
    /// The source's opaque catalog declaration, retained for numeric and
    /// temporal columns and marked big integers.
    /// A dialect uses it to preserve exact numeric key joins and destination
    /// float coercion, and to distinguish zoned instants from NTZ wall clocks.
    /// Other columns keep none. Absent when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_type: Option<String>,
    /// How the source's catalog declared the column when it was read, for
    /// every column a catalog lists. A later `materialize` compares it with
    /// the catalog then, and reads the table's keys and preview again only
    /// where they differ. Absent where no catalog was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<CatalogDeclaration>,
    /// Set for a column of numbers the host provider handed over as their
    /// exact decimal text (marked [`crate::data::EXACT_NUMBER_MARKER`]):
    /// whether its catalog declares it a key. The schema reads such a column
    /// by its role in the schema as it stands: as its text
    /// (`received` `utf8`, `dtype` `string`) where the catalog declares it a
    /// key, or where the schema keys it or joins it and every column it
    /// joins to is such a column too; as a double (`float64`) otherwise.
    /// `None` for every other column, and absent from the JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_number: Option<ExactNumber>,
}

/// A column of numbers handed over as their exact text
/// ([`DescribedColumn::exact_number`]), by what its catalog declares of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExactNumber {
    /// The catalog declares it a key, the one column of a primary, unique
    /// or foreign key: always read as its text, as the reference reads it.
    DeclaredKey,
    /// Any other: its text while the schema keys or joins on it, as above.
    Other,
}

// --- edit_schema ------------------------------------------------------------------

/// Check one edit to a schema and make it, as the reference client's
/// setters check and make it: the schema the host holds, as
/// plain data, and the edit; the result is the schema with the edit made,
/// or the refusal the reference gives at the assignment (contract v28,
///: the schema alone, with what the source said of each column on
/// the column, never a description the core answered earlier).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditSchema {
    /// A bytes attachment of a [`HeldSchema`] as JSON: the host's schema as
    /// it stands.
    pub schema: AttachmentId,
    /// A bytes attachment of a [`SchemaEdit`] as JSON.
    pub edit: AttachmentId,
    /// Optional explicit frame provenance and fresh native observations.
    /// Absent means source-table semantics; no catalog facts are fabricated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<AttachmentId>,
    /// Whole edited table for fresh Rust key observations, only with frame context.
    /// Alternative to explicit native key counts; never combined with them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<AttachmentId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SchemaEditContext {
    Frames {
        key_counts: std::collections::BTreeMap<String, crate::frames::FrameKeyCount>,
    },
}

/// `edit_schema`'s result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SchemaEdited {
    /// A bytes attachment of a [`HeldSchema`] as JSON: the schema with the
    /// edit made, which the host holds from now on: each column's data
    /// type, meanings and source facts, each table's key, time column and
    /// repeated keys, and the links.
    pub schema: AttachmentId,
    /// The column the edit gave a meaning the caller chose (the reference's
    /// `Column.stype_declared`): the column whose meaning was assigned, or
    /// the time column named, which is assigned `timestamp`; none for any
    /// other edit.
    pub declared: Option<ColumnRef>,
}

/// A schema as a host holds it, as plain data (contract v28): its
/// tables, columns, meanings, keys, time columns and links as they stand,
/// however the host came to hold them (described, built by hand, edited,
/// copied or unpickled), and, on each column the source was asked of,
/// what the source said of it ([`SourceFacts`]). `edit_schema` and
/// `materialize` read it as it is; `materialize` asks the source for the
/// facts of a column that carries none, as `describe_source` reads them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldSchema {
    /// Engine-recorded inference choices; absent on older saved schemas.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference: Option<SchemaInference>,
    /// The host's tables as they stand, in its order, each by the name the
    /// schema gives it.
    pub tables: Vec<HeldTable>,
    /// The host's relationships as they stand, each
    /// `[foreign key, referenced key]`.
    pub links: Vec<Vec<ColumnRef>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
    Excluded,
    Key,
    Feature,
}

pub type InputRoles = BTreeMap<String, BTreeMap<String, InputRole>>;

/// Engine-owned inference provenance, retained without reconstructing history in hosts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SchemaInference {
    /// Persist role restrictions across edits, without the caller's purpose text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_roles: Option<Box<InputRoles>>,
    /// Physical columns of hidden folded keys in the operational schema.
    /// Their raw values still identify rows when they have timestamp formats.
    #[serde(skip)]
    pub folded_key_parts: Vec<ColumnRef>,
    /// Older records have no evidence of whether missing choices were explicit.
    pub unknown_tables: BTreeSet<String>,
    pub key_declared: BTreeSet<String>,
    pub time_declared: BTreeSet<String>,
    pub times: BTreeMap<String, InferredTime>,
    /// Each link's origin: the schema's links of one column, then its links
    /// of pairs, each as [`Self::composite_links`] holds it. A link of pairs
    /// is always declared; one saved with no record has an unknown origin.
    pub links: Vec<LinkOrigin>,
    /// The links between keys of several columns (`composite-keys.md`),
    /// each the foreign key's columns, then the referenced key's, both in
    /// the referenced key's order. Each is declared, by the caller as pairs
    /// or by the source's catalog; none is found by names. Kept here, never
    /// among the schema's links of one column; absent on older saved
    /// schemas, which hold none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub composite_links: Vec<Vec<ColumnRef>>,
    /// The columns describing the source left out, in table order; absent
    /// on older saved schemas and where none was left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<LeftOutColumn>,
    /// The tables whose key the client picked itself: the one column the
    /// catalog declares unique, a column chosen by its name and values, or
    /// the column declared links point at. A key the caller named, or the
    /// source's own primary key, is not listed. Absent where none is, and
    /// on older saved schemas.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub key_inferred: BTreeSet<String>,
    /// The columns whose semantic type the caller gave: assigned, or named
    /// a time column, which assigns `timestamp`. Every other column's type
    /// was inferred. Absent where nothing is known of it: on older saved
    /// schemas, and on a schema handed to the core with no record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stype_declared: Option<BTreeSet<ColumnRef>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InferredTime {
    pub column: Option<String>,
    pub only_unlinked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InferenceOrigin {
    Declared,
    Inferred,
    Unknown,
}

/// Where a link came from: `link` as the schema holds it, two columns for a
/// link of one column, `2n` for a link of pairs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkOrigin {
    pub link: Vec<ColumnRef>,
    pub origin: InferenceOrigin,
}

/// One table as the host holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldTable {
    /// Explicit caller projections; source-owned columns remain independently checked.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calculated_columns: Vec<crate::sql_column::CalculatedColumn>,
    pub name: String,
    /// The relation of the source it reads, as the host holds it (design
    /// choice 12).
    pub source: Relation,
    pub columns: Vec<HeldColumn>,
    pub primary_key: Vec<String>,
    pub time_column: Option<String>,
    /// The table's other declared time columns ([`DescribedTable::later_time_columns`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub later_time_columns: Vec<String>,
    /// The columns declared unique ([`DescribedTable::unique_columns`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unique_columns: Vec<String>,
    /// Optional exclusive end of sampled entity validity. Null cells mean no end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time_column: Option<String>,
    /// Rows sharing a key value, as the host holds it
    /// ([`DescribedTable::duplicate_keys`]): a `u64` scalar, or none.
    /// `edit_schema` sets it as a key edit does; `materialize` does not
    /// read it. Absent from the JSON when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_keys: Option<Scalar>,
    /// Rows holding no value of the time column, as the host holds it
    /// ([`DescribedTable::null_time_rows`]): a `u64` scalar, or none. A
    /// time column edit clears it. Absent from the JSON when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_time_rows: Option<Scalar>,
}

/// One column as the host holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldColumn {
    pub name: String,
    /// The column's data type as the host names it, on the client's wire
    /// ([`Dtype::wire_name`]).
    /// None means the caller has not declared a dtype.
    pub dtype: Option<String>,
    pub stype: Stype,
    /// What the column meant before the schema joined on it, as the host
    /// holds it ([`DescribedColumn::stype_before_key`]).
    pub stype_before_key: Option<Stype>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_format: Option<String>,
    /// What the source said of the column when it was described or last
    /// edited, as the core answered it; absent from the JSON for a column
    /// the source was never asked of (built by hand). A column with none,
    /// or with facts of another relation than its table's, is one whose
    /// facts `materialize` reads from the source, and which `edit_schema`
    /// edits by its data type, as the reference's setters do.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceFacts>,
}

/// One column as its source's catalog declared it
/// ([`crate::catalog::CatalogColumn`], less its name).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogDeclaration {
    pub declared_type: String,
    pub not_null: bool,
    pub primary_key: bool,
    pub key_nullable: bool,
    pub unique: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<Dtype>,
}

impl From<&crate::catalog::CatalogColumn> for CatalogDeclaration {
    fn from(column: &crate::catalog::CatalogColumn) -> Self {
        Self {
            declared_type: column.declared_type.clone(),
            not_null: column.not_null,
            primary_key: column.primary_key,
            key_nullable: column.key_nullable,
            unique: column.unique,
            dtype: column.dtype,
        }
    }
}

/// What the source said of one column ([`DescribedColumn`]'s facts), which
/// a host keeps on the column and hands back whole (contract v28).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceFacts {
    /// The relation of the source the facts were read from: a column of a
    /// table the host points at another relation since holds facts of none
    /// of it, and is read afresh, as one with none is.
    pub relation: Relation,
    /// The data type the source's catalog and values give the column
    /// ([`DescribedColumn::dtype`]), which tells a date from a time of day
    /// where the wire's name does not.
    pub dtype: Dtype,
    /// The type the provider handed over, after admission
    /// ([`DescribedColumn::received`]).
    #[serde(
        serialize_with = "crate::types::checked_column_type",
        deserialize_with = "crate::types::strict_column_type"
    )]
    pub received: ColumnType,
    /// [`DescribedColumn::nullable`].
    pub nullable: bool,
    /// [`DescribedColumn::unique`].
    pub unique: bool,
    /// [`DescribedColumn::declared_type`]; absent from the JSON when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_type: Option<String>,
    /// [`DescribedColumn::catalog`]; absent from the JSON when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<CatalogDeclaration>,
    /// [`DescribedColumn::exact_number`]; absent from the JSON when none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_number: Option<ExactNumber>,
}

/// One edit to a schema, as the caller made it to the host's schema, each
/// value as the contract writes it or [`Given::Unreadable`]: the host
/// passes every edit it is given, and the core takes or refuses it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "edit", rename_all = "snake_case", deny_unknown_fields)]
pub enum SchemaEdit {
    /// Merge fresh observations into missing metadata or infer missing links.
    Infer {
        candidate: Box<HeldSchema>,
        links: bool,
    },
    RemoveTable {
        table: String,
    },
    /// A link added: `[foreign key, referenced key]`, or for a link of
    /// several columns its `n` foreign columns, then the `n` columns they
    /// point at, pair `i` aligned.
    AddLink {
        link: Vec<ColumnRef>,
    },
    /// A link removed, written as [`SchemaEdit::AddLink`] writes it; a link
    /// of several columns with its pairs in any order.
    RemoveLink {
        link: Vec<ColumnRef>,
    },
    /// Validate current meanings and links, restoring key roles without declaring meanings.
    Check {},
    /// A table's primary key set (`schema[table].primary_key = key`), its
    /// columns in order, or cleared (`null`).
    PrimaryKey {
        table: String,
        key: Given<Option<Vec<String>>>,
    },
    /// A table's time columns set (`schema[table].time_column = column`),
    /// one name or a list ([`TimeColumns`]), or cleared (`null`).
    TimeColumn {
        table: String,
        column: Given<Option<TimeColumns>>,
    },
    EndTimeColumn {
        table: String,
        column: Given<Option<String>>,
    },
    /// A table's unique columns set, a list of names, or cleared (`null`).
    UniqueColumns {
        table: String,
        columns: Given<Option<Vec<String>>>,
    },
    /// A column's meaning set (`schema[table][column].stype = stype`), as
    /// the text the caller gave.
    Stype {
        table: String,
        column: String,
        stype: Given<String>,
    },
    /// A column left out (`del schema[table][column]`).
    LeaveOut {
        table: String,
        column: Given<String>,
    },
    /// The relationships replaced (`schema.relationships = links`), or
    /// edited as a list, as the list stands after the edit; each written as
    /// [`SchemaEdit::AddLink`] writes it. The links of several columns the
    /// schema holds stay.
    Relationships {
        links: Vec<Given<Vec<ColumnRef>>>,
    },
}

/// A value a caller gave an edit or `describe_source`: the value, as the
/// contract writes it, or a value of the host's own no contract type holds
/// (a key named by a number, a set of names, a relationship that is not
/// one), which the core refuses as the reference refuses it.
///
/// The conformance rule every host holds to: the host's
/// null or none is `{"value": null}`; text is the value; a finite, ordered
/// collection read once without error, every member non-null text, is a
/// list of those texts; a collection with a null, non-text or nested
/// member, a collection with no order, a mapping, binary data, a number, a
/// boolean, a temporal value or anything else is `unreadable`. Text the
/// host cannot encode as UTF-8 is the host's encoding refusal, and an
/// error raised while reading a collection is the caller's, never
/// `unreadable`. Whether a value is valid (an empty key, a column the
/// table lacks) is the core's call, never the host's.
///
/// A value no contract type holds may instead be given `{"spelled":
/// "<text>"}`, the text the host's language shows it as (in Python, its
/// `repr`): the core takes it as `unreadable` and names it in its refusal
/// (`given`), as the reference names it, a value of the caller's own call
///.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Given<T> {
    Value(T),
    Unreadable,
    Spelled(String),
}

impl<T> Given<T> {
    /// The value, where the host could write it as the contract's type.
    pub fn value(&self) -> Option<&T> {
        match self {
            Given::Value(value) => Some(value),
            Given::Unreadable | Given::Spelled(_) => None,
        }
    }

    /// The host's text of a value no contract type holds, where it gave
    /// one.
    pub fn spelled(&self) -> Option<&str> {
        match self {
            Given::Spelled(text) => Some(text),
            Given::Value(_) | Given::Unreadable => None,
        }
    }
}

// --- materialize and predict --------------------------------------------------

/// One candidate of a ranking as a host gives it (`Materialize.candidates`,
/// ), each in one of these forms:
///
/// - `{"value": <scalar>}`: the host's value as the contract's scalar of
///   its own type, a missing value `null`.
/// - `{"integer": "<digits>"}`: an integer wider than an integer scalar
///   holds, by its digits (`-` before a negative one).
/// - `{"decimal": "<digits>"}`: an exact decimal of any precision, by its
///   fixed-point digits (`-12.50`), its scale the digits after the point.
/// - `{"spelled": "<text>"}`: a value of a type no scalar holds, by the
///   text the reference writes into its question (in Python, `str` of it);
///   it is no text candidate, and the core holds it equal to no other.
/// - `{"typed": {"text": "<text>", "type": "<name>"}}`: a value of a type
///   no scalar holds, written into its question by its text as `spelled`
///   is, with the name of the kind of value it is (`date`, `datetime` for a
///   timestamp with no zone, `datetime_zoned` for one with one, `time`).
///   Two of one kind and one text are one candidate; a host whose language
///   holds others equal (two zones of one instant) says so with `repeat`
///   .
/// - `repeat`: a value the host's own language holds equal to one given
///   before it, left out as the reference's `dict.fromkeys` leaves it out.
///   A host whose candidates are all scalars sends none, the core keeping
///   each distinct value once by its own equality.
/// - `unreadable`: a value the host cannot look up by value (in Python,
///   one it cannot hash), which names no row and which the core refuses by
///   name, as the reference fails on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum GivenCandidate {
    Value(Scalar),
    Integer(String),
    Decimal(String),
    Spelled(String),
    Typed(TypedCandidate),
    Repeat,
    Unreadable,
}

/// A candidate of a type no scalar holds, by its text and the name of its
/// kind (`GivenCandidate::Typed`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TypedCandidate {
    pub text: String,
    #[serde(rename = "type")]
    pub kind: TypedKind,
}

/// The kinds a typed candidate is of, a closed set: a kind no host may
/// name otherwise, an unknown one refused by the contract's reader by
/// name.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TypedKind {
    Date,
    Datetime,
    DatetimeZoned,
    Time,
}

/// Explicit bounded inference over supplied candidate values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidatePrediction {
    pub model: String,
    pub request_id: String,
    pub max_candidates: u32,
    pub time_limit_ms: u64,
    pub threshold: Option<Scalar>,
    pub model_endpoint: Option<ModelEndpoint>,
}

/// Build a request for a query over a described source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Materialize {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_prediction: Option<CandidatePrediction>,
    pub provider: ProviderChoice,
    /// A bytes attachment of a [`HeldSchema`] as JSON: the schema to
    /// sample, as the host holds it (contract v28).
    pub schema: AttachmentId,
    /// The query: a bytes attachment of a JSON [`crate::question::Question`].
    pub query: AttachmentId,
    /// The entities to predict for: an Arrow attachment of one column.
    pub indices: Option<AttachmentId>,
    /// Optional typed keys eligible to supply labelled context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_indices: Option<AttachmentId>,
    /// The rows a ranking (`RANK TOP k`) is over, as the caller named them
    /// (contract v27, optional): a bytes attachment of a JSON list of
    /// [`GivenCandidate`]s, each candidate as the host's value is written,
    /// so values of several types keep each its own. The core asks a
    /// ranking as one question per distinct candidate, writing each into
    /// its question by the type of the column ranked, and refuses
    /// candidates on any other question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidates: Option<AttachmentId>,
    /// The anchor time, a `ts` scalar.
    pub anchor_time: Option<Scalar>,
    /// The sampling seed, an integer of any size.
    pub seed: Option<Seed>,
    /// Whether the caller asked for an unseeded sample, a new one each
    /// call (`random_seed=None`), with `seed` left out; from contract v27
    /// the core draws it under a seed of its own, new each call.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unseeded: bool,
    /// Whether the caller anchored each entity at its own time
    /// (`anchor_time='entity'`), with `anchor_time` left out; from contract
    /// v27 taken for a static query.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub anchor_entity: bool,
    /// A bytes attachment of a JSON object of the call's option values the
    /// core reads, each as the caller gave it and the host's JSON
    /// writes it, a member only where the call names the option:
    /// `num_context_samples`, the context size, whose run mode the core
    /// chooses and bounds; `num_hops` and `num_neighbors`, whose hops it
    /// bounds before it refuses them by name; `prediction_statistic`, which
    /// it checks and records; `inference_config`, which it reads by the
    /// engine's rules and writes into the payload; and
    /// `random_seed`, in place of `seed` and `unseeded` where it is given
    /// (`null`, an unseeded sample); from contract v26, `rows_per_call`,
    /// the most rows one model call scores, which only lowers the profile's
    /// (`main`'s multi-call `predict`, read ); `max_groups`, the most
    /// groups a request for each value of a column predicts for, a whole
    /// number of at least one, 10,000 where absent, a request past it
    /// refused before any model call; `top_k`, how
    /// many candidates a ranking keeps, in place of the query's `TOP k`,
    /// read; from contract v27, `lag_timesteps`, the past steps
    /// of a temporal target added as features, any value, which the
    /// core refuses where the reference's engine refuses it, once the
    /// context is labelled; and from contract v27 the sampling options
    ///: `num_hops` and `num_neighbors`, the hops walked and each
    /// one's size; `max_pq_iterations`; `use_prediction_time`;
    /// `return_embeddings`, which names `embeddings` among the payload's
    /// outputs; `exclude_cols_dict`, as given; and `context_anchor_time`,
    /// written as `anchor_time` is (a `ts` scalar), or as the text
    /// `entity`, `null`, or the text `unreadable` for any other value. The core reads it with `sdm-wire`'s
    /// bounded reader and holds each value's type to what the reference's
    /// client takes, so the host checks none of them.
    /// Working v30's option encoding also preserves bare `NaN`, `Infinity`
    /// and `-Infinity` numeric tokens in this attachment only. The core
    /// admits only a NaN `lag_timesteps` under; other nonfinite
    /// option values remain named refusals. Text tokens and ordinary
    /// message JSON retain their existing strict interpretation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<AttachmentId>,
    /// The names of the call's other sampling options, which this message
    /// carries no value of (none from contract v27: every sampling option
    /// travels in `values`): the core refuses any name it is given as
    /// `INVALID_REQUEST`. The host
    /// passes each the call gave, so it refuses none of its own.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    /// The most steps a forecast is asked as, one call each, which the host
    /// lets its caller lower (the client's `decompose.MOST_PARTS`). The
    /// PQL maximum applies when absent. A forecast above the caller's limit
    /// is refused, `INVALID_REQUEST`, rule `too_many_parts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub most_parts: Option<u32>,
    /// The sampler state the materializer's last run left, which the host
    /// hands back as it took it; none for a materializer's
    /// first run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler_state: Option<SamplerState>,
}

/// The version of [`SamplerState`]'s format this build writes and reads;
/// it is independent of the contract's. A state of another version is
/// refused by name before anything of it is read.
pub const SAMPLER_STATE_VERSION: u32 = 1;

/// What a materializer's runs have read of its source, so a later run
/// skips a read the reference's sampler makes once: the
/// core holds no state across runs. A `materialize` run leaves it, done or
/// failed, and the host takes it after the run ends (a `sampler_state`
/// message), keeps it on its materializer as it is, opaque, and hands it
/// back with that materializer's next `materialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplerState {
    /// The version of this state's format, independent of the contract's.
    pub version: u32,
    /// A bytes attachment of a [`SamplerMemo`] as JSON.
    pub memo: AttachmentId,
}

/// [`SamplerState`]'s memo: what the runs read, and of what.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SamplerMemo {
    /// A fingerprint of the provider and source description the memo was
    /// made under; a memo of another is not read.
    pub source: String,
    /// Whether the sampler's check of the indexes its reads would use was
    /// made (and its warning given, if any).
    pub indexes_checked: bool,
    /// The time bounds read, at most one entry per table.
    pub bounds: Vec<MemoBounds>,
    /// One stored value of each windowed table's time column, read once
    /// where the provider compares a window's bounds with its stored text
    /// (SQLite's `_time_spelling`), at most one entry per table; left out
    /// where none was read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stored_times: Vec<MemoStoredTime>,
    /// Each table's rows, read once where the provider's sampling is sized
    /// by them ([`crate::data::ProviderCapabilities::sample_rows`],
    /// `neighbor_lookback`; contract v28), as the reference's warehouse
    /// samplers count every table's rows as they are built; left out where
    /// none was read.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<MemoRows>,
}

/// One table's rows, as counted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoRows {
    /// The table, as the schema names it.
    pub table: String,
    pub rows: u64,
}

/// One table's stored time value, as read: the text of one non-null value
/// of its time column, or none where that value was not text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoStoredTime {
    /// The table, as the schema names it.
    pub table: String,
    pub value: Option<String>,
}

/// The smallest and largest time of one table's time column, as read, in
/// nanoseconds since the epoch; none where no row holds a time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoBounds {
    /// The table, as the schema names it.
    pub table: String,
    pub column: String,
    pub min: Option<i64>,
    pub max: Option<i64>,
}

/// An integer of any size, as signed hexadecimal text with no leading
/// zeros (`0x0`, `0x2a`, `-0x400000000000000000`), so no language's integer
/// parser meets a digit limit; how large a seed the core takes is the
/// core's rule, not the decoder's.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Seed {
    negative: bool,
    /// Lowercase hexadecimal digits with no leading zero, `0` for zero.
    magnitude: String,
}

impl Seed {
    /// Whether the seed is below zero.
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// The seed's magnitude as lowercase hexadecimal digits, `0` for zero.
    pub fn magnitude_hex(&self) -> &str {
        &self.magnitude
    }

    /// The seed, when it is not negative and a `u128` holds it.
    pub fn to_u128(&self) -> Option<u128> {
        if self.negative {
            return None;
        }
        u128::from_str_radix(&self.magnitude, 16).ok()
    }
}

impl From<u128> for Seed {
    fn from(value: u128) -> Self {
        Seed {
            negative: false,
            magnitude: format!("{value:x}"),
        }
    }
}

impl From<i128> for Seed {
    fn from(value: i128) -> Self {
        Seed {
            negative: value < 0,
            magnitude: format!("{:x}", value.unsigned_abs()),
        }
    }
}

impl TryFrom<String> for Seed {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        let (negative, rest) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.as_str()),
        };
        let refused = || "a seed is signed hexadecimal text with no leading zeros".to_owned();
        let digits = rest.strip_prefix("0x").ok_or_else(refused)?;
        let lower = |c: char| c.is_ascii_digit() || ('a'..='f').contains(&c);
        if digits.is_empty()
            || !digits.chars().all(lower)
            || (digits.len() > 1 && digits.starts_with('0'))
            || (negative && digits == "0")
        {
            return Err(refused());
        }
        Ok(Seed {
            negative,
            magnitude: digits.to_owned(),
        })
    }
}

impl From<Seed> for String {
    fn from(seed: Seed) -> String {
        let sign = if seed.negative { "-" } else { "" };
        format!("{sign}0x{}", seed.magnitude)
    }
}

impl JsonSchema for Seed {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Seed".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "string",
            "pattern": "^(0x0|-?0x[1-9a-f][0-9a-f]*)$"
        })
    }
}

/// A materialized request, held by the host and handed back to `predict`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Materialized {
    /// Typed scoring keys in request order when PQL names the entities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<AttachmentId>,
    pub state: RequestState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub examples: Option<Box<crate::examples::ExampleFacts>>,
    /// What the core resolved of the query it gathered (contract v26,
    /// ), which a host reads instead of resolving the query itself:
    /// the core resolves a query naming any column, which a host's
    /// own validator may not. Absent from a core that does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<QueryFacts>,
    /// How each part's context examples were drawn, in the parts' order:
    /// one for a request, one per step of a forecast and per question of a
    /// ranking. Empty for context the caller gave, and from a core that
    /// does not say.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub context: Vec<ContextReport>,
}

/// How one part's context examples were drawn from the source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextReport {
    /// Scoring dates for this part, independent of the dates sampled for training.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_window: Option<Box<PredictionWindow>>,
    /// The draws of the entity table: more than one where the first kept
    /// too few examples.
    pub draws: u32,
    /// The rows those draws read, together.
    pub rows_drawn: u64,
    /// The examples of the last draw labelled: its entities at their
    /// anchors.
    pub candidates: u64,
    /// The candidates with an answer that the query's conditions keep,
    /// before the context is cut to the size asked for.
    pub kept: u64,
    /// The context examples asked for.
    pub asked: u64,
    /// Why drawing stopped.
    pub stopped: ContextStop,
    /// Whether any of the query's conditions went to the source with the
    /// draw (value filters).
    pub filtered_at_source: bool,
}

/// UTC nanoseconds. A bound can be absent outside the timestamp range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PredictionWindow {
    pub anchor_ns: i64,
    pub start_exclusive_ns: Option<i64>,
    pub end_inclusive_ns: Option<i64>,
    /// The target time column that supplied the latest timestamp, or None for an explicit anchor.
    pub inferred_from: Option<String>,
}

/// Why a part's context stopped drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContextStop {
    /// As many examples as asked for were kept.
    Full,
    /// The last draw held every row the source had to give.
    SourceExhausted,
    /// Another draw would have read more rows than one request may.
    RowBudget,
    /// The draws had taken the time one request's context may
    /// (`context_time_limit`): the examples kept so far are the context.
    TimeLimit,
}

/// The facts of a resolved query a host reads: plain values, no tree. Its
/// text, as the core writes it back, is the state's `query`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryFacts {
    /// Only returned to callers requesting a preview before materialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<Box<QueryPreview>>,
    /// True when the entity is an explicitly named complete composite primary key.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub composite_entity: bool,
    /// Resolved identifiers for an ordinary column-to-column question.
    /// Hosts must not recover these by splitting the canonical query text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<Box<QueryColumns>>,
    /// The table whose rows are the entities.
    pub entity_table: String,
    pub problem_type: Option<crate::pql::ProblemType>,
    /// Whether the target carries a time range, so its answer moves with
    /// the moment it is asked at.
    pub windowed: bool,
    /// How many timeframes `FORECAST n TIMEFRAMES` asks for; 1 otherwise.
    pub num_forecasts: u32,
    /// The query as the core writes it back, the reference's
    /// `ValidatedPredictiveQuery.to_string` (contract v28): given
    /// by `validate_query`; absent from `materialize`'s, whose state holds
    /// each question's text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// What a result of this query says of it: the value of a result's
    /// `metadata['query']`, key for key, in every host.
    pub result_query: Box<ResultQuery>,
}

/// Columns in scoring ID order, and the expressions the user asked about.
/// Operands precede their parents so even deeply nested PQL has shallow JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryPreview {
    pub columns: Vec<ColumnRef>,
    pub expressions: Vec<QueryExpression>,
    pub entity_filter: Option<usize>,
    pub entity_ids: Option<usize>,
    pub target: usize,
    pub assuming: Option<usize>,
    pub top_k: Option<String>,
}

/// One operation with its source column, literal or operands. Numeric
/// literals travel as text to preserve precision in both hosts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryExpression {
    pub operation: String,
    pub column: Option<ColumnRef>,
    pub time_column: Option<ColumnRef>,
    pub value: Option<String>,
    pub window: Option<crate::pql::Window>,
    pub condition: Option<usize>,
    pub arguments: Vec<usize>,
}

/// What a result says of the query that produced it. A host gives it as
/// the result's `metadata['query']`, as it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultQuery {
    /// The query as the engine read it: a path the query left out, where
    /// one route was followed, is written out.
    pub text: String,
    /// What the query predicts for, as the query writes it:
    /// `Customers.CustomerKey`, or `Budget.(StoreKey, Month)` for a key of
    /// several columns.
    pub entity: String,
    /// The entity's filter, then each aggregation's, each as `text` writes
    /// it; empty where nothing is filtered.
    pub filters: Vec<String>,
    /// The window of each aggregation of the target, in the order written;
    /// empty for a query with no window.
    pub window: Vec<ResultWindow>,
    /// The date each of those aggregations counts by, in the same order,
    /// as `Table.Column`: the one `ON` names, else its table's own.
    pub on: Vec<String>,
    /// When the predictions are made, as ISO text in UTC
    /// (`2024-03-01T00:00:00`): `materialize`'s, a forecast's first step's.
    /// Null for a query with no time, for an anchor at each entity's own
    /// time, and before `materialize`.
    pub anchor_time: Option<String>,
}

/// An aggregation's window: from `start` to `end` units after the anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResultWindow {
    pub start: i32,
    pub end: i32,
    pub unit: crate::pql::TimeUnit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryColumns {
    pub entity: ColumnRef,
    pub target: ColumnRef,
    pub target_stype: Stype,
}

/// The version of [`RequestState`]'s format this build writes and reads
///; it is independent of the contract's.
/// Version 2 (contract v26, design choice 1): the state of a request asked
/// in several model calls ([`RequestState::batches`]).
pub const REQUEST_STATE_VERSION: u32 = 2;

/// What `predict` needs of a materialized request: state that outlives the
/// run that made it. `materialize` answers it; the host takes its
/// attachments when that run finishes, holds them, and attaches them again
/// to the `start` of the `predict` run, under ids it picks for that
/// message. A version other than [`REQUEST_STATE_VERSION`] is refused by
/// name before anything of the state is read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestState {
    /// The version of this state's format, independent of the contract's.
    pub version: u32,
    /// A bytes attachment of the request's payload as JSON, as
    /// `materialize` wrote it or as the host holds it since.
    pub payload: AttachmentId,
    /// The query: a bytes attachment of a JSON [`crate::question::Question`].
    pub query: AttachmentId,
    /// A forecast (`FORECAST n TIMEFRAMES`), which the core asks as one
    /// regression per step, the window moved a span along at each (
    /// fix 21): `payload` and `query` are step 1's, and this holds every
    /// later step's, in order, empty for a forecast of one step. Absent for
    /// any other request. `predict` sends each step's payload and gives the
    /// answers back as one, each row carrying its step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast: Option<Vec<ForecastStep>>,
    /// A request of more rows than one model call scores, asked in several
    /// calls (`main`'s multi-call `predict`, design choice 1):
    /// `payload` is the first call's, and this holds every later call's, in
    /// order, each scoring the rows after the last; `predict` numbers each
    /// call's rows on from where the previous call's ended and gives the
    /// answers back as one. Absent for a request of one call; a forecast or
    /// ranking, already one call per step or candidate, is never batched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batches: Option<Vec<RequestBatch>>,
    /// A ranking (`RANK TOP k`), which the core asks as one binary question
    /// per distinct candidate, whether the entity reaches it in the window
    /// (the client's `_per_candidate`, contract v27, optional):
    /// `payload` and `query` are the first candidate's question, and this
    /// holds every later one's, in order. Absent for any other request.
    /// `predict` asks each and gives the answers back as one ranking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking: Option<Ranking>,
}

/// A ranking's request state ([`RequestState::ranking`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Ranking {
    /// How many candidates each row keeps, best first (the call's `top_k`,
    /// else the query's `TOP k`); none keeps every candidate scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// The first candidate's position among the candidates `materialize`
    /// was given (0, but where the host held the first a repeat); its
    /// question is the state's own. Each later part's position is past it,
    /// in increasing order, or `predict` refuses the state.
    pub candidate: u32,
    /// The first candidate as the result's `rankings` names it, the JSON
    /// text of its value.
    pub value: String,
    /// The question of each later candidate, in the order the candidates
    /// were named.
    pub parts: Vec<RankingPart>,
}

/// One later candidate's question of a ranking's request state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RankingPart {
    /// The candidate this question asks after: its position among the
    /// candidates `materialize` was given, its first where it was named
    /// more than once.
    pub candidate: u32,
    /// The candidate as the result's `rankings` names it: the JSON text of
    /// its value.
    pub value: String,
    /// A bytes attachment of this question's payload as JSON, as
    /// [`RequestState::payload`].
    pub payload: AttachmentId,
    /// This question: a bytes attachment of a JSON
    /// [`crate::question::Question`].
    pub query: AttachmentId,
    /// The id this question's call carries, as [`ForecastStep::request_id`];
    /// `materialize` writes none, and `predict` refuses a later candidate's
    /// question without one (`INVALID_REQUEST`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// One later call of a request asked in several ([`RequestState::batches`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestBatch {
    /// A bytes attachment of this call's payload as JSON, as
    /// [`RequestState::payload`].
    pub payload: AttachmentId,
    /// The rows this call scores.
    pub rows: u64,
    /// The id this call carries in its `metadata.request_id`, which the
    /// host draws for each call, as [`ForecastStep::request_id`];
    /// `materialize` writes none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// One later step of a forecast's request state: its number, from 2, and
/// its payload and query, as [`RequestState`]'s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ForecastStep {
    pub step: u32,
    pub payload: AttachmentId,
    pub query: AttachmentId,
    /// The id this step's call carries in its `metadata.request_id`, which
    /// the host draws for each step as it draws [`Predict::request_id`] for
    /// step 1's, one per call as the reference's client draws them (
    /// fix 24). `materialize` writes none; `predict` refuses a later step
    /// without one (`INVALID_REQUEST`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// A request the core did not materialize, as the host holds it
/// ([`Predict::held`]): its public contents only, each payload as the
/// request holds it and each question's text, with what the host was given
/// of a ranking's candidates. The core rebuilds from it what a
/// [`RequestState`] gives: a forecast's later steps numbered from 2, in
/// order; a ranking's questions named by their place among the candidates
/// held, each by the JSON text of its value, written from the candidate as
/// `materialize` writes it; the later calls of a request asked in several,
/// each scoring the rows after the last. No version applies: nothing in it
/// was written by a core.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldRequest {
    /// A bytes attachment of the first call's payload as JSON, as the
    /// request holds it: the request's own, a forecast's first step's, or a
    /// ranking's first question's.
    pub payload: AttachmentId,
    /// The first call's question: a bytes attachment of a JSON
    /// [`crate::question::Question`].
    pub query: AttachmentId,
    /// The later calls of a request asked in several, in order, as
    /// [`RequestState::batches`]. Absent for a request of one call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batches: Option<Vec<HeldCall>>,
    /// A forecast's later steps, in order, as [`RequestState::forecast`].
    /// Absent for any other request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forecast: Option<Vec<HeldPart>>,
    /// A ranking's candidates and later questions, as
    /// [`RequestState::ranking`]. Absent for any other request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking: Option<HeldRanking>,
}

/// A later call of a request held asked in several ([`HeldRequest::batches`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldCall {
    /// A bytes attachment of this call's payload as JSON.
    pub payload: AttachmentId,
    /// The id this call carries, which the host draws for each call, as
    /// [`RequestBatch::request_id`].
    pub request_id: String,
}

/// A later part of a request held asked in parts: a forecast's step or a
/// ranking's question, in order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldPart {
    /// A bytes attachment of this part's payload as JSON.
    pub payload: AttachmentId,
    /// This part's question: a bytes attachment of a JSON
    /// [`crate::question::Question`].
    pub query: AttachmentId,
    /// The id this part's call carries, as [`ForecastStep::request_id`].
    pub request_id: String,
}

/// A ranking held ([`HeldRequest::ranking`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldRanking {
    /// How many candidates each row keeps, as [`Ranking::top_k`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// The candidate each question asks after, the first question's first,
    /// one per question: a bytes attachment of a JSON list of
    /// [`GivenCandidate`]s, as [`Materialize::candidates`] gives them.
    pub candidates: AttachmentId,
    /// Each later question, in the order of the candidates.
    pub parts: Vec<HeldPart>,
}

/// Send a materialized request to the model and lay out its answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Predict {
    /// The host can route session HTTP operations. Reuse policy remains in Rust.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub supports_sessions: bool,
    /// A direct request, mutually exclusive with gathered state/held inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct: Option<crate::direct::DirectModelInput>,
    /// The request state `materialize` answered, as the host held it since;
    /// absent where the host holds a request the core did not
    /// materialize, which [`Predict::held`] gives instead. A start naming
    /// both, or neither, is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<RequestState>,
    /// Held data for saved or manually constructed requests without core state.
    /// The core rebuilds the prediction request from these payloads alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<HeldRequest>,
    /// The model id the request is sent to, as the wire names it.
    pub model: String,
    /// The id the request carries in its `metadata.request_id`. The host
    /// draws it, as the reference's client draws one for every request; the
    /// core draws nothing at random but under a seed.
    pub request_id: String,
    /// The outputs the caller asked for, by the wire's names, in order,
    /// as given (a name repeated, kept), which the core checks against the
    /// model as the client's `_prepare` does: an empty list refused
    /// (`INVALID_REQUEST`), a name the model does not produce refused
    /// (`UNSUPPORTED_REQUEST`). Empty when [`Predict::default_outputs`].
    pub outputs: Vec<String>,
    /// The caller named no outputs: the core asks the task's default ones
    /// (a regression's `prediction`, a classification's `prediction` and
    /// `probabilities`), and gives no notice of one the answer leaves out,
    /// which it gives only for outputs the caller named.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub default_outputs: bool,
    /// The inference-config keys the caller set at `materialize`, rather
    /// than left to their defaults, as the host holds them: a key the model
    /// does not read among them is refused before the call is made, the
    /// others' defaults left out of it silently.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inference_asked: Vec<String>,
    /// The model endpoint the host's transport calls, where the core writes
    /// its envelope and reads its answers (contract v28, for ):
    /// a Databricks Model Serving endpoint, by name, with the request size
    /// the caller allows it. Left out, the client's own endpoint, as
    /// before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_endpoint: Option<ModelEndpoint>,
}

/// The model endpoint a `predict`'s calls go to, as the caller configured
/// its transport ([`Predict::model_endpoint`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "endpoint", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelEndpoint {
    /// A Databricks Model Serving endpoint: its name, and the most bytes
    /// one request may take once wrapped in the endpoint's envelope
    /// (`max_request_bytes`, `CL/core/databricks_serving.py:127-148`).
    ServingEndpoint {
        name: String,
        max_request_bytes: u64,
    },
}

/// The prediction. Nothing inline grows with the result's width or the
/// endpoint's answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Predicted {
    /// An Arrow attachment, one row per answer, ordered by `row_index` as
    /// the reference's result frame orders them, whose schema
    /// names its columns in order: `row_index`, `id`, `id_as_written` where
    /// the ids are not all integers or all text (utf8: the JSON text of the
    /// reference's item value, null where there was none), `forecast_step`
    /// where an answer given as written carries one, `prediction` where an
    /// answer carries one, `prediction_as_answered` where the prediction
    /// column changed an answer (utf8: the JSON text of the reference's item
    /// value, null where there was none; present only for a regression's
    /// integer widened among doubles or a class written as a non-finite
    /// number), `probabilities` where an answer carries them, and
    /// `answer_index`, each answer's place in the endpoint's order
    /// (`sdm_request::predict::table`).
    ///
    /// Contract v26 fixes the columns ranking and forecasting add (design
    /// choice 1; written and ), after `probabilities` and
    /// before `answer_index`, each where an answer carries it: `scores`
    /// (list of float64, an item's scores in the endpoint's order),
    /// `rankings` (list of utf8, an item's rankings, each a mapping), and
    /// `quantiles` (a regression's quantiles, each named as the endpoint
    /// named it, in the order written; from contract v27, a
    /// mapping-valued field, laid out as the next paragraph says, an
    /// answer's `{}` the text `{}`, none null).
    ///
    /// A mapping-valued field (contract v27) is laid out as JSON
    /// object text in a Utf8 column, and a list of mappings as a list of
    /// those texts: a JSON object when every key is text, otherwise (a key
    /// that is a number, a boolean or null) the JSON list of its `[key,
    /// value]` pairs, as a JSON object holds no other key. Each is read
    /// from the answer as Python's `dict` reads it, keys equal as Python's
    /// are, by the one reader `sdm_wire::response::mapping`.
    ///
    /// A ranking's result (contract v27), one row per entity asked
    /// about, in place
    /// of `prediction` and `probabilities`: `rankings` (the candidates the
    /// row ranks, best first, at most `top_k`, each the JSON text of its
    /// value, as the state names it), `scores` (how sure the endpoint was
    /// of each, in the same order) and `candidates` (list of int64, each
    /// one's position among the candidates `materialize` was given, its
    /// first where it was given more than once, in the same order), which a
    /// host gives back as the outputs named in `outputs`, each candidate as
    /// the value it was given as, found by its position.
    ///
    /// Contract v27 adds, after those, `embeddings` (list of float64, an
    /// answer's embedding in the order written, null where it has none;
    /// ).
    /// Native result tables also retain scalar `sdm.answer_type` and
    /// `sdm.text_ids` schema metadata for lossless generic result merging.
    /// Ranking tables need only `sdm.text_ids` because they hold no prediction column.
    pub result: AttachmentId,
    /// The model that answered, as the endpoint names it.
    pub model: String,
    /// The endpoint's id for the call; empty for a request with no row to
    /// score, answered without a call.
    pub request_id: String,
    /// A bytes attachment of the endpoint's `metadata` object as JSON.
    pub metadata: AttachmentId,
    /// The outputs the call asked for, the task's default ones where the
    /// caller named none.
    pub outputs: Vec<String>,
    /// A ranking's candidates no question was sent for, the context sampled
    /// for each holding one answer only: each its position among the
    /// candidates `materialize` was given (of a request held, among the
    /// candidates it holds), in the order named. Empty for any other
    /// result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unscored_candidates: Vec<u32>,
}

// --- attachments ----------------------------------------------------------------

/// What each bytes attachment holds that a control message names and the
/// core reads or writes as JSON, by `<type>.<field>` of the field naming
/// it: part of the locked schema (`$defs/Attachments`, put there by
/// [`crate::schema_json`]), so a change to an attachment's shape needs a
/// version bump as a change to a control message's does. A model call's
/// body and the endpoint's answer are the endpoint's bytes, and an Arrow
/// attachment carries its own schema; neither is listed.
#[derive(JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Attachments {
    #[schemars(rename = "PrepareTimeSeries.input")]
    pub prepare_time_series_input: crate::frames::TimeSeriesOptions,
    #[schemars(rename = "DirectValue.prepare_time_series")]
    pub prepare_time_series_output: crate::frames::TimeSeriesPrepared,
    #[schemars(rename = "FeatureImportance.input")]
    pub feature_importance_input: crate::result::FeatureImportanceInput,
    #[schemars(rename = "DirectValue.feature_importance")]
    pub feature_importance_output: crate::result::FeatureImportanceOutput,
    #[schemars(rename = "PlanResultMerge.input")]
    pub plan_result_merge_input: crate::result::PlanResultMerge,
    #[schemars(rename = "DirectValue.plan_result_merge")]
    pub plan_result_merge_output: crate::result::ResultMergePlan,
    pub column_analysis: crate::columns::ColumnAnalysis,
    #[schemars(rename = "MergeResults.input")]
    pub merge_results_input: crate::result::MergeInput,
    #[schemars(rename = "ReadResultItems.input")]
    pub read_result_items_input: crate::result::ResultPart,
    pub tabular_arrow_request: crate::tabular_arrow::ArrowRequest,
    pub tabular_arrow_prediction: crate::tabular_arrow::ArrowPrediction,
    pub tabular_arrow_fit: crate::tabular_arrow::ArrowFit,
    pub tabular_arrow_score: crate::tabular_arrow::ArrowScore,
    pub tabular_arrow_materialize: crate::tabular_arrow::ArrowMaterialize,
    pub tabular_arrow_description: crate::tabular_arrow::ArrowDescription,
    pub tabular_arrow_session: crate::tabular_arrow::ArrowSession,

    #[schemars(rename = "SelectTabularRows.input")]
    pub select_tabular_rows_input: crate::tabular::SelectTabularRows,
    #[schemars(rename = "DirectValue.select_tabular_rows")]
    pub select_tabular_rows_output: crate::tabular::SelectedTabularRows,
    #[schemars(rename = "ObserveTabularMembership.input")]
    pub observe_tabular_membership_input: crate::tabular::ObserveTabularMembership,
    #[schemars(rename = "DirectValue.observe_tabular_membership")]
    pub observe_tabular_membership_output: crate::tabular::ObservedTabularMembership,
    #[schemars(rename = "DecideTabularTask.input")]
    pub decide_tabular_task_input: crate::tabular::DecideTabularTask,
    #[schemars(rename = "DirectValue.decide_tabular_task")]
    pub decide_tabular_task_output: crate::tabular::TabularTaskDecision,
    #[schemars(rename = "OrderSampledTabularRows.input")]
    pub order_sampled_tabular_rows_input: crate::tabular::OrderSampledTabularRows,
    #[schemars(rename = "DirectValue.order_sampled_tabular_rows")]
    pub order_sampled_tabular_rows_output: crate::tabular::OrderedSampledTabularRows,

    #[schemars(rename = "ExpandTabularKeys.input")]
    pub expand_tabular_keys_input: crate::tabular::ExpandTabularKeys,
    #[schemars(rename = "DirectValue.expand_tabular_keys")]
    pub expand_tabular_keys_output: crate::tabular::ExpandedTabularKeys,
    #[schemars(rename = "FilterTabularRows.input")]
    pub filter_tabular_rows_input: crate::tabular::FilterTabularRows,
    #[schemars(rename = "DirectValue.filter_tabular_rows")]
    pub filter_tabular_rows_output: crate::tabular::FilteredTabularRows,
    #[schemars(rename = "DecideTabularContext.input")]
    pub decide_tabular_context_input: crate::tabular::DecideTabularContext,
    #[schemars(rename = "DirectValue.decide_tabular_context")]
    pub decide_tabular_context_output: crate::tabular::TabularContextDecision,
    #[schemars(rename = "SampleTabularRows.input")]
    pub sample_tabular_rows_input: crate::tabular::SampleTabularRows,
    #[schemars(rename = "DirectValue.sample_tabular_rows")]
    pub sample_tabular_rows_output: crate::tabular::SampledTabularRows,

    #[schemars(rename = "DirectValue.meaning")]
    pub directvalue_meaning: crate::direct::schema::MeaningResult,
    #[schemars(rename = "ObserveDirectOutputs.input")]
    pub observedirectoutputs_input: crate::direct::native_response::NativeOutputQuery,
    #[schemars(rename = "RestoreDirectResponse.input")]
    pub restoredirectresponse_input: crate::direct::native_response::RestorationObservation,
    #[schemars(rename = "CheckDirectResponseField.input")]
    pub checkdirectresponsefield_input: crate::direct::native_response::NativeResponseField,
    #[schemars(rename = "DirectValue.checked_response_field")]
    pub directvalue_checked_response_field: crate::direct::native_response::CheckedResponseField,
    #[schemars(rename = "PreparedDirectCall.value")]
    pub prepareddirectcall_value: crate::direct::native_response::NativeDirectCall,
    #[schemars(rename = "LayoutNativeDirect.input")]
    pub layoutnativedirect_input: crate::direct::native_response::NativeLayoutInput,
    #[schemars(rename = "DirectValue.native_layout")]
    pub directvalue_native_layout: crate::direct::native_response::NativeLayoutResult,

    #[schemars(rename = "CheckDirectCell.input")]
    pub checkdirectcell_input: crate::direct::cell::DirectCellInput,
    #[schemars(rename = "CheckColumn.input")]
    pub checkcolumn_input: CheckColumn,
    #[schemars(rename = "CheckDirectOption.input")]
    pub checkdirectoption_input: crate::direct::DirectOptionObservation,
    #[schemars(rename = "ObserveDirectDtype.input")]
    pub observedirectdtype_input: crate::direct::dtype::DtypeObservation,
    #[schemars(rename = "AssembleFrameSchema.input")]
    pub assembleframeschema_input: crate::frames::AssembleFrameSchema,
    #[schemars(rename = "FrameTables.names")]
    pub frame_tables_names: Vec<String>,
    #[schemars(rename = "Labels.input")]
    pub labels_input: crate::labels::LabelsCall,
    pub static_range_input: crate::static_range::StaticRangeCall,
    pub sql_column_input: crate::sql_column::SqlColumnCall,
    pub example_input: crate::examples::ExampleCall,
    #[schemars(rename = "MaterializeFrames.input")]
    pub materialize_frames_input: crate::frames::FrameCall,
    #[schemars(rename = "ObserveDirectSchema.input")]
    pub observedirectschema_input: crate::direct::schema::SchemaObservation,
    #[schemars(rename = "DirectValue.observed_schema")]
    pub directvalue_observed_schema: crate::direct::schema::ObservedSchema,
    #[schemars(rename = "CheckDirectPreparation.input")]
    pub checkdirectpreparation_input: crate::direct::schema::PreparationObservation,
    #[schemars(rename = "ResolveDirectDtype.input")]
    pub resolvedirectdtype_input: crate::direct::dtype::DtypeResolutionObservation,
    #[schemars(rename = "DirectValue.dtype_resolution")]
    pub directvalue_dtype_resolution: crate::direct::dtype::DtypeResolution,
    #[schemars(rename = "DirectValue.dtype_declarations")]
    pub directvalue_dtype_declarations: crate::direct::DirectDtypeDeclarations,
    #[schemars(rename = "ResolveObservedTabular.input")]
    pub resolveobservedtabular_input: crate::direct::ObservedTabularInput,
    #[schemars(rename = "InspectObservedKeys.input")]
    pub inspectobservedkeys_input: crate::direct::ObservedKeyPair,
    #[schemars(rename = "EncodeDirectColumn.input")]
    pub encodedirectcolumn_input: crate::direct::DirectColumnEncoding,
    #[schemars(rename = "InferDirectColumn.input")]
    pub inferdirectcolumn_input: crate::direct::DirectHeader,
    #[schemars(rename = "InferDirectTimeStart.input")]
    pub inferdirecttimestart_input: crate::direct::DirectHeader,
    #[schemars(rename = "DirectValue.time_start")]
    pub directvalue_time_start: crate::direct::schema::TimeStart,
    #[schemars(rename = "DirectValue.encoded_column")]
    pub directvalue_encoded_column: crate::direct::EncodedDirectColumn,
    #[schemars(rename = "DirectValue.dtype_finding")]
    pub directvalue_dtype_finding: crate::direct::dtype::DtypeFinding,
    #[schemars(rename = "DirectValue.checked_cell")]
    pub directvalue_checked_cell: crate::direct::cell::CheckedDirectCell,
    #[schemars(rename = "CheckDirectShape.input")]
    pub checkdirectshape_input: crate::direct::DirectShape,
    #[schemars(rename = "PrepareDirect.input")]
    pub preparedirect_input: crate::direct::DirectPreparation,
    #[schemars(rename = "DirectValue.description")]
    pub directvalue_description: crate::direct::DirectDescription,
    #[schemars(rename = "BindDirect.input")]
    pub binddirect_input: crate::direct::DirectCallFacts,
    #[schemars(rename = "DirectValue.bound")]
    pub directvalue_bound: crate::direct::BoundDirectCall,
    #[schemars(rename = "FrameSession.input")]
    pub frame_session_input: crate::frame_session::FrameSessionInput,
    #[schemars(rename = "FrameSession.state")]
    pub frame_session_state: crate::frame_session::FrameSessionState,
    #[schemars(rename = "InspectDirectPair.input")]
    pub inspectdirectpair_input: crate::direct::TabularInput,
    #[schemars(rename = "ResolveTabular.input")]
    pub resolvetabular_input: crate::direct::TabularInput,
    #[schemars(rename = "DirectValue.resolved_tabular")]
    pub directvalue_resolved_tabular: crate::direct::ResolvedTabular,
    #[schemars(rename = "EncodeTabular.input")]
    pub encodetabular_input: crate::direct::TabularEncoding,
    #[schemars(rename = "EncodeTabularTable.input")]
    pub encodetabulartable_input: crate::direct::TabularTableEncoding,
    #[schemars(rename = "DirectValue.encoded_table")]
    pub directvalue_encoded_table: crate::direct::EncodedTabularTable,
    #[schemars(rename = "TabularSession.state")]
    pub tabularsession_state: crate::session::TabularSessionState,
    #[schemars(rename = "CountTabularSessionOverlap.input")]
    pub count_tabular_session_overlap_input: crate::session::CountTabularSessionOverlap,
    #[schemars(rename = "DirectValue.session_overlap")]
    pub directvalue_session_overlap: crate::session::TabularSessionOverlap,
    #[schemars(rename = "DirectValue.session_id_selection")]
    pub directvalue_session_id_selection: crate::session::SessionIdSelection,
    #[schemars(rename = "DirectValue.session_question_difference")]
    pub directvalue_session_question_difference: crate::session::SessionQuestionDifference,
    #[schemars(rename = "DirectValue.session_reply")]
    pub directvalue_session_reply: crate::session::SessionTransportReply,
    #[schemars(rename = "DirectValue.session_keys")]
    pub directvalue_session_keys: crate::session::SessionKeys,
    #[schemars(rename = "PrepareTabularFit.holdout")]
    pub prepare_tabular_fit_holdout: crate::session::TabularHoldout,
    #[schemars(rename = "DirectValue.prepared_score")]
    pub directvalue_prepared_score: crate::session::PreparedTabularScore,
    #[schemars(rename = "DirectValue.prepared_fit")]
    pub directvalue_prepared_fit: crate::session::PreparedTabularFit,
    #[schemars(rename = "SendTabularSession.input")]
    pub send_tabular_session_input: crate::session::SendTabularSession,
    #[schemars(rename = "PrepareTabularScore.input")]
    pub prepare_tabular_score_input: crate::session::PrepareTabularScore,
    #[schemars(rename = "CheckTabularSessionReply.input")]
    pub check_tabular_session_reply_input: crate::session::SessionIdObservation,
    #[schemars(rename = "CheckTabularSessionQuestion.input")]
    pub check_tabular_session_question_input: crate::session::CheckTabularSessionQuestion,
    #[schemars(rename = "AcceptTabularSession.input")]
    pub accept_tabular_session_input: crate::session::AcceptTabularSession,
    #[schemars(rename = "PrepareTabularFit.input")]
    pub prepare_tabular_fit_input: crate::session::PrepareTabularFit,
    #[schemars(rename = "CloseTabularSession.input")]
    pub closetabularsession_input: crate::session::TabularSessionState,
    #[schemars(rename = "DirectValue.session_state")]
    pub directvalue_session_state: crate::session::TabularSessionState,
    #[schemars(rename = "DirectValue.encoded")]
    pub directvalue_encoded: crate::direct::EncodedDirectBody,
    #[schemars(rename = "Predict.direct.input")]
    pub predict_direct_input: crate::direct::DirectPrediction,
    #[schemars(rename = "DecodedDirectResponse.value")]
    pub decodeddirectresponse_value: crate::direct::DirectResponseData,
    #[schemars(rename = "DirectResponseData.rows")]
    pub directresponsedata_rows: Vec<crate::direct::DecodedDirectRow>,
    #[schemars(rename = "CheckDirectRows.input")]
    pub checkdirectrows_input: crate::direct::DirectRowsInput,
    #[schemars(rename = "DirectValue.checked_rows")]
    pub directvalue_checked_rows: crate::direct::CheckedDirectRows,
    #[schemars(rename = "InterpretDirectJson.input")]
    pub interpretdirectjson_input: crate::direct::DirectJsonInput,
    #[schemars(rename = "DirectValue.interpreted")]
    pub directvalue_interpreted: crate::direct::InterpretedDirectRow,
    #[schemars(rename = "SelectDirectMember.input")]
    pub selectdirectmember_input: crate::direct::DirectMemberInput,
    #[schemars(rename = "DirectValue.member")]
    pub directvalue_member: crate::direct::SelectedDirectMember,
    #[schemars(rename = "AttributeDirectRow.input")]
    pub attributedirectrow_input: crate::direct::DirectAttributionInput,
    #[schemars(rename = "DirectValue.attributed")]
    pub directvalue_attributed: crate::direct::AttributedDirectRow,
    #[schemars(rename = "DecodeDirectResponse.input")]
    pub decodedirectresponse_input: crate::direct::DirectDecodeInput,
    #[schemars(rename = "LayoutDirect.input")]
    pub layoutdirect_input: crate::direct::DirectLayoutInput,

    #[schemars(rename = "ValidateQuery.query")]
    pub validate_query_query: crate::question::Question,
    #[schemars(rename = "ValidateQuery.schema")]
    pub validate_query_schema: HeldSchema,
    #[schemars(rename = "DescribeSource.source")]
    pub describe_source_source: SourceSpec,
    #[schemars(rename = "DescribedSource.description")]
    pub described_source_description: SourceDescription,
    #[schemars(rename = "EditSchema.schema")]
    pub edit_schema_schema: HeldSchema,
    #[schemars(rename = "EditSchema.edit")]
    pub edit_schema_edit: SchemaEdit,
    #[schemars(rename = "EditSchema.context")]
    pub edit_schema_context: SchemaEditContext,
    #[schemars(rename = "SchemaEdited.schema")]
    pub schema_edited_schema: HeldSchema,
    #[schemars(rename = "Materialize.schema")]
    pub materialize_schema: HeldSchema,
    #[schemars(rename = "Materialize.query")]
    pub materialize_query: crate::question::Question,
    #[schemars(rename = "Materialize.values")]
    pub materialize_values: CallValues,
    #[schemars(rename = "Materialize.candidates")]
    pub materialize_candidates: Vec<GivenCandidate>,
    #[schemars(rename = "SamplerState.memo")]
    pub sampler_state_memo: SamplerMemo,
    #[schemars(rename = "RequestState.payload")]
    pub request_state_payload: StatePayload,
    #[schemars(rename = "RequestState.query")]
    pub request_state_query: crate::question::Question,
    #[schemars(rename = "ForecastStep.payload")]
    pub forecast_step_payload: StatePayload,
    #[schemars(rename = "ForecastStep.query")]
    pub forecast_step_query: crate::question::Question,
    #[schemars(rename = "RequestBatch.payload")]
    pub request_batch_payload: StatePayload,
    #[schemars(rename = "RankingPart.payload")]
    pub ranking_part_payload: StatePayload,
    #[schemars(rename = "RankingPart.query")]
    pub ranking_part_query: crate::question::Question,
    #[schemars(rename = "HeldRequest.payload")]
    pub held_request_payload: StatePayload,
    #[schemars(rename = "HeldRequest.query")]
    pub held_request_query: crate::question::Question,
    #[schemars(rename = "HeldCall.payload")]
    pub held_call_payload: StatePayload,
    #[schemars(rename = "HeldPart.payload")]
    pub held_part_payload: StatePayload,
    #[schemars(rename = "HeldPart.query")]
    pub held_part_query: crate::question::Question,
    #[schemars(rename = "HeldRanking.candidates")]
    pub held_ranking_candidates: Vec<GivenCandidate>,
    #[schemars(rename = "Predicted.metadata")]
    pub predicted_metadata: EndpointMetadata,
}

/// [`RequestState`]'s payload: the prediction request as JSON, as
/// `materialize` writes it (`sdm_request::payload`) and `predict` reads it
/// (`sdm_request::predict`), at the state's version, which the schema
/// records as `x-request-state-version`.
///
/// Its definition is the schema `sdm-wire`'s typed payload
/// (`sdm_wire::payload::StatePayload`, which the writer serializes)
/// derives, committed as `schema/state-payload.json` and embedded here
/// ([`STATE_PAYLOAD_SCHEMA`]); `sdm-wire`'s `tests/state_payload_schema.rs`
/// holds the file to what the types generate, so the payload has one
/// definition and a change to it fails the lock until the version moves
///. What is fixed is closed (every object whose keys
/// the format names refuses a key it does not name) and what is open is the
/// data (the tables named by the source, and each row's cells).
/// `sdm-request`'s tests hold the payload its producer builds, and
/// `sdm-testkit`'s the payload of every case `rust-host` materializes, to
/// this definition.
pub struct StatePayload;

/// The schema `sdm-wire`'s typed payload derives, as committed.
pub const STATE_PAYLOAD_SCHEMA: &str = include_str!("../schema/state-payload.json");

impl JsonSchema for StatePayload {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "StatePayload".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let mut payload: serde_json::Value = serde_json::from_str(STATE_PAYLOAD_SCHEMA)
            .expect("the committed state payload schema is JSON");
        payload["x-request-state-version"] = serde_json::json!(REQUEST_STATE_VERSION);
        schemars::Schema::try_from(payload).expect("the state payload's schema is an object")
    }
}

/// [`Materialize`]'s `values`: the call's option values, a JSON object of
/// the options' names and the values given, read with `sdm-wire`'s bounded
/// reader.
pub struct CallValues;

impl JsonSchema for CallValues {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "CallValues".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "object" })
    }
}

/// [`Predicted`]'s metadata: the endpoint's `metadata` object, as it gave
/// it.
pub struct EndpointMetadata;

impl JsonSchema for EndpointMetadata {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "EndpointMetadata".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "object" })
    }
}
