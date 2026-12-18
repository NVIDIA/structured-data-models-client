// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `materialize`: a query over a described source, to the payload of its
//! prediction request, as the reference's materializer gathers it through
//! its relational engine (`KumoRelational._get_task_table`, then
//! `materialize_task`) over DuckDB.
//!
//! The steps are the reference's, in its order, one data request for each
//! statement it runs (design, row): the source's indexes, for the
//! sampler's "Missing N indices" warning, when a key or foreign key is not
//! one the source enforces and the provider declares index advice;
//! the time bounds of the aggregated tables, or of every table
//! with a time column for a static query; the reservoir sample of the
//! entity table (`sample_entities`), with the entity table's columns the
//! query reads; for each aggregated table, the windowed rows each
//! example's labels aggregate (`neighbors` with a window, `_by_time`);
//! the entity rows of every example (`lookup`); and then the subgraph,
//! walked hop by hop as the reference walks it ([`crate::subgraph`]: the
//! keys each table's rows refer to looked up, the latest rows referring to
//! them read, `_by_fkey`, nulls placed as the provider declares its source
//! places them). The examples' order is numpy's (`sdm_engine::random`), the
//! labels the reference executor's (`sdm_engine::labels`, over the fetched
//! Arrow; a window's months by `sdm_engine::time::offset`),
//! the payload the engine's layout (`sdm_request::payload`).
//!
//! What the reference's sampler reads once and keeps, the index check and
//! the time bounds, a run reads only where the memo its host hands back
//! does not hold it: the run keeps what it read in a memo it
//! leaves the host, done or failed (`Asker::keep`), and the core holds no
//! state across runs. The coverage warning, which the reference gives once
//! in a process, is given on every run that meets it, and once in a process
//! by the host ([`ONCE_PER_PROCESS`]).
//!
//! It labels, for each entity of a table that refers to no other, a
//! windowed `SUM`, `COUNT`, `AVG`, `MIN` or `MAX` of a table referring to
//! it, a comparison of one with a number or `NULL` (binary), or a column
//! of the entity's own row (static: multiclass or regression);
//! every target the query's validation lets through for the
//! relational model: an aggregation of the rows a filter keeps (`WHERE`), a
//! comparison or `IN` of any column with constants of its type, and `NOT`,
//! `AND` and `OR` of them (binary), each table aggregated read once over
//! the window its aggregations span together;
//! it materializes each of those tasks' requests, with the
//! client's rules the core holds (design, "Host-held semantics"): the run
//! mode the context size selects (a fast run of 1,000 examples and two
//! hops of 32 neighbors, or a best run of 10,000 and 64), the context
//! narrowed to the size asked, the hops the options ask bounded, the
//! entity count, the reserved names, the statistic, the inference
//! options, a static target's columns kept out of what is read and sent,
//! the payload's layout ([`sdm_request::payload`]), and the notices of what the request leaves
//! out, each a code and fields the host words; and it refuses with
//! `UNSUPPORTED_REQUEST` naming the rule ([`sdm_engine::not_yet`]) every
//! input whose request takes a rule it does not port yet (register entry
//! P1B-3), and the requests and policies it needs of its provider before
//! anything is fetched.

mod clock;
mod composite;
mod coverage;
mod date_keys;
pub(crate) mod derived;
pub(crate) mod examples;
mod filter_values;
pub(crate) mod frames;
mod identity;
pub(crate) mod label_query;
mod lookups;
mod nested;
mod path;
mod pushdown;
mod reach;
mod relationships;
mod routes;
pub(crate) mod static_range;
mod target_integrity;
mod values;

use sdm_contract::question::Question;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, RecordBatch, TimestampNanosecondArray, UInt32Array};
use arrow_schema::{DataType, TimeUnit as ArrowUnit};
use sdm_contract::catalog::{CatalogAnswer, IndexCoverage};
use sdm_contract::data::{
    AttachmentId, BATCH_COLUMN, DataRequest, DescribePart, Filter, IndexAdvice, KeySet,
    MATCHES_COLUMN, NullOrder, OptionalRequest, ProviderChoice, SEED_STORED_TIME, TableColumn,
    TextTimes,
};
use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::ops::{
    ColumnRef, ForecastStep, Materialized, MemoBounds, MemoRows, MemoStoredTime, OperationResult,
    ProfileName, ProfileSpec, QueryFacts, RequestBatch, RequestState, SamplerMemo, Seed,
    SourceDescription,
};
use sdm_contract::ops::{ContextReport, ContextStop, PredictionWindow};
use sdm_contract::ops::{Dtype, Stype};
use sdm_contract::plan::{JoinPath, PathKey, Plan, Use};
use sdm_contract::pql::{
    Aggregation, CheckedQuery, ConditionOp, NodeKind, NodeType, PqlLiteral, PqlNode,
};
use sdm_contract::{
    ColumnType, CoreError, CoreWarning, Detail, Field, HostFacts, Scalar, Sentence, Unit,
    WarningCode,
};
use sdm_engine::graph::{Graph, Table};
use sdm_engine::keys;
use sdm_engine::labels;
use sdm_engine::not_yet;
use sdm_engine::random::{Entropy, default_rng};
use sdm_engine::sample::{self, SEED_END, SEED_START};
use sdm_engine::time::Instant;
use sdm_engine::time::offset::{Offset, timeframe};
use sdm_engine::time::text::{Reader, Unread};
use sdm_request::options::{self, AskedAnchor, AskedSeed, Kind as Task};
use sdm_request::payload::{self, Sampled};

use crate::describe::{ask, describe};
use crate::pql::exists;
use crate::profiles::{Profile, Rule};
use crate::run::{ArrowData, Asker, Attachment, Budget, internal};

/// The warning that indices the sampler's reads would use are missing.
pub const MISSING_INDICES: &str = WarningCode::MissingIndices.as_str();
/// The warning that a large entity table gave fewer than half the context
/// examples asked for, which the reference gives once in a process
/// (`_coverage_warned`).
pub const CONTEXT_COVERAGE: &str = WarningCode::ContextCoverage.as_str();

/// The warnings the reference gives once in a process: a host gives each
/// once in its process, `sdm-host` for every binding, so
/// the core, which holds no state across runs, gives it on every run that
/// meets it.
pub const ONCE_PER_PROCESS: &[&str] = &[CONTEXT_COVERAGE];

/// The notice that the default run mode gathered as many context examples
/// as it takes (the client's `_warn_of_a_context_the_default_mode_capped`).
pub const CONTEXT_CAPPED: &str = WarningCode::ContextCapped.as_str();
/// The notice that tables of the schema no relationship connects to the
/// entity table are not in the request (`_warn_of_tables_left_out`).
pub const TABLES_UNLINKED: &str = WarningCode::TablesUnlinked.as_str();
/// The notice that tables linked into the schema were reached by no row
/// the sampler read (`_warn_of_tables_left_out`).
pub const TABLES_UNREACHED: &str = WarningCode::TablesUnreached.as_str();
/// The notice that columns of a meaning the model does not read are left
/// out of the request (`_warn_of_columns_the_model_does_not_read`).
pub const COLUMNS_UNREAD: &str = WarningCode::ColumnsUnread.as_str();
/// The notice that context examples answering the question were taken out
/// (`_drop_context_that_answers_the_question`).
pub const CONTEXT_ANSWERS: &str = WarningCode::ContextAnswers.as_str();
/// The seed the reference samples with when none is given.
const DEFAULT_SEED: u128 = 42;
/// How many times as many candidates as examples a run tries
/// (`max_pq_iterations`' default).
const ITERATIONS: usize = 10;
/// How many examples the reference labels at once, stopping once it has
/// the run mode's (`_sample_target_set`'s `batch_size`): the first batch
/// holds every example a context takes whenever all of it is labelled.
const LABEL_BATCH: usize = 10_000;
/// `pd.Timestamp.max` and `min`, in nanoseconds: the bounds of a table
/// whose time column holds no value.
const TIME_MAX: i64 = i64::MAX;
const TIME_MIN: i64 = -i64::MAX;
const DAY_NS: i128 = 86_400_000_000_000;
/// The version of [`RequestState`]'s format this build writes: the
/// contract's, which `predict` reads.
pub use sdm_contract::ops::REQUEST_STATE_VERSION;

/// What a `materialize` start gives its body.
#[derive(Clone)]
pub(crate) struct Inputs {
    // Decomposed requests check the original filters once. A generated
    // candidate predicate must not reject a valid but unobserved candidate.
    pub(crate) filters: Option<filter_values::Checks>,
    pub candidate_prediction: Option<sdm_contract::ops::CandidatePrediction>,
    pub frames: Option<frames::FrameGraph>,
    pub description: SourceDescription,
    pub query: Question,
    pub indices: Option<ArrowData>,
    pub context_indices: Option<ArrowData>,
    /// The rows a ranking is over (`Materialize.candidates`), as the host
    /// gave them.
    pub candidates: Option<Vec<sdm_contract::ops::GivenCandidate>>,
    pub anchor_time: Option<Scalar>,
    pub seed: Option<Seed>,
    pub unseeded: bool,
    pub anchor_entity: bool,
    /// The call's option values (`Materialize.values`), as read.
    pub values: Option<sdm_wire::json::Value>,
    pub options: Vec<String>,
    /// The most steps a forecast is asked as (`Materialize.most_parts`).
    pub most_parts: Option<u32>,
    pub facts: HostFacts,
    /// The zones the run resolves names with: the host's local zone, which
    /// places a date literal's two-digit year (`pql::local_year`).
    pub zones: Arc<dyn sdm_engine::time::Zones>,
    /// The memo the host handed back, made under this provider and
    /// description.
    pub memo: Option<SamplerMemo>,
    /// The fingerprint of this provider and description ([`fingerprint`]).
    pub source: String,
    /// The schema as the host holds it, where the run reads its tables once
    /// the request's inputs are checked (`describe::initialize`): every
    /// table of a source as it stands at this run, or
    /// a host provider's columns that hold no facts; `description` is read
    /// until then by the columns' facts, or data types where they hold
    /// none.
    pub pending: Option<sdm_contract::ops::HeldSchema>,
    /// The data type names the host gave its columns, which the
    /// request's checks before the source is read take, as the reference's
    /// `check_consistent` reads the caller's schema.
    pub types: sdm_schema::assemble::HostTypes,
    /// The test-only `labels` operation's run: it finishes with the
    /// context's labels, before anything of the task's layout is read.
    #[cfg(feature = "test-ops")]
    pub labels_only: bool,
}

impl Inputs {
    pub(crate) fn next_part(&mut self) -> Self {
        let part = self.clone();
        self.filters = Some(Default::default());
        part
    }
}

/// The fingerprint a sampler memo is made under: FNV-1a, as sixteen hex
/// digits, over the JSON of what the memo's reads depend on, the provider
/// and, of each table, its name, source name, key, time column and which
/// columns the source keeps unique, and the links (the index check reads
/// those, the time bounds the table and its time column). A host keeps a
/// materializer's memo for that materializer; this only keeps a memo of
/// another source, or of a schema whose keys, links or time columns were
/// edited since, from being read, the threat being honest drift, not a
/// forger. A column's type or meaning edited is not in it: the reference's
/// sampler, built once, keeps what it read across such an edit too.
pub fn fingerprint(
    provider: &ProviderChoice,
    description: &SourceDescription,
) -> Result<String, CoreError> {
    let tables: Vec<_> = description
        .tables
        .iter()
        .map(|t| {
            let unique: Vec<&str> = t
                .columns
                .iter()
                .filter(|c| c.unique)
                .map(|c| c.name.as_str())
                .collect();
            (&t.name, &t.source, &t.primary_key, &t.time_column, unique)
        })
        .collect();
    let text = serde_json::to_vec(&(provider, tables, &description.links))
        .map_err(|_| internal("a description does not serialize"))?;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(format!("{hash:016x}"))
}

/// Refuses a sampler memo no run left, naming `sampler_state`, before
/// anything of it is used: one naming a table's bounds twice, or bounds no
/// read gives (a smallest time after the largest, or one of the two
/// missing without the other: a time column holding no time gives
/// neither); or one holding bounds or stored times with the index check
/// not made, which every run makes before it reads either (M6).
pub fn check_memo(memo: &SamplerMemo) -> Result<(), CoreError> {
    let mut tables = BTreeSet::new();
    let read = !memo.bounds.is_empty() || !memo.stored_times.is_empty();
    let sound = (memo.indexes_checked || !read)
        && memo.bounds.iter().all(|b| {
            tables.insert(&b.table)
                && match (b.min, b.max) {
                    (Some(min), Some(max)) => min <= max,
                    (None, None) => true,
                    _ => false,
                }
        });
    let mut spelled = BTreeSet::new();
    if sound && memo.stored_times.iter().all(|s| spelled.insert(&s.table)) {
        return Ok(());
    }
    Err(invalid(
        Sentence::SamplerStateUnread,
        "the sampler state is not one a run left",
        "sampler_state",
    ))
}

/// `error`, said of the forecast's step it happened in, `step` of `steps`
/// (`forecast_step`, `forecast_steps`): with the remedy of asking for fewer
/// steps where the step's window outran the data (`window_outran_the_data`),
/// as the client says each part's refusal (`about_the_part`, fix 2).
pub(crate) fn in_step(error: CoreError, step: u32, steps: u32) -> CoreError {
    let outran =
        error.fields.get("window_outran_the_data") == Some(&Detail::Scalar(Scalar::Bool(true)));
    error
        .with_field("forecast_step", Detail::Scalar(Scalar::UInt32(step)))
        .with_field("forecast_steps", Detail::Scalar(Scalar::UInt32(steps)))
        .in_part(if outran {
            Sentence::PartForecastStepOutran
        } else {
            Sentence::PartForecastStep
        })
}

fn invalid(sentence: Sentence, message: &str, field: &str) -> CoreError {
    CoreError::new(sentence, message).with_field("field", Detail::text(field))
}

fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

/// A seed's value as decimal text, `-` before a negative one, of any size,
/// for the host's words.
pub(crate) fn seed_text(seed: Option<&Seed>) -> String {
    let Some(seed) = seed else {
        return String::new();
    };
    // Each hexadecimal digit into a little-endian vector of decimal digits.
    let mut digits: Vec<u8> = vec![0];
    for hex in seed.magnitude_hex().chars() {
        let mut carry = hex.to_digit(16).unwrap_or(0);
        for digit in &mut digits {
            let value = u32::from(*digit) * 16 + carry;
            *digit = (value % 10) as u8;
            carry = value / 10;
        }
        while carry > 0 {
            digits.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    while digits.len() > 1 && digits.last() == Some(&0) {
        digits.pop();
    }
    let text: String = digits.iter().rev().map(|d| char::from(b'0' + d)).collect();
    if seed.is_negative() && text != "0" {
        format!("-{text}")
    } else {
        text
    }
}

/// The scalar a sample's seed travels as: as exact as the integer is, the
/// narrowest of `u64` and a 38-digit decimal that holds it.
pub fn seed_scalar(seed: &Seed) -> Result<Scalar, CoreError> {
    let value = seed
        .to_u128()
        .filter(|v| *v < 10_u128.pow(38))
        .ok_or_else(|| not_yet("seed_size"))?;
    Ok(match u64::try_from(value) {
        Ok(small) => Scalar::UInt64(small),
        Err(_) => Scalar::Decimal128 {
            precision: 38,
            scale: 0,
            value: value as i128,
        },
    })
}

/// A windowed aggregation of a table referring to the entity's.
#[derive(Debug, Clone)]
struct Windowed {
    /// None for the explicit list-valued Shape::Links path, and for an
    /// aggregation that picks one row's value ([`Windowed::pick`]).
    aggregation: Option<labels::Aggregation>,
    /// `FIRST`, `LAST`, and `MIN` and `MAX` of a column that is not
    /// numerical: the value of the one row of the window it picks, a
    /// column of the examples ([`Groups::edges`](labels::Groups::edges)).
    pick: Option<labels::Pick>,
    /// The aggregated table, and its column; none for the table's `*`.
    table: String,
    /// The path its rows follow to the entity's table, as the query's
    /// plan holds it (`routes-in-any-direction.md`).
    path: JoinPath,
    column: Option<String>,
    /// The condition choosing the rows aggregated (`WHERE`), over the
    /// table's columns: a [`Shape`] whose columns are the table's.
    filter: Option<Box<Shape>>,
    /// The window's ends, as offsets from each example's anchor; no start
    /// for a window open to the past (`-INF`).
    start: Option<Offset>,
    end: Offset,
    /// Each "some row" test its filter holds: a column of the aggregated
    /// rows read as whether some row of another table, many of whose rows
    /// one aggregated row reaches, meets a condition (`one-row-links.md`).
    exists: Vec<Exists>,
}

/// One "some row" test of an aggregation's filter: the hidden column of
/// the aggregated rows it is read into, the reference whose path reaches
/// the other table, and the condition some reached row meets, over that
/// table's own columns.
#[derive(Debug, Clone)]
struct Exists {
    name: String,
    reference: usize,
    met: Shape,
}

/// What a condition tests its operand against.
#[derive(Debug, Clone)]
enum Test {
    /// `op constant`; no constant is `NULL`.
    Compare(labels::RelOp, Option<labels::Constant>),
    /// `IN (constants)`.
    In(Vec<labels::Constant>),
    Text(labels::TextOp, String),
}

/// What a query predicts, in the shapes this build labels.
#[derive(Debug, Clone)]
enum Shape {
    /// A column of the entity's own row: a static target, or a condition's
    /// operand; in a filter, a column of the rows aggregated.
    Column(String),
    Aggregated(Windowed),
    /// Frame-only list-valued target.
    Links(Windowed),
    /// A column or an aggregation tested.
    Condition {
        target: Box<Shape>,
        test: Test,
    },
    Not(Box<Shape>),
    Both {
        op: labels::BoolOp,
        left: Box<Shape>,
        right: Box<Shape>,
    },
}

impl Shape {
    /// Visit every path, including paths inside nested filters.
    fn visit_windows_mut(&mut self, visit: &mut impl FnMut(&mut Windowed)) {
        match self {
            Shape::Column(_) => {}
            Shape::Aggregated(windowed) | Shape::Links(windowed) => {
                visit(windowed);
                if let Some(filter) = &mut windowed.filter {
                    filter.visit_windows_mut(visit);
                }
            }
            Shape::Condition { target, .. } | Shape::Not(target) => target.visit_windows_mut(visit),
            Shape::Both { left, right, .. } => {
                left.visit_windows_mut(visit);
                right.visit_windows_mut(visit);
            }
        }
    }

    /// Windows in this row scope; nested filters are read in their own scope.
    fn windowed<'a>(&'a self, into: &mut Vec<&'a Windowed>) {
        match self {
            Shape::Column(_) => {}
            Shape::Aggregated(windowed) | Shape::Links(windowed) => into.push(windowed),
            Shape::Condition { target, .. } | Shape::Not(target) => target.windowed(into),
            Shape::Both { left, right, .. } => {
                left.windowed(into);
                right.windowed(into);
            }
        }
    }

    /// The entity table's columns the target reads outside its
    /// aggregations (`get_exclude_cols_dict`'s).
    fn entity_columns(&self, into: &mut BTreeSet<String>) {
        match self {
            Shape::Column(column) => {
                into.insert(column.clone());
            }
            Shape::Aggregated(_) | Shape::Links(_) => {}
            Shape::Condition { target, .. } | Shape::Not(target) => target.entity_columns(into),
            Shape::Both { left, right, .. } => {
                left.entity_columns(into);
                right.entity_columns(into);
            }
        }
    }
}

/// A request's labels retain their actual scalar or list representation.
enum PreparedLabels {
    Scalar(labels::Labels),
    Links(Vec<Vec<sdm_engine::frame_labels::LinkValue>>),
}
impl PreparedLabels {
    fn kept(self, keep: &[bool]) -> Self {
        match self {
            Self::Scalar(values) => Self::Scalar(values.kept(keep)),
            Self::Links(values) => Self::Links(
                values
                    .iter()
                    .zip(keep)
                    .filter(|(_, keep)| **keep)
                    .map(|(v, _)| v.clone())
                    .collect(),
            ),
        }
    }
    fn truncated(self, count: usize) -> Self {
        match self {
            Self::Scalar(values) => Self::Scalar(values.truncated(count)),
            Self::Links(values) => Self::Links(values.iter().take(count).cloned().collect()),
        }
    }
}
struct PreparedLabelled {
    mask: Vec<bool>,
    labels: PreparedLabels,
    /// How many examples the entity filter and the assumption kept, label
    /// or none: all of them where there is neither.
    passed: usize,
    /// Why the examples without a label have none.
    losses: Losses,
}

/// How many examples of a draw were left without a label, by why: the
/// target's path reaches no row from the entity (a link on the way, from
/// the entity's side up to a parent, is null or names no row); the target
/// has no answer in the example's window, or the entity's key no value;
/// or the query's conditions (the entity filter, the assumption) do not
/// hold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Losses {
    unreached: usize,
    unanswered: usize,
    filtered: usize,
}

/// The parts of a validated query this build materializes.
struct Asked {
    entity_table: String,
    entity_column: String,
    target: Shape,
    /// The window the target's aggregations span together, merged as the
    /// query's validation merges them (`target_ast.date_offset_range`);
    /// none for a static target.
    range: Option<sdm_contract::pql::Window>,
    task: Task,
    /// The conditions that choose the examples, each over the entity's row
    /// and its windowed aggregations: the entity filter (`WHERE`), then
    /// the assumption (`ASSUMING`), and-ed into the examples' mask as the
    /// reference's executor and-s them (`execute`).
    choosing: Vec<Shape>,
}

impl Asked {
    /// The windowed aggregations the labels read, in the order the
    /// reference's sampler meets them (`_get_query_time_offset_dict`): the
    /// target's, then the entity filter's, then the assumption's.
    fn every_windowed(&self) -> Vec<&Windowed> {
        let mut windows = Vec::new();
        self.target.windowed(&mut windows);
        for shape in &self.choosing {
            shape.windowed(&mut windows);
        }
        windows
    }
}

fn column_of(node: &PqlNode) -> Option<&ColumnRef> {
    match &node.kind {
        NodeKind::Column { column } => Some(column),
        _ => None,
    }
}

/// The entity's WHERE condition selects context independently of scored IDs.
fn entity_selection(query: &CheckedQuery) -> Result<(&ColumnRef, Option<&PqlNode>), CoreError> {
    // The entity column, or the column a filter chooses the examples of
    // (`execute_filter` over the entity's row and its aggregations).
    Ok(match &query.entity.kind {
        NodeKind::Filter { target, condition } => (
            column_of(target).ok_or_else(|| invariant(Invariant::EntityIsColumn))?,
            Some(condition.as_ref()),
        ),
        _ => (
            column_of(&query.entity).ok_or_else(|| invariant(Invariant::EntityIsColumn))?,
            None,
        ),
    })
}

fn asked(query: &CheckedQuery, plan: &Plan) -> Result<Asked, CoreError> {
    if query.problem_type.is_some() || query.num_forecasts != 1 || query.top_k.is_some() {
        return Err(not_yet("problem_type"));
    }
    let (entity, filter) = entity_selection(query)?;
    let operand = |node: &PqlNode| shape(node, &entity.table, plan);
    let choosing = filter
        .map(|condition| entity_filter_shape(condition, &entity.table, plan))
        .into_iter()
        .chain(
            query
                .assuming
                .as_ref()
                .map(|condition| condition_shape(condition, &operand)),
        )
        .collect::<Result<Vec<_>, _>>()?;
    let target = target_shape(&query.target, &entity.table, plan)?;
    let task = match &target {
        Shape::Condition { .. } | Shape::Not(_) | Shape::Both { .. } => Task::Binary,
        // A picked value of a category or an ID is one of its values.
        Shape::Aggregated(Windowed { pick: Some(_), .. }) => match query.target.stype {
            Some(Stype::Id | Stype::Categorical) => Task::Multiclass,
            Some(Stype::Numerical) => Task::Regression,
            _ => return Err(not_yet("target_stype")),
        },
        // `MIN` or `MAX` of an ID stored as numbers is one of its values;
        // of a category stored as numbers, still a number (Q7,
        // `aggregation-types.md`).
        Shape::Aggregated(Windowed {
            aggregation: Some(labels::Aggregation::Min | labels::Aggregation::Max),
            ..
        }) if query.target.stype == Some(Stype::Id) => Task::Multiclass,
        Shape::Aggregated(_) | Shape::Links(_) => Task::Regression,
        Shape::Column(_) => match query.target.stype {
            Some(Stype::Id | Stype::Categorical) => Task::Multiclass,
            Some(Stype::Numerical) => Task::Regression,
            // The reference raises `NotImplementedError` here.
            _ => return Err(not_yet("target_stype")),
        },
    };
    let mut windows = Vec::new();
    target.windowed(&mut windows);
    let range = match (windows.is_empty(), query.target.range) {
        (true, _) => None,
        (false, Some(range)) => Some(range),
        (false, None) => return Err(internal("a windowed target spans no window")),
    };
    Ok(Asked {
        entity_table: entity.table.clone(),
        entity_column: entity.column.clone(),
        target,
        range,
        task,
        choosing,
    })
}

fn literals(literal: &PqlLiteral) -> Vec<&PqlLiteral> {
    match literal {
        PqlLiteral::Array { items } => items
            .iter()
            .filter_map(|item| match &item.kind {
                NodeKind::Constant { literal } => Some(literal),
                _ => None,
            })
            .collect(),
        one => vec![one],
    }
}

/// Leave key conversion to the same exact cast used for caller-supplied IDs.
/// In particular, a decimal ID must never take a detour through f64.
fn query_indices(named: Option<&PqlNode>) -> Result<(ArrayRef, bool), CoreError> {
    let absent = || invalid(Sentence::IndicesAbsent, "no entities to score", "indices");
    let Some(NodeKind::Condition { value, .. }) = named.map(|n| &n.kind) else {
        return Err(absent());
    };
    let NodeKind::Constant { literal } = &value.kind else {
        return Err(absent());
    };
    let ids = literals(literal);
    if ids.is_empty() {
        return Err(absent());
    }
    let values = ids.iter().map(|item| match item {
        PqlLiteral::Int { value } | PqlLiteral::String { value } => Some(value.as_str()),
        PqlLiteral::Float { text } | PqlLiteral::Time { text, .. } => Some(text.as_str()),
        PqlLiteral::Bool { value } => Some(if *value { "true" } else { "false" }),
        _ => None,
    });
    let decimal = ids.iter().any(|v| matches!(v, PqlLiteral::Float { .. }));
    Ok((
        Arc::new(arrow_array::StringArray::from_iter(values)),
        decimal,
    ))
}

/// `indices` narrowed to the entities `named`, the condition of
/// `FOR t.c IN (...)` or `FOR t.c = v`, names (D6, owner, 3 Dec): each
/// compared as the entity key's type `key` reads it, a listed value that
/// is no key naming none. The indices left out are said
/// (`IndicesOutsideList`); none left is refused (`IndicesNoneListed`).
fn listed_indices(
    asker: &Asker,
    named: &PqlNode,
    indices: ArrayRef,
    originals: &mut ArrayRef,
    key: &DataType,
    entity: &Table,
    to_key: impl Fn(&ArrayRef) -> Result<ArrayRef, CoreError>,
) -> Result<ArrayRef, CoreError> {
    let NodeKind::Condition {
        target, op, value, ..
    } = &named.kind
    else {
        return Ok(indices);
    };
    let (Some(column), NodeKind::Constant { literal }) = (column_of(target), &value.kind) else {
        return Ok(indices);
    };
    let listed = literals(literal);
    let written = |literal: &PqlLiteral| match literal {
        PqlLiteral::Null => "NULL".to_owned(),
        PqlLiteral::Bool { value } => value.to_string(),
        PqlLiteral::Int { value } => value.clone(),
        PqlLiteral::Float { text } | PqlLiteral::Time { text, .. } => text.clone(),
        PqlLiteral::String { value } => format!("'{}'", value.replace('\'', "\\'")),
        PqlLiteral::Array { .. } => String::new(),
    };
    let original_column = crate::folding::folded_from(
        &column.column,
        entity.columns.iter().map(|c| c.name.as_str()),
    );
    let column_name = original_column.as_deref().unwrap_or(&column.column);
    let clause = match (op, literal) {
        (ConditionOp::In, _) | (_, PqlLiteral::Array { .. }) => format!(
            "FOR {}.{} IN ({})",
            column.table,
            column_name,
            listed
                .iter()
                .map(|l| written(l))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => format!(
            "FOR {}.{} = {}",
            column.table,
            column_name,
            written(literal)
        ),
    };
    // Each listed value as the key's type reads it: a value that does not
    // cast names no entity.
    let mut wanted = BTreeSet::new();
    let converter = arrow_row::RowConverter::new(vec![arrow_row::SortField::new(key.clone())])
        .map_err(|_| internal("keys could not be compared"))?;
    for literal in &listed {
        let one: ArrayRef = match literal {
            PqlLiteral::Int { value } => match value.parse::<i64>() {
                Ok(v) => Arc::new(arrow_array::Int64Array::from(vec![v])),
                Err(_) => Arc::new(arrow_array::StringArray::from(vec![value.as_str()])),
            },
            PqlLiteral::Float { text } if key.is_numeric() => {
                let written: ArrayRef =
                    Arc::new(arrow_array::StringArray::from(vec![text.as_str()]));
                if key.is_integer() {
                    // A scale-zero decimal checks integrality exactly and 20 digits hold any u64.
                    let Ok(whole) = keys::cast(&written, &DataType::Decimal128(20, 0)) else {
                        continue;
                    };
                    whole
                } else {
                    written
                }
            }
            PqlLiteral::Float { text } => match text.parse::<f64>() {
                Ok(v) => Arc::new(arrow_array::Float64Array::from(vec![v])),
                Err(_) => continue,
            },
            PqlLiteral::String { value } => {
                Arc::new(arrow_array::StringArray::from(vec![value.as_str()]))
            }
            PqlLiteral::Bool { value } => Arc::new(arrow_array::BooleanArray::from(vec![*value])),
            _ => continue,
        };
        let Ok(cast) = to_key(&one) else {
            continue;
        };
        let rows = converter
            .convert_columns(&[cast])
            .map_err(|_| internal("keys could not be compared"))?;
        wanted.insert(rows.row(0).owned());
    }
    let cast = to_key(&indices)?;
    let rows = converter
        .convert_columns(&[cast])
        .map_err(|_| internal("keys could not be compared"))?;
    let keep: Vec<usize> = (0..indices.len())
        .filter(|&at| wanted.contains(&rows.row(at).owned()))
        .collect();
    if keep.len() == indices.len() {
        return Ok(indices);
    }
    let given = indices.len();
    if keep.is_empty() {
        return Err(invalid(
            Sentence::IndicesNoneListed,
            "no entity in indices is named in the query's FOR ... IN list",
            "indices",
        )
        .with_field("given", count(given))
        .with_field("clause", Detail::text(clause)));
    }
    let dropped: Vec<usize> = (0..given)
        .filter(|at| keep.binary_search(at).is_err())
        .take(5)
        .collect();
    let shown = take(&indices, &dropped)?;
    let examples = (0..shown.len())
        .map(|at| {
            arrow_cast::display::array_value_to_string(&shown, at)
                .map(Scalar::Utf8)
                .map_err(|_| internal("an index could not be written"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    asker.warn(
        CoreWarning::new(
            Sentence::IndicesOutsideList,
            "indices the query's FOR ... IN list does not name are left out",
        )
        .with_fields([
            ("given", count(given)),
            ("kept", count(keep.len())),
            ("dropped", count(given - keep.len())),
            ("clause", Detail::text(clause)),
            ("examples", Detail::List(examples)),
        ]),
    );
    *originals = take(originals, &keep)?;
    take(&indices, &keep)
}

/// What the query's validation guarantees a query that reaches gathering,
/// which no profile lifts: one variant per guarantee a site relies on.
#[derive(Debug, Clone, Copy)]
enum Invariant {
    /// The entity, filtered or not, is a column (the grammar).
    EntityIsColumn,
    /// An aggregation, filtered or not, aggregates a column (the grammar).
    AggregatesAColumn,
    /// Every aggregation has a window (`PQL_TIME_AGGREGATION_NEEDS_RANGE`).
    AggregationHasWindow,
    /// A filter is inside an aggregation (the grammar).
    FilterInAnAggregation,
    /// The target is not a constant (the type rules).
    TargetNotConstant,
    /// An aggregation's table reaches the entity's by the path the plan
    /// holds for the two (the join validator and the plan).
    PathReachesEntity,
    /// A column a query reads on a table's rows is one of its own, or of a
    /// table they reach up links alone, which the plan holds a reference
    /// to (the join validator and the plan).
    FilterOperandOnItsTable,
    /// A `Join` holds an aggregation; a column of another table is read
    /// along a reference (the join validator).
    JoinHoldsAnAggregation,
    /// A condition tests a column or an aggregation, and `AND` and `OR`
    /// have two sides (the grammar and the type rules).
    WellFormedCondition,
    /// A condition compares with constants, and `IN` with a list of them
    /// (the type rules).
    ComparedWithConstants,
    /// A filter of rows holds no aggregation: a filter's operand is a
    /// column ([`operand`]).
    FilterHoldsColumns,
    /// A time literal validation read reads as a date (the date reader).
    TimeLiteralReads,
}

/// A query gathering cannot read although its validation guarantees it
/// can ([`Invariant`]): a fault of this build, never the caller's.
fn invariant(broken: Invariant) -> CoreError {
    internal(&format!(
        "the query's validation let through what it guarantees gathering: {broken:?}"
    ))
}

/// A query gathering does not answer, which the unsupported list's `rule`
/// refuses before gathering for every named profile: refused by the
/// rule's name, should a profile lift the rule.
fn assumed(rule: Rule) -> CoreError {
    not_yet(rule.name())
}

/// The target `node` as a [`Shape`]: a column of the entity's row; a
/// windowed `SUM`, `COUNT`, `AVG`, `MIN` or `MAX` of a column or of the
/// rows a filter keeps; a comparison or `IN` of either with constants;
/// `NOT`, `AND` and `OR` of those.
fn shape(node: &PqlNode, entity_table: &str, plan: &Plan) -> Result<Shape, CoreError> {
    match &node.kind {
        // A join holds an aggregation (`execute_join`).
        NodeKind::Join { target, .. } => match &target.kind {
            NodeKind::Aggregation { .. } => shape(target, entity_table, plan),
            _ => Err(invariant(Invariant::JoinHoldsAnAggregation)),
        },
        // A column of the entity's row, or of a table it reaches up links
        // alone, one value for each entity.
        NodeKind::Column { .. } => operand(node, entity_table, plan),
        NodeKind::Aggregation {
            aggregation,
            target,
            window,
            ..
        } => {
            // `MIN` and `MAX` of a column that is not a number pick one
            // row's value in the column's own order, as `FIRST` and `LAST`
            // pick one by time (`aggregation-types.md`).
            // Numbers keep the summed path, which a source may push down;
            // the label's kind still follows the semantic type.
            let column_dtype = match &target.kind {
                NodeKind::Filter { target, .. } => target.dtype,
                _ => target.dtype,
            };
            let numerical = matches!(
                column_dtype,
                Some(NodeType::Value(
                    Dtype::Int
                        | Dtype::Byte
                        | Dtype::Int16
                        | Dtype::Int32
                        | Dtype::Int64
                        | Dtype::Float
                        | Dtype::Float32
                        | Dtype::Float64
                ))
            );
            let (aggregation, pick) = match aggregation {
                Aggregation::Sum => (Some(labels::Aggregation::Sum), None),
                Aggregation::Count => (Some(labels::Aggregation::Count), None),
                Aggregation::Avg => (Some(labels::Aggregation::Avg), None),
                Aggregation::Min if numerical => (Some(labels::Aggregation::Min), None),
                Aggregation::Max if numerical => (Some(labels::Aggregation::Max), None),
                Aggregation::Min => (None, Some(labels::Pick::Min)),
                Aggregation::Max => (None, Some(labels::Pick::Max)),
                Aggregation::CountDistinct => (Some(labels::Aggregation::CountDistinct), None),
                Aggregation::First => (None, Some(labels::Pick::First)),
                Aggregation::Last => (None, Some(labels::Pick::Last)),
                // List-valued targets use target_shape; a scalar operand
                // cannot consume an entire set of related identifiers.
                Aggregation::ListDistinct => return Err(not_yet("aggregation")),
            };
            // A column of the aggregated table, or its rows a filter
            // chooses (`execute_filter`).
            let mut exists = Vec::new();
            let (column, filter) = aggregation_target(target, plan, &mut exists)?;
            let window = window.ok_or_else(|| invariant(Invariant::AggregationHasWindow))?;
            // A window counting the rows of a table the path reaches going
            // down, by its clock (`window-clock.md`): each of the
            // aggregated table's rows read up from them, counted once.
            if let Some(clock) = counted_clock(plan, &column.table) {
                let read = |name: &str| read_up(plan, clock, name);
                let (aggregation, column) = match (aggregation, column.column.as_str()) {
                    (Some(labels::Aggregation::Count), "*") => (
                        Some(labels::Aggregation::CountDistinct),
                        Some(aggregated_key(plan, clock)?),
                    ),
                    (aggregation, "*") => (aggregation, None),
                    (aggregation, name) => (aggregation, Some(read(name)?)),
                };
                return Ok(Shape::Aggregated(Windowed {
                    aggregation,
                    pick,
                    table: clock.counted.clone(),
                    path: planned(plan, &clock.counted, entity_table)?,
                    column,
                    filter,
                    start: window.start.map(|start| Offset::of(start, window.unit)),
                    end: Offset::of(window.end, window.unit),
                    exists,
                }));
            }
            let path = planned(plan, &column.table, entity_table)?;
            Ok(Shape::Aggregated(Windowed {
                aggregation,
                pick,
                table: column.table.clone(),
                path,
                column: (column.column != "*").then(|| column.column.clone()),
                filter,
                start: window.start.map(|start| Offset::of(start, window.unit)),
                end: Offset::of(window.end, window.unit),
                exists,
            }))
        }
        NodeKind::Condition { .. } | NodeKind::Logical { .. } => {
            condition_shape(node, &|node| shape(node, entity_table, plan))
        }
        NodeKind::Filter { .. } => Err(invariant(Invariant::FilterInAnAggregation)),
        NodeKind::Constant { .. } => Err(invariant(Invariant::TargetNotConstant)),
    }
}

/// Select scalar or list-valued target semantics independently of the data source.
fn target_shape(node: &PqlNode, entity: &str, plan: &Plan) -> Result<Shape, CoreError> {
    if let NodeKind::Join { target, .. } = &node.kind {
        return target_shape(target, entity, plan);
    }
    if let NodeKind::Aggregation {
        aggregation: Aggregation::ListDistinct,
        target,
        window,
        ..
    } = &node.kind
    {
        let mut exists = Vec::new();
        let (column, filter) = aggregation_target(target, plan, &mut exists)?;
        let window = window.ok_or_else(|| assumed(Rule::StaticLinkPrediction))?;
        if let Some(clock) = counted_clock(plan, &column.table) {
            return Ok(Shape::Links(Windowed {
                aggregation: None,
                pick: None,
                table: clock.counted.clone(),
                path: planned(plan, &clock.counted, entity)?,
                column: Some(read_up(plan, clock, &column.column)?),
                filter,
                start: window.start.map(|start| Offset::of(start, window.unit)),
                end: Offset::of(window.end, window.unit),
                exists,
            }));
        }
        let path = planned(plan, &column.table, entity)?;
        return Ok(Shape::Links(Windowed {
            aggregation: None,
            pick: None,
            table: column.table.clone(),
            path,
            column: Some(column.column.clone()),
            filter,
            start: window.start.map(|start| Offset::of(start, window.unit)),
            end: Offset::of(window.end, window.unit),
            exists,
        }));
    }
    shape(node, entity, plan)
}

/// The aggregated column and its predicate, evaluated once on the rows
/// the clock actually counts (for example a purchase carrying a category).
fn aggregation_target<'a>(
    target: &'a PqlNode,
    plan: &Plan,
    exists: &mut Vec<Exists>,
) -> Result<(&'a ColumnRef, Option<Box<Shape>>), CoreError> {
    let (target, condition) = match &target.kind {
        NodeKind::Filter { target, condition } => (target.as_ref(), Some(condition)),
        _ => (target, None),
    };
    let column = column_of(target).ok_or_else(|| invariant(Invariant::AggregatesAColumn))?;
    let home = counted_clock(plan, &column.table).map_or(&column.table, |clock| &clock.counted);
    let filter = condition
        .map(|condition| filter_shape(condition, home, plan, exists).map(Box::new))
        .transpose()?;
    Ok((column, filter))
}

/// The clock of a target window over `table` that counts the rows of
/// another table (`window-clock.md`); none where it counts `table`'s own.
fn counted_clock<'p>(plan: &'p Plan, table: &str) -> Option<&'p sdm_contract::plan::Clock> {
    plan.clocks
        .iter()
        .find(|c| c.table == table && c.counted != c.table)
}

/// `column` of `clock.table`, as read up on the rows `clock` counts.
fn read_up(
    plan: &Plan,
    clock: &sdm_contract::plan::Clock,
    column: &str,
) -> Result<String, CoreError> {
    match plan.reference(&clock.counted, &clock.table) {
        Some((index, reference)) if reference.uses == Use::Read => {
            Ok(names::reference_column(index, column))
        }
        _ => Err(invariant(Invariant::FilterOperandOnItsTable)),
    }
}

/// The aggregated table's key as read up on the rows `clock` counts, by
/// which each of its rows counts once.
fn aggregated_key(plan: &Plan, clock: &sdm_contract::plan::Clock) -> Result<String, CoreError> {
    match clock.key.as_slice() {
        [key] => read_up(plan, clock, key),
        _ => Err(not_yet("count_through_a_table_with_no_single_key")),
    }
}

/// The path the plan holds from `table`, the aggregated table, to
/// `entity_table`.
fn planned(plan: &Plan, table: &str, entity_table: &str) -> Result<JoinPath, CoreError> {
    plan.path(table, entity_table)
        .cloned()
        .ok_or_else(|| invariant(Invariant::PathReachesEntity))
}

/// A filter's column, which validation guarantees is one of `table`'s own.
fn own_column(node: &PqlNode, table: &str) -> Result<Shape, CoreError> {
    match column_of(node) {
        Some(column) if column.table == table && column.column != "*" => {
            Ok(Shape::Column(column.column.clone()))
        }
        _ => Err(invariant(Invariant::FilterOperandOnItsTable)),
    }
}

/// A condition of `table`'s own columns as a [`Shape`] (a member filter).
fn own_condition(node: &PqlNode, table: &str) -> Result<Shape, CoreError> {
    condition_shape(node, &|node| own_column(node, table))
}

/// A condition's column read on the rows of `home`: one of its own; or a
/// column of another table its rows reach up links alone, one value for
/// each row, read along the plan's reference to it ([`Plan::reference`],
/// [`names::reference_column`]). Validation refuses any other.
fn operand(node: &PqlNode, home: &str, plan: &Plan) -> Result<Shape, CoreError> {
    let column = column_of(node)
        .filter(|c| c.column != "*")
        .ok_or_else(|| invariant(Invariant::FilterOperandOnItsTable))?;
    if column.table == home {
        return Ok(Shape::Column(column.column.clone()));
    }
    match plan.reference(home, &column.table) {
        Some((index, reference)) if reference.uses == Use::Read => Ok(Shape::Column(
            names::reference_column(index, &column.column),
        )),
        _ => Err(invariant(Invariant::FilterOperandOnItsTable)),
    }
}

/// The entity filter `node` as a [`Shape`], as [`condition_shape`] reads
/// it, except the comparisons of a table many of whose rows one entity
/// reaches: read as whether some one such row, up to the example's anchor
/// time, meets the boolean expression they make together, the count
/// `COUNT(t.* WHERE <expression>, -INF, 0, days) > 0` the validation warns
/// it means (owner decision D5, 3 Dec; [`exists::scope`]).
fn entity_filter_shape(
    node: &PqlNode,
    entity_table: &str,
    plan: &Plan,
) -> Result<Shape, CoreError> {
    let key = |leaf: &&PqlNode| counted_on(leaf, entity_table, plan);
    scoped_shape(&exists::scope(&formula(node), &key), entity_table, plan)
}

/// `node`, a condition, `NOT`, `AND` or `OR`, as a [`exists::Formula`] of
/// its conditions.
fn formula(node: &PqlNode) -> exists::Formula<&PqlNode> {
    use exists::{Formula, Op};
    match &node.kind {
        NodeKind::Logical {
            op: sdm_contract::pql::LogicalOp::Not,
            left,
            right: None,
        } => Formula::Not(Box::new(formula(left))),
        NodeKind::Logical {
            op,
            left,
            right: Some(right),
        } if *op != sdm_contract::pql::LogicalOp::Not => Formula::Both(
            if *op == sdm_contract::pql::LogicalOp::And {
                Op::And
            } else {
                Op::Or
            },
            Box::new(formula(left)),
            Box::new(formula(right)),
        ),
        _ => Formula::Leaf(node),
    }
}

/// Where `node` is a condition of the entity filter on a column of a
/// table many of whose rows one entity of `entity_table` reaches: the
/// table whose rows it is counted on. That of the table the route turns
/// at where the plan counts there (a table of no time of its own), the
/// column read up their links; else the column's own.
fn counted_on(node: &PqlNode, entity_table: &str, plan: &Plan) -> Option<String> {
    let NodeKind::Condition { target, .. } = &node.kind else {
        return None;
    };
    let column = column_of(target)?;
    let (_, reference) = plan
        .reference(entity_table, &column.table)
        .filter(|(_, r)| column.table != entity_table && r.uses == Use::Exists)?;
    let turn = reference.path.turn().filter(|turn| {
        plan.path(&column.table, entity_table).is_none() && plan.path(turn, entity_table).is_some()
    });
    Some(turn.unwrap_or(&column.table).to_owned())
}

/// `scoped` as a [`Shape`]: each existence a count of the rows meeting
/// its expression, each operand read on them ([`operand`]), up to the
/// anchor, above zero.
fn scoped_shape(
    scoped: &exists::Scoped<&PqlNode, String>,
    entity_table: &str,
    plan: &Plan,
) -> Result<Shape, CoreError> {
    use exists::Scoped;
    Ok(match scoped {
        Scoped::Leaf(node) => condition_shape(node, &|node| shape(node, entity_table, plan))?,
        Scoped::Some(counted, met) => Shape::Condition {
            target: Box::new(Shape::Aggregated(Windowed {
                aggregation: Some(labels::Aggregation::Count),
                pick: None,
                table: counted.clone(),
                path: planned(plan, counted, entity_table)?,
                column: None,
                filter: Some(Box::new(met_shape(met, counted, plan)?)),
                start: None,
                end: Offset::of(0, sdm_contract::pql::TimeUnit::Days),
                exists: Vec::new(),
            })),
            test: Test::Compare(labels::RelOp::Gt, Some(labels::Constant::Int(0))),
        },
        Scoped::Not(inner) => Shape::Not(Box::new(scoped_shape(inner, entity_table, plan)?)),
        Scoped::Both(op, left, right) => Shape::Both {
            op: bool_op(*op),
            left: Box::new(scoped_shape(left, entity_table, plan)?),
            right: Box::new(scoped_shape(right, entity_table, plan)?),
        },
    })
}

/// `met`, the expression some row of `counted` meets, as a filter of
/// those rows.
fn met_shape(
    met: &exists::Formula<&PqlNode>,
    counted: &str,
    plan: &Plan,
) -> Result<Shape, CoreError> {
    use exists::Formula;
    Ok(match met {
        Formula::Leaf(node) => condition_shape(node, &|target| operand(target, counted, plan))?,
        Formula::Not(inner) => Shape::Not(Box::new(met_shape(inner, counted, plan)?)),
        Formula::Both(op, left, right) => Shape::Both {
            op: bool_op(*op),
            left: Box::new(met_shape(left, counted, plan)?),
            right: Box::new(met_shape(right, counted, plan)?),
        },
    })
}

/// An aggregation's filter `node` over the rows of `home` as a [`Shape`]:
/// each comparison of a table many of whose rows one row of `home`
/// reaches read as whether some reached row meets it, the comparisons of
/// one such table side by side in one `AND` met by one row together
/// ([`exists::scope`], as the entity filter reads them); each such test
/// a hidden column of `home`'s rows, recorded in `found`
/// (`one-row-links.md`).
fn filter_shape(
    node: &PqlNode,
    home: &str,
    plan: &Plan,
    found: &mut Vec<Exists>,
) -> Result<Shape, CoreError> {
    let key = |leaf: &&PqlNode| -> Option<usize> {
        let NodeKind::Condition { target, .. } = &leaf.kind else {
            return None;
        };
        let column = column_of(target)?;
        if column.table == home {
            return None;
        }
        plan.reference(home, &column.table)
            .filter(|(_, r)| r.uses == Use::Exists)
            .map(|(index, _)| index)
    };
    let scoped = exists::scope(&formula(node), &key);
    filter_scoped(&scoped, home, plan, found)
}

fn filter_scoped(
    scoped: &exists::Scoped<&PqlNode, usize>,
    home: &str,
    plan: &Plan,
    found: &mut Vec<Exists>,
) -> Result<Shape, CoreError> {
    use exists::Scoped;
    Ok(match scoped {
        Scoped::Leaf(node) => condition_shape(node, &|node| match &node.kind {
            NodeKind::Aggregation { .. } | NodeKind::Join { .. } => shape(node, home, plan),
            _ => operand(node, home, plan),
        })?,
        Scoped::Some(reference, met) => {
            let table = &plan
                .references
                .get(*reference)
                .ok_or_else(|| internal("a filter's test names no reference"))?
                .table;
            let name = names::reference_column(*reference, &format!("some{}", found.len()));
            found.push(Exists {
                name: name.clone(),
                reference: *reference,
                met: met_shape(met, table, plan)?,
            });
            Shape::Condition {
                target: Box::new(Shape::Column(name)),
                test: Test::Compare(labels::RelOp::Eq, Some(labels::Constant::Bool(true))),
            }
        }
        Scoped::Not(inner) => Shape::Not(Box::new(filter_scoped(inner, home, plan, found)?)),
        Scoped::Both(op, left, right) => Shape::Both {
            op: bool_op(*op),
            left: Box::new(filter_scoped(left, home, plan, found)?),
            right: Box::new(filter_scoped(right, home, plan, found)?),
        },
    })
}

fn bool_op(op: exists::Op) -> labels::BoolOp {
    match op {
        exists::Op::And => labels::BoolOp::And,
        exists::Op::Or => labels::BoolOp::Or,
    }
}

/// A condition, `NOT`, `AND` or `OR` as a [`Shape`], each condition's
/// operand read by `operand`.
fn condition_shape(
    node: &PqlNode,
    operand: &dyn Fn(&PqlNode) -> Result<Shape, CoreError>,
) -> Result<Shape, CoreError> {
    match &node.kind {
        NodeKind::Condition {
            target, op, value, ..
        } => {
            let target = operand(target)?;
            if !matches!(target, Shape::Column(_) | Shape::Aggregated(_)) {
                return Err(invariant(Invariant::WellFormedCondition));
            }
            Ok(Shape::Condition {
                target: Box::new(target),
                test: test_of(*op, value)?,
            })
        }
        NodeKind::Logical { op, left, right } => {
            let left = Box::new(condition_shape(left, operand)?);
            let op = match op {
                sdm_contract::pql::LogicalOp::Not => return Ok(Shape::Not(left)),
                sdm_contract::pql::LogicalOp::And => labels::BoolOp::And,
                sdm_contract::pql::LogicalOp::Or => labels::BoolOp::Or,
            };
            let right = right
                .as_ref()
                .ok_or_else(|| invariant(Invariant::WellFormedCondition))?;
            Ok(Shape::Both {
                op,
                left,
                right: Box::new(condition_shape(right, operand)?),
            })
        }
        _ => Err(invariant(Invariant::WellFormedCondition)),
    }
}

/// What a condition of operator `op` tests its operand against: `value`,
/// a constant, or a list of them for `IN`.
fn test_of(op: ConditionOp, value: &PqlNode) -> Result<Test, CoreError> {
    let NodeKind::Constant { literal } = &value.kind else {
        return Err(invariant(Invariant::ComparedWithConstants));
    };
    let rel = match op {
        ConditionOp::Eq => labels::RelOp::Eq,
        ConditionOp::Ne => labels::RelOp::Ne,
        ConditionOp::Lt => labels::RelOp::Lt,
        ConditionOp::Le => labels::RelOp::Le,
        ConditionOp::Gt => labels::RelOp::Gt,
        ConditionOp::Ge => labels::RelOp::Ge,
        ConditionOp::In => {
            let PqlLiteral::Array { items } = literal else {
                return Err(invariant(Invariant::ComparedWithConstants));
            };
            let values = items
                .iter()
                .map(|item| match &item.kind {
                    NodeKind::Constant { literal } => constant(literal)?
                        .ok_or_else(|| invariant(Invariant::ComparedWithConstants)),
                    _ => Err(invariant(Invariant::ComparedWithConstants)),
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(Test::In(values));
        }
        ConditionOp::IsIn => return Err(invariant(Invariant::WellFormedCondition)),
        ConditionOp::Contains
        | ConditionOp::NotContains
        | ConditionOp::StartsWith
        | ConditionOp::EndsWith => {
            let PqlLiteral::String { value } = literal else {
                return Err(invariant(Invariant::ComparedWithConstants));
            };
            let op = match op {
                ConditionOp::Contains => labels::TextOp::Contains,
                ConditionOp::NotContains => labels::TextOp::NotContains,
                ConditionOp::StartsWith => labels::TextOp::StartsWith,
                _ => labels::TextOp::EndsWith,
            };
            return Ok(Test::Text(op, value.clone()));
        }
    };
    Ok(Test::Compare(rel, constant(literal)?))
}

/// A condition's constant as the executor reads it (`typed_value`); none
/// for `NULL`. An integer past what a condition compares is refused by name
/// (`condition_value`).
fn constant(literal: &PqlLiteral) -> Result<Option<labels::Constant>, CoreError> {
    use labels::Constant;
    Ok(Some(match literal {
        PqlLiteral::Null => return Ok(None),
        PqlLiteral::Int { value } => {
            Constant::Int(value.parse().map_err(|_| not_yet("condition_value"))?)
        }
        PqlLiteral::Float { text } => {
            Constant::Float(text.parse().map_err(|_| not_yet("condition_value"))?)
        }
        PqlLiteral::Bool { value } => Constant::Bool(*value),
        PqlLiteral::String { value } => Constant::Text(value.clone()),
        PqlLiteral::Time { value, offset, .. } => Constant::Time(time_constant(value, *offset)?),
        PqlLiteral::Array { .. } => return Err(invariant(Invariant::ComparedWithConstants)),
    }))
}

/// The window a target spans, as its start and end; none for a target
/// with no window. A window with no start looks back from the prediction
/// time, which validation refuses ([`Rule::PastWindow`]).
fn target_span(
    range: Option<&sdm_contract::pql::Window>,
) -> Result<Option<(Offset, Offset)>, CoreError> {
    range
        .map(|range| {
            let start = range.start.ok_or_else(|| assumed(Rule::PastWindow))?;
            Ok((
                Offset::of(start, range.unit),
                Offset::of(range.end, range.unit),
            ))
        })
        .transpose()
}

/// A date literal's time, `YYYY-MM-DDTHH:MM:SS` as validation reads it, in
/// nanoseconds, as `pd.to_datetime` reads the literal: a time past what a
/// `Timestamp` holds is the caller's error, as pandas' out-of-bounds
/// refusal is; so is a literal with a UTC offset, which the reference
/// cannot compare with times that have none (the query's grammar writes
/// none).
fn time_constant(value: &str, offset: Option<i32>) -> Result<i64, CoreError> {
    let refused = |sentence, message: &str| {
        CoreError::new(sentence, message).with_field("field", Detail::text("query"))
    };
    if offset.is_some() {
        return Err(refused(
            Sentence::TimeConstantOffset,
            "a time constant with a UTC offset cannot be compared with times that have none",
        ));
    }
    let civil = (|| {
        let (date, time) = value.split_once('T')?;
        let mut date = date.rsplitn(3, '-');
        let day: u8 = date.next()?.parse().ok()?;
        let month: u8 = date.next()?.parse().ok()?;
        let year: i64 = date.next()?.parse().ok()?;
        let mut time = time.splitn(3, ':');
        let hour: u8 = time.next()?.parse().ok()?;
        let minute: u8 = time.next()?.parse().ok()?;
        let second: u8 = time.next()?.parse().ok()?;
        sdm_engine::time::Civil::new(year, month, day, hour, minute, second, 0)
    })()
    .ok_or_else(|| invariant(Invariant::TimeLiteralReads))?;
    i64::try_from(Instant::from_civil(&civil, 0).nanos())
        .ok()
        .filter(|nanos| *nanos != i64::MIN)
        .ok_or_else(|| {
            refused(
                Sentence::TimeConstantPast,
                "a time constant past what a timestamp of nanoseconds holds",
            )
        })
}

/// One batch of a fetch's answer, all its rows.
pub(crate) fn one_batch(data: &ArrowData) -> Result<RecordBatch, CoreError> {
    arrow_select::concat::concat_batches(&data.schema, &data.batches)
        .map_err(|_| internal("a fetch's batches do not concatenate"))
}

pub(crate) fn named<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef, CoreError> {
    batch.column_by_name(name).ok_or_else(|| {
        crate::run::schema_mismatch(
            "expected",
            Some(name),
            "an answer lacks a column it asked for",
        )
    })
}

/// The column of an answer the core names by its own alias, `name`, as
/// the source folds an unquoted one (`sdm_schema::catalog::result_column`).
pub(crate) fn aliased<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef, CoreError> {
    sdm_schema::catalog::result_column(batch, name).ok_or_else(|| {
        crate::run::schema_mismatch(
            "expected",
            Some(name),
            "an answer lacks a column it asked for",
        )
    })
}

/// Hide future end dates only in owned model-input columns, per sampled copy.
pub(crate) fn mask_future_end_times(
    graph: &Graph,
    walked: &mut crate::subgraph::Walked,
    anchors: &[i64],
) -> Result<(), CoreError> {
    for table in &mut walked.tables {
        let Some(end) = graph
            .table(&table.name)
            .and_then(|t| t.end_time_column.as_ref())
        else {
            continue;
        };
        let Some((_, sdm_request::payload::SampledColumn::Arrow(values))) =
            table.columns.iter_mut().find(|(name, _)| name == end)
        else {
            continue;
        };
        let times = times_ns(values, end)?;
        let indices = times
            .iter()
            .enumerate()
            .map(|(row, value)| {
                let batch = table
                    .batch
                    .get(row)
                    .ok_or_else(|| internal("end-time rows misaligned"))?;
                let anchor = anchors
                    .get(*batch)
                    .ok_or_else(|| internal("end-time anchor absent"))?;
                Ok::<_, CoreError>(if value.is_some_and(|value| value > *anchor) {
                    None
                } else {
                    Some(row as u64)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if indices.iter().any(Option::is_none) {
            *values =
                arrow_select::take::take(values, &arrow_array::UInt64Array::from(indices), None)
                    .map_err(|_| internal("end-time mask failed"))?;
        }
    }
    Ok(())
}

/// A time column's values in nanoseconds, a zone-less timestamp's only.
fn times_ns(array: &ArrayRef, column: &str) -> Result<Vec<Option<i64>>, CoreError> {
    times_ns_from(array, column, false)
}

/// DuckDB's `'-infinity'` in a timestamp of any unit: `-(2^63 - 1)`.
const NEGATIVE_INFINITY: i64 = -i64::MAX;

/// A time column's values in nanoseconds, as [`times_ns`]; with
/// `earliest`, for the smallest times of the time bounds, [`NEGATIVE_INFINITY`] in a coarser unit read as
/// [`TIME_MIN`], `pd.Timestamp.min`: the reference reads that bound (the
/// time bounds' cast to `TIMESTAMP` turns a `TIMESTAMP_NS`, `_S` or `_MS`
/// `'-infinity'` into the microsecond one) as `datetime.min`, 0001-01-01,
/// which is before every anchor a nanosecond count holds, as `TIME_MIN`
/// is, and goes on. Any other time past what nanoseconds
/// hold, a finite one or `'infinity'`, is refused as before (DT-14).
fn times_ns_from(
    array: &ArrayRef,
    column: &str,
    earliest: bool,
) -> Result<Vec<Option<i64>>, CoreError> {
    let DataType::Timestamp(unit, None) = array.data_type() else {
        return Err(not_yet("time_type"));
    };
    let per: i64 = match unit {
        ArrowUnit::Second => 1_000_000_000,
        ArrowUnit::Millisecond => 1_000_000,
        ArrowUnit::Microsecond => 1_000,
        ArrowUnit::Nanosecond => 1,
    };
    let raw: Vec<Option<i64>> = match unit {
        ArrowUnit::Second => array.as_primitive::<TimestampSecondType>().iter().collect(),
        ArrowUnit::Millisecond => array
            .as_primitive::<TimestampMillisecondType>()
            .iter()
            .collect(),
        ArrowUnit::Microsecond => array
            .as_primitive::<TimestampMicrosecondType>()
            .iter()
            .collect(),
        ArrowUnit::Nanosecond => array
            .as_primitive::<TimestampNanosecondType>()
            .iter()
            .collect(),
    };
    raw.into_iter()
        .map(|v| {
            v.map(|v| match v.checked_mul(per) {
                Some(nanos) => Ok(nanos),
                None if earliest && v == NEGATIVE_INFINITY => Ok(TIME_MIN),
                None => Err(sample::out_of_range(column)),
            })
            .transpose()
        })
        .collect()
}

/// How `materialize` reads the times a source returns as anything but a
/// zone-less timestamp, as the reference's engine reads every column a
/// fetch returns whose meaning is a timestamp (`Table._sanitize`, its
/// `to_datetime`): a timestamp with a zone at its UTC instants, the zone
/// dropped; a date at its midnight; text by the reading the provider
/// declares (`ProviderCapabilities::text_times`, register DT-7), never by
/// a dialect: by the core's list (`date-rules.md`, "The core's text
/// formats"), refusing a value outside it, an order of day and month the
/// fetch leaves open and offsets mixed by name ([`text_unread`]), and a
/// blank value dropped and warned of (`TIME_VALUES_UNREAD`), as the
/// reference drops it and warns.
///
/// It also keeps, for a provider whose source compares a window's bounds
/// with its stored text (`ProviderCapabilities::compares_stored_times`, SQLite's),
/// one stored value of each windowed table's time column, read once before
/// that table's first windowed read and kept in the sampler's memo.
/// A fresh SQL source read expires it under plan B; host providers keep
/// it across the materializer's runs. The stored value is
/// the reference SQLite sampler's `_time_spelling`, named
/// it on each window bound's seed column ([`SEED_STORED_TIME`]) for the
/// data layer to spell the bound by.
pub(crate) struct Times {
    frames: Option<frames::FrameGraph>,
    reader: Reader,
    text: Option<TextTimes>,
    /// Native frame dates normalize offsets to UTC before sampling.
    text_utc: bool,
    /// An explicit linked clock names malformed source text by its public path.
    linked_path: Option<String>,
    /// Each windowed table's stored value, by the schema's name of the
    /// table: the text read, or none where its column held no text.
    stored: Mutex<BTreeMap<String, Option<String>>>,
}

impl Times {
    fn text_error(&self, why: Unread, values: &[Option<&str>], column: &str) -> CoreError {
        if !self.text_utc && self.linked_path.is_none() {
            return text_unread(why);
        }
        let column = self.linked_path.as_deref().unwrap_or(column);
        let sentence = match why {
            Unread::Order => Sentence::FrameTimeOrder,
            Unread::Outside
                if self
                    .reader
                    .share(values)
                    .is_ok_and(|share| share.listed == 0) =>
            {
                Sentence::FrameTimeEmpty
            }
            _ => Sentence::FrameTimeUnread,
        };
        CoreError::new(sentence, "the frame time column cannot be read")
            .with_field("column", Detail::text(column))
            .with_field(
                "rows",
                count(values.iter().filter(|value| value.is_some()).count()),
            )
    }

    /// The same reading of times, of no frames and no stored values: what a
    /// derived time is read by ([`derived::DerivedTime`]).
    pub(crate) fn reading(&self, linked_path: Option<String>) -> Times {
        Times {
            frames: None,
            reader: self.reader,
            text: self.text,
            text_utc: self.text_utc,
            linked_path,
            stored: Mutex::new(BTreeMap::new()),
        }
    }

    /// The reading of a run's times, holding the memo's stored values
    /// after the source refresh policy has expired any stale data facts.
    pub(crate) fn new(reader: Reader, text: Option<TextTimes>, memo: &SamplerMemo) -> Self {
        Times {
            frames: None,
            reader,
            text,
            text_utc: text == Some(TextTimes::ClientRules),
            linked_path: None,
            stored: Mutex::new(
                memo.stored_times
                    .iter()
                    .map(|s| (s.table.clone(), s.value.clone()))
                    .collect(),
            ),
        }
    }

    pub(super) fn for_frames(reader: Reader) -> Self {
        Self::new(
            reader,
            Some(TextTimes::ClientRules),
            &SamplerMemo::default(),
        )
    }

    /// Each table's stored value read so far, for the memo the run leaves.
    fn stored_times(&self) -> Vec<MemoStoredTime> {
        self.stored
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(table, value)| MemoStoredTime {
                table: table.clone(),
                value: value.clone(),
            })
            .collect()
    }

    /// `request`, a windowed `neighbors` of `table` or a join path read
    /// ending at it, with each window
    /// bound's seed column naming one stored value of the window's column
    /// ([`SEED_STORED_TIME`]), where the run's provider compares a bound
    /// with that stored text; the value read first, once in the run, by a
    /// `scan` of one non-null value (`_probe_time_spelling`'s statement).
    /// Any other request, and any provider comparing times as times, is
    /// asked as it is.
    pub(crate) async fn windowed(
        &self,
        asker: &Asker,
        table: &Table,
        mut request: DataRequest,
    ) -> Result<DataRequest, CoreError> {
        let windowed = matches!(
            request,
            DataRequest::Neighbors {
                window: Some(_),
                ..
            } | DataRequest::PathTotals { .. }
        );
        if !asker.compares_stored_times() || !windowed {
            return Ok(request);
        }
        let (window, seeds) = match &mut request {
            DataRequest::Neighbors {
                window: Some(window),
                seeds,
                ..
            } => (window, seeds),
            DataRequest::PathTotals { path, .. } => (&mut path.window, &mut path.seeds),
            _ => return Err(internal("a windowed read lost its window")),
        };
        let known = self
            .stored
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&table.name)
            .cloned();
        let stored = match known {
            Some(stored) => stored,
            None => {
                let read = ask(
                    asker,
                    DataRequest::Scan {
                        table: table.source.clone(),
                        columns: vec![window.column.clone()],
                        filters: vec![Filter::NotNull {
                            column: window.column.clone(),
                        }],
                        limit: Some(1),
                    },
                )
                .await?;
                // The reference spells the bounds by the value only when it
                // is text, and by its default otherwise.
                let stored = read
                    .batches
                    .iter()
                    .find(|b| b.num_rows() > 0)
                    .and_then(|b| {
                        let column = b.column(0);
                        let text = column.as_string_opt::<i32>()?;
                        (!text.is_null(0)).then(|| text.value(0).to_owned())
                    });
                self.stored
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(table.name.clone(), stored.clone());
                stored
            }
        };
        if let Some(stored) = stored {
            let bounds: Vec<String> = window
                .lower
                .iter()
                .chain(&window.upper)
                .map(|b| b.seed_column.clone())
                .collect();
            for column in &mut seeds.columns {
                if bounds.contains(&column.name) {
                    column
                        .metadata
                        .insert(SEED_STORED_TIME.to_owned(), stored.clone());
                }
            }
        }
        Ok(request)
    }

    /// A bound of the time bounds in nanoseconds (`earliest` for the
    /// smallest, [`times_ns_from`]), read as the reference reads each bound
    /// its source returns (`Timestamp(value)`), whatever the column's type:
    /// a zone-less timestamp as it is; a timestamp with a zone at its UTC
    /// instant, the zone dropped, as the reference's engine reads an aware
    /// time; a date at its midnight; a column holding no time, of whatever
    /// type the source's driver gave it, as none; text, as a source with no
    /// time type answers its stored values (SQLite's) or a text column's
    /// (Postgres's), read by the reading the provider declares, a value no
    /// reading takes refused by name ([`text_unread`]).
    fn bounds(
        &self,
        array: &ArrayRef,
        column: &str,
        earliest: bool,
    ) -> Result<Vec<Option<i64>>, CoreError> {
        macro_rules! unzoned {
            ($t:ty) => {
                Arc::new(
                    array
                        .as_primitive::<$t>()
                        .clone()
                        .with_timezone_opt::<Arc<str>>(None),
                ) as ArrayRef
            };
        }
        match array.data_type() {
            DataType::Timestamp(_, None) => times_ns_from(array, column, earliest),
            DataType::Timestamp(unit, Some(_)) => {
                let unzoned = match unit {
                    ArrowUnit::Second => unzoned!(TimestampSecondType),
                    ArrowUnit::Millisecond => unzoned!(TimestampMillisecondType),
                    ArrowUnit::Microsecond => unzoned!(TimestampMicrosecondType),
                    ArrowUnit::Nanosecond => unzoned!(TimestampNanosecondType),
                };
                times_ns_from(&unzoned, column, earliest)
            }
            DataType::Date32 => array
                .as_primitive::<Date32Type>()
                .iter()
                .map(|d| {
                    d.map(|d| Instant::from_days(d).to_count(ArrowUnit::Nanosecond, column))
                        .transpose()
                })
                .collect(),
            _ if array.null_count() == array.len() => Ok(vec![None; array.len()]),
            DataType::Utf8 => {
                let values: Vec<Option<&str>> = array.as_string::<i32>().iter().collect();
                let read = match self.text {
                    Some(TextTimes::ValueByValue | TextTimes::ClientRules) => {
                        self.reader.column(&values, self.text_utc)
                    }
                    None => return Err(not_yet("text_times")),
                }
                .map_err(|why| self.text_error(why, &values, column))?;
                values
                    .iter()
                    .zip(read)
                    .map(|(value, at)| match (value, at) {
                        (_, Some(at)) => at.to_count(ArrowUnit::Nanosecond, column).map(Some),
                        (None, None) => Ok(None),
                        (Some(_), None) => Err(not_yet("time_type")),
                    })
                    .collect()
            }
            _ => Err(not_yet("time_type")),
        }
    }

    /// `batch`, fetched from `table`, with each column whose meaning is a
    /// timestamp read so.
    pub(crate) fn read(
        &self,
        asker: &Asker,
        table: &Table,
        batch: RecordBatch,
    ) -> Result<RecordBatch, CoreError> {
        self.read_ordered(asker, table, batch, None)
    }

    fn read_ordered(
        &self,
        asker: &Asker,
        table: &Table,
        batch: RecordBatch,
        order: Option<sdm_engine::time::text::Order>,
    ) -> Result<RecordBatch, CoreError> {
        // Its big integers in their columns' tiers first (big_integers).
        let (batch, mut read_any) = big_integers(table, batch)?;
        let (schema, mut fields) = (batch.schema(), Vec::new());
        let mut columns = Vec::with_capacity(schema.fields().len());
        for (field, array) in schema.fields().iter().zip(batch.columns()) {
            let timestamp = table
                .column(field.name())
                .is_some_and(|c| c.stype == sdm_contract::ops::Stype::Timestamp);
            match timestamp
                .then(|| self.column(asker, table, field.name(), array, order))
                .transpose()?
                .flatten()
            {
                Some(read) => {
                    read_any = true;
                    fields.push(arrow_schema::Field::new(
                        field.name(),
                        read.data_type().clone(),
                        field.is_nullable(),
                    ));
                    columns.push(read);
                }
                None => {
                    fields.push(field.as_ref().clone());
                    columns.push(Arc::clone(array));
                }
            }
        }
        if !read_any {
            return Ok(batch);
        }
        RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), columns)
            .map_err(|_| internal("a fetch's times do not read back into its rows"))
    }

    /// Column `name` of `table` read to a zone-less timestamp, or `None`
    /// when it is one already or of a type no reading takes.
    fn column(
        &self,
        asker: &Asker,
        table: &Table,
        name: &str,
        array: &ArrayRef,
        order: Option<sdm_engine::time::text::Order>,
    ) -> Result<Option<ArrayRef>, CoreError> {
        if let Some(format) = table
            .column(name)
            .and_then(|c| c.timestamp_format.as_deref())
            && !matches!(
                array.data_type(),
                DataType::Timestamp(_, _) | DataType::Date32
            )
        {
            let epoch = matches!(format, "s" | "ms" | "us" | "ns");
            let text = matches!(array.data_type(), DataType::Utf8 | DataType::LargeUtf8);
            let mut nanos = Vec::with_capacity(array.len());
            let column = self.linked_path.clone().unwrap_or_else(|| {
                let original = sdm_contract::names::derived_time_written(name);
                format!("{}.{}", table.name, original.as_deref().unwrap_or(name))
            });
            for row in 0..array.len() {
                if array.is_null(row) {
                    nanos.push(None);
                    continue;
                }
                let value = arrow_cast::display::array_value_to_string(array, row)
                    .map_err(|_| internal("a timestamp value could not be shown"))?;
                let parsed = if epoch && array.data_type().is_numeric() {
                    sdm_engine::time::text::epoch_nanos(&value, format)
                } else if !epoch && text {
                    sdm_engine::time::text::formatted(&value, format, asker)
                } else {
                    None
                };
                let at = parsed.ok_or_else(|| {
                    CoreError::new(
                        Sentence::TimestampFormatUnread,
                        "value does not match the configured timestamp format",
                    )
                    .with_field("column", Detail::text(&column))
                    .with_field("example", Detail::text(&value))
                    .with_field("format", Detail::text(format))
                })?;
                nanos.push(Some(at));
            }
            return Ok(Some(Arc::new(TimestampNanosecondArray::from(nanos))));
        }
        macro_rules! unzoned {
            ($t:ty) => {
                Arc::new(
                    array
                        .as_primitive::<$t>()
                        .clone()
                        .with_timezone_opt::<Arc<str>>(None),
                ) as ArrayRef
            };
        }
        Ok(Some(match array.data_type() {
            DataType::Timestamp(_, None) => return Ok(None),
            // A zoned column keeps its unit, empty or not, so each of a
            // table's answers reads it alike.
            DataType::Timestamp(ArrowUnit::Second, Some(_)) => unzoned!(TimestampSecondType),
            DataType::Timestamp(ArrowUnit::Millisecond, Some(_)) => {
                unzoned!(TimestampMillisecondType)
            }
            DataType::Timestamp(ArrowUnit::Microsecond, Some(_)) => {
                unzoned!(TimestampMicrosecondType)
            }
            DataType::Timestamp(ArrowUnit::Nanosecond, Some(_)) => {
                unzoned!(TimestampNanosecondType)
            }
            // A column holding no value says nothing of its type: a source
            // whose driver types a column by its values (SQLite's) gives an
            // empty answer's columns as integers. It holds no time.
            _ if array.null_count() == array.len() => {
                Arc::new(TimestampNanosecondArray::from(vec![None; array.len()]))
            }
            DataType::Date32 => {
                let days = array.as_primitive::<Date32Type>();
                let nanos = days
                    .iter()
                    .map(|d| {
                        d.map(|d| Instant::from_days(d).to_count(ArrowUnit::Nanosecond, name))
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Arc::new(TimestampNanosecondArray::from(nanos))
            }
            DataType::Utf8 => {
                let text = array.as_string::<i32>();
                let values: Vec<Option<&str>> = text.iter().collect();
                let read = match self.text {
                    Some(TextTimes::ValueByValue | TextTimes::ClientRules) => match order {
                        Some(order) => self.reader.column_in_order(&values, self.text_utc, order),
                        None => self.reader.column(&values, self.text_utc),
                    },
                    None => return Err(not_yet("text_times")),
                }
                .map_err(|why| {
                    self.text_error(why, &values, &format!("{}.{}", table.name, name))
                })?;
                let mut unread = 0;
                let mut examples: Vec<Scalar> = Vec::new();
                for (value, at) in values.iter().zip(&read) {
                    if let (Some(value), None) = (value, at) {
                        unread += 1;
                        let example = Scalar::Utf8((*value).to_owned());
                        if examples.len() < 3 && !examples.contains(&example) {
                            examples.push(example);
                        }
                    }
                }
                if unread > 0 {
                    asker.warn(CoreWarning {
                        fields: [
                            ("table".to_owned(), Detail::text(&table.name)),
                            ("column".to_owned(), Detail::text(name)),
                            ("unread".to_owned(), count(unread)),
                            ("rows".to_owned(), count(values.len())),
                            ("examples".to_owned(), Detail::List(examples)),
                        ]
                        .into(),
                        ..CoreWarning::new(
                            Sentence::TimeValuesUnread,
                            "a time column's values were read as no time and dropped",
                        )
                    });
                }
                let nanos = read
                    .iter()
                    .map(|at| {
                        at.map(|at| at.to_count(ArrowUnit::Nanosecond, name))
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Arc::new(TimestampNanosecondArray::from(nanos))
            }
            DataType::Time64(_) => {
                times_of_day_unread(asker, table, name, array);
                return Ok(None);
            }
            // Whole numbers written `YYYYMMDD`, each its date's midnight; one
            // naming no date is no time, dropped and said as text is. A
            // decimal of no fraction holds whole numbers too.
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Decimal128(_, 0)
            | DataType::Decimal256(_, 0) => {
                let wide = arrow_cast::cast(array, &DataType::Int64)
                    .map_err(|_| internal("whole numbers could not be read as int64"))?;
                let mut unread = 0;
                let mut examples: Vec<Scalar> = Vec::new();
                let mut nanos = Vec::with_capacity(wide.len());
                for (row, value) in wide.as_primitive::<Int64Type>().iter().enumerate() {
                    let at = match value {
                        // A number past what an int64 holds names no date.
                        None if array.is_valid(row) => {
                            unread += 1;
                            let example = Scalar::Utf8(
                                arrow_cast::display::array_value_to_string(array, row)
                                    .map_err(|_| internal("a whole number could not be shown"))?,
                            );
                            if examples.len() < 3 && !examples.contains(&example) {
                                examples.push(example);
                            }
                            None
                        }
                        None => None,
                        Some(value) => match sdm_engine::time::yyyymmdd(value) {
                            Some(at) => Some(at.to_count(ArrowUnit::Nanosecond, name)?),
                            None => {
                                unread += 1;
                                let example = Scalar::Utf8(value.to_string());
                                if examples.len() < 3 && !examples.contains(&example) {
                                    examples.push(example);
                                }
                                None
                            }
                        },
                    };
                    nanos.push(at);
                }
                if unread > 0 {
                    asker.warn(CoreWarning {
                        fields: [
                            ("table".to_owned(), Detail::text(&table.name)),
                            ("column".to_owned(), Detail::text(name)),
                            ("unread".to_owned(), count(unread)),
                            ("rows".to_owned(), count(nanos.len())),
                            ("examples".to_owned(), Detail::List(examples)),
                        ]
                        .into(),
                        ..CoreWarning::new(
                            Sentence::TimeValuesUnread,
                            "a time column's values were read as no time and dropped",
                        )
                    });
                }
                Arc::new(TimestampNanosecondArray::from(nanos))
            }
            _ => return Ok(None),
        }))
    }
}

/// A time of day whose meaning is a timestamp holds no time as the
/// reference's engine reads it (its `to_datetime`): every value is dropped
/// (the request sends each cell null, `sdm_request::payload`), and, as the
/// reference warns, `TIME_VALUES_UNREAD` says how many of the fetch's rows
/// were, with three distinct values (the contract's `time64` scalars).
/// The reference's three are the first in the fetch's row order, which
/// DuckDB varies from run to run; the core's are the earliest three times
/// of day, the same on every run.
fn times_of_day_unread(asker: &Asker, table: &Table, name: &str, array: &ArrayRef) {
    let (unit, values): (Unit, BTreeSet<i64>) = match array.data_type() {
        DataType::Time64(ArrowUnit::Microsecond) => (
            Unit::Us,
            array
                .as_primitive::<Time64MicrosecondType>()
                .iter()
                .flatten()
                .collect(),
        ),
        DataType::Time64(ArrowUnit::Nanosecond) => (
            Unit::Ns,
            array
                .as_primitive::<Time64NanosecondType>()
                .iter()
                .flatten()
                .collect(),
        ),
        _ => return,
    };
    let examples: Vec<Scalar> = values
        .into_iter()
        .take(3)
        .map(|value| Scalar::Time64 { unit, value })
        .collect();
    let unread = array.len() - array.null_count();
    if unread > 0 {
        asker.warn(CoreWarning {
            fields: [
                ("table".to_owned(), Detail::text(&table.name)),
                ("column".to_owned(), Detail::text(name)),
                ("unread".to_owned(), count(unread)),
                ("rows".to_owned(), count(array.len())),
                ("examples".to_owned(), Detail::List(examples)),
            ]
            .into(),
            ..CoreWarning::new(
                Sentence::TimeValuesUnread,
                "a time of day's values were read as no time and dropped",
            )
        });
    }
}

/// The batch positions a `neighbors` or `lookup` answer names.
/// Its column is the core's own alias, found as the source folds it
/// (Snowflake's `__KUMO_BATCH__`, the reference's unquoted alias).
pub(crate) fn batches(batch: &RecordBatch, seeds: usize) -> Result<Vec<usize>, CoreError> {
    let column = aliased(batch, BATCH_COLUMN)?;
    let values = column
        .as_primitive_opt::<Int64Type>()
        .ok_or_else(|| crate::run::schema_mismatch("expected", Some(BATCH_COLUMN), "not int64"))?;
    values
        .iter()
        .map(|v| {
            v.and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v < seeds)
                .ok_or_else(|| {
                    crate::run::schema_mismatch(
                        "expected",
                        Some(BATCH_COLUMN),
                        "a row names no seed asked for",
                    )
                })
        })
        .collect()
}

/// An aggregated column's values, as the reference's executor reads them
/// (`execute_column`): a float at float32, an integer at int64, a decimal
/// exactly; any other type is refused by name (`target_type`).
fn label_values(array: &ArrayRef) -> Result<labels::Values, CoreError> {
    use labels::Values;
    macro_rules! ints {
        ($t:ty) => {
            Values::Int(
                array
                    .as_primitive::<$t>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
            )
        };
    }
    Ok(match array.data_type() {
        DataType::Float64 => Values::Float(
            array
                .as_primitive::<Float64Type>()
                .iter()
                .map(|v| v.map(|v| v as f32))
                .collect(),
        ),
        DataType::Float32 => Values::Float(array.as_primitive::<Float32Type>().iter().collect()),
        DataType::Int8 => ints!(Int8Type),
        DataType::Int16 => ints!(Int16Type),
        DataType::Int32 => ints!(Int32Type),
        DataType::Int64 => ints!(Int64Type),
        DataType::UInt8 => ints!(UInt8Type),
        DataType::UInt16 => ints!(UInt16Type),
        DataType::UInt32 => ints!(UInt32Type),
        DataType::UInt64 => Values::Int(unsigned(array)?),
        DataType::Decimal128(precision, scale) => Values::Decimal {
            values: array.as_primitive::<Decimal128Type>().iter().collect(),
            precision: *precision,
            scale: *scale,
        },
        _ => return Err(not_yet("target_type")),
    })
}

/// Whether a double of `array` is finite and past float32's range, so the
/// executor's cast of it to float32 ([`label_values`], [`static_column`])
/// makes it an infinity, which NumPy warns of (FX-1).
fn float32_overflows(array: &ArrayRef) -> bool {
    array.data_type() == &DataType::Float64
        && array
            .as_primitive::<Float64Type>()
            .iter()
            .flatten()
            .any(|v| v.is_finite() && (v as f32).is_infinite())
}

/// The warning NumPy gives where the executor's cast of a double to
/// float32 overflows (FX-1), which the host shows as the reference's
/// `RuntimeWarning`. Not over a source whose floats the reference reads as
/// pandas' nullable `Float64` (Postgres's, `_sanitize_postgres_frame`, the
/// reading that takes a NaN as missing), whose cast to float32 warns of
/// nothing.
fn warn_float32_overflow(asker: &Asker) {
    if asker.reads_nan_as_missing() {
        return;
    }
    warn(
        asker,
        Sentence::Float32Overflow,
        "a double past float32's range was cast to float32, as an infinity",
    );
}

/// A `UInt64` column at int64, as pandas' `astype('int64')` takes it: a
/// value past int64, which that cast refuses, is refused by name
/// (`target_type`).
fn unsigned(array: &ArrayRef) -> Result<Vec<Option<i64>>, CoreError> {
    array
        .as_primitive::<UInt64Type>()
        .iter()
        .map(|v| {
            v.map(|v| i64::try_from(v).map_err(|_| not_yet("target_type")))
                .transpose()
        })
        .collect()
}

/// A static target's values at `rows` of `array`, the entity rows sampled,
/// as the executor reads them: a float at float32, an integer at int64,
/// a boolean, text, a decimal exactly (compared exactly in a condition,
/// read as a target by `labels::label` and `labels::label_classes`,
/// ); a time or any other type is refused by name (`target_type`):
/// the reference's task table takes none of them.
fn static_column(array: &ArrayRef, rows: &[usize]) -> Result<labels::Column, CoreError> {
    use labels::Column;
    let taken = take(array, rows)?;
    let array = &taken;
    macro_rules! ints {
        ($t:ty) => {
            Column::Int(
                array
                    .as_primitive::<$t>()
                    .iter()
                    .map(|v| v.map(i64::from))
                    .collect(),
            )
        };
    }
    Ok(match array.data_type() {
        DataType::Float64 => Column::Float(
            array
                .as_primitive::<Float64Type>()
                .iter()
                .map(|v| v.map(|v| v as f32))
                .collect(),
        ),
        DataType::Float32 => Column::Float(array.as_primitive::<Float32Type>().iter().collect()),
        DataType::Int8 => ints!(Int8Type),
        DataType::Int16 => ints!(Int16Type),
        DataType::Int32 => ints!(Int32Type),
        DataType::Int64 => ints!(Int64Type),
        DataType::UInt8 => ints!(UInt8Type),
        DataType::UInt16 => ints!(UInt16Type),
        DataType::UInt32 => ints!(UInt32Type),
        DataType::UInt64 => Column::Int(unsigned(array)?),
        DataType::Boolean => Column::Bool(array.as_boolean().iter().collect()),
        DataType::Decimal128(precision, scale) => Column::Decimal {
            values: array.as_primitive::<Decimal128Type>().iter().collect(),
            precision: *precision,
            scale: *scale,
        },
        DataType::Utf8 => Column::Text(
            array
                .as_string::<i32>()
                .iter()
                .map(|v| v.map(str::to_owned))
                .collect(),
        ),
        DataType::LargeUtf8 => Column::Text(
            array
                .as_string::<i64>()
                .iter()
                .map(|v| v.map(str::to_owned))
                .collect(),
        ),
        DataType::Utf8View => Column::Text(
            array
                .as_string_view()
                .iter()
                .map(|v| v.map(str::to_owned))
                .collect(),
        ),
        _ => return Err(not_yet("target_type")),
    })
}

/// A categorical ID's stored float64 value is its class identity, so a
/// narrower model feature representation must never merge its classes.
fn class_column(array: &ArrayRef, rows: &[usize]) -> Result<labels::Labelled, CoreError> {
    if array.data_type() != &DataType::Float64 {
        return labels::label_classes(&labels::Target::Column(static_column(array, rows)?));
    }
    let taken = take(array, rows)?;
    let values = taken.as_primitive::<Float64Type>();
    Ok(labels::Labelled {
        mask: values
            .iter()
            .map(|v| v.is_some_and(|v| !v.is_nan()))
            .collect(),
        labels: labels::Labels::Float64(values.iter().flatten().filter(|v| !v.is_nan()).collect()),
    })
}

/// A condition's column at `rows` of `array` (an entity's static column,
/// or a column of the rows a filter tests), as the executor reads it: as
/// [`static_column`] reads a target; a time too, which the reads have
/// made a zone-less timestamp ([`Times::read`]), in nanoseconds; and an
/// unsigned 64-bit column whole, past int64 too, which a condition
/// compares without the target's signed reading.
fn condition_column(array: &ArrayRef, rows: &[usize]) -> Result<labels::Column, CoreError> {
    match array.data_type() {
        DataType::Timestamp(_, None) => {
            let all = times_ns(array, "")?;
            Ok(labels::Column::Time(rows.iter().map(|&r| all[r]).collect()))
        }
        DataType::UInt64 => Ok(labels::Column::UInt(
            take(array, rows)?
                .as_primitive::<UInt64Type>()
                .iter()
                .collect(),
        )),
        _ => static_column(array, rows),
    }
}

/// `rows` as the indices of an Arrow take: 32-bit where every position
/// fits, else 64-bit, so a position past 4,294,967,295 never wraps.
pub(crate) fn take_indices(rows: &[usize]) -> ArrayRef {
    if rows.iter().all(|&r| u32::try_from(r).is_ok()) {
        Arc::new(UInt32Array::from_iter_values(
            rows.iter().map(|&r| r as u32),
        ))
    } else {
        Arc::new(arrow_array::UInt64Array::from_iter_values(
            rows.iter().map(|&r| r as u64),
        ))
    }
}

/// The rows `rows` of `array`, in that order.
fn take(array: &ArrayRef, rows: &[usize]) -> Result<ArrayRef, CoreError> {
    arrow_select::take::take(array.as_ref(), take_indices(rows).as_ref(), None)
        .map_err(|_| internal("rows could not be taken"))
}

fn take_batch(batch: &RecordBatch, rows: &[usize]) -> Result<RecordBatch, CoreError> {
    arrow_select::take::take_record_batch(batch, take_indices(rows).as_ref())
        .map_err(|_| internal("rows could not be taken"))
}

/// Attaches `seeds` and names them as a request's key set.
pub(crate) fn key_set(asker: &Asker, seeds: RecordBatch) -> Result<KeySet, CoreError> {
    let columns = seeds
        .schema()
        .fields()
        .iter()
        .map(|f| {
            Ok(Field {
                name: f.name().clone(),
                column_type: ColumnType::from_arrow(f.name(), f.data_type())?,
                nullable: f.is_nullable(),
                metadata: Default::default(),
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let schema = seeds.schema();
    let attachment: AttachmentId =
        asker.attach(Attachment::Arrow(ArrowData::new(schema, vec![seeds])))?;
    Ok(KeySet {
        attachment,
        columns,
    })
}

/// The smallest and largest time of `table`'s time column, as the
/// reference's sampler reads them, once.
struct Bounds {
    min: i64,
    max: i64,
    latest: Option<usize>,
}

impl Bounds {
    fn include(&mut self, index: usize, min: Option<i64>, max: Option<i64>) {
        self.min = self.min.min(min.unwrap_or(TIME_MAX));
        if let Some(value) = max
            && (value > self.max || self.latest.is_none())
        {
            self.max = value;
            self.latest = Some(index);
        }
    }
}

/// What the run has read of its source, which it leaves the host
///: the memo handed back, or a new one.
struct Memo<'a> {
    asker: &'a Asker,
    memo: SamplerMemo,
}

impl Memo<'_> {
    /// Keeps the memo as what the run leaves.
    fn keep(&self) {
        self.asker.keep(self.memo.clone());
    }
}

/// The stored time values `times` read, kept in the memo the run leaves
/// where they are new. A SQL source refresh expires them at the next run;
/// a host provider keeps its E52 lifetime.
fn keep_stored_times(memo: &mut Memo<'_>, times: &Times) {
    let stored = times.stored_times();
    if stored != memo.memo.stored_times {
        memo.memo.stored_times = stored;
        memo.keep();
    }
}

/// The time bounds of `tables` together, the smallest of their smallest
/// times and the largest of their largest (`get_min_time` and
/// `get_max_time` over those tables, a table whose time column holds no
/// time counting as `pd.Timestamp.max` and `min`): each as the memo holds
/// it, read by a run of this materializer before, as the reference's
/// sampler reads them once and keeps them; the others read, in one
/// request, and kept. A fresh SQL source read expires earlier bounds, so
/// the memo reuses them only within that run; host providers retain E52.
async fn time_bounds(
    memo: &mut Memo<'_>,
    times: &Times,
    tables: &[&Table],
) -> Result<Bounds, CoreError> {
    let mut bounds = Bounds {
        min: TIME_MAX,
        max: TIME_MIN,
        latest: None,
    };
    if let Some(frames) = &times.frames {
        for (index, table) in tables.iter().enumerate() {
            let (min, max) = frames.time_bounds(&table.name)?;
            bounds.include(index, min, max);
        }
        return Ok(bounds);
    }
    let mut unknown: Vec<(&Table, String)> = Vec::new();
    for table in tables {
        let column = table
            .time_column
            .clone()
            .ok_or_else(|| internal("a table bounded in time has no time column"))?;
        let kept = memo
            .memo
            .bounds
            .iter()
            .any(|b| b.table == table.name && b.column == column);
        if !kept {
            unknown.push((table, column));
        }
    }
    if !unknown.is_empty() {
        let read = read_bounds(memo.asker, times, &unknown).await?;
        for ((table, column), (min, max)) in unknown.into_iter().zip(read) {
            memo.memo.bounds.push(MemoBounds {
                table: table.name.clone(),
                column,
                min,
                max,
            });
        }
        memo.keep();
    }
    for (index, table) in tables.iter().enumerate() {
        let column = table.time_column.as_deref();
        let Some(kept) = memo
            .memo
            .bounds
            .iter()
            .find(|b| b.table == table.name && Some(b.column.as_str()) == column)
        else {
            return Err(internal("a table's time bounds were not kept"));
        };
        bounds.include(index, kept.min, kept.max);
    }
    Ok(bounds)
}

/// The smallest and largest time of each table's time column, in the
/// order asked, one request for them all.
async fn read_bounds(
    asker: &Asker,
    times: &Times,
    tables: &[(&Table, String)],
) -> Result<Vec<(Option<i64>, Option<i64>)>, CoreError> {
    let answer = ask(
        asker,
        DataRequest::TimeBounds {
            columns: tables
                .iter()
                .map(|(table, column)| TableColumn {
                    table: table.source.clone(),
                    column: column.clone(),
                })
                .collect(),
        },
    )
    .await?;
    let batch = one_batch(&answer)?;
    if batch.num_rows() != tables.len() {
        return Err(crate::run::schema_mismatch(
            "expected",
            None,
            "the time bounds do not hold one row per column",
        ));
    }
    use sdm_contract::data::results::{BOUNDS_MAX, BOUNDS_MIN, BOUNDS_POSITION};
    // A position of either width: DuckDB writes the literal as an `int32`,
    // SQLite's driver reads every integer as an `int64`.
    let positions: Vec<Option<i64>> = {
        let column = aliased(&batch, BOUNDS_POSITION)?;
        if let Some(values) = column.as_primitive_opt::<Int32Type>() {
            values.iter().map(|v| v.map(i64::from)).collect()
        } else if let Some(values) = column.as_primitive_opt::<Int64Type>() {
            values.iter().collect()
        } else {
            return Err(crate::run::schema_mismatch(
                "expected",
                Some(BOUNDS_POSITION),
                "not an integer",
            ));
        }
    };
    let mins = times.bounds(aliased(&batch, BOUNDS_MIN)?, BOUNDS_MIN, true)?;
    let maxs = times.bounds(aliased(&batch, BOUNDS_MAX)?, BOUNDS_MAX, false)?;
    let mut out = vec![None; tables.len()];
    for row in 0..batch.num_rows() {
        let at = positions[row]
            .and_then(|p| usize::try_from(p).ok())
            .filter(|at| *at < tables.len() && out[*at].is_none())
            .ok_or_else(|| {
                crate::run::schema_mismatch(
                    "expected",
                    Some(BOUNDS_POSITION),
                    "a row names no column asked for",
                )
            })?;
        out[at] = Some((mins[row], maxs[row]));
    }
    Ok(out.into_iter().map(|b| b.unwrap_or((None, None))).collect())
}

/// The requests and policies the sampler needs of its provider, each
/// refused by name before anything is fetched, as a capability is refused
/// wherever the core reads it: the optional requests it
/// asks (`UNSUPPORTED_REQUEST` naming the request, as `DataAccess::plan`
/// refuses one undeclared), then where its source puts a null when it
/// orders (`null_order`), without which it is not asked for rows in an
/// order. The order the sampler keeps neighbors in, which a provider
/// declaring none would leave to the source.
fn sampling_capabilities(asker: &Asker) -> Result<NullOrder, CoreError> {
    let capabilities = asker.capabilities()?;
    for needed in [
        OptionalRequest::TimeBounds,
        OptionalRequest::SampleEntities,
        OptionalRequest::Neighbors,
        OptionalRequest::Lookup,
    ] {
        if !capabilities.optional.contains(&needed) && capabilities.fallback.is_none() {
            return Err(crate::compose::undeclared(needed.name()));
        }
    }
    capabilities.null_order.ok_or_else(|| not_yet("null_order"))
}

/// The sampler's check of the indexes its reads would use, under the
/// provider's index advice (`ProviderCapabilities::index_advice`): every
/// key and foreign key the source does not enforce as unique, less those
/// an index the advice counts covers, warned of as the reference warns of
/// them. A provider declaring no advice is not asked for its indexes and
/// gets no warning. The data layer reads the source's indexes (decision
/// E54): which columns an index covers, or that it cannot tell, is its
/// dialect's reading, never this module's.
///
/// The check is made once for a materializer: a run whose
/// memo says it was made skips it, as the reference builds its sampler,
/// and checks, once; a run that makes it keeps that in its memo, warning
/// given or not.
/// Each table's rows, counted once for a materializer where the provider
/// sizes its sampling by them (`ProviderCapabilities::sample_rows`,
/// `neighbor_lookback`; contract v28), as the reference's warehouse
/// samplers count every table of the graph, in its order, as they are
/// built (`num_rows_dict`); kept in the memo, so a later run counts none
/// again unless the run refreshes its SQL source (plan B), which expires
/// source-data facts. A provider declaring neither is asked nothing.
async fn table_rows(memo: &mut Memo<'_>, graph: &Graph) -> Result<(), CoreError> {
    let capabilities = memo.asker.capabilities()?;
    if !(capabilities.sample_rows || capabilities.neighbor_lookback) {
        return Ok(());
    }
    let mut counted = false;
    for table in &graph.tables {
        if memo.memo.rows.iter().any(|r| r.table == table.name) {
            continue;
        }
        let answer = ask(
            memo.asker,
            DataRequest::CountRows {
                table: table.source.clone(),
                filters: vec![],
            },
        )
        .await?;
        let rows = row_count(&answer)?;
        // A table of no rows, as the reference's warehouse table refuses
        // it when its sampler counts it (`databricks/table.py:402-411`).
        if rows == 0 {
            return Err(sdm_schema::infer::empty_table(
                &memo.asker.read_as(&table.source),
            ));
        }
        memo.memo.rows.push(MemoRows {
            table: table.name.clone(),
            rows,
        });
        counted = true;
    }
    if counted {
        memo.keep();
    }
    Ok(())
}

/// The most rows the draws of one request's context read, together: the
/// limit the in-memory fallback reads a table within by default.
const MOST_DRAWN: u64 = 5_000_000;

/// The size of the next draw, or why there is none: the labels keep as
/// many examples as the context asks for, the last draw held fewer rows
/// than were asked for (the source holds no more), or a larger draw would
/// pass [`MOST_DRAWN`]. Otherwise sized by the share of the rows drawn that
/// gave an example, a fifth again over, or twice the last where none did;
/// always larger than the last.
fn next_draw(
    asked: usize,
    drawn: usize,
    gathered: usize,
    context_examples: usize,
    drawn_rows: u64,
) -> Result<usize, ContextStop> {
    if gathered >= context_examples {
        return Err(ContextStop::Full);
    }
    if drawn < asked {
        return Err(ContextStop::SourceExhausted);
    }
    let sized = if gathered == 0 {
        asked.saturating_mul(2)
    } else {
        let wanted = context_examples as f64 * 1.2 * drawn as f64 / gathered as f64;
        wanted.ceil() as usize
    };
    let left = usize::try_from(MOST_DRAWN.saturating_sub(drawn_rows)).unwrap_or(usize::MAX);
    let larger = sized.max(asked + 1).min(left);
    if larger > asked {
        Ok(larger)
    } else {
        Err(ContextStop::RowBudget)
    }
}

/// A seeded sample of `n` entities of `entity`, `columns` in order, from
/// the rows meeting every filter: sized, for a provider sizing its draw by
/// the table's rows, by `rows`, or with `count`, by the rows the filters
/// keep, counted first.
#[allow(clippy::too_many_arguments, reason = "one sample request's fields")]
async fn drawn(
    asker: &Asker,
    times: &Times,
    entity: &Table,
    key: &str,
    columns: Vec<String>,
    n: usize,
    seed: Scalar,
    filters: Vec<Filter>,
    rows: Option<u64>,
    count: bool,
) -> Result<RecordBatch, CoreError> {
    let rows = if count {
        Some(row_count(
            &ask(
                asker,
                DataRequest::CountRows {
                    table: entity.source.clone(),
                    filters: filters.clone(),
                },
            )
            .await?,
        )?)
    } else {
        rows
    };
    times.read(
        asker,
        entity,
        one_batch(
            &ask(
                asker,
                DataRequest::SampleEntities {
                    table: entity.source.clone(),
                    key: vec![key.to_owned()],
                    n: n as u64,
                    seed,
                    columns,
                    filters,
                    // The schema's type of the key, for a provider that
                    // orders the draw by it (SQLite's, which reads the
                    // type the key's declaration fixes first).
                    key_dtype: asker
                        .samples_by_key_dtype()
                        .then(|| entity.column(key).map(|c| c.dtype))
                        .flatten(),
                    rows,
                },
            )
            .await?,
        )?,
    )
}

/// One aggregate row whose first column holds a nonnegative integer count.
pub(super) fn row_count(answer: &ArrowData) -> Result<u64, CoreError> {
    let batch = one_batch(answer)?;
    let unread =
        || crate::run::schema_mismatch("expected", None, "a row count is not one row of one count");
    if batch.num_rows() != 1 || batch.num_columns() == 0 {
        return Err(unread());
    }
    let column = batch.column(0);
    if column.is_null(0) {
        return Err(unread());
    }
    let count: i128 = if let Some(values) = column.as_primitive_opt::<Int64Type>() {
        values.value(0).into()
    } else if let Some(values) = column.as_primitive_opt::<Int32Type>() {
        values.value(0).into()
    } else if let Some(values) = column.as_primitive_opt::<arrow_array::types::UInt64Type>() {
        values.value(0).into()
    } else if let Some(values) = column.as_primitive_opt::<arrow_array::types::Decimal128Type>() {
        values.value(0)
    } else {
        return Err(unread());
    };
    u64::try_from(count).map_err(|_| unread())
}

/// The rows the memo counted of `table`, if it counted them.
fn rows_of(memo: &SamplerMemo, table: &str) -> Option<u64> {
    memo.rows.iter().find(|r| r.table == table).map(|r| r.rows)
}

/// The rate of rows per referenced row and second of each table with a
/// time column referring to another, for a provider whose neighbor reads
/// look back no further than the reference's warehouse samplers do
/// (`ProviderCapabilities::neighbor_lookback`, `_by_fkey`): the table's
/// rows over the referenced table's, over the seconds its time column
/// spans (at least one), each step a double as the reference's arithmetic
/// rounds it, the span its `Timedelta.total_seconds` (whole microseconds
/// over a million). None for any other provider, and none for a table
/// whose times or counts are not known.
async fn lookbacks(
    memo: &mut Memo<'_>,
    times: &Times,
    graph: &Graph,
) -> Result<Vec<crate::subgraph::Lookback>, CoreError> {
    if !memo.asker.capabilities()?.neighbor_lookback {
        return Ok(vec![]);
    }
    let mut timed: Vec<&Table> = Vec::new();
    for table in &graph.tables {
        if table.time_column.is_some()
            && graph.tables.iter().any(|dst| {
                graph
                    .referring(&dst.name)
                    .iter()
                    .any(|(src, _)| *src == table.name)
            })
        {
            timed.push(table);
        }
    }
    if timed.is_empty() {
        return Ok(vec![]);
    }
    // Every bound read in one request, as the reference reads its
    // sampler's bounds together.
    time_bounds(memo, times, &timed).await?;
    let mut out = Vec::new();
    for dst in &graph.tables {
        for (src, _) in graph.referring(&dst.name) {
            let Some(src_table) = timed.iter().find(|t| t.name == src) else {
                continue;
            };
            let bounds = time_bounds(memo, times, &[*src_table]).await?;
            let (Some(facts), Some(entities)) =
                (rows_of(&memo.memo, src), rows_of(&memo.memo, &dst.name))
            else {
                continue;
            };
            if entities == 0 || bounds.min > bounds.max {
                continue;
            }
            let micros = (i128::from(bounds.max) - i128::from(bounds.min)).div_euclid(1_000);
            #[allow(
                clippy::cast_precision_loss,
                reason = "integers to the nearest double, as the reference computes them"
            )]
            let (span, rate) = {
                let span = micros as f64 / 1e6;
                let rate = facts as f64 / entities as f64;
                (span, rate)
            };
            let span = if span < 1.0 { 1.0 } else { span };
            if out
                .iter()
                .any(|l: &crate::subgraph::Lookback| l.src == src && l.dst == dst.name)
            {
                continue;
            }
            out.push(crate::subgraph::Lookback {
                src: src.to_owned(),
                dst: dst.name.clone(),
                rate: rate / span,
            });
        }
    }
    Ok(out)
}

async fn missing_indexes(
    memo: &mut Memo<'_>,
    graph: &Graph,
    advice: Option<IndexAdvice>,
) -> Result<(), CoreError> {
    if memo.memo.indexes_checked {
        return Ok(());
    }
    check_indexes(memo.asker, graph, advice).await?;
    memo.memo.indexes_checked = true;
    memo.keep();
    Ok(())
}

async fn check_indexes(
    asker: &Asker,
    graph: &Graph,
    advice: Option<IndexAdvice>,
) -> Result<(), CoreError> {
    match advice {
        None => Ok(()),
        Some(IndexAdvice::SingleColumn) => check_single_columns(asker, graph).await,
        Some(IndexAdvice::LeadingColumn) => check_leading_columns(asker, graph).await,
    }
}

/// The reference's warning of the indexes missing, by its two counts: the
/// indices and the tables they are missing from; the host words it.
fn warn_missing(asker: &Asker, indexes: usize, tables: usize) {
    // Which of the reference's sentences, by its two counts' number
    //.
    let (variant, sentence) = match (indexes == 1, tables == 1) {
        (true, true) => ("index_table", Sentence::MissingIndexTable),
        (true, false) => ("index_tables", Sentence::MissingIndexTables),
        (false, true) => ("indices_table", Sentence::MissingIndicesTable),
        (false, false) => ("indices_tables", Sentence::MissingIndicesTables),
    };
    asker.warn(CoreWarning {
        fields: [
            ("indices".to_owned(), count(indexes)),
            ("tables".to_owned(), count(tables)),
            ("variant".to_owned(), Detail::text(variant)),
        ]
        .into(),
        ..CoreWarning::new(
            sentence,
            "indices the sampler's reads would use are missing",
        )
    });
}

/// [`IndexAdvice::LeadingColumn`], the reference's SQLite sampler's check
/// (`SQLiteSampler.__init__`): each table's key, and each foreign key with
/// its table's time column where it has one, that the source does not
/// enforce as unique, in the reference's order (the tables with keys, then
/// the links); then each such table's indexes, read one table at a time,
/// each index's columns by its name where the list does not give them; an
/// index whose first column is a read's first serves it. What is left is
/// warned of, by tuple and table.
async fn check_leading_columns(asker: &Asker, graph: &Graph) -> Result<(), CoreError> {
    let mut wanted: Vec<(&Table, Vec<Vec<String>>)> = Vec::new();
    for table in &graph.tables {
        if let Some(key) = &table.primary_key
            && let Some(column) = table.column(key)
            && !column.unique
        {
            push_read(&mut wanted, table, vec![key.clone()]);
        }
    }
    for edge in &graph.edges {
        let Some(table) = graph.table(&edge.child) else {
            continue;
        };
        let joined = edge.column()?;
        if let Some(column) = table.column(joined)
            && !column.unique
        {
            let read = match &table.time_column {
                // A time the run derives is held in memory, never read by
                // an index of the source.
                Some(time) if table.column(time).is_some() && !names::is_reserved(time) => {
                    vec![joined.to_owned(), time.clone()]
                }
                _ => vec![joined.to_owned()],
            };
            push_read(&mut wanted, table, read);
        }
    }
    let mut missing: Vec<usize> = Vec::new();
    for (table, mut reads) in wanted {
        let answer = describe(
            asker,
            DataRequest::Describe {
                tables: vec![table.source.clone()],
                part: DescribePart::Indexes,
            },
        )
        .await?;
        let CatalogAnswer::Indexes(indexes) = answer else {
            return Err(internal(
                "the data layer read another part of the catalog than was asked for",
            ));
        };
        for index in indexes {
            let first = match index.columns {
                IndexCoverage::Resolved(columns) => columns.into_iter().next(),
                IndexCoverage::Unresolved => None,
                IndexCoverage::Named(name) => {
                    // The index is its table's schema's object.
                    let mut relation = table.source.clone();
                    if let Some(last) = relation.source.last_mut() {
                        *last = name;
                    }
                    let answer = describe(
                        asker,
                        DataRequest::Describe {
                            tables: vec![relation],
                            part: DescribePart::IndexColumns,
                        },
                    )
                    .await?;
                    let CatalogAnswer::IndexColumns(columns) = answer else {
                        return Err(internal(
                            "the data layer read another part of the catalog than was asked for",
                        ));
                    };
                    columns.into_iter().next().flatten()
                }
            };
            reads.retain(|read| Some(&read[0]) != first.as_ref());
        }
        if !reads.is_empty() {
            missing.push(reads.len());
        }
    }
    if !missing.is_empty() {
        warn_missing(asker, missing.iter().sum(), missing.len());
    }
    Ok(())
}

/// `read`, a read of `table` wanting an index, added once, its table's
/// reads kept in the order first wanted.
fn push_read<'a>(
    wanted: &mut Vec<(&'a Table, Vec<Vec<String>>)>,
    table: &'a Table,
    read: Vec<String>,
) {
    match wanted.iter_mut().find(|(t, _)| t.name == table.name) {
        Some((_, reads)) => {
            if !reads.contains(&read) {
                reads.push(read);
            }
        }
        None => wanted.push((table, vec![read])),
    }
}

/// [`IndexAdvice::SingleColumn`], DuckDB's: every key and foreign key the
/// source does not enforce as unique, less those an index over exactly
/// that one column covers, read from the source's whole index list.
async fn check_single_columns(asker: &Asker, graph: &Graph) -> Result<(), CoreError> {
    let mut missing: Vec<(String, Vec<String>)> = Vec::new();
    let mut add = |table: &str, column: &str| match missing.iter_mut().find(|(t, _)| t == table) {
        Some((_, columns)) => {
            if !columns.iter().any(|c| c == column) {
                columns.push(column.to_owned());
            }
        }
        None => missing.push((table.to_owned(), vec![column.to_owned()])),
    };
    for table in &graph.tables {
        if let Some(key) = &table.primary_key
            && let Some(column) = table.column(key)
            && !column.unique
        {
            add(&table.name, key);
        }
    }
    for edge in &graph.edges {
        let joined = edge.column()?;
        if let Some(column) = graph.table(&edge.child).and_then(|t| t.column(joined))
            && !column.unique
        {
            add(&edge.child, joined);
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    let answer = describe(
        asker,
        DataRequest::Describe {
            tables: vec![],
            part: DescribePart::Indexes,
        },
    )
    .await?;
    let CatalogAnswer::Indexes(indexes) = answer else {
        return Err(internal(
            "the data layer read another part of the catalog than was asked for",
        ));
    };
    // An index is the source's, named by the source's name of its table:
    // it covers each table of the graph read from that one.
    for index in indexes {
        // Only an index over exactly one column, resolved, serves a read;
        // one the reader could not resolve serves none, as the reference
        // reads no column from it.
        let IndexCoverage::Resolved(columns) = &index.columns else {
            continue;
        };
        let [column] = columns.as_slice() else {
            continue;
        };
        // A relation of several parts names its table by them, which an
        // index's one name does not say: it is covered by none (design
        // names only one part).
        for table in graph
            .tables
            .iter()
            .filter(|t| t.source.single() == Some(index.table.as_str()))
        {
            if let Some(at) = missing.iter().position(|(t, _)| *t == table.name) {
                missing[at].1.retain(|c| c != column);
                if missing[at].1.is_empty() {
                    missing.remove(at);
                }
            }
        }
    }
    if !missing.is_empty() {
        let indexes: usize = missing.iter().map(|(_, c)| c.len()).sum();
        warn_missing(asker, indexes, missing.len());
    }
    Ok(())
}

fn warn(asker: &Asker, sentence: Sentence, message: &str) {
    asker.warn(CoreWarning::new(sentence, message));
}

/// Holds the schema `materialize` is handed as the reference holds a
/// schema it is asked to make a request of (`Schema.check_consistent`,
/// ): the columns it joins on marked again, from what the
/// host holds, so a host's edit is followed as the reference's schema
/// follows it; each column's meaning one its values can carry, as the
/// language answers it (`Stype.supports_dtype`); each time column of the
/// timestamp meaning, as the engine's table takes one (from fix
/// round 1, found by the differential: a time column set on a column the
/// schema joins on keeps its identifier's meaning); and each link able to
/// join. Before anything else of the call is read, as the reference asks
/// it before the gathering starts.
/// Refuses a schema whose column means what its data type cannot carry,
/// before anything else of the call is read, as the reference refuses it
///: with `types`, as the caller holds it, as its `check_consistent`
/// reads the caller's schema, a column named by no data type the client
/// knows let through; without, as the source gave it, as its engine refuses
/// a column of an incompatible semantic type when it reads the table in
/// place.
pub(crate) fn meanings_carried(
    description: &SourceDescription,
    types: Option<&sdm_schema::assemble::HostTypes>,
) -> Result<(), CoreError> {
    let mut marked = description.clone();
    sdm_schema::assemble::mark_keys(&mut marked);
    for table in &marked.tables {
        for column in &table.columns {
            let unknown = types.is_some_and(|t| t.is_unknown(&table.name, &column.name));
            if unknown
                || crate::edit::supports(column.stype, column.dtype)
                || column.stype == Stype::Timestamp && column.timestamp_format.is_some()
            {
                continue;
            }
            let stype = name_of(serde_json::to_value(column.stype));
            return Err(match types {
                // As `check_consistent` says it, quoting the type the
                // caller's schema holds.
                Some(types) => not_carried(Sentence::MeaningNotCarried, &table.name, &column.name)
                    .with_field("reason", Detail::text("meaning_not_carried"))
                    .with_field(
                        "dtype",
                        Detail::text(types.name(&table.name, &column.name, column.dtype)),
                    )
                    .with_field("stype", Detail::text(stype)),
                // As the reference's engine says it when it reads the table
                // in place, naming the source's type in the language's
                // name.
                None => not_carried(
                    Sentence::IncompatibleSemanticType,
                    &table.name,
                    &column.name,
                )
                .with_field("reason", Detail::text("incompatible_semantic_type"))
                .with_field(
                    "dtype",
                    Detail::text(name_of(serde_json::to_value(column.dtype))),
                )
                .with_field("stype", Detail::text(stype)),
            });
        }
    }
    Ok(())
}

/// A contract enum's name, as its JSON spells it.
fn name_of(value: Result<serde_json::Value, serde_json::Error>) -> String {
    value
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

fn not_carried(sentence: Sentence, table: &str, column: &str) -> CoreError {
    invalid(
        sentence,
        "a column's meaning is not one its values can carry",
        "schema",
    )
    .with_field("table", Detail::text(table))
    .with_field("column", Detail::text(column))
}

/// The reference's `Schema.check_consistent` over the caller's schema,
/// before its engine reads anything (`relational.py:514`): the key columns
/// marked as the schema joins on them (`_mark_key_columns`), then each link
/// able to join, each column's type read by the name `types` gives it (the
/// host's). Each column's meaning against the type the caller gave it is
/// that check's other half, [`meanings_carried`] with the host's types,
/// made where the run is asked (dispatch).
fn consistent(
    description: &mut SourceDescription,
    types: &sdm_schema::assemble::HostTypes,
) -> Result<(), CoreError> {
    sdm_schema::assemble::mark_keys(description);
    sdm_schema::assemble::check_links(description, types)
}

/// The reference's engine's refusals of the schema over the tables it read
/// and kept, each over the types the source holds, in its order: each
/// column's meaning set on the engine's table (`relational.py:551`,
/// `Column.__setattr__`), one its values can carry, and a time column's
/// the timestamp meaning (the engine's table takes a time column only of
/// it: one the schema joins on keeps its identifier's); then the edges, as
/// `Graph.validate` refuses them (`relational.py:418`). `description`'s
/// key columns are marked ([`consistent`]).
fn kept_checks(description: &SourceDescription) -> Result<(), CoreError> {
    meanings_carried(description, None)?;
    for table in &description.tables {
        // A time the run derives (a path, whole numbers, the key) keeps
        // its column's own meaning (`sdm_schema::derive`).
        if let Some(time) = &table.time_column
            && sdm_schema::derive::derived(description, table).is_none()
            && table
                .columns
                .iter()
                .any(|c| c.name == *time && c.stype != Stype::Timestamp)
        {
            return Err(invalid(
                Sentence::TimeColumnNotATime,
                "a table's time column does not mean a time",
                "time_column",
            )
            .with_field("table", Detail::text(&table.name))
            .with_field("column", Detail::text(time)));
        }
    }
    sdm_schema::assemble::check_edges(description)
}

/// The names of options the host passes without their values
/// (`Materialize::options`): every sampling option the
/// reference takes travels in the call's values, so any name here is the
/// host's fault, `INVALID_REQUEST`, refused before anything of the call is
/// read.
fn options_taken(inputs: &Inputs) -> Result<(), CoreError> {
    if inputs.options.is_empty() {
        return Ok(());
    }
    Err(invalid(
        Sentence::OptionsWithoutValues,
        "an option named is not one of the sampling options",
        "options",
    ))
}

/// A seed for an unseeded sample (`random_seed=None`), a new one each
/// call, as the reference draws a new sample each call: the host's clock
/// (`HostFacts.now`, the core reading none of its own), mixed by
/// SplitMix64's finalizer, at most the provider's largest seed. Every
/// provider then draws as it draws under a seed, and the sample is judged
/// by its properties (I-2).
fn fresh_seed(now: &Scalar, max_seed: u64) -> u64 {
    let clock = match now {
        Scalar::Timestamp { value, .. } => *value as u64,
        _ => 0,
    };
    let mut z = clock.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let drawn = z ^ (z >> 31);
    match max_seed.checked_add(1) {
        Some(bound) => drawn % bound,
        None => drawn,
    }
}

/// The rows of `array` holding a NaN: none but in a float column.
fn nan_rows(array: &ArrayRef) -> BTreeSet<usize> {
    use arrow_array::types::{Float32Type, Float64Type};
    match array.data_type() {
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_some_and(f32::is_nan))
            .map(|(row, _)| row)
            .collect(),
        DataType::Float64 => array
            .as_primitive::<Float64Type>()
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_some_and(f64::is_nan))
            .map(|(row, _)| row)
            .collect(),
        _ => BTreeSet::new(),
    }
}

/// Refuses a column of the schema named as the wire names a column of its
/// own (`instance_id`, `__kumo_anchor_time`), as the client refuses it
/// (`_refuse_a_name_the_wire_reserves`): `INVALID_SCHEMA`, naming each
/// table and column, in order.
fn reserved(description: &SourceDescription) -> Result<(), CoreError> {
    let mut taken: Vec<(&str, &str)> = description
        .tables
        .iter()
        .flat_map(|t| {
            t.columns
                .iter()
                .filter(|c| names::WIRE_RESERVED.contains(&c.name.as_str()))
                .map(move |c| (t.name.as_str(), c.name.as_str()))
        })
        .collect();
    if taken.is_empty() {
        return Ok(());
    }
    taken.sort_unstable();
    let list = |names: Vec<&str>| {
        Detail::List(
            names
                .into_iter()
                .map(|n| Scalar::Utf8(n.to_owned()))
                .collect(),
        )
    };
    // Each named as `table.column`, and a name for it that the request does
    // not need (`_unreserved`), for the host's words.
    let unreserved = |column: &str| {
        let suggested = format!("{}_from_the_data", column.trim_start_matches('_'));
        if names::WIRE_RESERVED.contains(&suggested.as_str()) {
            format!("{column}_")
        } else {
            suggested
        }
    };
    Err(CoreError::new(
        if taken.len() > 1 {
            Sentence::WireReservedSeveral
        } else {
            Sentence::WireReservedOne
        },
        "a column of the schema has a name the request needs for its own",
    )
    .with_field("tables", list(taken.iter().map(|(t, _)| *t).collect()))
    .with_field("columns", list(taken.iter().map(|(_, c)| *c).collect()))
    .with_field(
        "reserved",
        Detail::List(
            taken
                .iter()
                .map(|(t, c)| Scalar::Utf8(format!("{t}.{c}")))
                .collect(),
        ),
    )
    .with_field(
        "renamed",
        Detail::List(
            taken
                .iter()
                .map(|(_, c)| Scalar::Utf8(unreserved(c)))
                .collect(),
        ),
    ))
}

/// A list of names as a warning's field.
fn names<'a>(names: impl IntoIterator<Item = &'a str>) -> Detail {
    Detail::List(
        names
            .into_iter()
            .map(|n| Scalar::Utf8(n.to_owned()))
            .collect(),
    )
}

fn linked_tables<'a>(graph: &'a Graph, entity: &'a str) -> BTreeSet<&'a str> {
    let mut linked = BTreeSet::from([entity]);
    let mut queue = vec![entity];
    while let Some(at) = queue.pop() {
        for edge in &graph.edges {
            for (from, to) in [(&edge.child, &edge.parent), (&edge.parent, &edge.child)] {
                if from == at && linked.insert(to.as_str()) {
                    queue.push(to.as_str());
                }
            }
        }
    }
    linked
}

/// The notices of what the request leaves out, given as the client gives
/// them after it gathers, each a code and fields the host words: the
/// schema's tables the request does not carry, those no edge of the graph
/// the request was built over connects to the entity table apart from those
/// linked and reached by no row (`_warn_of_tables_left_out`), less the
/// tables of values the run added, `values`. The graph, not
/// the schema's links, since the entity can be a table the run added, a
/// table of a column's values, linked only there; the columns left out because the
/// model does not read them, `unread` ([`warn_of_unread_columns`]); and the
/// context examples that answered the question, taken out
/// (`_drop_context_that_answers_the_question`).
#[allow(clippy::too_many_arguments, reason = "each a part of what is noticed")]
fn notices(
    asker: &Asker,
    graph: &Graph,
    values: &BTreeSet<String>,
    asked: &Asked,
    sent: &BTreeSet<String>,
    unread: &[(String, String)],
    answering: usize,
    windowed: bool,
) {
    // The schema's tables: the graph's, apart from the tables of values
    // the run adds, which the caller never named.
    let mut missing: Vec<&str> = graph
        .tables
        .iter()
        .map(|t| t.name.as_str())
        .filter(|n| !values.contains(*n) && !sent.contains(*n))
        .collect();
    missing.sort_unstable();
    // The tables a path of edges connects to the entity table, read in
    // both directions (`_tables_linked_to`).
    let linked = linked_tables(graph, &asked.entity_table);
    let (unreached, unlinked): (Vec<&str>, Vec<&str>) =
        missing.into_iter().partition(|n| linked.contains(n));
    let several = |n: usize| if n > 1 { "several" } else { "one" };
    if !unlinked.is_empty() {
        asker.warn(CoreWarning {
            fields: [
                ("variant".to_owned(), Detail::text(several(unlinked.len()))),
                ("tables".to_owned(), names(unlinked.iter().copied())),
                (
                    "entity_table".to_owned(),
                    Detail::text(names::shown_table(&asked.entity_table)),
                ),
            ]
            .into(),
            ..CoreWarning::new(
                if unlinked.len() > 1 {
                    Sentence::TablesUnlinkedSeveral
                } else {
                    Sentence::TablesUnlinkedOne
                },
                "tables of the schema no relationship connects are not in the request",
            )
        });
    }
    if !unreached.is_empty() {
        asker.warn(CoreWarning {
            fields: [
                ("variant".to_owned(), Detail::text(several(unreached.len()))),
                ("tables".to_owned(), names(unreached.iter().copied())),
            ]
            .into(),
            ..CoreWarning::new(
                if unreached.len() > 1 {
                    Sentence::TablesUnreachedSeveral
                } else {
                    Sentence::TablesUnreachedOne
                },
                "tables linked into the schema were reached by no row sampled",
            )
        });
    }
    warn_of_unread_columns(asker, sent, unread);
    if answering > 0 {
        asker.warn(CoreWarning {
            fields: [
                (
                    "variant".to_owned(),
                    Detail::text(if windowed { "windowed" } else { "static" }),
                ),
                ("examples".to_owned(), count(answering)),
            ]
            .into(),
            ..CoreWarning::new(
                if windowed {
                    Sentence::ContextAnswersWindowed
                } else {
                    Sentence::ContextAnswersStatic
                },
                "context examples answering the question were taken out",
            )
        });
    }
}

/// The body of a `materialize` run.
/// Default forecast horizon when the host supplies no lower limit.
pub const MOST_PARTS: u32 = crate::pql::MAX_TIMEFRAMES as u32;

/// One call's payload as gathered: its bytes, and the rows it scores.
pub(crate) type Call = (Vec<u8>, u64);

/// What one question's run gathered: each call's payload, in order (one
/// for a request of no more rows than one call scores), and its query's
/// text; or, for the test-only `labels` operation, its result.
pub(crate) enum Gathered {
    Request(Vec<Call>, String, ContextReport, Option<ArrayRef>),
    #[cfg_attr(not(feature = "test-ops"), allow(dead_code))]
    Done(OperationResult),
}

/// Source lookup seeds contain any training prefix followed by the scored
/// keys. Keep the original scoring values for diagnostics after casting.
struct LookupKeys<'a> {
    seeds: &'a ArrayRef,
    original: &'a ArrayRef,
    field: &'a str,
}

impl LookupKeys<'_> {
    fn prefix(&self) -> usize {
        self.seeds.len() - self.original.len()
    }

    fn record(
        &self,
        table: &str,
        missing: &mut keys::MissingEntities,
        at: usize,
        time: bool,
    ) -> Result<(), CoreError> {
        let row = at.checked_sub(self.prefix()).ok_or_else(|| {
            CoreError::new(
                Sentence::SampledContextChanged,
                "a sampled row disappeared before lookup",
            )
            .with_field("reason", Detail::text("sampled_context_changed"))
            .with_field("table", Detail::text(table))
        })?;
        missing.record(self.original, row, time);
        Ok(())
    }
}

/// Validate one-row entity lookup identities before labels or overlap filtering.
/// `start` leaves the already checked training prefix outside scoring diagnostics.
fn checked_lookup(
    entity: &Table,
    key: &str,
    looked_up: &RecordBatch,
    requested: &LookupKeys,
    missing: &mut keys::MissingEntities,
) -> Result<Vec<usize>, CoreError> {
    let start = requested.prefix();
    let examples_total = requested.seeds.len();
    let positions = batches(looked_up, examples_total)?;
    // A key the source enforces unique is held by one row each: a
    // dialect may leave its count out (`SEED_KEY_UNIQUE`), and any
    // other count is read.
    let unique = entity.column(key).is_some_and(|c| c.unique);
    let matches = match looked_up.column_by_name(MATCHES_COLUMN) {
        None if unique => None,
        _ => Some(
            named(looked_up, MATCHES_COLUMN)?
                .as_primitive_opt::<Int64Type>()
                .ok_or_else(|| {
                    crate::run::schema_mismatch("expected", Some(MATCHES_COLUMN), "not int64")
                })?,
        ),
    };
    // Each requested entity that more than one row holds, in the order
    // the caller gave them, each value once, as the reference names
    // them (`_refuse_an_id_scored_twice`): the table, its key and the
    // values, values of the caller's own call.
    let mut repeated: Vec<usize> = positions
        .iter()
        .enumerate()
        .filter(|&(row, &at)| at >= start && matches.is_some_and(|m| m.value(row) > 1))
        .map(|(_, &at)| at)
        .collect();
    if !repeated.is_empty() {
        repeated.sort_unstable();
        repeated.dedup();
        let mut keys: Vec<Scalar> = Vec::with_capacity(repeated.len());
        for at in repeated {
            let value = sdm_engine::keys::named(requested.original.as_ref(), at - start);
            if !keys.contains(&value) {
                keys.push(value);
            }
        }
        // Said of the first five, and how many more, as the reference
        // says them (`_refuse_an_id_scored_twice`).
        let (sentence, more) = match keys.len() {
            1 => (Sentence::HeldBySeveralRowsOne, 0),
            2..=5 => (Sentence::HeldBySeveralRows, 0),
            n => (Sentence::HeldBySeveralRowsMany, n - 5),
        };
        let mut refused = invalid(
            sentence,
            "an entity to predict for is held by more than one row, so which is meant \
                 would be a guess",
            requested.field,
        );
        if more > 0 {
            refused = refused
                .with_field("shown", Detail::List(keys[..5].to_vec()))
                .with_field("more", count(more));
        }
        return Err(refused
            .with_field("reason", Detail::text("held_by_several_rows"))
            .with_field("table", Detail::text(&entity.name))
            .with_field("key", Detail::text(key))
            .with_field("keys", Detail::List(keys)));
    }
    let found: BTreeSet<usize> = positions
        .iter()
        .enumerate()
        .filter_map(|(row, &at)| {
            matches
                .is_none_or(|counts| counts.value(row) > 0)
                .then_some(at)
        })
        .collect();
    if found.len() != examples_total {
        for at in (0..examples_total).filter(|at| !found.contains(at)) {
            requested.record(&entity.name, missing, at, false)?;
        }
    }
    Ok(positions)
}

/// Admit both scored keys and explicitly selected context keys by the same type rules.
fn typed_indices(
    indices: &ArrayRef,
    entity: &Table,
    key: &str,
    frames: Option<&frames::FrameGraph>,
    held: &DataType,
    field: &str,
) -> Result<ArrayRef, CoreError> {
    let folded_from =
        crate::folding::folded_from(key, entity.columns.iter().map(|c| c.name.as_str()));
    let typed = match folded_from {
        Some(column) => {
            let held = match &frames {
                Some(frames) => frames.column_type(&entity.name, &column)?,
                None => entity
                    .column(&column)
                    .map(|c| c.received.to_arrow())
                    .ok_or_else(|| internal("a folded key's column is not in the graph"))?,
            };
            let uncast = || {
                invalid(
                    Sentence::EntityUncast,
                    "an entity to predict for does not cast to the type of the entity table's key",
                    field,
                )
            };
            let mut exact = None;
            let typed = match &held {
                DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => {
                    exact = match indices.data_type() {
                        DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => {
                            Some(Arc::clone(indices))
                        }
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
                            let zone = match &held {
                                DataType::Timestamp(_, zone) => zone.clone(),
                                _ => None,
                            };
                            Some(
                                arrow_cast::cast(
                                    indices,
                                    &DataType::Timestamp(ArrowUnit::Nanosecond, zone),
                                )
                                .map_err(|_| uncast())?,
                            )
                        }
                        _ => None,
                    };
                    arrow_cast::cast(indices, &held).map_err(|_| uncast())?
                }
                _ => keys::cast(indices, &held)?,
            };
            let encoded =
                sdm_engine::fold::encode_arrays(&[typed], std::slice::from_ref(&column), &[false])?;
            // Narrowing a timestamp must never turn a missing key into
            // a different, existing instant, including lookup seeds.
            if let Some(exact) = exact
                && sdm_engine::fold::encode_arrays(&[exact], &[column], &[false])? != encoded
            {
                return Err(uncast());
            }
            Arc::new(encoded) as ArrayRef
        }
        None => keys::cast(indices, held)?,
    };
    Ok(typed)
}

/// Judge a forecast as a whole. Earlier steps may already have elapsed.
pub(crate) fn warn_prediction(asker: &Asker, now: &Scalar, reports: &[ContextReport]) {
    let Scalar::Timestamp { unit, value, .. } = now else {
        return;
    };
    let now = i128::from(*value) * if *unit == Unit::Us { 1000 } else { 1 };
    let Some(window) = reports.last().and_then(|r| r.prediction_window.as_deref()) else {
        return;
    };
    let future = i128::from(window.anchor_ns) > now;
    let mut warning = match window.inferred_from.as_deref() {
        Some(source) if future => CoreWarning::new(
            Sentence::PredictionInFuture,
            "the inferred prediction date is in the future",
        )
        .with_field("source", Detail::text(source)),
        Some(source)
            if window
                .end_inclusive_ns
                .is_some_and(|end| i128::from(end) < now) =>
        {
            CoreWarning::new(
                Sentence::PredictionInPast,
                "the inferred forecast is entirely in the past",
            )
            .with_field("source", Detail::text(source))
        }
        None if future => CoreWarning::new(
            Sentence::ExplicitPredictionInFuture,
            "the supplied prediction date is in the future",
        ),
        _ => return,
    };
    if !future && let Some(end) = window.end_inclusive_ns {
        warning = warning.with_field("end", coverage::at_detail(end));
    }
    asker.warn(warning.with_field("anchor", coverage::at_detail(window.anchor_ns)));
}

pub(crate) async fn run(asker: Asker, inputs: Inputs) -> Result<OperationResult, CoreError> {
    let now = inputs.facts.now.clone();
    let result = gather(asker.clone(), inputs).await?;
    if let OperationResult::Materialize(request) = &result {
        warn_prediction(&asker, &now, &request.context);
    }
    Ok(result)
}

async fn gather(asker: Asker, mut inputs: Inputs) -> Result<OperationResult, CoreError> {
    if let Some(scoring) = &inputs.candidate_prediction {
        crate::ranking::check_prediction(scoring, &inputs)?;
        inputs.query.text = crate::pql::candidate_query(
            &inputs.query.text,
            scoring.threshold.is_some(),
            &inputs.facts,
            &*inputs.zones,
        )?;
    }
    let Resolved {
        steps,
        ranked,
        facts,
        links,
        named,
        filters,
    } = resolved(&inputs);
    inputs.filters = filters;
    if inputs.indices.is_none() && !named {
        return Err(invalid(
            Sentence::IndicesAbsent,
            "no entities to score",
            "indices",
        ));
    }
    // A ranking, asked as one binary question per candidate.
    if let Some(plan) = ranked {
        if crate::pql::explained_query(&inputs.query.text).is_some() {
            return Err(CoreError::new(
                Sentence::ModelLacksOutputs,
                "explanations are unavailable for client-assembled candidate rankings",
            )
            .with_field("model", Detail::text("kumo-relational"))
            .with_field("unsupported_outputs", names(["explanation"]))
            .with_field(
                "supported_outputs",
                names(["prediction", "scores", "rankings"]),
            ));
        }
        return crate::ranking::materialize(asker, inputs, plan, facts).await;
    }
    // Candidates on a question that ranks nothing, refused before anything
    // is gathered, as the client's `parts_of` refuses them; a query that
    // does not resolve is refused as itself, below.
    if inputs.candidates.is_some() && facts.is_some() {
        return Err(crate::ranking::candidates_on_no_ranking());
    }
    // A link target asked without candidates, refused before anything is
    // read, since no released model serves the request it would build.
    if links {
        return Err(sdm_request::predict::temporal_link_unserved());
    }
    let Some(steps) = steps else {
        return match one(&asker, inputs, None).await? {
            Gathered::Done(result) => Ok(result),
            Gathered::Request(calls, query, report, selected) => {
                // The first call's payload is the state's, and each later
                // call's a batch of it, in order (`main`'s multi-call
                // `predict`): `predict` sends them one after another.
                let mut calls = calls.into_iter();
                let (first, _) = calls
                    .next()
                    .ok_or_else(|| internal("a request gathered as no call"))?;
                let (payload, query) = attach_request(&asker, first, &query)?;
                let mut batches = Vec::new();
                for (later, rows) in calls {
                    batches.push(RequestBatch {
                        payload: asker.attach(Attachment::Bytes(later))?,
                        rows,
                        request_id: None,
                    });
                }
                Ok(OperationResult::Materialize(Materialized {
                    selected: attach_selected(&asker, selected)?,
                    examples: None,
                    state: RequestState {
                        version: REQUEST_STATE_VERSION,
                        payload,
                        query,
                        forecast: None,
                        batches: (!batches.is_empty()).then_some(batches),
                        ranking: None,
                    },
                    query: facts,
                    context: vec![report],
                }))
            }
        };
    };
    // A forecast, asked as one regression per step, each gathered as the
    // client's `_in_parts` gathers it: in order, each by a
    // materializer of its own, so with no memo of an earlier one's reads,
    // each refusal naming the step it happened in (`forecast_step`).
    // The materializer's own memo is left as it was handed, done or failed,
    // as the client's per-step materializers leave the caller's untouched.
    // The client's refusals of a forecast before it gathers anything
    // (`parts_of`): `top_k`, which ranks, then more steps than the host's
    // limit (`_refuse_too_many`).
    if inputs
        .values
        .as_ref()
        .is_some_and(|values| values.get("top_k").is_some())
    {
        return Err(CoreError::new(
            Sentence::ForecastTopK,
            "top_k is a ranking's, and a forecast ranks nothing",
        )
        .with_field("field", Detail::text("top_k")));
    }
    // The host's limit is checked against the plan's count before any step
    // is written, so nothing grows with a count past it.
    let most = inputs.most_parts.unwrap_or(MOST_PARTS);
    if steps.count > u64::from(most) {
        return Err(CoreError::new(
            Sentence::TooManySteps,
            "a forecast asks for more steps than the host's limit, one call each",
        )
        .with_field("field", Detail::text("query"))
        .with_field("steps", Detail::Scalar(Scalar::UInt64(steps.count)))
        .with_field("limit", Detail::Scalar(Scalar::UInt32(most))));
    }
    // Then, before anything is gathered, as the client's `_in_parts`
    // refuses them (`main`'s 1fc5a686): the batch size asked for, a step
    // being one call (a forecast over more entities than one call scores
    // would make the steps times the batches), and the population each step
    // gathers, counted across the steps.
    let after_intersection =
        PartKind::Forecast.row_limit(&inputs, steps.count, steps.has_entity_list)?;
    let handed = inputs.memo.clone().unwrap_or_else(|| SamplerMemo {
        source: inputs.source.clone(),
        ..SamplerMemo::default()
    });
    // Within the checked bound, a `u32` (the limit's type).
    let bound = u32::try_from(steps.count).map_err(|_| internal("a forecast's steps past u32"))?;
    let mut selected = None;
    let mut gathered = Vec::with_capacity(bound as usize);
    for step in 1..=bound {
        let mut asked = inputs.next_part();
        // Each step is asked with the query's `via` (`path-choice.md`).
        asked.query.text = steps.step(u64::from(step));
        asked.memo = None;
        let tagged = |e: CoreError| in_step(e, step, bound);
        let done = one(&asker, asked, after_intersection).await;
        asker.keep(handed.clone());
        match done.map_err(tagged)? {
            Gathered::Done(result) => return Ok(result),
            // A step scores no more rows than one call (refused above), so
            // it is gathered as one call.
            Gathered::Request(calls, query, report, ids) => match <[Call; 1]>::try_from(calls) {
                Ok([(payload, _)]) => {
                    selected = ids;
                    gathered.push((step, payload, query, report));
                }
                Err(_) => return Err(internal("a forecast's step gathered as several calls")),
            },
        }
    }
    let mut attached = Vec::with_capacity(gathered.len());
    let mut context = Vec::with_capacity(gathered.len());
    for (step, payload, query, report) in gathered {
        context.push(report);
        let (payload, query) = attach_request(&asker, payload, &query)?;
        attached.push(ForecastStep {
            step,
            payload,
            query,
            request_id: None,
        });
    }
    let first = attached.remove(0);
    if bound > 1 {
        asker.warn(
            CoreWarning::new(
                Sentence::ForecastCalls,
                "the forecast uses one model call per step",
            )
            .with_fields([("steps", count(bound as usize))]),
        );
    }
    Ok(OperationResult::Materialize(Materialized {
        selected: attach_selected(&asker, selected)?,
        examples: None,
        state: RequestState {
            version: REQUEST_STATE_VERSION,
            payload: first.payload,
            query: first.query,
            forecast: Some(attached),
            batches: None,
            ranking: None,
        },
        query: facts,
        context,
    }))
}

#[derive(Clone, Copy)]
pub(crate) enum PartKind {
    Forecast,
    Ranking,
}

impl PartKind {
    /// Defer the one-call limit only when the explicit PQL entity list
    /// can shrink an otherwise oversized set of indices.
    pub(crate) fn row_limit(
        self,
        inputs: &Inputs,
        parts: u64,
        has_entity_list: bool,
    ) -> Result<Option<PartRowLimit>, CoreError> {
        let per_call = options::rows_one_call_scores(asked_rows_per_call(inputs.values.as_ref())?);
        let entities = inputs.indices.as_ref().map_or(0, |data| {
            data.batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>()
        });
        let entities = u64::try_from(entities).unwrap_or(u64::MAX);
        let limit = PartRowLimit {
            kind: self,
            parts,
            per_call,
        };
        if has_entity_list && (inputs.indices.is_none() || entities > per_call) {
            Ok(Some(limit))
        } else {
            limit.check(entities)?;
            Ok(None)
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PartRowLimit {
    kind: PartKind,
    parts: u64,
    per_call: u64,
}

impl PartRowLimit {
    fn check(self, entities: u64) -> Result<(), CoreError> {
        if entities <= self.per_call {
            return Ok(());
        }
        let (kind, sentence, message) = match self.kind {
            PartKind::Forecast => (
                "forecast",
                Sentence::BatchedPartForecast,
                "a forecast over more entities than one call scores would batch each step",
            ),
            PartKind::Ranking => (
                "ranking",
                Sentence::BatchedPartRanking,
                "a ranking over more entities than one call scores would batch each candidate's question",
            ),
        };
        Err(CoreError::new(sentence, message)
            .with_field("field", Detail::text("indices"))
            .with_field("part_kind", Detail::text(kind))
            .with_field("entities", Detail::Scalar(Scalar::UInt64(entities)))
            .with_field("parts", Detail::Scalar(Scalar::UInt64(self.parts)))
            .with_field(
                "rows_per_call",
                Detail::Scalar(Scalar::UInt64(self.per_call)),
            ))
    }
}

/// The batch size the call's values ask for (`rows_per_call`), read alone,
/// as the client's `_in_parts` reads it before a part is gathered: none
/// where the values name none.
pub(crate) fn asked_rows_per_call(
    values: Option<&sdm_wire::json::Value>,
) -> Result<Option<u64>, CoreError> {
    match values.and_then(|v| v.get("rows_per_call")) {
        None => Ok(None),
        Some(given) => options::rows_per_call(given),
    }
}

pub(crate) fn attach_selected(
    asker: &Asker,
    selected: Option<ArrayRef>,
) -> Result<Option<AttachmentId>, CoreError> {
    selected
        .map(|ids| {
            let batch = RecordBatch::try_from_iter([("indices", ids)])
                .map_err(|_| internal("selected indices could not be attached"))?;
            asker.attach(Attachment::Arrow(ArrowData::new(
                batch.schema(),
                vec![batch],
            )))
        })
        .transpose()
}

/// A request's payload and query, attached.
pub(crate) fn attach_request(
    asker: &Asker,
    payload: Vec<u8>,
    query: &str,
) -> Result<(AttachmentId, AttachmentId), CoreError> {
    let payload = asker.attach(Attachment::Bytes(payload))?;
    let query = asker.attach(Attachment::Bytes(
        serde_json::to_vec(query).map_err(|_| internal("a query does not serialize"))?,
    ))?;
    Ok((payload, query))
}

/// The original query determines the selection and filters for every part.
/// If it cannot be resolved here, gather it directly for the full diagnostic.
#[derive(Default)]
struct Resolved {
    steps: Option<crate::pql::ForecastPlan>,
    ranked: Option<crate::pql::RankingPlan>,
    facts: Option<QueryFacts>,
    links: bool,
    named: bool,
    filters: Option<filter_values::Checks>,
}

fn resolved(inputs: &Inputs) -> Resolved {
    let mut description = inputs.description.clone();
    if consistent(&mut description, &inputs.types).is_err() {
        return Resolved::default();
    }
    // Use the same effective clocks as materialization and labels. A counted
    // table can acquire a clock through a linked table for this query alone.
    match clock::timed(&description, &inputs.query, &inputs.facts, &*inputs.zones) {
        Ok(Some(timed)) => description = timed,
        Ok(None) => {}
        Err(_) => return Resolved::default(),
    }
    // Resolved as the run resolves it, each key of several columns folded
    // (`composite-keys.md`); a frame graph's description was folded as the
    // graph was prepared.
    if inputs.frames.is_none() {
        description = sdm_schema::fold::operational(&description).description;
    }
    description = sdm_schema::derive::operational(&description).0;
    let profile = Profile::resolve(&ProfileSpec {
        name: ProfileName::Relational,
        model: None,
        capabilities: Default::default(),
    });
    let Ok(schema) = sdm_schema::graph::from_description(&description) else {
        return Resolved::default();
    };
    match crate::pql::resolve(
        &inputs.query,
        &schema,
        &profile,
        &inputs.facts,
        &*inputs.zones,
    ) {
        Ok(validation) => {
            let filters = validation
                .query
                .as_ref()
                .map(filter_values::Checks::collect);
            let facts = validation.facts(&schema);
            let links = match (&validation.query, &validation.plan, &facts) {
                (Some(query), Some(plan), Some(facts)) => matches!(
                    target_shape(&query.target, &facts.entity_table, plan),
                    Ok(Shape::Links(_))
                ),
                _ => false,
            };
            let named = validation
                .query
                .as_ref()
                .is_some_and(|q| q.entity_ids.is_some());
            Resolved {
                steps: validation.steps,
                ranked: validation.ranking,
                facts,
                links,
                named,
                filters,
            }
        }
        Err(_) => Resolved::default(),
    }
}

async fn sampler_metadata(memo: &mut Memo<'_>, graph: &Graph) -> Result<(), CoreError> {
    let advice = memo.asker.capabilities()?.index_advice;
    missing_indexes(memo, graph, advice).await?;
    table_rows(memo, graph).await
}

/// One question gathered: the body of `materialize` before fix 21.
pub(crate) async fn one(
    asker: &Asker,
    inputs: Inputs,
    limit_after_intersection: Option<PartRowLimit>,
) -> Result<Gathered, CoreError> {
    let mut frames = inputs.frames.clone();
    // The memo the run leaves the host: the one handed back, or a new one
    //, left as it is by a run refused before it reads.
    let mut memo = Memo {
        asker,
        memo: inputs.memo.clone().unwrap_or_else(|| SamplerMemo {
            source: inputs.source.clone(),
            ..SamplerMemo::default()
        }),
    };
    memo.keep();
    // The call's option values, each of the type the client takes; then
    // the context size's bounds and the run mode it selects. The
    // client checks these in another order (the context size's lower
    // bound, the indices, the statistic, the reserved names, then its
    // upper bound, the entity count and the shapes); a call with several
    // faults may be refused here for another of them than the client
    // names, which the core does not claim to match ((iii)).
    let asked_values = options::values(inputs.values.as_ref())?;
    let time_limit = options::context_time_limit(&asked_values)?;
    let mode = options::run_mode(
        asked_values.num_context_samples,
        asked_values.num_context_samples_given.as_deref(),
    )?;
    // The hops the sampling options ask, bounded as the client bounds them,
    // before the options this core does not take are refused by name.
    options::hops(asked_values.num_hops, asked_values.num_neighbors)?;
    // The seed the call names, in place of the host's `seed` and
    // `unseeded` where it names one.
    let (seed, unseeded) = match &asked_values.seed {
        AskedSeed::Absent => (inputs.seed.clone(), inputs.unseeded),
        AskedSeed::Unseeded => (None, true),
        AskedSeed::Given(text) => (
            Some(
                Seed::try_from(text.clone())
                    .map_err(|_| internal("a seed the call named does not read"))?,
            ),
            false,
        ),
    };
    options_taken(&inputs)?;
    // A seed the caller named that the provider cannot draw by is said once.
    if matches!(asked_values.seed, AskedSeed::Given(_))
        && asker
            .capabilities()
            .is_ok_and(|c| c.sampling == sdm_contract::data::Determinism::Unseeded)
    {
        asker.warn(CoreWarning {
            fields: [(
                "database".to_owned(),
                Detail::text(asker.source_database().unwrap_or_default()),
            )]
            .into(),
            ..CoreWarning::new(
                Sentence::SeedIgnored,
                "the provider cannot draw a seeded sample, so the seed is ignored",
            )
        });
    }
    if seed.as_ref().is_some_and(Seed::is_negative) {
        return Err(
            CoreError::new(Sentence::SeedNegative, "a sampling seed cannot be negative")
                .with_field("field", Detail::text("seed"))
                .with_field("reason", Detail::text("negative"))
                .with_field("given", Detail::text(seed_text(seed.as_ref()))),
        );
    }
    #[cfg(feature = "test-ops")]
    let labels_only = inputs.labels_only;
    let inputs_anchor_entity = inputs.anchor_entity;
    let Inputs {
        mut description,
        filters: query_filters,
        pending,
        query,
        indices,
        context_indices,
        anchor_time,
        facts,
        zones,
        types,
        ..
    } = inputs;
    // The sampling options the engine reads later than the client's
    // checks, each read where the reference reads it.
    let deferred = asked_values.clone();
    let options::Asked {
        num_context_samples,
        prediction_statistic,
        inference_config,
        top_k,
        rows_per_call,
        lag_timesteps,
        ..
    } = asked_values;
    let anchor_entity = inputs_anchor_entity;
    // The most context examples asked for, which narrows the context the
    // mode gathers (`_narrow_context`); the bound above holds it to the
    // best mode's.
    let asked_examples = num_context_samples
        .and_then(|n| n.magnitude)
        .and_then(|n| usize::try_from(n).ok());
    // A table the schema names otherwise than the source does is read by
    // its source name (`Table::source`), as the reference's engine reads
    // it; the query and the payload name it as the schema does.
    // The schema as the caller holds it, its types by the host's names, as
    // the reference's `check_consistent` reads it before anything is read
    // (`relational.py:514`); where a column holds no facts of the source,
    // the schema is read by what the source says of it once the inputs are
    // checked (below). The reference's engine's checks wait for its reads.
    consistent(&mut description, &types)?;
    // The seed reaches this entry as the integer the caller gave, of any
    // size; numpy's generator takes it whole, and the sample
    // takes it as the narrowest exact scalar.
    // An unseeded sample draws under a seed of its own, new each call.
    let seed = match seed {
        Some(seed) => seed,
        None if unseeded => Seed::from(u128::from(fresh_seed(
            &facts.now,
            if frames.is_some() {
                u32::MAX as u64
            } else {
                asker.capabilities()?.max_seed
            },
        ))),
        None => Seed::from(DEFAULT_SEED),
    };
    if frames.is_some() && seed.to_u128().is_none_or(|seed| seed > u32::MAX as u128) {
        return Err(crate::compose::past_seed_range(
            OptionalRequest::SampleEntities.name(),
            u32::MAX as u64,
        ));
    }
    let entropy = Entropy::from_hex(seed.magnitude_hex())
        .ok_or_else(|| internal("a seed's digits do not read"))?;

    let indices = indices.as_ref().map(one_batch).transpose()?;
    let context_indices = context_indices
        .map(|data| {
            let batch = one_batch(&data)?;
            if batch.num_columns() != 1 {
                return Err(invalid(
                    Sentence::IndicesNotOneColumn,
                    "the context entities are one column",
                    "context_indices",
                ));
            }
            Ok(Arc::clone(batch.column(0)))
        })
        .transpose()?;
    if indices.as_ref().is_some_and(|batch| batch.num_rows() == 0) {
        return Err(invalid(
            Sentence::IndicesEmpty,
            "the entities to predict for are none",
            "indices",
        )
        .with_field("reason", Detail::text("empty")));
    }
    // More entities than one call scores are gathered as several calls
    // (`main`'s 1fc5a686), however many there are.
    // The statistic the caller chose, one the endpoint reports, and no
    // column named as the wire names its own (the client's checks before
    // it gathers; their order among the checks above is not the client's,
    // (iii)).
    let statistic = options::statistic(prediction_statistic.as_deref())?;
    reserved(&description)?;
    // Every input check of the request made, the tables are read: a
    // source's tables as they stand at this run, a host provider's columns
    // that held no facts. The reference's engine read a source's tables once
    // and kept them on the schema (`materializers/sources.py:56-71`); this
    // reads each table's catalog again each run, so a column dropped or
    // retyped since is found, and its keys and preview only where the
    // catalog changed. On every
    // path, every check over what the source holds comes after: the
    // engine's meanings, time columns and edges ([`kept_checks`]), the
    // graph and what the sampler needs.
    let refresh_source_facts = asker.located().is_none()
        && asker
            .data()
            .is_some_and(crate::compose::DataAccess::reads_a_source);
    if let Some(located) = crate::describe::initialize(asker, pending.as_ref(), &facts).await? {
        // Plan B reads current rows and view definitions. Neither the
        // held schema's fingerprint nor a matching fresh preview proves
        // that their bounds, counts or stored time spelling are unchanged.
        // Expire only data facts, once at the fresh source boundary: E52's
        // index/warning lifetime and reuse within this run remain intact.
        // Providers without source refresh retain E52's
        // cross-run data memo as well.
        if refresh_source_facts {
            memo.memo.bounds.clear();
            memo.memo.rows.clear();
            memo.memo.stored_times.clear();
            memo.keep();
        }
        description = located;
        sdm_schema::assemble::mark_keys(&mut description);
    }
    kept_checks(&description)?;
    date_keys::validate(asker, &description, frames.as_ref()).await?;
    composite::warn_unlinked(asker, &description, frames.as_ref()).await?;
    relationships::validate(asker, &description, frames.as_ref()).await?;
    let lookup_frames = frames.clone();
    // Each target window's clock, the time of the table it counts
    // (`window-clock.md`).
    if let Some(timed) = clock::timed(&description, &query, &facts, &*zones)? {
        match &frames {
            None => description = timed,
            Some(graph) => {
                let times = Times::for_frames(crate::describe::text_reader(&facts)?);
                let (graph, timed) = graph.timed(asker, &times, &timed)?;
                frames = Some(graph);
                description = timed;
            }
        }
    }
    // Each key of several columns, and each foreign key of several, folded
    // into one hidden column of its table, which the graph, the query and
    // the labels read as any other key; a source's rows are read with the
    // key's columns and folded alike (`composite-keys.md`).
    // A frame graph's description was folded as the graph was prepared.
    let folds = if let Some(frames) = &frames {
        frames.folds().to_vec()
    } else {
        derived::validate_paths(asker, &description).await?;
        let folded = sdm_schema::fold::operational(&description);
        asker.fold(crate::folding::Folds::new(
            &folded.folds,
            &folded.description,
        ));
        description = folded.description;
        folded.folds
    };
    // Each table whose time the run derives given its hidden time column,
    // computed and held once the run reads times (below); a frame graph's
    // tables were given it as the graph was prepared.
    let derived_times = if frames.is_none() {
        let (operational, derived) = derived::operational(asker, &description)?;
        description = operational;
        derived
    } else {
        Vec::new()
    };

    // Normal host admission narrows text that fits small offsets. A retained
    // large physical representation can be described without copying, but is
    // not materialized. Metadata alone is not a measurement of value length.
    for table in &description.tables {
        for column in &table.columns {
            if column.received == ColumnType::LargeUtf8 {
                return Err(CoreError::new(
                    Sentence::LargeTextMaterialize,
                    "retained large text storage is not supported for materialization",
                )
                .with_field("column", Detail::text(&column.name)));
            }
        }
    }

    let mut graph = if let Some(frames) = &frames {
        frames.graph()
    } else {
        Graph::new(&description)?
    };
    let profile = Profile::resolve(&ProfileSpec {
        name: ProfileName::Relational,
        model: None,
        capabilities: Default::default(),
    });
    let mut query_schema = sdm_schema::graph::from_description(&description)?;
    query_schema.folds = folds.clone();
    let validation = crate::pql::resolve(&query, &query_schema, &profile, &facts, &*zones)?;
    // Literal warnings belong to validate_query: a public call validates its query
    // before it materializes it (`PredictiveQuery._resolve`), so this run,
    // which reads the same literals, does not give it again.
    let (Some(validated), Some(source_query), Some(mut plan)) =
        (validation.query, validation.text, validation.plan)
    else {
        return Err(unresolved(&query.text, &validation.diagnostics));
    };
    let has_indices = indices.is_some();
    let (indices, decimal_literal) = match indices {
        Some(batch) if batch.num_columns() == 1 => (Arc::clone(batch.column(0)), false),
        Some(_) => {
            return Err(invalid(
                Sentence::IndicesNotOneColumn,
                "the entities to predict for are one column",
                "indices",
            ));
        }
        None => query_indices(validated.entity_ids.as_ref())?,
    };
    // The tables of a column's values the query was resolved with, each
    // added to the graph with its links (`per-value-entities.md`).
    let value_tables = values::tables(&plan.tables, validated.value_entity.as_ref());
    // A provider reading the core's grouped relations builds each table
    // itself; any other source's rows are read and grouped here.
    let pushdown = frames.is_none() && asker.capabilities()?.grouped_relations;
    let grouped = values::add(&mut graph, &value_tables, pushdown)?;
    // The tables of values the run added, by name: the graph's tables the
    // caller never named.
    let value_names: BTreeSet<String> = value_tables.iter().map(|t| t.name.clone()).collect();
    // The member filter of the link the entity names, written as a mask
    // the provider reads, where it can be.
    let link_pushed = match &validated.link {
        Some(named) => values::push_link_mask(&mut graph, named, pushdown)?,
        None => false,
    };
    let graph = graph;
    let data_coverage = coverage::Coverage::read(deferred.data_coverage.as_ref(), &graph)?;
    // An entity filter chooses the labelled examples, never the entities
    // scored, which the client says before it gathers
    // (`_warn_the_filter_chose_only_the_examples`), as a code and the
    // filter's condition and the entities' count the host words.
    if let Some(condition) = &validation.entity_filter {
        asker.warn(CoreWarning {
            fields: [
                ("condition".to_owned(), Detail::text(condition.as_str())),
                ("entities".to_owned(), count(indices.len())),
            ]
            .into(),
            ..CoreWarning::new(
                Sentence::FilterChoseExamples,
                "the entity filter chooses the labelled examples, not the entities scored",
            )
        });
    }
    // What the sampler needs of its provider, refused before anything is
    // fetched.
    let nulls = if frames.is_some() {
        NullOrder::Last
    } else {
        sampling_capabilities(asker)?
    };
    // The index read, the sampler's check of the indexes it would use
    // (only under the provider's index advice, once for a materializer),
    // comes before anything of the task is read, as the reference builds
    // its sampler, and gives its warning, before its task table. The checks
    // after it (null entities, then the seed, then the task's shape) are in
    // this core's own order, not the reference's: an input with several
    // errors may be refused for another of them than the reference's first
    // ((i)).
    if frames.is_none() && limit_after_intersection.is_none() {
        sampler_metadata(&mut memo, &graph).await?;
    }
    // The context's anchor and the candidates per example, read with the
    // task (`_get_task_table`).
    let (context_anchor, max_pq_iterations) = options::task_table(&deferred)?;
    if keys::missing(&indices) {
        let entity = validated
            .value_entity
            .as_ref()
            .map(|value| &value.entity)
            .unwrap_or(entity_selection(&validated)?.0);
        let nan = nan_rows(&indices);
        let positions = (0..indices.len())
            .filter(|&at| {
                indices.data_type() == &DataType::Null || indices.is_null(at) || nan.contains(&at)
            })
            .map(|at| Scalar::UInt64(at as u64))
            .collect::<Vec<_>>();
        return Err(invalid(
            Sentence::IndexMissing,
            "an entity to predict for is missing",
            "indices",
        )
        .with_field("table", Detail::text(&entity.table))
        .with_field(
            "shown",
            Detail::List(positions.iter().take(5).cloned().collect()),
        )
        .with_field("positions", Detail::List(positions)));
    }
    // A seed past what its scalar carries (10**38 or more) is past every
    // largest seed a provider can declare (a `u64`), which every provider
    // declares from contract v26: RS-7's refusal, as for
    // any seed past it.
    let seed_value = match seed_scalar(&seed) {
        Ok(value) => value,
        Err(_) if !seed.is_negative() => {
            return Err(crate::compose::past_seed_range(
                OptionalRequest::SampleEntities.name(),
                if frames.is_some() {
                    u32::MAX as u64
                } else {
                    asker.capabilities()?.max_seed
                },
            ));
        }
        Err(err) => return Err(err),
    };
    let mut asked = asked(&validated, &plan)?;
    let mut original_indices = indices.clone();
    let indices = if validation.composite_parts.is_empty() {
        indices
    } else {
        let table = graph
            .table(&asked.entity_table)
            .ok_or_else(|| internal("tuple entity absent"))?;
        composite::validate(asker, table, frames.as_ref(), &validation.composite_parts).await?;
        composite::indices(
            &indices,
            table,
            frames.as_ref(),
            &validation.composite_parts,
        )?
    };
    // A column of the entity's row in a windowed target is read as it is
    // now at every anchor (D4, owner, 3 Dec), which can leak; said.
    if asked.range.is_some() {
        let mut read = BTreeSet::new();
        asked.target.entity_columns(&mut read);
        if !read.is_empty() {
            asker.warn(
                CoreWarning::new(
                    Sentence::TargetColumnAsNow,
                    "a windowed target reads a column of the entity's row as it is now",
                )
                .with_fields([
                    ("table", Detail::text(&asked.entity_table)),
                    (
                        "columns",
                        Detail::List(read.into_iter().map(Scalar::Utf8).collect()),
                    ),
                ]),
            );
        }
    }
    // The entities `FOR t.c IN (...)` names narrow `indices` (D6): both
    // name the entities to score.
    let indices = match &validated.entity_ids {
        Some(named) => {
            let entity = graph
                .table(&asked.entity_table)
                .ok_or_else(|| internal("the query's entity table is not in the graph"))?;
            // The key's type as the rows hold it: a frame's own, else the
            // type the provider hands over.
            let key = match &frames {
                // A table of the values of one column (a value entity, such
                // as one part of a key of several) holds that column's type
                // (`composite-key-fixes.md`): the frames hold the column,
                // never the table of its values.
                Some(frames) => match sdm_contract::names::decode(&asked.entity_table) {
                    Some(sdm_contract::names::Hidden::ValueTable { table, column }) => {
                        frames.column_type(&table, &column)?
                    }
                    _ => frames.column_type(&asked.entity_table, &asked.entity_column)?,
                },
                None => entity
                    .column(&asked.entity_column)
                    .map(|c| c.received.to_arrow())
                    .ok_or_else(|| internal("the query's entity column is not in the graph"))?,
            };
            if has_indices {
                listed_indices(
                    asker,
                    named,
                    indices,
                    &mut original_indices,
                    &key,
                    entity,
                    |input| {
                        typed_indices(
                            input,
                            entity,
                            &asked.entity_column,
                            frames.as_ref(),
                            &key,
                            "indices",
                        )
                    },
                )?
            } else if key.is_integer() && decimal_literal {
                // The same exact integrality check used by listed_indices.
                keys::cast(&indices, &DataType::Decimal128(20, 0))?
            } else {
                indices
            }
        }
        None => indices,
    };
    if let Some(limit) = limit_after_intersection {
        limit.check(u64::try_from(indices.len()).unwrap_or(u64::MAX))?;
        if frames.is_none() {
            sampler_metadata(&mut memo, &graph).await?;
        }
    }
    // An aggregation that does not follow the link the entity names.
    for warning in std::mem::take(&mut plan.link_warnings) {
        asker.warn(warning);
    }
    // The path an aggregated table follows, where it reaches the entity's
    // by more than one.
    let shared_warnings =
        routes::choose(asker, frames.as_ref(), &graph, &mut asked, &mut plan).await?;
    lookups::validate(asker, lookup_frames.as_ref(), &graph, &plan).await?;
    // For each route through a shared parent, how many of the entities the
    // last draw labelled reach no parent.
    let mut unreached_entities: BTreeMap<PathKey, usize> = BTreeMap::new();
    let nested_unreached = NestedUnreached::default();
    // A static target read along a reference is its table's column.
    let two_whole = match (&frames, &asked.target) {
        (Some(frame), Shape::Column(column)) if asked.task == Task::Regression => {
            let (table, column) = held_by(&plan, &asked.entity_table, column)?;
            frame
                .two_whole_values(&table, &column)?
                .then_some((table, column))
        }
        _ => None,
    };
    if let Some((table, column)) = two_whole {
        asker.warn(
            CoreWarning::new(
                Sentence::BinaryTargetAsQuantity,
                "a numerical target with two whole values is being asked as a regression",
            )
            .with_fields([
                ("table", Detail::text(&table)),
                ("column", Detail::text(&column)),
            ]),
        );
    }
    if matches!(asked.target, Shape::Links(_)) {
        if statistic.is_some() {
            return Err(not_yet("link_prediction_statistic"));
        }
    } else {
        options::statistic_for(asked.task, statistic.as_ref())?;
    }
    let entity = graph
        .table(&asked.entity_table)
        .ok_or_else(|| internal("the query's entity table is not in the graph"))?;
    let key = entity
        .primary_key
        .clone()
        .filter(|k| *k == asked.entity_column)
        .ok_or_else(|| not_yet("entity_key"))?;
    // A temporal query's aggregated tables, each with the foreign key by
    // which it refers to the entity table and the window its rows are read
    // over (`_get_query_time_offset_dict`).
    // The labels read every table the target, the entity filter and the
    // assumption aggregate, each over the windows of them all pooled; the
    // lags and the anchor's bounds the target's alone
    // (`to_autoregressive_query`, `get_all_target_aggregations`).
    let labelled_fetches = fetches(&graph, &asked.entity_table, &asked.every_windowed(), &plan)?;
    let mut windows = Vec::new();
    asked.target.windowed(&mut windows);
    let fetches = fetches(&graph, &asked.entity_table, &windows, &plan)?;

    // The times every fetch below returns, read as the reference's engine
    // reads them.
    let mut read_times = Times::new(
        crate::describe::text_reader(&facts)?,
        if frames.is_some() {
            Some(TextTimes::ValueByValue)
        } else {
            asker.capabilities()?.text_times
        },
        &memo.memo,
    );
    read_times.frames = frames.clone();
    read_times.text_utc |= frames.is_some();
    derived::register(asker, &graph, &read_times, &derived_times)?;
    derived::warn_unread(asker, &graph, frames.is_none()).await?;
    query_filters
        .unwrap_or_else(|| filter_values::Checks::collect(&validated))
        .validate(asker, frames.as_ref(), &graph)
        .await?;
    // The link the entity names, read through its member filter: before
    // the tables of values, which read the same rows.
    if let Some(named) = &validated.link
        && let Some(masked) = values::mask_link(
            asker,
            frames.as_ref(),
            &graph,
            &read_times,
            named,
            link_pushed,
        )
        .await?
    {
        frames = Some(masked);
        read_times.frames = frames.clone();
    }
    // Each table of values built once, over the rows of the columns linked
    // to it, and the graph read through it from here on.
    let values = if value_tables.is_empty() {
        None
    } else {
        let built = values::build(
            asker,
            frames.as_ref(),
            &graph,
            &read_times,
            &value_tables,
            &grouped,
        )
        .await?;
        if built.frames.is_some() {
            frames.clone_from(&built.frames);
            read_times.frames = frames.clone();
        }
        for table in &built.built {
            table.warn(asker, &graph);
        }
        Some(built)
    };
    // The entity's table of values, and that table where the run built it
    // itself and draws from it in memory.
    let values_entity = values.as_ref().and_then(|v| v.of(&entity.name));
    let value_entity = values_entity.filter(|b| b.drawn_here());

    // The tables whose times bound the anchor: a temporal query's
    // aggregated tables; for a static query, every table with a time
    // column (`get_min_time`, `get_max_time`), none of which leaves the
    // anchor unchecked (`_validate_time` returns) and, by default, no
    // anchor at all (`pd.Timestamp.min`).
    let bounded: Vec<&Table> = if fetches.is_empty() {
        graph
            .tables
            .iter()
            .filter(|t| t.time_column.is_some())
            .collect()
    } else {
        fetches.iter().map(|f| f.table).collect()
    };
    // The window the target spans (`target_ast.date_offset_range`), whose
    // end steps the context's anchor back and whose length steps the
    // examples back.
    let span = target_span(asked.range.as_ref())?;
    let confirmed_coverage = data_coverage.known(&asked);
    let explicit_context_anchor = matches!(context_anchor, AskedAnchor::At(_));

    // An anchor at each entity's own time (`anchor_time='entity'`) is a
    // static query's only, of an entity table with a time column, with the
    // context anchored the same way; no time bounds are read or checked
    // for it (`_get_task_table`). Otherwise the anchor and the context's
    // anchor, checked against the data's times.
    let inferred = anchor_time.is_none();
    let (anchor, context_anchor, bounds) = if anchor_entity {
        if span.is_some() {
            return Err(invalid(
                Sentence::AnchorEntityNotStatic,
                "an anchor at each entity's own time is for a static query only",
                "anchor_time",
            )
            .with_field("reason", Detail::text("entity_not_static")));
        }
        if entity.time_column.is_none() {
            return Err(invalid(
                Sentence::AnchorEntityNoTimeColumn,
                "an anchor at each entity's own time needs the entity table to have a time column",
                "anchor_time",
            )
            .with_field("reason", Detail::text("entity_without_time_column"))
            .with_field("table", Detail::text(&entity.name)));
        }
        if matches!(context_anchor, AskedAnchor::At(_)) {
            return Err(shared_anchor());
        }
        (TIME_MIN, TIME_MIN, None)
    } else {
        anchors_checked(
            asker,
            &mut memo,
            &read_times,
            &bounded,
            span.map(|(_, end)| end),
            anchor_time,
            &context_anchor,
            confirmed_coverage,
        )
        .await?
    };
    let earliest = bounds.as_ref().map(|b| b.min);
    let prediction_window = span.map(|(start, end)| {
        let inferred_from = if inferred {
            bounds.as_ref().and_then(|b| b.latest).map(|index| {
                let table = bounded[index];
                let clock = table.time_column.as_deref().unwrap_or_default();
                let column = names::derived_time_written(clock);
                format!("{}.{}", table.name, column.as_deref().unwrap_or(clock))
            })
        } else {
            None
        };
        // Diagnostics must never reject a valid request near a timestamp limit.
        Box::new(PredictionWindow {
            anchor_ns: anchor,
            start_exclusive_ns: start.add_to(anchor, "anchor_time").ok(),
            end_inclusive_ns: end.add_to(anchor, "anchor_time").ok(),
            inferred_from,
        })
    });
    let schedule = span
        .map(|span| {
            coverage::Schedule::new(
                asker,
                &data_coverage,
                &asked,
                span,
                anchor,
                context_anchor,
                explicit_context_anchor,
                earliest.unwrap_or(TIME_MAX),
            )
        })
        .transpose()?;
    let context_anchor = schedule.as_ref().map_or(context_anchor, |s| s.anchor);

    // The examples: a reservoir sample of the entity table, kept one row
    // per entity, with the entity table's columns the query reads; for a
    // temporal query, walked back from the context's anchor by the window.
    // A best run gathers its own examples, or as many as were asked past
    // them: the client sets no most.
    let context_examples = match mode {
        options::RunMode::Fast => mode.context_examples(),
        options::RunMode::Best => mode.context_examples().max(asked_examples.unwrap_or(0)),
    };
    // The examples the request keeps: as many as were asked, where fewer
    // than the mode gathers. A short first draw is drawn again only until
    // these are kept, and the report counts against them.
    let wanted_examples = asked_examples.map_or(context_examples, |n| n.min(context_examples));
    // `max_pq_iterations` times as many candidates as examples; a
    // float's count is no slice bound for a temporal query's walk, the
    // engine's `TypeError`, the caller's error.
    let trials = max_pq_iterations
        .unwrap_or(options::Iterations::Whole(ITERATIONS as u64))
        .trials(context_examples, span.is_some())
        .ok_or_else(|| {
            invalid(
                Sentence::IterationsWholeForWindow,
                "max_pq_iterations is a whole number for a query over a window",
                "max_pq_iterations",
            )
        })?;
    let mut entity_columns = BTreeSet::from([key.clone()]);
    if let Some(time) = &entity.time_column {
        entity_columns.insert(time.clone());
    }
    if let Some(end) = &entity.end_time_column {
        entity_columns.insert(end.clone());
    }
    asked.target.entity_columns(&mut entity_columns);
    for shape in &asked.choosing {
        shape.entity_columns(&mut entity_columns);
    }
    // The columns of other tables the target and the entity filter read
    // on the entity's row, each read along its reference's path for the
    // rows drawn, from the entity's column the path starts from.
    let entity_reads = extensions(&graph, &plan, &mut entity_columns)?;
    let mut filters = Vec::new();
    if entity.column(&key).is_none_or(|c| c.nullable) {
        filters.push(Filter::NotNull {
            column: key.clone(),
        });
    }
    if let Some(time) = &entity.time_column
        && entity.column(time).is_none_or(|c| c.nullable)
    {
        filters.push(Filter::NotNull {
            column: time.clone(),
        });
    }
    // The query's conditions on the entity's own row, and its static
    // target's column holding a value, so the draw is of the rows that may
    // give an example rather than of every row; the labels below still
    // check each example by the query's own rules. Only the kinds the
    // provider applies, or, where the sample is drawn in memory (a table
    // of values built here, or the in-memory fallback's answer), every kind
    // a draw in memory applies: all but a window check, which reads another
    // table's rows ([`crate::value_filter`]).
    // Frames are sampled in memory and hold no provider: no filter is sent.
    let in_memory = || -> BTreeSet<sdm_contract::data::FilterKind> {
        sdm_contract::data::FilterKind::ALL
            .into_iter()
            .filter(|kind| *kind != sdm_contract::data::FilterKind::HasRows)
            .collect()
    };
    let taken = if value_entity.is_some() {
        in_memory()
    } else if frames.is_some() {
        BTreeSet::new()
    } else if asker.holds(&entity.source) || asker.derives(&entity.source) {
        // The run draws a table it holds, or one whose time it derives,
        // in memory, whatever the source declares.
        in_memory()
    } else if asker
        .capabilities()?
        .optional
        .contains(&OptionalRequest::SampleEntities)
    {
        asker.capabilities()?.filters.clone()
    } else {
        in_memory()
    };
    // A condition on a column of a table the entity's row reaches up its
    // links, and a static target read there, are sent as checks along the
    // links ([`pushdown::Reach`]).
    let reach = pushdown::Reach {
        graph: &graph,
        plan: &plan,
        values: &value_names,
    };
    for filter in pushdown::entity_filters(&asked, entity, &reach) {
        if let Some(filter) = pushdown::kept(filter, &taken)
            && !filters.contains(&filter)
        {
            filters.push(filter);
        }
    }
    let filtered = filters.iter().any(|f| f.kind().is_some());
    // A temporal query's windowed conditions, and an aggregated target that
    // has no answer over a window of no rows, as `has_rows` filters at each
    // anchor, sent along each aggregation's whole path, for a provider
    // applying them (a table of values it builds included): the entity
    // table is then drawn from at one anchor at a time, newest first, as
    // the walk below takes the anchors, each draw of the entities that may
    // give an example there. Where no check can be written, one draw of
    // every anchor.
    let checks = match &span {
        Some(_)
            if !anchor_entity
                && value_entity.is_none()
                && taken.contains(&sdm_contract::data::FilterKind::HasRows) =>
        {
            pushdown::window_checks(&asked, &graph)
        }
        _ => Vec::new(),
    };
    // Each check holds only the conditions the source takes ([`pushdown::kept`]).
    let windowed_at = |at: i64| -> Vec<Filter> {
        checks
            .iter()
            .filter_map(|check| pushdown::has_rows(check, &graph, entity, &value_names, at))
            .filter_map(|filter| pushdown::kept(filter, &taken))
            .collect()
    };
    let per_anchor = !windowed_at(context_anchor).is_empty();
    // Whether the source is asked only for entities the target has an
    // answer for at each anchor.
    let target_pushed = checks.iter().any(|check| {
        pushdown::is_target_check(check, &asked, &graph)
            && pushdown::has_rows(check, &graph, entity, &value_names, context_anchor).is_some()
    });
    // A provider sizing its draw by the table's rows draws a share of them
    // before its value filters thin it: sized instead by the rows the
    // filters keep, counted with them, the draw keeps about as many as
    // were asked for.
    let sizes_by_rows =
        frames.is_none() && values_entity.is_none() && asker.capabilities()?.sample_rows;
    let table_rows = if sizes_by_rows {
        rows_of(&memo.memo, &entity.name)
    } else {
        None
    };
    let columns = entity.ordered(&entity_columns);
    let original_context = context_indices.clone();
    let context_indices = context_indices
        .map(|indices| {
            if indices.is_empty() {
                return Err(
                    CoreError::new(Sentence::NoContextRows, "no context rows are left")
                        .with_field("context_rows", count(0)),
                );
            }
            let nan = nan_rows(&indices);
            let missing_rows = (0..indices.len()).filter(|&at| {
                indices.data_type() == &DataType::Null || indices.is_null(at) || nan.contains(&at)
            });
            if let Some(built) = values_entity {
                let keys: Vec<_> = missing_rows
                    .map(|at| keys::named(indices.as_ref(), at))
                    .collect();
                if !keys.is_empty() {
                    return Err(built.absent_error("context_indices", keys, Vec::new()));
                }
            } else {
                let mut missing = keys::MissingEntities::default();
                for at in missing_rows {
                    missing.record(&indices, at, false);
                }
                if let Some(error) = missing.error(&entity.name, "context_indices", || None) {
                    return Err(error);
                }
            }
            if !validation.composite_parts.is_empty() {
                return composite::indices(
                    &indices,
                    entity,
                    frames.as_ref(),
                    &validation.composite_parts,
                );
            }
            let held = match &frames {
                Some(frames) => frames.column_type(&entity.name, &key)?,
                None => entity
                    .column(&key)
                    .map(|column| column.received.to_arrow())
                    .ok_or_else(|| internal("the entity key is absent"))?,
            };
            typed_indices(
                &indices,
                entity,
                &key,
                frames.as_ref(),
                &held,
                "context_indices",
            )
        })
        .transpose()?;
    let allowed_context = context_indices
        .as_ref()
        .map(|indices| {
            crate::subgraph::key_values(entity, &key, indices)
                .map(|keys| keys.into_iter().collect::<BTreeSet<_>>())
        })
        .transpose()?;
    // The draw, its examples and their labels; drawn again, larger, while
    // the labels keep fewer than the context asks for and the source has
    // more rows than were drawn, within the rows a request may draw
    // ([`MOST_DRAWN`]). Each draw replaces the one before: a larger seeded
    // sample is still a sample of the same rows.
    let mut draw_size = trials;
    let mut drawn_rows: u64 = 0;
    let mut budget_used: u64 = 0;
    // The rows the last draw read.
    let mut last_drawn: usize;
    let mut draws: u32 = 0;
    // A draw is not started once the draws have taken the time the
    // request allows (`context_time_limit`); one already reading runs on.
    // The time is the host's, told with its replies.
    let drawing_since = asker.elapsed();
    let mut answering: usize;
    let mut selected_context: Option<RecordBatch> = None;
    let mut skipped_coverage_windows = 0;
    let mut target_checks = target_integrity::Checked::default();
    let (kept, entity_key, indices, examples, labelled, labelled_rows, mut report) = loop {
        let mut context_timed_out = false;
        // Seeds are optional. An unseeded provider warns only of a seed the
        // caller named, above, not of the default one.
        let (sampled, row_anchors) = if let Some(context) = &context_indices {
            // Read and validate the allowed population once. Temporal retries
            // revisit its anchors without re-reading the same entity rows.
            let selected = if let Some(rows) = &selected_context {
                rows.clone()
            } else {
                let requested = LookupKeys {
                    seeds: context,
                    original: original_context.as_ref().expect("context supplied"),
                    field: "context_indices",
                };
                if let Some(built) = values_entity {
                    built.absent(context, requested.original, requested.field)?;
                }
                let mut missing = keys::MissingEntities::default();
                let rows = if let Some(frames) = &frames {
                    frames
                        .lookup_requested(entity, context, &columns, |at, time| {
                            requested.record(&entity.name, &mut missing, at, time)
                        })?
                        .ok_or_else(|| {
                            missing
                                .error(&entity.name, requested.field, || frames.dropped_summary())
                                .expect("missing frame rows")
                        })?
                } else if let Some(built) = value_entity {
                    built.draw(
                        &columns,
                        &filters,
                        usize::MAX,
                        seed.to_u128()
                            .ok_or_else(|| internal("a values seed exceeds u128"))?,
                    )?
                } else {
                    let rows = read_times.read(
                        asker,
                        entity,
                        one_batch(
                            &ask(
                                asker,
                                sample::by_pkey(
                                    entity,
                                    columns.clone(),
                                    key_set(asker, sample::seeds(context.clone(), vec![])?)?,
                                    true,
                                )?,
                            )
                            .await?,
                        )?,
                    )?;
                    checked_lookup(entity, &key, &rows, &requested, &mut missing)?;
                    if let Some(error) = missing.error(&entity.name, requested.field, || None) {
                        return Err(error);
                    }
                    rows
                };
                // Enforce membership even when a provider over-returns rows.
                let allowed = allowed_context.as_ref().expect("context keys are admitted");
                let keys = crate::subgraph::key_values(entity, &key, named(&rows, &key)?)?;
                let selected: Vec<_> = keys
                    .iter()
                    .enumerate()
                    .filter_map(|(row, key)| allowed.contains(key).then_some(row))
                    .collect();
                let selected = take_batch(&rows, &selected)?;
                selected_context = Some(selected.clone());
                selected
            };
            (selected, None)
        } else if let Some(built) = value_entity {
            let seed = seed
                .to_u128()
                .ok_or_else(|| internal("a seed of a draw of values past u128"))?;
            // Every filter a provider building the table would apply.
            (built.draw(&columns, &filters, draw_size, seed)?, None)
        } else if let Some(frames) = &frames {
            (frames.entities(entity, &columns, draw_size, &seed)?, None)
        } else if let (true, Some(schedule)) = (per_anchor, &schedule) {
            let mut batches = Vec::new();
            let mut anchors: Vec<i64> = Vec::new();
            let mut walk = schedule.walk();
            while let Some(at) = walk.next()? {
                let mut at_anchor = filters.clone();
                at_anchor.extend(windowed_at(at));
                let batch = drawn(
                    asker,
                    &read_times,
                    entity,
                    &key,
                    columns.clone(),
                    draw_size.saturating_sub(anchors.len()),
                    seed_value.clone(),
                    at_anchor,
                    table_rows,
                    sizes_by_rows,
                )
                .await?;
                anchors.extend(std::iter::repeat_n(at, batch.num_rows()));
                batches.push(batch);
                if anchors.len() >= draw_size {
                    break;
                }
                if asker.elapsed().saturating_sub(drawing_since) >= time_limit {
                    context_timed_out = true;
                    break;
                }
            }
            skipped_coverage_windows = skipped_coverage_windows.max(walk.skipped);
            let schema = batches[0].schema();
            let sampled = arrow_select::concat::concat_batches(&schema, &batches)
                .map_err(|_| internal("the draws at each anchor do not make one batch"))?;
            (sampled, Some(anchors))
        } else {
            let sampled = drawn(
                asker,
                &read_times,
                entity,
                &key,
                columns.clone(),
                draw_size,
                seed_value.clone(),
                filters.clone(),
                table_rows,
                sizes_by_rows && filtered,
            )
            .await?;
            (sampled, None)
        };
        // OWNER DECISION D4 (`data-model-design.md`, 2.5): each column of
        // another table is read as its row is now, at no anchor.
        let sampled = extended(asker, &read_times, &entity_reads, sampled).await?;
        // With value filters, no row drawn is no entity passing them: the
        // labels below find no example and say so.
        if sampled.num_rows() == 0 && !filtered && !per_anchor {
            if matches!(asked.target, Shape::Column(_)) {
                return Err(
                    invalid(Sentence::NoLabel, "no example drawn had a label", "query")
                        .with_field("reason", Detail::text("no_label")),
                );
            }
            return Err(invalid(
                Sentence::EntityTableEmpty,
                "the entity table holds no row to sample",
                "query",
            )
            .with_field("table", Detail::text(&entity.name)));
        }
        // One entity per key value: `1.0` and `1.00` of a column of numbers
        // handed over as their text are one key (`subgraph::key_values`).
        let sampled_keys = crate::subgraph::key_values(entity, &key, named(&sampled, &key)?)?;
        // Drawn at each anchor, one entity per key value at each.
        let mut seen = BTreeSet::new();
        let kept: Vec<usize> = (0..sampled_keys.len())
            .filter(|&row| {
                seen.insert((
                    sampled_keys[row].clone(),
                    row_anchors.as_ref().map(|anchors| anchors[row]),
                ))
            })
            .collect();
        let entity_key = take(named(&sampled, &key)?, &kept)?;
        let entity_time = match &entity.time_column {
            Some(time) => {
                let column = named(&sampled, time)?;
                // A time of day holds no instant: the reference's engine reads
                // each as none (`to_datetime`, see `times_of_day_unread`), so no
                // entity is valid at any anchor and a temporal query collects no
                // context example, the caller's error below. A
                // static query never gets here with one: its time bounds read
                // every time column first and fail on it (register DT-12).
                let all = if matches!(
                    column.data_type(),
                    DataType::Time32(_) | DataType::Time64(_)
                ) {
                    vec![None; column.len()]
                } else {
                    times_ns(column, time)?
                };
                Some(kept.iter().map(|&r| all[r]).collect::<Vec<_>>())
            }
            None => None,
        };
        // The entities, cast to the sampled key's type under the core's rule
        // table, where the reference casts them, after its sample
        // (`pd.Series(indices, dtype=train_pkey.dtype)`): an entity that does
        // not cast is the caller's error, never the core's.
        // A key folded from one column (`date-keys.md`): the entities are
        // given as that column's values, folded as its rows are.
        let indices = typed_indices(
            &indices,
            entity,
            &key,
            frames.as_ref(),
            entity_key.data_type(),
            "indices",
        )?;
        let entity_end = entity
            .end_time_column
            .as_ref()
            .map(|end| {
                let values = times_ns(named(&sampled, end)?, end)?;
                Ok::<_, CoreError>(kept.iter().map(|&i| values[i]).collect::<Vec<_>>())
            })
            .transpose()?;
        let validity = sample::Validity {
            start: entity_time.as_deref(),
            end: entity_end.as_deref(),
        };
        let mut rng = default_rng(&entropy);
        let examples = if let Some(row_anchors) = &row_anchors {
            // Each anchor's draw, the entities valid at the anchor (all of
            // them, or those whose time is not after it and whose end is),
            // put in their keys' order and shuffled as the walk shuffles
            // them, then cut to the draw's size. A source may hand the same
            // rows over in any order (Snowflake's sample has none), and the
            // seed then still chooses the same examples.
            let valid = |at: usize, anchor: i64| {
                validity
                    .start
                    .is_none_or(|v| v[at].is_some_and(|t| t <= anchor))
                    && validity
                        .end
                        .is_none_or(|v| v[at].is_none_or(|t| t > anchor))
            };
            let mut index = Vec::new();
            let mut anchors = Vec::new();
            let mut from = 0;
            while from < kept.len() {
                let anchor = row_anchors[kept[from]];
                let to = (from..kept.len())
                    .find(|&i| row_anchors[kept[i]] != anchor)
                    .unwrap_or(kept.len());
                let mut group: Vec<usize> = (from..to).filter(|&i| valid(i, anchor)).collect();
                group.sort_by(|&a, &b| sampled_keys[kept[a]].cmp(&sampled_keys[kept[b]]));
                rng.shuffle(&mut group);
                anchors.extend(std::iter::repeat_n(anchor, group.len()));
                index.extend(group);
                from = to;
            }
            index.truncate(draw_size);
            anchors.truncate(draw_size);
            sample::Examples { index, anchors }
        } else {
            match &span {
                Some(_) => {
                    let (examples, skipped, timed_out) = schedule
                        .as_ref()
                        .expect("temporal schedule")
                        .examples(&mut rng, kept.len(), validity, draw_size, || {
                            asker.elapsed().saturating_sub(drawing_since) >= time_limit
                        })?;
                    context_timed_out |= timed_out;
                    skipped_coverage_windows = skipped_coverage_windows.max(skipped);
                    examples
                }
                None if anchor_entity => sample::entity_examples(
                    &mut rng,
                    kept.len(),
                    entity_time.as_deref().unwrap_or_default(),
                    sample::MISSING_ANCHOR,
                ),
                None => sample::static_examples_with_validity(
                    &mut rng,
                    kept.len(),
                    validity,
                    context_anchor,
                )?,
            }
        };

        // A NaN key a source hands over, which the reference reads as missing
        // where it reads floats into NumPy-backed pandas (Postgres's rows), is
        // a missing key its sampler cannot coerce (`_coerce_id`'s `int` or
        // `float` of `NA`) where an example's key seeds the read of a windowed
        // target's rows (`_by_time`): refused as the caller's error before that
        // read. A static target reads no rows by the key, and such an example
        // is left out once labelled, below.
        let nan_key = nan_rows(&entity_key);
        if asker.reads_nan_as_missing()
            && !labelled_fetches.is_empty()
            && examples.index.iter().any(|i| nan_key.contains(i))
        {
            return Err(invalid(
                Sentence::EntityKeyMissing,
                "an entity sampled has no value for its table's primary key",
                "query",
            )
            .with_field("table", Detail::text(&entity.name))
            .with_field("column", Detail::text(&key)));
        }
        // Their labels, as the reference's executor computes them over the
        // rows read for them.
        let entity_rows: Vec<usize> = examples.index.iter().map(|&i| kept[i]).collect();
        target_integrity::validate(
            asker,
            &read_times,
            &description,
            &graph,
            &asked.target,
            &examples.anchors,
            &mut target_checks,
        )
        .await?;
        let labelling = Labelling {
            graph: &graph,
            plan: &plan,
            nested_unreached: Some(&nested_unreached),
            nested_unreached_reserved: 0,
            asker,
            times: &read_times,
            sampled: &sampled,
            entity_rows: &entity_rows,
            entity_key: &entity_key,
            examples: &examples,
        };
        let fetched = labelling
            .read(&labelled_fetches, &asked.every_windowed())
            .await?;
        unreached_entities.extend(routes::unreached(&fetched, &examples, &entity_key)?);

        let mut labelled = label_examples(&asked, &labelling, fetched, &examples, &nan_key)?;
        answering = 0;
        if context_indices.is_some() || span.is_some() {
            let scored: BTreeSet<_> = crate::subgraph::key_values(entity, &key, &indices)?
                .into_iter()
                .collect();
            let keys = crate::subgraph::key_values(entity, &key, &entity_key)?;
            let mut keep = Vec::new();
            for (row, has_label) in labelled.mask.iter_mut().enumerate() {
                if *has_label {
                    let answers_scored = scored.contains(&keys[examples.index[row]])
                        && (span.is_none() || examples.anchors[row] == anchor);
                    let eligible = !answers_scored;
                    keep.push(eligible);
                    *has_label = eligible;
                    answering += usize::from(!eligible);
                }
            }
            // Count usable labels before deciding whether a larger draw is needed.
            labelled.labels = labelled.labels.kept(&keep);
        }
        // The examples with a label, in order, the first a context holds.
        let labelled_rows: Vec<usize> = (0..labelled.mask.len())
            .filter(|&row| labelled.mask[row])
            .collect();
        draws += 1;
        last_drawn = sampled.num_rows();
        drawn_rows = drawn_rows.saturating_add(sampled.num_rows() as u64);
        // A short entity draw can still fill the candidate limit across
        // historical anchors. Exhaustion is measured in customer/date pairs
        // on that path. An explicit allowlist already includes every entity.
        let sampled_pairs = if context_indices.is_some() {
            examples.index.len()
        } else if span.is_some() && row_anchors.is_none() {
            examples.index.len().max(last_drawn)
        } else {
            last_drawn
        };
        budget_used = budget_used.saturating_add(sampled_pairs.max(last_drawn) as u64);
        let next = if context_timed_out && labelled_rows.len() < wanted_examples {
            Err(ContextStop::TimeLimit)
        } else if context_indices.is_some() && span.is_none() {
            Err(if labelled_rows.len() >= wanted_examples {
                ContextStop::Full
            } else {
                ContextStop::SourceExhausted
            })
        } else {
            next_draw(
                draw_size,
                sampled_pairs,
                labelled_rows.len(),
                wanted_examples,
                budget_used,
            )
        }
        .and_then(|larger| {
            if asker.elapsed().saturating_sub(drawing_since) >= time_limit {
                Err(ContextStop::TimeLimit)
            } else {
                Ok(larger)
            }
        });
        match next {
            Ok(larger) => draw_size = larger,
            Err(stopped) => {
                let report = ContextReport {
                    prediction_window,
                    draws,
                    rows_drawn: drawn_rows,
                    candidates: examples.index.len() as u64,
                    kept: labelled_rows.len() as u64,
                    asked: wanted_examples as u64,
                    stopped,
                    filtered_at_source: context_indices.is_none() && (filtered || per_anchor),
                };
                break (
                    kept,
                    entity_key,
                    indices,
                    examples,
                    labelled,
                    labelled_rows,
                    report,
                );
            }
        }
    };
    coverage::shortage(asker, skipped_coverage_windows);
    // Each route through a shared parent said, with how many of the
    // entities labelled reach no parent.
    routes::warn_shared(
        asker,
        shared_warnings,
        &nested_unreached,
        &unreached_entities,
    );
    drop(nested_unreached);
    let gathered = labelled_rows.len().min(context_examples);
    if gathered == 0 && (answering > 0 || context_indices.is_some()) {
        return Err(
            CoreError::new(Sentence::NoContextRows, "no context rows are left")
                .with_field("model", Detail::text("kumo-relational"))
                .with_field("context_rows", count(0)),
        );
    }
    // Examples were drawn, and kept by the filter, and none had a label
    // (or the source was asked only for entities with one, and gave none):
    // the refusal says the labels are what is missing.
    if gathered == 0 && (labelled.passed > 0 || target_pushed) {
        let refused = match validation.entity_filter.as_deref() {
            Some(condition) => invalid(
                Sentence::NoLabelFiltered,
                "no example drawn had a label",
                "anchor_time",
            )
            .with_field("condition", Detail::text(condition)),
            None => invalid(
                Sentence::NoLabel,
                "no example drawn had a label",
                "anchor_time",
            ),
        }
        .with_field("reason", Detail::text("no_label"));
        return Err(values::members_named(refused, &graph, &entity.name));
    }
    if gathered == 0 {
        let ends: Vec<Offset> = windows.iter().map(|w| w.end).collect();
        let mut aggregated: Vec<&Table> = Vec::new();
        for fetch in &fetches {
            if !aggregated.iter().any(|t| t.name == fetch.table.name) {
                aggregated.push(fetch.table);
            }
        }
        aggregated.sort_by(|a, b| a.name.cmp(&b.name));
        let refused = empty_sample(
            &mut memo,
            &read_times,
            entity,
            &aggregated,
            &ends,
            (!anchor_entity).then_some(context_anchor),
            validation.entity_filter.as_deref(),
        )
        .await;
        // A table of values' rows are its members' values.
        return Err(values::members_named(refused, &graph, &entity.name));
    }
    let short = gathered < wanted_examples.div_ceil(2);
    let full_draw = report.draws > 1 || kept.len() >= draw_size;
    if short && full_draw {
        // The reference warns of it once in a process: given on every run
        // that meets it, and once in a process by the host
        // ([`ONCE_PER_PROCESS`]).
        asker.warn(CoreWarning {
            fields: [
                ("examples".to_owned(), count(wanted_examples)),
                ("candidates".to_owned(), count(draw_size)),
            ]
            .into(),
            ..CoreWarning::new(
                Sentence::ContextCoverage,
                "fewer than half the context examples asked for were collected",
            )
        });
    }
    // A selective filter can exhaust the source on the first draw.
    // Report an explicit shortfall without suggesting more iterations.
    let filtered_request = asked_examples.is_some() && validation.entity_filter.is_some();
    if short && (full_draw || filtered_request) {
        let (sentence, limit) = match report.stopped {
            ContextStop::RowBudget => (Sentence::ContextShortRowBudget, Some(MOST_DRAWN)),
            ContextStop::TimeLimit => (Sentence::ContextShortTimeLimit, None),
            ContextStop::SourceExhausted | ContextStop::Full => {
                (Sentence::ContextShortExhausted, None)
            }
        };
        let losses = labelled.losses;
        let mut warning = CoreWarning::new(
            sentence,
            "the context is short, and the warning says where the examples drawn were lost",
        )
        .with_fields([
            ("examples", count(wanted_examples)),
            ("kept", count(gathered)),
            ("rows", count(last_drawn)),
            ("candidates", count(examples.index.len())),
            ("unreached", count(losses.unreached)),
            ("unanswered", count(losses.unanswered)),
            ("filtered", count(losses.filtered)),
        ]);
        if let Some(limit) = limit {
            warning = warning.with_field("limit", Detail::Scalar(Scalar::UInt64(limit)));
        }
        asker.warn(warning);
    }
    // The target's own past as features (`lag_timesteps`), where the
    // reference's engine adds them: its value refused, as the engine
    // refuses it, once the context is labelled; for a temporal query, each
    // aggregated table's rows the lags read, in the labels' order, for the
    // context's examples and the entities predicted for, in that order,
    // before the context is narrowed ([`crate::lag`]).
    // The stored values the labels' reads spelled their bounds by, kept.
    keep_stored_times(&mut memo, &read_times);
    let steps = match lag_timesteps {
        None => 0,
        Some(asked) => asked.refusal(!fetches.is_empty())?,
    };
    // The old client validates lag count but does not add scalar lag features to link targets.
    let steps = if matches!(asked.target, Shape::Links(_)) {
        0
    } else {
        steps
    };
    // Validate value entities before a lag can look them up in the folded graph.
    if let Some(built) = values_entity {
        built.absent(&indices, &original_indices, "indices")?;
    }
    let lag = match steps {
        0 => None,
        steps => {
            // Each step moves by the target's window's end
            // (`target_timeframe.end_date_offset`).
            let (_, end) = span.ok_or_else(|| internal("a lag without its target's window"))?;
            let context: Vec<usize> = labelled_rows[..gathered]
                .iter()
                .map(|&row| examples.index[row])
                .collect();
            let keys = arrow_select::concat::concat(&[
                take(&entity_key, &context)?.as_ref(),
                indices.as_ref(),
            ])
            .map_err(|_| internal("the examples' keys do not concatenate"))?;
            let mut lag_anchors: Vec<i64> = labelled_rows[..gathered]
                .iter()
                .map(|&row| examples.anchors[row])
                .collect();
            lag_anchors.extend(std::iter::repeat_n(anchor, indices.len()));
            let back = crate::lag::shifted(steps, end, &lag_anchors)?;
            // Each table read once from the moved anchors, over its pooled
            // window stretched by the steps (`sample_lagged_target`'s
            // `time_offset_dict`).
            let mut fetched = BTreeMap::new();
            for fetch in &fetches {
                // Only the target's windows are lagged, and validation
                // refuses a target's window with no start.
                let start = fetch.start.ok_or_else(|| assumed(Rule::PastWindow))?;
                let (starts, ends) = crate::lag::reach(steps, start, fetch.end, &back)?;
                let rows = fetch_rows(
                    asker,
                    &read_times,
                    fetch,
                    Arc::clone(&keys),
                    Some(starts),
                    ends,
                    &lag_anchors,
                )
                .await
                .map_err(|error| match &frames {
                    Some(frames) => {
                        frames.lag_error(error, &entity.name, &indices, &original_indices)
                    }
                    None => error,
                })?;
                fetched.insert(fetch.key(), rows);
            }
            keep_stored_times(&mut memo, &read_times);
            let shape = autoregressive(&asked.target);
            // Each column of the entity's row the target reads, for each
            // lagged example's entity, as it is now.
            let mut read = BTreeSet::new();
            shape.entity_columns(&mut read);
            let mut statics = BTreeMap::new();
            for column in read {
                let (distinct, which) = distinct_keys(&keys)?;
                let (found, of) =
                    step_rows(asker, &read_times, entity, None, &distinct, &column).await?;
                let mut row_of_key: Vec<Option<u32>> = vec![None; distinct.len()];
                for (row, key) in of.iter().enumerate() {
                    if let Some(key) = key {
                        row_of_key[*key] = u32::try_from(row).ok();
                    }
                }
                let indices = UInt32Array::from(
                    which
                        .iter()
                        .map(|key| key.and_then(|k| row_of_key[k]))
                        .collect::<Vec<_>>(),
                );
                let values = arrow_select::take::take(found.as_ref(), &indices, None)
                    .map_err(|_| internal("an entity's column could not be taken"))?;
                statics.insert(column, values);
            }
            let lagged = lag_anchors.len();
            Some(crate::lag::Lag {
                steps,
                end,
                shifted: back,
                target: Box::new(move |anchors: &[i64]| {
                    temporal_target(&shape, &fetched, &statics, anchors, lagged, "lag_timesteps")
                }),
            })
        }
    };
    // The default mode capped the context at as many examples as it takes:
    // said, as the client says it, the caller having chosen no size.
    if num_context_samples.is_none() && gathered >= options::RunMode::Fast.context_examples() {
        asker.warn(CoreWarning {
            fields: [
                (
                    "cap".to_owned(),
                    count(options::RunMode::Fast.context_examples()),
                ),
                (
                    "most".to_owned(),
                    count(options::RunMode::Best.context_examples()),
                ),
            ]
            .into(),
            ..CoreWarning::new(
                Sentence::ContextCapped,
                "the default run mode gathered as many context examples as it takes",
            )
        });
    }
    // Then narrowed to the size asked for (`_narrow_context`).
    let num_train = asked_examples.map_or(gathered, |n| gathered.min(n));
    let train_rows: Vec<usize> = labelled_rows[..num_train]
        .iter()
        .map(|&row| examples.index[row])
        .collect();
    let train_keys = take(&entity_key, &train_rows)?;
    // Default static sampling keeps its original seeded prefix and does not
    // replace scored examples. Remove them from every batch's payload only
    // after that selection, retaining the original instance IDs. Explicit
    // context populations opt into selection from eligible rows above.
    let excluded_context: Vec<usize> = if context_indices.is_none() && span.is_none() {
        let scored: BTreeSet<_> = crate::subgraph::key_values(entity, &key, &indices)?
            .into_iter()
            .collect();
        let keys = crate::subgraph::key_values(entity, &key, &entity_key)?;
        report.kept = labelled_rows
            .iter()
            .filter(|&&row| !scored.contains(&keys[examples.index[row]]))
            .count() as u64;
        train_rows
            .iter()
            .enumerate()
            .filter_map(|(row, &entity_row)| scored.contains(&keys[entity_row]).then_some(row))
            .collect()
    } else {
        Vec::new()
    };
    let mut anchors: Vec<i64> = labelled_rows[..num_train]
        .iter()
        .map(|&row| examples.anchors[row])
        .collect();
    let labels = labelled.labels.truncated(num_train);
    #[cfg(feature = "test-ops")]
    if labels_only {
        let PreparedLabels::Scalar(scalar) = &labels else {
            return Err(not_yet("link_labels_only"));
        };
        return labels_result(asker, &train_keys, &anchors, scalar).map(Gathered::Done);
    }
    // How many entities one call scores: 200 for temporal links, otherwise
    // the endpoint's 10,000, or fewer
    // where the caller asked (`rows_per_call`); a request of more is
    // gathered as several calls, each with a context of its own, at most as
    // many as the host's limit, 100 where it names none, refused once the
    // context is gathered, as the client refuses it after its engine's task
    // table (`_refuse_more_entities_than_fit_in_memory`, `main`'s 1fc5a686).
    let batch_task = if matches!(asked.target, Shape::Links(_)) {
        options::BatchTask::TemporalLink
    } else {
        options::BatchTask::Ordinary
    };
    let per_call = usize::try_from(options::rows_one_task_call_scores(
        rows_per_call,
        batch_task,
    ))
    .map_err(|_| internal("a call's rows past usize"))?;
    let num_test = indices.len();
    // How many candidates the call asked be kept (`_candidates_to_rank`,
    // ), which the engine writes into the task; then the inference
    // options, read for the task's config class, as the engine reads them
    // before it lays out any request.
    let top_k = top_k.as_ref().map(options::top_k).transpose()?;
    let options = if matches!(asked.target, Shape::Links(_)) {
        options::frame_link_options(inference_config.as_ref())?
    } else {
        options::options(asked.task, inference_config.as_ref())?
    };
    // A static target's columns, kept out of what the request reads and
    // sends (`get_exclude_cols_dict`); each must be one of its table's
    // features, as the reference's sampler requires.
    let mut excluded_columns = BTreeSet::new();
    asked.target.entity_columns(&mut excluded_columns);
    // A column read along a reference is kept out of the table holding it.
    let mut excluded: Vec<(String, String)> = Vec::new();
    for column in excluded_columns {
        let held = held_by(&plan, &entity.name, &column)?;
        if !excluded.contains(&held) {
            excluded.push(held);
        }
    }
    for fold in &folds {
        if excluded
            .iter()
            .any(|(table, column)| *table == fold.table && fold.parts.contains(column))
            && !excluded.contains(&(fold.table.clone(), fold.column.clone()))
        {
            excluded.push((fold.table.clone(), fold.column.clone()));
        }
    }
    // Remove the answer's links before either direction of the graph is sampled.
    let original_linked = linked_tables(&graph, &asked.entity_table);
    let mut graph = graph.clone();
    graph.edges.retain(|edge| {
        !excluded.iter().any(|(table, column)| {
            (edge.child == *table && edge.child_columns.contains(column))
                || (edge.parent == *table && edge.parent_columns.contains(column))
        })
    });
    let mut notice_values = value_names.clone();
    notice_values.extend(
        original_linked
            .difference(&linked_tables(&graph, &asked.entity_table))
            .map(|table| (*table).to_owned()),
    );
    for (table, column) in &excluded {
        let features = graph.table(table).map(|t| graph.features(t));
        if !features.is_some_and(|f| f.iter().any(|(n, _)| n == column)) {
            return Err(invalid(
                Sentence::TargetNotAFeature,
                "the column a static target reads is not one of its table's features",
                "query",
            ));
        }
    }
    // Then the columns the caller keeps out (`exclude_cols_dict`),
    // merged after the query's (`_columns_to_leave_out`), each a feature of
    // a table of the graph, as the reference's sampler requires.
    // (`_columns_to_leave_out`, then the hops `_resolve_options` resolves,
    // then the names `sample_subgraph` checks.)
    let exclude_cols = options::excluded(&deferred)?;
    let walk_hops = options::neighbors(
        &deferred,
        if matches!(asked.target, Shape::Links(_)) {
            options::RunMode::Fast
        } else {
            mode
        },
    )?;
    // A table of values is one hop further from its rows (Decision 6).
    let walk_hops = match values_entity {
        Some(built) => values::hops(asker, built, walk_hops, deferred.neighbors.is_some()),
        None => walk_hops,
    };
    let lookback = if frames.is_none() {
        lookbacks(&mut memo, &read_times, &graph).await?
    } else {
        Vec::new()
    };
    let hops_ignored = options::hops_ignored(&deferred);
    // The engine says it ignores `num_hops` where `num_neighbors` is given
    // (`_resolve_options`), once the task is labelled.
    if let Some(num_hops) = hops_ignored {
        asker.warn(CoreWarning {
            fields: [("num_hops".to_owned(), Detail::text(&num_hops))].into(),
            ..CoreWarning::new(
                Sentence::HopsIgnored,
                "num_hops is ignored where num_neighbors is given",
            )
        });
    }
    excluded_by_caller(&graph, &exclude_cols, &mut excluded)?;
    // A formatted clock is a normalized operational copy of a public column.
    // It remains available to eligibility and window reads even when the
    // model-facing feature was excluded.
    for table in &graph.tables {
        if let Some(clock) = table.time_column.as_deref()
            && sdm_contract::names::derived_time_written(clock).is_some()
            && table
                .column(clock)
                .is_some_and(|c| c.timestamp_format.is_some())
        {
            excluded.push((table.name.clone(), clock.to_owned()));
        }
    }
    // An inline text clock's parsed copy is operational only. Its original
    // timestamp feature is still normalized by Times::read, unless the caller
    // excluded it; never send a second copy that bypasses that exclusion.
    if asker.compares_stored_times() {
        for clock in &derived_times {
            if clock.steps.is_empty()
                && graph.table(&clock.table).is_some_and(|table| {
                    table.column(&clock.read).is_some_and(|column| {
                        matches!(column.received, ColumnType::Utf8 | ColumnType::LargeUtf8)
                    }) && graph
                        .features(table)
                        .iter()
                        .any(|(name, _)| *name == clock.read)
                })
            {
                excluded.push((clock.table.clone(), clock.column.clone()));
            }
        }
    }
    // Then the columns the model does not read, which the endpoint refuses
    // (`_with_unread_columns`), after the query's and the caller's.
    let unread = unread_columns(&graph, &excluded);
    excluded.extend(unread.iter().cloned());
    let train_anchors = anchors.len();
    let entity_names = crate::subgraph::sample_columns(&graph, entity, &excluded);
    // The labelled context's examples before narrowing, then the entities
    // predicted for: the examples the lags were read for.
    let labelled_examples = gathered;
    // The request's lagged columns, made once, and how many
    // entities the whole request scores.
    let mut lag_columns: Option<Vec<sdm_request::payload::LagColumn>> = None;
    let all_scored = num_test;
    // The columns each call reads of its examples' entity rows: with an
    // anchor at each entity's own time, its time column too, which anchors
    // each row (`_sample_subgraph`), sent only where it is a feature.
    let mut entity_read = entity_names.clone();
    if anchor_entity
        && let Some(time) = &entity.time_column
        && !entity_read.contains(time)
    {
        entity_read.push(time.clone());
    }
    let mut gathered = Vec::with_capacity(num_test.div_ceil(per_call));
    let mut sent = BTreeSet::new();
    // Each call's payload, in order: the context's examples and labels, the
    // same for every call, with the call's own entities, and the subgraph
    // walked from both, as the reference's engine builds each batch
    // (`_iter_task_requests`: `narrow_prediction`, then `_get_context`),
    // every one before any is sent.
    let mut missing = keys::MissingEntities::default();
    for start in (0..num_test).step_by(per_call) {
        let scored = indices.slice(start, per_call.min(num_test - start));
        let num_test = scored.len();
        let all_keys = arrow_select::concat::concat(&[train_keys.as_ref(), scored.as_ref()])
            .map_err(|_| internal("the examples' keys do not concatenate"))?;
        anchors.truncate(train_anchors);
        anchors.extend(std::iter::repeat_n(anchor, num_test));

        // The subgraph: each example's entity row.
        let original = original_indices.slice(start, num_test);
        let requested = LookupKeys {
            seeds: &all_keys,
            original: &original,
            field: "indices",
        };
        let looked_up = if let Some(frames) = &frames {
            let Some(rows) =
                frames.lookup_requested(entity, &all_keys, &entity_read, |at, time| {
                    requested.record(&entity.name, &mut missing, at, time)
                })?
            else {
                continue;
            };
            rows
        } else {
            read_times.read(
                asker,
                entity,
                one_batch(
                    &ask(
                        asker,
                        sample::by_pkey(
                            entity,
                            entity_read.clone(),
                            key_set(asker, sample::seeds(all_keys.clone(), vec![])?)?,
                            true,
                        )?,
                    )
                    .await?,
                )?,
            )?
        };
        let positions = checked_lookup(entity, &key, &looked_up, &requested, &mut missing)?;
        if !missing.is_empty() {
            // Finish checking subsequent batches, but the request can no longer be sent.
            continue;
        }
        let mut order: Vec<usize> = (0..positions.len()).collect();
        order.sort_by_key(|&row| positions[row]);
        let entity_rows = take_batch(&looked_up, &order)?;
        // Each predicted entity anchored at its own time, read from its row.
        if anchor_entity && let Some(time) = &entity.time_column {
            let times = times_ns(named(&entity_rows, time)?, time)?;
            for (at, time) in anchors[train_anchors..].iter_mut().zip(&times[num_train..]) {
                // A null time is a missing anchor (`NaT`), never the
                // no-anchor sentinel.
                *at = time.unwrap_or(sample::MISSING_ANCHOR);
            }
        }
        let entity_rows = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(
                entity_names
                    .iter()
                    .map(|name| {
                        Ok(arrow_schema::Field::new(
                            name,
                            named(&entity_rows, name)?.data_type().clone(),
                            true,
                        ))
                    })
                    .collect::<Result<Vec<_>, CoreError>>()?,
            )),
            entity_names
                .iter()
                .map(|name| named(&entity_rows, name).map(Arc::clone))
                .collect::<Result<Vec<_>, _>>()?,
        )
        .map_err(|_| internal("the entity rows do not make one batch"))?;

        // The neighbors of each example's entity, hop by hop.
        let walked = walk_examples(
            crate::subgraph::Walk {
                link_entity: match &asked.target {
                    Shape::Links(window) => graph.edges.iter().find_map(|edge| {
                        (edge.child == window.table
                            && edge.column().ok() == window.column.as_deref())
                        .then_some(edge.parent.as_str())
                    }),
                    _ => None,
                },
                asker,
                graph: &graph,
                values: &value_names,
                times: &read_times,
                anchors: &anchors,
                nulls,
                entity,
                neighbors: &walk_hops,
                excluded: &excluded,
                lookback: &lookback,
            },
            frames.as_ref(),
            &all_keys,
            entity_rows,
            (!unseeded).then(|| seed.to_u128()).flatten(),
        )
        .await?;
        let mut walked = walked;
        if !validation.composite_parts.is_empty() {
            composite::wire_parts(&mut walked.tables, &folds)?;
        }
        if let (Some(values), Some(&earliest)) = (&values, anchors.iter().min()) {
            values
                .sized(asker, &graph, &read_times, &mut walked.tables, earliest)
                .await?;
        }
        keep_stored_times(&mut memo, &read_times);
        sent.extend(walked.tables.iter().map(|t| t.name.clone()));
        // The lagged columns of this call's examples: the narrowed
        // context's, then this call's own entities, each its own row's,
        // sliced from the whole request's columns, so each column's type
        // is the request's whatever this call's rows hold, typed
        // over the gathered context before narrowing; the
        // columns are computed at the first call's payload.
        if lag_columns.is_none()
            && let Some(lag) = &lag
        {
            lag_columns = Some(
                lag.columns(
                    &(0..num_train)
                        .chain(labelled_examples..labelled_examples + all_scored)
                        .collect::<Vec<_>>(),
                )?,
            );
        }
        let rows: Vec<usize> = (0..num_train)
            .chain(num_train + start..num_train + start + num_test)
            .collect();
        let lags = lag_columns
            .iter()
            .flatten()
            .map(|column| column.rows(&rows))
            .collect();
        // The options the engine's request model holds to a boolean, read
        // as the request is built.
        let (use_prediction_time, return_embeddings) = options::request_flags(&deferred)?;

        let sampled_payload = Sampled {
            num_train,
            num_test,
            anchors: anchors.clone(),
            kind: asked.task,
            labels: match &labels {
                PreparedLabels::Scalar(values) => values.clone(),
                PreparedLabels::Links(_) => labels::Labels::Float(Vec::new()),
            },
            windowed: asked.range.is_some(),
            tables: walked.tables,
            links: walked.links,
            entity_table: entity.name.clone(),
            source_query: source_query.clone(),
            run_mode: mode,
            use_prediction_time,
            return_embeddings,
            options: options.clone(),
            statistic: statistic.clone(),
            top_k,
            lags,
            float_text: crate::pql::float_text,
        };
        let built = match &labels {
            PreparedLabels::Scalar(_) => {
                payload::build_excluding(&sampled_payload, &excluded_context)?
            }
            PreparedLabels::Links(values) => {
                let Shape::Links(window) = &asked.target else {
                    return Err(internal("link labels without a link target"));
                };
                let column = window
                    .column
                    .as_ref()
                    .ok_or_else(|| internal("link target column missing"))?;
                let edge = graph
                    .edges
                    .iter()
                    .find(|edge| {
                        edge.child == window.table && edge.column().ok() == Some(column.as_str())
                    })
                    .ok_or_else(|| internal("link target does not refer to an entity table"))?;
                if !sampled_payload
                    .tables
                    .iter()
                    .any(|table| table.name == edge.parent)
                {
                    return Err(invalid(
                        Sentence::InvalidMessage,
                        "link prediction requires historical target entities; increase the number of hops",
                        "num_hops",
                    ));
                }
                payload::build_links(
                    &sampled_payload,
                    &payload::LinkTarget {
                        table: edge.parent.clone(),
                        labels: values.clone(),
                    },
                )?
            }
        };
        answering += built.answering;
        gathered.push((
            identity::retain(
                built.bytes,
                entity,
                frames.as_ref(),
                &validation.composite_parts,
            )?,
            u64::try_from(num_test).map_err(|_| internal("a call's rows past u64"))?,
        ));
    }
    if let Some(error) = missing.error(&entity.name, "indices", || {
        frames
            .as_ref()
            .and_then(frames::FrameGraph::dropped_summary)
    }) {
        return Err(filter_values::missing_id(asker, frames.as_ref(), entity, &key, error).await?);
    }
    // What the request leaves out, said once as the client says it of all
    // its calls, in its order: the tables no call carries, the columns the
    // model does not read, and the context that answers the question,
    // counted across the calls.
    notices(
        asker,
        &graph,
        &notice_values,
        &asked,
        &sent,
        &unread,
        answering,
        asked.range.is_some(),
    );
    let selected = if validated.entity_ids.is_some() && validation.composite_parts.is_empty() {
        Some(identity::visible(&indices, entity, frames.as_ref(), &key)?)
    } else {
        None
    };
    Ok(Gathered::Request(gathered, source_query, report, selected))
}

/// The refusal of a query that does not resolve against the schema, with
/// the query and each error PQL found (its message names where), for the
/// host's words (`PredictiveQuery._refusal`).
fn unresolved(query: &str, diagnostics: &[sdm_contract::ops::PqlDiagnostic]) -> CoreError {
    let errors: Vec<_> = diagnostics
        .iter()
        .filter(|d| d.severity == sdm_contract::ops::Severity::Error)
        .collect();
    let correction = |d: &sdm_contract::ops::PqlDiagnostic| {
        d.remedy
            .as_ref()
            .and_then(|r| r.fields.get("correction"))
            .and_then(|value| match value {
                Detail::Scalar(Scalar::Utf8(text)) => Some(text.clone()),
                _ => None,
            })
    };
    invalid(
        Sentence::Unresolved,
        "the query does not resolve against the schema",
        "query",
    )
    .with_field(
        "reason",
        Detail::text(errors.first().map_or("unresolved", |d| d.code.as_str())),
    )
    .with_field("query", Detail::text(query))
    .with_field(
        "reasons",
        Detail::List(
            errors
                .iter()
                .map(|d| {
                    Scalar::Utf8(match correction(d) {
                        Some(fix) => format!("{} {fix}", d.message),
                        None => d.message.clone(),
                    })
                })
                .collect(),
        ),
    )
    .with_field(
        "codes",
        Detail::List(
            errors
                .iter()
                .map(|d| Scalar::Utf8(d.code.clone()))
                .collect(),
        ),
    )
    .with_field(
        "remedies",
        Detail::List(
            errors
                .iter()
                .filter_map(|d| correction(d).map(Scalar::Utf8))
                .collect(),
        ),
    )
}

/// The refusal of anchors set apart where one is each entity's own time
/// (`_get_task_table`'s "needs to be shared").
fn shared_anchor() -> CoreError {
    invalid(
        Sentence::AnchorEntityNotShared,
        "an anchor at each entity's own time is shared by the context and the predictions",
        "context_anchor_time",
    )
    .with_field("reason", Detail::text("entity_not_shared"))
}

/// The anchor and the context's anchor, in nanoseconds, checked against
/// the times of the tables that bound them (`bounded`, `_validate_time`):
/// the anchor given, or the latest time of those tables; the context's
/// anchor given (`context_anchor_time`), or the window's end
/// (`end`, a temporal query's) before the anchor, by the calendar for
/// months, a static query's being the anchor itself. Also the observed
/// bounds of those tables, where read. Confirmed recording coverage
/// replaces observed event bounds when checking context completeness.
#[allow(
    clippy::too_many_arguments,
    reason = "the two anchors and their observed or confirmed bounds"
)]
async fn anchors_checked(
    asker: &Asker,
    memo: &mut Memo<'_>,
    read_times: &Times,
    bounded: &[&Table],
    end: Option<Offset>,
    anchor_time: Option<Scalar>,
    context_given: &AskedAnchor,
    confirmed_coverage: bool,
) -> Result<(i64, i64, Option<Bounds>), CoreError> {
    let mut bounds: Option<Bounds> = None;
    let anchor = match anchor_time {
        None if bounded.is_empty() => TIME_MIN,
        None => {
            let read = time_bounds(memo, read_times, bounded).await?;
            let max = read.max;
            bounds = Some(read);
            max
        }
        // A zoned anchor counts its UTC instant, the zone only how it is
        // shown: read at its UTC wall clock, as the reference's engine
        // reads one (`to_naive_utc`).
        Some(Scalar::Timestamp { unit, value, .. }) => match unit {
            Unit::Ns => value,
            Unit::Us => value
                .checked_mul(1_000)
                .ok_or_else(|| sample::out_of_range("anchor_time"))?,
        },
        Some(_) => {
            return Err(invalid(
                Sentence::AnchorNotATime,
                "an anchor time is a ts scalar",
                "anchor_time",
            ));
        }
    };
    let context_anchor = match context_given {
        AskedAnchor::Entity => return Err(shared_anchor()),
        AskedAnchor::At(at) => *at,
        AskedAnchor::Absent => match end {
            Some(end) => end.negated().add_to(anchor, "anchor_time")?,
            None => anchor,
        },
    };
    let bounds = match bounds {
        Some(bounds) => Some(bounds),
        None if confirmed_coverage => None,
        None if bounded.is_empty() => None,
        None => Some(time_bounds(memo, read_times, bounded).await?),
    };
    if let Some(bounds) = &bounds
        && !confirmed_coverage
    {
        // Each names the times, as the reference's words show them.
        let at = |value: i64| {
            Detail::Scalar(Scalar::Timestamp {
                unit: Unit::Ns,
                zone: None,
                value,
            })
        };
        if anchor < bounds.min {
            return Err(invalid(
                Sentence::AnchorBeforeData,
                "the anchor time is before the earliest time in the data",
                "anchor_time",
            )
            .with_field("reason", Detail::text("anchor_before_data"))
            .with_field("anchor", at(anchor))
            .with_field("earliest", at(bounds.min)));
        }
        if context_anchor < bounds.min {
            return Err(invalid(
                Sentence::ContextBeforeDataRefused,
                "the context's anchor time is before the earliest time in the data",
                "anchor_time",
            )
            .with_field("reason", Detail::text("context_before_data"))
            .with_field("context_anchor", at(context_anchor))
            .with_field("earliest", at(bounds.min))
            // As the reference's client marks this refusal
            // (`window_outran_the_data`), so a forecast's step says its
            // window is that step's.
            .with_field("window_outran_the_data", Detail::Scalar(Scalar::Bool(true))));
        }
        // The reference's three warnings of the context's anchor, of which
        // it gives the first that holds: a context anchored after the
        // predictions; a temporal context whose window reaches past the
        // predictions' anchor; a context reaching back before the data. A
        // static query's window is empty, so its context reaches back no
        // further than its anchor, which was checked above.
        // Each names the times it compares, as the reference's words show
        // them.
        let at = |value: i64| {
            Detail::Scalar(Scalar::Timestamp {
                unit: Unit::Ns,
                zone: None,
                value,
            })
        };
        let timed = |sentence: Sentence, message: &str, fields: [(&str, i64); 2]| {
            asker.warn(
                CoreWarning::new(sentence, message)
                    .with_fields(fields.map(|(name, value)| (name, at(value)))),
            );
        };
        let anchored = |sentence: Sentence, message: &str| {
            timed(
                sentence,
                message,
                [("context_anchor", context_anchor), ("anchor", anchor)],
            );
        };
        if context_anchor > anchor {
            anchored(
                Sentence::ContextAfterAnchor,
                "the context's anchor time is after the predictions' anchor time",
            );
        } else if let Some(end) = end
            && reaches(end, context_anchor)? > i128::from(anchor)
        {
            anchored(
                Sentence::ContextLeaks,
                "the context's window reaches past the predictions' anchor time",
            );
        } else if let Some(end) = end
            && let back = reaches(end.negated(), context_anchor)?
            && back < i128::from(bounds.min)
        {
            // How far back the context reaches, and the earliest time of
            // the data (M4): a reach past what a time holds names neither.
            match i64::try_from(back) {
                Ok(back) => timed(
                    Sentence::ContextBeforeData,
                    "the context reaches back before the data",
                    [("back_to", back), ("earliest", bounds.min)],
                ),
                Err(_) => warn(
                    asker,
                    Sentence::ContextBeforeDataUntimed,
                    "the context reaches back before the data",
                ),
            }
        }
        if i128::from(anchor) > i128::from(bounds.max) + DAY_NS {
            // The anchor and the latest time of the data (M4).
            timed(
                Sentence::AnchorAfterData,
                "the anchor time is after the data",
                [("anchor", anchor), ("latest", bounds.max)],
            );
        }
    }
    Ok((anchor, context_anchor, bounds))
}

/// The feature columns of `graph` typed text that `excluded` does not
/// already name, each table's in its order (`_unread_columns`). The model
/// carries no text processor and the endpoint refuses a column typed text,
/// so each is left out of the request rather than sent.
pub(crate) fn unread_columns(
    graph: &Graph,
    excluded: &[(String, String)],
) -> Vec<(String, String)> {
    graph
        .tables
        .iter()
        .flat_map(|table| {
            crate::subgraph::features(graph, table, excluded)
                .into_iter()
                .filter(|(_, stype)| *stype == Stype::Text)
                .map(|(column, _)| (table.name.clone(), column))
        })
        .collect()
}

/// Says which of the `unread` columns of a table the request carries,
/// `sent`, were left out because the model does not read them
/// (`_warn_of_columns_the_model_does_not_read`). The request is still
/// answered, and the caller should know a column contributed nothing.
///
/// A column the query or the caller already left out is not named: it
/// would not have been sent either way.
pub(crate) fn warn_of_unread_columns(
    asker: &Asker,
    sent: &BTreeSet<String>,
    unread: &[(String, String)],
) {
    let mut named: Vec<String> = unread
        .iter()
        .filter(|(table, _)| sent.contains(table))
        .map(|(table, column)| format!("{table}.{column}"))
        .collect();
    named.sort_unstable();
    if named.is_empty() {
        return;
    }
    asker.warn(CoreWarning {
        fields: [
            (
                "variant".to_owned(),
                Detail::text(if named.len() > 1 { "several" } else { "one" }),
            ),
            (
                "columns".to_owned(),
                names(named.iter().map(String::as_str)),
            ),
            ("stypes".to_owned(), names(["text"])),
        ]
        .into(),
        ..CoreWarning::new(
            if named.len() > 1 {
                Sentence::ColumnsUnreadSeveral
            } else {
                Sentence::ColumnsUnreadOne
            },
            "columns of a meaning the model does not read are left out of the request",
        )
    });
}

/// Adds the columns the caller keeps out of the request (`exclude_cols_dict`)
/// to `excluded`, each once, in the order given, as the reference merges
/// them after the query's (`_columns_to_leave_out`) and its sampler reads
/// them (`sample_subgraph`): a table the graph does not hold, or a name
/// that is not one of its table's features (its key and foreign keys
/// never are), is the caller's error, `INVALID_REQUEST` naming
/// `exclude_cols_dict`, the table and the column.
fn excluded_by_caller(
    graph: &Graph,
    given: &[(String, Vec<sdm_wire::json::Value>)],
    excluded: &mut Vec<(String, String)>,
) -> Result<(), CoreError> {
    for (table_name, columns) in given {
        let table = graph.table(table_name).ok_or_else(|| {
            let mut tables: Vec<&str> = graph.tables.iter().map(|t| t.name.as_str()).collect();
            tables.sort_unstable();
            invalid(
                Sentence::ExcludedUnknownTable,
                "a table the caller keeps columns of is not in the graph",
                "exclude_cols_dict",
            )
            .with_field("reason", Detail::text("unknown_table"))
            .with_field("table", Detail::text(table_name))
            .with_field("tables", names(tables))
        })?;
        let features = graph.features(table);
        for column in columns {
            let name = column
                .as_text()
                .filter(|name| features.iter().any(|(n, _)| n == name));
            let Some(name) = name else {
                let mut excludable: Vec<&str> = features.iter().map(|(n, _)| n.as_str()).collect();
                excludable.sort_unstable();
                // The column as the caller gave it, its JSON text, for the
                // host's words.
                return Err(invalid(
                    Sentence::ExcludedNotAFeature,
                    "a column the caller keeps out is not one of its table's features",
                    "exclude_cols_dict",
                )
                .with_field("reason", Detail::text("not_a_feature"))
                .with_field("table", Detail::text(table_name))
                .with_field(
                    "given",
                    Detail::text(String::from_utf8_lossy(&column.to_bytes()).into_owned()),
                )
                .with_field("columns", names(excludable)));
            };
            let pair = (table.name.clone(), name.to_owned());
            if !excluded.contains(&pair) {
                excluded.push(pair);
            }
        }
    }
    Ok(())
}

/// `at + offset` in nanoseconds: a fixed span added without bound, as the
/// reference compares such times; a calendar one as pandas adds it.
fn reaches(offset: Offset, at: i64) -> Result<i128, CoreError> {
    match offset.fixed_nanos() {
        Some(span) => Ok(i128::from(at) + span),
        None => offset.add_to(at, "anchor_time").map(i128::from),
    }
}

/// An average, a minimum or a maximum compared with `NULL`, checked over
/// the examples [`labels::label`] gave a label (`mask`), as the reference
/// meets it: its executor labels only the examples with a value in their
/// window, then indexes every example with those labels (`execute`), so
/// its first batch of examples ([`LABEL_BATCH`]) decides. Each with a
/// value: labelled. None with one: numpy's broadcast fails, the caller's
/// error, `INVALID_REQUEST`. Some without: an `IndexError` the reference
/// gives as `INTERNAL_ERROR`, refused by name here (`average_null`,
/// `min_max_null`; B-21, the class of ). An
/// example past the batch without a value is left unlabelled, never in a
/// context, as there.
fn null_compared(target: &Shape, mask: &[bool]) -> Result<(), CoreError> {
    let Shape::Condition {
        target,
        test: Test::Compare(_, None),
    } = target
    else {
        return Ok(());
    };
    let Shape::Aggregated(Windowed {
        aggregation: Some(aggregation),
        ..
    }) = target.as_ref()
    else {
        return Ok(());
    };
    let rule = match aggregation {
        labels::Aggregation::Avg => "average_null",
        labels::Aggregation::Min | labels::Aggregation::Max => "min_max_null",
        labels::Aggregation::Sum
        | labels::Aggregation::Count
        | labels::Aggregation::CountDistinct => return Ok(()),
    };
    let batch = &mask[..mask.len().min(LABEL_BATCH)];
    if batch.is_empty() {
        return Ok(());
    }
    if !batch.contains(&true) {
        return Err(invalid(
            Sentence::NullComparedNowhere,
            "no example's window holds a value to compare with NULL",
            "query",
        ));
    }
    if batch.contains(&false) {
        return Err(not_yet(rule));
    }
    Ok(())
}

/// The refusal of a context no example was collected for, with the reason
/// the reference's sampler finds for it (`_diagnose_empty_sample`), as a
/// `reason` and the facts it names, which the host words: `anchor` is the
/// context's anchor asked, none for an anchor at each entity's own time;
/// `aggregated` the tables the target aggregates, by name, and `ends` the
/// ends of its aggregations' windows; `condition` the entity filter's.
///
/// - `no_entity_at_anchor`: the entity table's earliest time is after the
///   anchor (`entity_table`, `column`, `anchor`, `earliest`, and `later`
///   where an anchor after it leaves the target's window room in the data);
/// - `no_entity_passed`: the data leaves room after the anchor for the
///   target's whole window, and an entity filter chose no example
///   (`anchor`, `tables`, `min_time`, `max_time`, `condition`);
/// - `anchor_too_late`: the data leaves no such room (the same facts but
///   the condition);
/// - `too_restrictive`: anything else, as the reference's generic reason.
///
/// A time bound that cannot be read gives the reason without it, as the
/// reference's diagnosis falls back when its own reads fail.
async fn empty_sample(
    memo: &mut Memo<'_>,
    times: &Times,
    entity: &Table,
    aggregated: &[&Table],
    ends: &[Offset],
    anchor: Option<i64>,
    condition: Option<&str>,
) -> CoreError {
    let refused = |sentence: Sentence, reason: &str| {
        invalid(sentence, "no context example was collected", "anchor_time")
            .with_field("reason", Detail::text(reason))
    };
    let too_restrictive = || refused(Sentence::ContextTooRestrictive, "too_restrictive");
    let several = aggregated.len() > 1;
    let Some(anchor) = anchor else {
        return too_restrictive();
    };
    let at = |value: i64| {
        Detail::Scalar(Scalar::Timestamp {
            unit: Unit::Ns,
            zone: None,
            value,
        })
    };
    // Whether `from` plus the latest of the ends is not after `max`
    // (`_window_fits_after`).
    let fits = |from: i64, max: i64| {
        let Some(first) = ends.first() else {
            return false;
        };
        let end = ends[1..]
            .iter()
            .fold(*first, |end, other| pooled(end, *other, false));
        reaches(end, from).is_ok_and(|reached| reached <= i128::from(max))
    };
    let bounds = if aggregated.is_empty() {
        None
    } else {
        time_bounds(memo, times, aggregated).await.ok()
    };
    if let Some(column) = &entity.time_column {
        let earliest = time_bounds(memo, times, &[entity])
            .await
            .ok()
            .map(|b| b.min)
            .filter(|&min| min != TIME_MAX && min > anchor);
        if let Some(earliest) = earliest {
            let later = bounds.as_ref().is_some_and(|b| fits(earliest, b.max));
            let sentence = if later {
                Sentence::NoEntityAtAnchorLater
            } else {
                Sentence::NoEntityAtAnchor
            };
            return refused(sentence, "no_entity_at_anchor")
                .with_field("entity_table", Detail::text(entity.name.as_str()))
                .with_field("column", Detail::text(column.as_str()))
                .with_field("anchor", at(anchor))
                .with_field("earliest", at(earliest))
                .with_field("later", Detail::Scalar(Scalar::Bool(later)));
        }
    }
    let Some(bounds) = bounds else {
        return too_restrictive();
    };
    let facts = |error: CoreError| {
        error
            .with_field("anchor", at(anchor))
            .with_field("tables", names(aggregated.iter().map(|t| t.name.as_str())))
            .with_field("min_time", at(bounds.min))
            .with_field("max_time", at(bounds.max))
    };
    if fits(anchor, bounds.max) {
        return match condition {
            Some(condition) => {
                let sentence = if several {
                    Sentence::NoEntityPassedSeveral
                } else {
                    Sentence::NoEntityPassed
                };
                facts(refused(sentence, "no_entity_passed"))
                    .with_field("condition", Detail::text(condition))
            }
            None => too_restrictive(),
        };
    }
    let sentence = if several {
        Sentence::AnchorTooLateSeveral
    } else {
        Sentence::AnchorTooLate
    };
    facts(refused(sentence, "anchor_too_late"))
}

/// One aggregated table's read of the rows the target's aggregations of it
/// along one path take (`_by_time`): the path by which its rows reach the
/// entity table; the tables the path passes, the aggregated table first
/// and the entity's last; the window its rows are read over
/// from each example's anchor, pooled over those aggregations; and the
/// columns they and their filters read, with the table's time column.
pub(crate) struct Fetch<'g> {
    table: &'g Table,
    path: JoinPath,
    tables: Vec<&'g Table>,
    /// The pooled window; no start where one of its windows has none.
    start: Option<Offset>,
    end: Offset,
    columns: BTreeSet<String>,
    /// The columns its filters read of other tables, each read for the
    /// rows along its reference's path ([`extended`]).
    references: Vec<Extension<'g>>,
}

/// A column the rows of a reference's home carry once read along its path
/// of links up (`data-model-design.md`, 2.5): a column of the table it
/// reaches ([`names::reference_column`]).
pub(crate) struct Extension<'g> {
    /// The name the rows carry it by.
    name: String,
    /// The link column of the home the path starts from.
    start: String,
    path: JoinPath,
    /// The table each step reaches.
    tables: Vec<&'g Table>,
    /// The column read where the path ends.
    column: String,
    /// For a "some row" test ([`Exists`]): the condition some row reached
    /// meets, read into a boolean column named `name`.
    met: Option<Shape>,
    /// For a "some row" test: the table each step reaches, none for a
    /// table of values, which no source holds.
    reached: Vec<Option<&'g Table>>,
}

impl Extension<'_> {
    /// What the reads of several are ordered by: the column the path
    /// starts from, the table it ends at, and the column read there.
    fn order(&self) -> (&str, &str, &str) {
        (
            self.start.as_str(),
            self.path.goal.as_str(),
            self.column.as_str(),
        )
    }
}

/// The table and the column a column of the rows of `home` holds: one of
/// its own, or one of another table read along a reference of `plan`
/// ([`names::reference_column`]).
fn held_by(plan: &Plan, home: &str, column: &str) -> Result<(String, String), CoreError> {
    Ok(match names::decode(column) {
        Some(names::Hidden::Reference { index, column }) => {
            let reference = plan
                .references
                .get(index)
                .ok_or_else(|| internal("a column read along a path names no reference"))?;
            (reference.table.clone(), column)
        }
        _ => (home.to_owned(), column.to_owned()),
    })
}

/// The column of the table a step leaves from that the step joins on, a
/// link of one column: walked up, the child's link column; walked down to
/// a child keyed by the link ([`PathStep::keyed`]), the parent's key the
/// child's key holds, by which the child's one row is looked up.
///
/// [`PathStep::keyed`]: sdm_contract::plan::PathStep::keyed
fn link_column(step: &sdm_contract::plan::PathStep) -> Result<String, CoreError> {
    let (child, parent) = step
        .link
        .single()
        .ok_or_else(|| internal("a link of several columns was read as a link of one"))?;
    Ok(if step.up { child } else { parent }.to_owned())
}

/// The read along a reference of `plan` that the column `name` of its
/// home's rows names ([`names::decode`]); none for a column of the home's
/// own.
fn extension<'g>(
    graph: &'g Graph,
    plan: &Plan,
    name: &str,
) -> Result<Option<Extension<'g>>, CoreError> {
    let Some(names::Hidden::Reference { index, column }) = names::decode(name) else {
        return Ok(None);
    };
    let reference = plan
        .references
        .get(index)
        .ok_or_else(|| internal("a column read along a path names no reference"))?;
    let path = reference.path.clone();
    let first = path
        .steps
        .first()
        .ok_or_else(|| internal("a reference follows no link"))?;
    let tables = path
        .tables()
        .into_iter()
        .skip(1)
        .map(|table| {
            graph
                .table(table)
                .ok_or_else(|| internal("a table of a reference is not in the graph"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(Extension {
        name: name.to_owned(),
        start: link_column(first)?,
        tables,
        path,
        column,
        met: None,
        reached: Vec::new(),
    }))
}

/// The read of `test`, a "some row" test of an aggregation's filter,
/// along its reference's path.
fn exists_extension<'g>(
    graph: &'g Graph,
    plan: &Plan,
    test: &Exists,
) -> Result<Extension<'g>, CoreError> {
    let reference = plan
        .references
        .get(test.reference)
        .ok_or_else(|| internal("a filter's test names no reference"))?;
    let path = reference.path.clone();
    let first = path
        .steps
        .first()
        .ok_or_else(|| internal("a reference follows no link"))?;
    let reached = path
        .tables()
        .into_iter()
        .skip(1)
        .map(|table| graph.table(table))
        .collect();
    Ok(Extension {
        name: test.name.clone(),
        start: link_column(first)?,
        tables: Vec::new(),
        path,
        column: test.name.clone(),
        met: Some(test.met.clone()),
        reached,
    })
}

/// The reads along references of `plan` that `columns`, the columns
/// asked of the rows of one table, name ([`extension`]): each name
/// replaced in `columns` by the column of the table its path starts from,
/// and the reads in the order they are made ([`Extension::order`]).
fn extensions<'g>(
    graph: &'g Graph,
    plan: &Plan,
    columns: &mut BTreeSet<String>,
) -> Result<Vec<Extension<'g>>, CoreError> {
    let mut reads = Vec::new();
    for name in columns.clone() {
        if let Some(read) = extension(graph, plan, &name)? {
            columns.remove(&name);
            columns.insert(read.start.clone());
            reads.push(read);
        }
    }
    reads.sort_by(|a, b| a.order().cmp(&b.order()));
    Ok(reads)
}

impl Windowed {
    fn key(&self) -> PathKey {
        self.path.key()
    }
}

/// One hop of a route walked from the entity's table toward the
/// aggregated one ([`Fetch::hops`]): the column `to` of the rows `read`
/// reaches from each key held, or, for a pass through a table of values,
/// the key itself; and whether it is on the climb, where a key reaching
/// nothing leaves its entity unlabelled.
pub(crate) struct Hop<'a> {
    pub(crate) read: Option<HopRead<'a>>,
    pub(crate) to: String,
    pub(crate) climbing: bool,
}

/// The rows a [`Hop`] reads: those of `table` whose column `from` holds a
/// key held, the link `by` where that column is a link's (a step down to a
/// child), none where it is the table's key.
pub(crate) struct HopRead<'a> {
    pub(crate) table: &'a Table,
    pub(crate) by: Option<&'a GraphLink>,
    pub(crate) from: String,
}

impl Fetch<'_> {
    /// Intermediate dated relations must be read as of each example's
    /// cutoff. The target table has its own window and the entity its own
    /// admission rules; neither is an intermediate relation.
    fn timed_hops(&self) -> bool {
        self.tables
            .iter()
            .skip(1)
            .take(self.tables.len().saturating_sub(2))
            .any(|table| table.time_column.is_some())
    }
    fn key(&self) -> PathKey {
        self.path.key()
    }

    /// The route's hops from the entity's table to the keys of the column
    /// the aggregated table is read by (`routes-in-any-direction.md`,
    /// point 6): first, where the route arrives down a link the entity's
    /// table holds, that link's column read from the entity's rows; then a
    /// hop per table on the way, a step walked up from the aggregated side
    /// reading the rows of its child whose link names the keys held, one
    /// walked down the parent's rows those keys name, a table of values
    /// none; and last, where the whole route is the climb, the aggregated
    /// table's rows keyed by the keys held, so a key naming none is a
    /// dangling link. The climb is the route's [`JoinPath::climb_len`]
    /// links from the entity's side, the hops on them first.
    pub(crate) fn hops(&self) -> Result<Vec<Hop<'_>>, CoreError> {
        let last = self.path.len() - 1;
        let climb = self.path.climb_len();
        let mut hops = Vec::new();
        let at_entity = self.joined(last, false)?;
        let entity_table = self.tables[last + 1];
        let entity_key = graph_key(entity_table)?;
        if at_entity != entity_key {
            hops.push(Hop {
                read: Some(HopRead {
                    table: entity_table,
                    by: None,
                    from: entity_key,
                }),
                to: at_entity,
                climbing: true,
            });
        }
        for step in (1..=last).rev() {
            let read = if self.path.steps[step - 1].through_values {
                None
            } else {
                let table = self.tables[step];
                // From the entity's side, a step walked up from the
                // aggregated side goes down to its child, one walked down
                // goes up to its parent.
                let by = self.path.steps[step]
                    .up
                    .then_some(&self.path.steps[step].link);
                let from = match by {
                    Some(link) => link.column()?.to_owned(),
                    None => graph_key(table)?,
                };
                Some(HopRead { table, by, from })
            };
            hops.push(Hop {
                read,
                to: self.joined(step - 1, false)?,
                climbing: last - step < climb,
            });
        }
        if climb == self.path.len() {
            let table = self.tables[0];
            hops.push(Hop {
                read: Some(HopRead {
                    table,
                    by: None,
                    from: graph_key(table)?,
                }),
                to: self.joined(0, true)?,
                climbing: true,
            });
        }
        Ok(hops)
    }

    /// The column a step of the route joins on at the table on its
    /// aggregated side (`near`) or on its entity's side: a link's own
    /// column at its child, the key it points at at its parent.
    fn joined(&self, step: usize, near: bool) -> Result<String, CoreError> {
        let child_side = self.path.steps[step].up == near;
        if child_side {
            Ok(self.path.steps[step].link.column()?.to_owned())
        } else {
            graph_key(self.tables[if near { step } else { step + 1 }])
        }
    }
}

/// The reads the target's aggregations take, one for each route they
/// aggregate along, in the order the reference's sampler meets the tables
/// (`_get_query_time_offset_dict`): each route is the one the query's
/// validation found, and each of its links must be an edge of the graph
/// ending at the entity table, or the query is refused as there; the
/// window is the earliest start and the latest end of its aggregations'
/// (`min_date_offset`, `max_date_offset`).
fn fetches<'g>(
    graph: &'g Graph,
    entity_table: &str,
    windows: &[&Windowed],
    plan: &Plan,
) -> Result<Vec<Fetch<'g>>, CoreError> {
    let mut out: Vec<Fetch<'g>> = Vec::new();
    for windowed in windows {
        // The route joins its links in turn from the aggregated table and
        // ends at the entity's, every link an edge of the graph.
        let mut tables = vec![windowed.table.as_str()];
        for step in &windowed.path.steps {
            let edge = &step.link;
            let (from, to) = if step.up {
                (&edge.child, &edge.parent)
            } else {
                (&edge.parent, &edge.child)
            };
            if tables.last() != Some(&from.as_str()) {
                tables.clear();
                break;
            }
            tables.push(to);
        }
        let joined = tables.last() == Some(&entity_table)
            && windowed.path.links().all(|e| graph.edges.contains(e));
        if !joined {
            return Err(invalid(
                Sentence::NoUniqueForeignKey,
                "no unique foreign key leads from the aggregated table to the entity table",
                "query",
            ));
        }
        let key = windowed.key();
        let mut columns = BTreeSet::new();
        if let Some(column) = &windowed.column {
            columns.insert(column.clone());
        }
        if let Some(filter) = &windowed.filter {
            filter.entity_columns(&mut columns);
        }
        for test in &windowed.exists {
            columns.remove(&test.name);
        }
        if nested::has_counts(windowed) {
            let table = graph
                .table(&windowed.table)
                .ok_or_else(|| internal("nested home absent"))?;
            columns.insert(graph_key(table)?);
        }
        // A column of another table is read along its reference's path,
        // from the column of the aggregated table the path starts from,
        // which the aggregated table's read holds. Each aggregation's in
        // its order, after those of the aggregations before it on the same
        // path.
        let mut references = extensions(graph, plan, &mut columns)?;
        for test in &windowed.exists {
            let read = exists_extension(graph, plan, test)?;
            columns.insert(read.start.clone());
            references.push(read);
        }
        match out.iter_mut().find(|f| f.key() == key) {
            Some(fetch) => {
                fetch.start = earliest(fetch.start, windowed.start);
                fetch.end = pooled(fetch.end, windowed.end, false);
                fetch.columns.extend(columns);
                for read in references {
                    if !fetch.references.iter().any(|r| r.name == read.name) {
                        fetch.references.push(read);
                    }
                }
            }
            None => {
                let table = graph
                    .table(&windowed.table)
                    .ok_or_else(|| internal("the aggregated table is not in the graph"))?;
                columns.insert(
                    table
                        .time_column
                        .clone()
                        .ok_or_else(|| internal("the aggregated table has no time column"))?,
                );
                let tables = tables
                    .iter()
                    .map(|name| {
                        graph
                            .table(name)
                            .ok_or_else(|| internal("a table of a route is not in the graph"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                out.push(Fetch {
                    table,
                    path: windowed.path.clone(),
                    tables,
                    start: windowed.start,
                    end: windowed.end,
                    columns,
                    references,
                });
            }
        }
    }
    Ok(out)
}

/// The most and the fewest seconds `offset` can span, as the reference's
/// sampler bounds a calendar offset (`date_offset_to_seconds`): a month
/// from 28 to 31 days.
fn offset_seconds(offset: Offset, latest: bool) -> i128 {
    let count = i128::from(offset.count);
    let days = |shortest: i128, longest: i128| {
        if (count > 0) == latest {
            longest
        } else {
            shortest
        }
    };
    match offset.unit {
        sdm_contract::pql::TimeUnit::Months => count * days(28, 31) * 86_400,
        _ => offset
            .fixed_nanos()
            .map_or(0, |nanos| nanos / 1_000_000_000),
    }
}

/// Of two offsets, the one that reaches furthest back (`earliest`) or
/// forward for every anchor, as the reference pools a table's windows
/// (`_pooled_offset`): one of them where it bounds the other at every
/// anchor, the first such; otherwise the extreme span either can take, in
/// seconds.
fn pooled(first: Offset, second: Offset, earliest: bool) -> Offset {
    if first == second {
        return first;
    }
    // The candidate's span at the far end from the pool's own bound,
    // against the other's at that bound.
    let bounds = |candidate: Offset, other: Offset| {
        let mine = offset_seconds(candidate, earliest);
        let theirs = offset_seconds(other, !earliest);
        if earliest {
            mine <= theirs
        } else {
            mine >= theirs
        }
    };
    if bounds(first, second) {
        return first;
    }
    if bounds(second, first) {
        return second;
    }
    let spans = [
        offset_seconds(first, !earliest),
        offset_seconds(second, !earliest),
    ];
    let span = if earliest {
        spans[0].min(spans[1])
    } else {
        spans[0].max(spans[1])
    };
    Offset {
        count: i64::try_from(span).unwrap_or(if earliest { i64::MIN } else { i64::MAX }),
        unit: sdm_contract::pql::TimeUnit::Seconds,
    }
}

/// Of two window starts, the one that reaches furthest back for every
/// anchor ([`pooled`]); none, the earliest of all, where either has none.
fn earliest(first: Option<Offset>, second: Option<Offset>) -> Option<Offset> {
    Some(pooled(first?, second?, true))
}

#[derive(Default)]
struct NestedMissing {
    keys: BTreeMap<PathKey, BTreeSet<keys::Key>>,
    bytes: u64,
}

type NestedUnreached = Mutex<NestedMissing>;

/// What a run's labels are read from: the entity rows sampled and, for
/// each table the target aggregates, its rows each example's windows hold
/// (`_sample_query_data`).
struct Labelling<'a> {
    graph: &'a Graph,
    plan: &'a Plan,
    nested_unreached: Option<&'a NestedUnreached>,
    /// Diagnostic bytes already reserved by this scope's asker.
    nested_unreached_reserved: u64,
    asker: &'a Asker,
    times: &'a Times,
    /// The entity sample, and each example's row of it.
    sampled: &'a RecordBatch,
    entity_rows: &'a [usize],
    /// Each kept entity's key, which the examples index.
    entity_key: &'a ArrayRef,
    examples: &'a sample::Examples,
}

/// One aggregated table's rows read for the examples: the rows some
/// example's window holds, each once, in the order read, and which of
/// them each example's windows draw on; and, along a route through a
/// shared parent, the examples whose entity reaches no row of the parent,
/// which get no label.
struct Fetched {
    rows: RecordBatch,
    groups: labels::Groups,
    unreached: Vec<usize>,
}

/// One aggregated table's labels for the examples: each aggregation of
/// its rows the query asks, by its form (`Debug`), and the link target's
/// labels, one for each example, none where it has none; and the examples
/// whose entity reaches no row of a shared parent.
struct Folded {
    aggregated: BTreeMap<String, labels::Aggregated>,
    /// Each `FIRST` and `LAST` the query asks, by its form: the value of
    /// each example's edge row, null where it has none.
    picked: BTreeMap<String, ArrayRef>,
    links: Option<Vec<Option<Vec<sdm_engine::frame_labels::LinkValue>>>>,
    unreached: Vec<usize>,
}

impl Folded {
    /// The labels of the examples `groups` holds rows for taken from
    /// `part`, the fold of their rows alone.
    fn merge(&mut self, part: Folded, groups: &labels::Groups) {
        for (name, aggregated) in part.aggregated {
            if let Some(whole) = self.aggregated.get_mut(&name) {
                for example in 0..whole.values.len() {
                    if groups.takes(example) {
                        whole.values[example] = aggregated.values[example];
                        whole.present[example] = aggregated.present[example];
                    }
                }
            }
        }
        if !part.picked.is_empty() {
            let takes = arrow_array::BooleanArray::from(
                (0..groups.examples())
                    .map(|e| groups.takes(e))
                    .collect::<Vec<_>>(),
            );
            for (name, picked) in part.picked {
                if let Some(whole) = self.picked.get_mut(&name)
                    && let Ok(merged) = arrow_select::zip::zip(&takes, &picked, &*whole)
                {
                    *whole = merged;
                }
            }
        }
        if let (Some(whole), Some(links)) = (&mut self.links, part.links) {
            for (example, labels) in links.into_iter().enumerate() {
                if groups.takes(example) {
                    whole[example] = labels;
                }
            }
        }
    }
}

/// The rows of an aggregated table one read returns: each row, the seed it
/// was read for, and its time.
pub(crate) struct Read {
    pub(crate) rows: RecordBatch,
    pub(crate) seed: Vec<usize>,
    pub(crate) times: Vec<Option<i64>>,
}

impl Labelling<'_> {
    /// Each table in `fetches` read for the examples, in order, by name,
    /// and folded into the aggregations and link labels `asked` asks of it,
    /// which [`Labelling::build`] puts a target or a condition together
    /// from. Where its rows are past the memory the run may take, the
    /// entities and shared parents are read in halves, each half folded and
    /// dropped before the next is read; each example's labels come from
    /// the one half its rows are in, so they are the same as one read
    /// gives. Where one entity's or shared parent's rows alone are past
    /// it, refused ([`too_large`]).
    async fn read(
        &self,
        fetches: &[Fetch<'_>],
        wanted: &[&Windowed],
    ) -> Result<BTreeMap<PathKey, Folded>, CoreError> {
        let keys = take(self.entity_key, &self.examples.index)?;
        let anchors = &self.examples.anchors;
        let mut folded = BTreeMap::new();
        let mut reads = Vec::new();
        for fetch in fetches {
            let ends = if fetch.timed_hops() {
                wanted
                    .iter()
                    .filter(|w| w.key() == fetch.key())
                    .map(|w| w.end)
                    .fold(Vec::new(), |mut ends, end| {
                        if !ends.contains(&end) {
                            ends.push(end);
                        }
                        ends
                    })
            } else {
                vec![fetch.end]
            };
            for end in ends {
                reads.push((fetch, end));
            }
        }
        for (fetch, end) in reads {
            let (asker, reserved) = nested::diagnostics(self, &fetch.table.name)?;
            let scoped = Labelling {
                asker: &asker,
                nested_unreached_reserved: reserved,
                ..*self
            };
            let starts = shifted_start(anchors, fetch.start, "anchor_time")?;
            let ends = shifted(anchors, end, "anchor_time")?;
            let mut mine: Vec<&Windowed> = wanted
                .iter()
                .copied()
                .filter(|w| w.key() == fetch.key() && (!fetch.timed_hops() || w.end == end))
                .collect();
            // The exact aggregations the source sums itself, where it reads
            // the route in one statement; the rest read as rows and folded.
            let (summed, broken) = scoped.path_totals(fetch, &mine, &keys).await?;
            mine.retain(|w| !summed.contains_key(&format!("{w:?}")));
            if let (true, Some(unreached)) = (mine.is_empty(), broken) {
                folded.insert(
                    fetch.key(),
                    Folded {
                        aggregated: summed,
                        picked: BTreeMap::new(),
                        links: None,
                        unreached,
                    },
                );
                continue;
            }
            let seeded = seeded(scoped.asker, self.times, fetch, &keys, &ends).await?;
            let mut pending = vec![(0..seeded.walked.groups).collect::<Vec<usize>>()];
            let mut whole: Option<Folded> = None;
            while let Some(chosen) = pending.pop() {
                // A prior chunk can have recorded more missing keys.
                let (asker, reserved) = nested::diagnostics(self, &fetch.table.name)?;
                let scoped = Labelling {
                    asker: &asker,
                    nested_unreached_reserved: reserved,
                    ..*self
                };
                let read = chunk_rows(
                    scoped.asker,
                    self.times,
                    fetch,
                    &seeded,
                    &chosen,
                    starts.as_deref(),
                    &ends,
                )
                .await?;
                let Some(rows) = read else {
                    if chosen.len() < 2 {
                        return Err(too_large(scoped.asker, fetch));
                    }
                    let (first, second) = chosen.split_at(chosen.len() / 2);
                    pending.push(second.to_vec());
                    pending.push(first.to_vec());
                    continue;
                };
                let part = scoped.fold(&mine, &rows).await?;
                match &mut whole {
                    None => whole = Some(part),
                    Some(whole) => whole.merge(part, &rows.groups),
                }
            }
            let mut whole = whole.ok_or_else(|| internal("a fetch's rows were not read"))?;
            whole.aggregated.extend(summed);
            if let Some(previous) = folded.get_mut(&fetch.key()) {
                previous.aggregated.extend(whole.aggregated);
                previous.picked.extend(whole.picked);
                if whole.links.is_some() {
                    previous.links = whole.links;
                }
                previous.unreached.extend(whole.unreached);
                previous.unreached.sort_unstable();
                previous.unreached.dedup();
            } else {
                folded.insert(fetch.key(), whole);
            }
        }
        Ok(folded)
    }

    /// The aggregations of `wanted` the source sums itself along `fetch`'s
    /// whole route in one statement ([`path::total`]), by their form
    /// (`Debug`), for the examples whose entities are `keys`; and the
    /// examples whose entity's climb breaks, none where no aggregation is
    /// summed so, as where the route is read a step at a time
    /// ([`path::in_one`]).
    async fn path_totals(
        &self,
        fetch: &Fetch<'_>,
        wanted: &[&Windowed],
        keys: &ArrayRef,
    ) -> Result<(BTreeMap<String, labels::Aggregated>, Option<Vec<usize>>), CoreError> {
        let mut summed = BTreeMap::new();
        let mut unreached = None;
        if !path::in_one(self.asker, self.times, fetch)? {
            return Ok((summed, unreached));
        }
        // Each answer once, however many aggregations share its key.
        let mut totals: Vec<(path::TotalKey, labels::Aggregated)> = Vec::new();
        for windowed in wanted {
            let Some(key) = path::exact(self.asker, fetch, windowed)? else {
                continue;
            };
            let answer = match totals.iter().find(|(total, _)| *total == key) {
                Some((_, answer)) => answer.clone(),
                None => {
                    let (answer, broken) = path::total(
                        self.asker,
                        self.times,
                        fetch,
                        windowed,
                        Arc::clone(keys),
                        &self.examples.anchors,
                    )
                    .await?;
                    totals.push((key, answer.clone()));
                    unreached = Some(broken);
                    answer
                }
            };
            summed.insert(format!("{windowed:?}"), answer);
        }
        Ok((summed, unreached))
    }

    /// Each of `wanted`, aggregations of one fetch's rows and its link
    /// target, over `fetched`.
    async fn fold(&self, wanted: &[&Windowed], fetched: &Fetched) -> Result<Folded, CoreError> {
        let mut aggregated = BTreeMap::new();
        let mut picked = BTreeMap::new();
        let mut links = None;
        for windowed in wanted {
            if windowed.pick.is_some() {
                picked.insert(
                    format!("{windowed:?}"),
                    edge_values(windowed, fetched, &self.examples.anchors, "anchor_time")?,
                );
                continue;
            }
            match windowed.aggregation {
                Some(_) => {
                    if let Some(column) = &windowed.column
                        && float32_overflows(named(&fetched.rows, column)?)
                    {
                        warn_float32_overflow(self.asker);
                    }
                    // The columns its filter reads, which the executor
                    // casts to float32 too (`execute_column`).
                    if let Some(filter) = &windowed.filter {
                        let mut read = BTreeSet::new();
                        filter.entity_columns(&mut read);
                        for column in read {
                            if float32_overflows(named(&fetched.rows, &column)?) {
                                warn_float32_overflow(self.asker);
                                break;
                            }
                        }
                    }
                    aggregated.insert(
                        format!("{windowed:?}"),
                        if nested::has_counts(windowed) {
                            nested::aggregate(self, windowed, fetched).await?
                        } else {
                            aggregate(
                                windowed,
                                fetched,
                                &self.examples.anchors,
                                self.examples.index.len(),
                                "anchor_time",
                            )?
                        },
                    );
                }
                None => links = Some(link_labels(windowed, fetched, &self.examples.anchors)?),
            }
        }
        Ok(Folded {
            aggregated,
            picked,
            links,
            unreached: fetched.unreached.clone(),
        })
    }

    /// `shape` over the examples, from the rows read; `whole` where it is
    /// the whole target, whose column is a static target read as one.
    fn build(
        &self,
        shape: &Shape,
        fetched: &BTreeMap<PathKey, Folded>,
        whole: bool,
    ) -> Result<labels::Target, CoreError> {
        Ok(match shape {
            Shape::Links(_) => {
                return Err(internal("link labels require the frame label operation"));
            }
            Shape::Column(column) => {
                let array = named(self.sampled, column)?;
                if float32_overflows(&take(array, self.entity_rows)?) {
                    warn_float32_overflow(self.asker);
                }
                labels::Target::Column(if whole {
                    static_column(array, self.entity_rows)?
                } else {
                    condition_column(array, self.entity_rows)?
                })
            }
            Shape::Aggregated(windowed) if windowed.pick.is_some() => {
                let picked = fetched
                    .get(&windowed.key())
                    .and_then(|folded| folded.picked.get(&format!("{windowed:?}")))
                    .ok_or_else(|| internal("an aggregation's table was not read"))?;
                edge_target(picked, whole)?
            }
            Shape::Aggregated(windowed) => labels::Target::Aggregated(
                fetched
                    .get(&windowed.key())
                    .and_then(|folded| folded.aggregated.get(&format!("{windowed:?}")))
                    .cloned()
                    .ok_or_else(|| internal("an aggregation's table was not read"))?,
            ),
            Shape::Condition { target, test } => tested(self.build(target, fetched, false)?, test),
            Shape::Not(inner) => labels::Target::Not(Box::new(self.build(inner, fetched, false)?)),
            Shape::Both { op, left, right } => labels::Target::Both {
                op: *op,
                left: Box::new(self.build(left, fetched, false)?),
                right: Box::new(self.build(right, fetched, false)?),
            },
        })
    }
}

/// The target the lags label, as `to_autoregressive_query` makes it: a
/// `NOT` around the whole target dropped, so a negated condition's lags
/// are the condition's own; a `NOT` inside the target kept. (Its other
/// step, dropping a comparison of an aggregation, never applies: the
/// reference's comparison holds the aggregation's join, not the
/// aggregation.)
fn autoregressive(target: &Shape) -> Shape {
    match target {
        Shape::Not(inner) => inner.as_ref().clone(),
        shape => shape.clone(),
    }
}

/// A temporal target `shape` over `examples` examples anchored at
/// `anchors`, from each aggregated table's rows read for them (`fetched`):
/// each aggregation over its own window from the example's anchor, its
/// conditions and logical operations over those (`execute`, as the
/// reference's executor puts the target together). The reference's
/// validation lets no static column into a temporal target. A time
/// outside what nanoseconds hold is refused naming `field`.
fn temporal_target(
    shape: &Shape,
    fetched: &BTreeMap<PathKey, Fetched>,
    statics: &BTreeMap<String, ArrayRef>,
    anchors: &[i64],
    examples: usize,
    field: &str,
) -> Result<labels::Target, CoreError> {
    let part = |inner: &Shape| temporal_target(inner, fetched, statics, anchors, examples, field);
    Ok(match shape {
        Shape::Aggregated(windowed) if windowed.pick.is_some() => edge_target(
            &edge_values(
                windowed,
                fetched
                    .get(&windowed.key())
                    .ok_or_else(|| internal("an aggregation's table was not read"))?,
                anchors,
                field,
            )?,
            false,
        )?,
        Shape::Aggregated(windowed) => labels::Target::Aggregated(aggregate(
            windowed,
            fetched
                .get(&windowed.key())
                .ok_or_else(|| internal("an aggregation's table was not read"))?,
            anchors,
            examples,
            field,
        )?),
        Shape::Condition { target, test } => tested(part(target)?, test),
        Shape::Not(inner) => labels::Target::Not(Box::new(part(inner)?)),
        Shape::Both { op, left, right } => labels::Target::Both {
            op: *op,
            left: Box::new(part(left)?),
            right: Box::new(part(right)?),
        },
        Shape::Links(_) => return Err(not_yet("link_prediction_lags")),
        // A column of the entity's row, as it is now (D4, owner, 3 Dec).
        Shape::Column(column) => {
            let values = statics
                .get(column)
                .ok_or_else(|| internal("an entity's column was not read for its lags"))?;
            labels::Target::Column(condition_column(
                values,
                &(0..values.len()).collect::<Vec<_>>(),
            )?)
        }
    })
}

/// `fetch`'s rows, read for the examples whose entities are `keys` (one
/// per example), after their `starts` (where the window has a start) and
/// not after their `ends`, all at once: the lags' read, which their target
/// reads at other anchors. Past the memory the run may take, refused
/// ([`too_large`]).
async fn fetch_rows(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    keys: ArrayRef,
    starts: Option<Vec<i64>>,
    ends: Vec<i64>,
    cutoffs: &[i64],
) -> Result<Fetched, CoreError> {
    let seeded = seeded(asker, times, fetch, &keys, cutoffs).await?;
    let all: Vec<usize> = (0..seeded.walked.groups).collect();
    chunk_rows(asker, times, fetch, &seeded, &all, starts.as_deref(), &ends)
        .await?
        .ok_or_else(|| too_large(asker, fetch))
}

/// A fetch's route walked from the examples' entities once: each entity
/// followed along it ([`walk`]), the examples of each group, each
/// example's group, and the examples left unlabelled.
struct Seeded {
    walked: Walked,
    examples_of_group: Vec<Vec<usize>>,
    group_of_example: Vec<Option<usize>>,
    unreached: Vec<usize>,
}

async fn seeded(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    keys: &ArrayRef,
    cutoffs: &[i64],
) -> Result<Seeded, CoreError> {
    // The distinct entities, and which each example is.
    let (entities, of_example) = distinct_keys(keys)?;
    // Without dated intermediates, repeated examples of one entity share
    // the entire walk, including its key-association budget.
    let timed = fetch.timed_hops();
    let unique;
    let origins = if timed {
        &of_example
    } else {
        unique = (0..entities.len()).map(Some).collect::<Vec<_>>();
        &unique
    };
    let walked = walk(asker, times, fetch, &entities, origins, cutoffs).await?;
    let mut examples_of_group: Vec<Vec<usize>> = vec![Vec::new(); walked.groups];
    let mut unreached: Vec<usize> = Vec::new();
    let mut group_of_example: Vec<Option<usize>> = vec![None; of_example.len()];
    for (example, entity) in of_example.iter().enumerate() {
        let origin = if timed { Some(example) } else { *entity };
        if entity.is_none() || origin.is_none_or(|origin| walked.unreached[origin]) {
            unreached.push(example);
        }
        let group = origin.and_then(|origin| walked.group_of[origin]);
        group_of_example[example] = group;
        if let Some(group) = group {
            examples_of_group[group].push(example);
        }
    }
    Ok(Seeded {
        walked,
        examples_of_group,
        group_of_example,
        unreached,
    })
}

/// The rows of the groups `chosen` of `seeded`: one seed for each key
/// their route reaches at the aggregated table, read once over the
/// widest window any of its examples asks, and each row some example's
/// window holds kept once, with the examples whose windows draw on it
/// ([`labels::Groups`]), never copied for each; the examples of other
/// groups take no row. None where the rows are past the memory the run may
/// take ([`windowed_rows`]).
async fn chunk_rows(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    seeded: &Seeded,
    chosen: &[usize],
    starts: Option<&[i64]>,
    ends: &[i64],
) -> Result<Option<Fetched>, CoreError> {
    let walked = &seeded.walked;
    let mut taken = vec![false; walked.groups];
    for &group in chosen {
        taken[group] = !seeded.examples_of_group[group].is_empty();
    }
    let mut groups_of_key: Vec<Vec<usize>> = vec![Vec::new(); walked.keys.len()];
    for &(group, key) in &walked.pairs {
        if taken[group] {
            groups_of_key[key].push(group);
        }
    }
    let mut seeds = Vec::new();
    let mut seed_starts = Vec::new();
    let mut seed_ends = Vec::new();
    let mut seed_groups: Vec<Vec<usize>> = Vec::new();
    for (key, groups) in groups_of_key.into_iter().enumerate() {
        if groups.is_empty() {
            continue;
        }
        seeds.push(key);
        let examples = || groups.iter().flat_map(|&g| &seeded.examples_of_group[g]);
        if let Some(starts) = starts {
            seed_starts.push(examples().map(|&e| starts[e]).min().unwrap_or(i64::MIN));
        }
        seed_ends.push(examples().map(|&e| ends[e]).max().unwrap_or(i64::MIN));
        seed_groups.push(groups);
    }
    let group_of_example: Vec<Option<usize>> = seeded
        .group_of_example
        .iter()
        .map(|group| group.filter(|&g| taken[g]))
        .collect();
    let Some(read) = windowed_rows(
        asker,
        times,
        fetch,
        take(&walked.keys, &seeds)?,
        starts.is_some().then_some(seed_starts),
        seed_ends,
    )
    .await?
    else {
        return Ok(None);
    };
    let bounds = labels::Bounds { starts, ends };
    // Groups::used allocates windows for all groups and examples. Bound
    // these and the live Arrow/row buffers before building those windows.
    if let Some(memory) = asker.memory()
        && label_read_bytes(&read.rows, &[], &seed_groups, walked.groups, ends.len())?
            > memory.available
    {
        return Ok(None);
    }
    // The rows some example's window holds, each once, in the order read.
    let timed: Vec<usize> = (0..read.times.len())
        .filter(|&row| read.times[row].is_some())
        .collect();
    let times_of = |rows: &[usize]| -> Vec<i64> {
        rows.iter()
            .map(|&r| read.times[r].unwrap_or(i64::MIN))
            .collect()
    };
    let seeds_of = |rows: &[usize]| -> Vec<usize> { rows.iter().map(|&r| read.seed[r]).collect() };
    let used = labels::Groups::used(
        &times_of(&timed),
        &seeds_of(&timed),
        &seed_groups,
        &group_of_example,
        walked.groups,
        bounds,
    )?;
    let kept: Vec<usize> = timed
        .into_iter()
        .zip(used)
        .filter_map(|(row, keep)| keep.then_some(row))
        .collect();
    let kept_seeds = seeds_of(&kept);
    // A target row can belong to many dated route groups. Its sorted row
    // index and timestamp repeat for each membership; counting Arrow rows
    // alone does not bound this allocation. None invokes the caller's
    // existing split into smaller groups, before Groups::new allocates.
    if let Some(memory) = asker.memory()
        && label_read_bytes(
            &read.rows,
            &kept_seeds,
            &seed_groups,
            walked.groups,
            ends.len(),
        )? > memory.available
    {
        return Ok(None);
    }
    let groups = labels::Groups::new(
        &times_of(&kept),
        &kept_seeds,
        &seed_groups,
        &group_of_example,
        walked.groups,
    )?;
    drop((read.seed, read.times, kept_seeds));
    // Filtering 0..num_rows preserves order, so a full selection is the original batch.
    let rows = if kept.len() == read.rows.num_rows() {
        read.rows
    } else {
        let selected = take_batch(&read.rows, &kept)?;
        drop(read.rows);
        selected
    };
    drop(kept);
    Ok(Some(Fetched {
        rows: extended(asker, times, &fetch.references, rows).await?,
        groups,
        unreached: seeded.unreached.clone(),
    }))
}

/// The refusal of `fetch`'s rows past the memory the run may take, even
/// for the examples of one entity or shared parent alone.
fn too_large(asker: &Asker, fetch: &Fetch<'_>) -> CoreError {
    let entity = fetch.tables.last().map_or("", |table| table.name.as_str());
    let column = fetch.joined(0, true).unwrap_or_default();
    let (available, read_from) = match asker.memory() {
        Some(memory) => (
            memory.available,
            match memory.read_from {
                sdm_contract::facts::MemoryReading::Cgroup => "the process's control group",
                sdm_contract::facts::MemoryReading::Meminfo => "the machine's available memory",
            },
        ),
        None => (0, "the host"),
    };
    CoreError::new(
        Sentence::StepTooLarge,
        "the rows one entity reaches need more memory than the process has",
    )
    .with_field("table", Detail::text(&fetch.table.name))
    .with_field(
        "column",
        Detail::text(format!("{}.{column}", fetch.table.name)),
    )
    .with_field("entity", Detail::text(entity))
    .with_field("available", Detail::Scalar(Scalar::UInt64(available)))
    .with_field("read_from", Detail::text(read_from))
}

/// `rows` with each column `reads` names, read along its reference's
/// path of links up from the rows' own column, in order: one request for
/// each step of each, by the keys the rows hold there; null where a link on the way is null or names
/// no row.
async fn extended(
    asker: &Asker,
    times: &Times,
    reads: &[Extension<'_>],
    rows: RecordBatch,
) -> Result<RecordBatch, CoreError> {
    if reads.is_empty() {
        return Ok(rows);
    }
    let mut fields: Vec<arrow_schema::FieldRef> = rows.schema().fields().iter().cloned().collect();
    let mut columns = rows.columns().to_vec();
    for read in reads {
        if let Some(met) = &read.met {
            let values = some_row(asker, times, read, met, named(&rows, &read.start)?).await?;
            fields.push(Arc::new(arrow_schema::Field::new(
                &read.name,
                DataType::Boolean,
                false,
            )));
            columns.push(values);
            continue;
        }
        let mut values = Arc::clone(named(&rows, &read.start)?);
        for (at, table) in read.tables.iter().enumerate() {
            let column = match read.path.steps.get(at + 1) {
                Some(next) => link_column(next)?,
                None => read.column.clone(),
            };
            let (keys, which) = distinct_keys(&values)?;
            let (found, of) = step_rows(asker, times, table, None, &keys, &column).await?;
            let mut row_of_key: Vec<Option<u32>> = vec![None; keys.len()];
            for (row, key) in of.iter().enumerate() {
                if let Some(key) = key {
                    if row_of_key[*key].is_some() {
                        return Err(lookups::repeated(table, &graph_key(table)?, 1));
                    }
                    row_of_key[*key] = u32::try_from(row).ok();
                }
            }
            let indices = UInt32Array::from(
                which
                    .iter()
                    .map(|key| key.and_then(|k| row_of_key[k]))
                    .collect::<Vec<_>>(),
            );
            values = arrow_select::take::take(found.as_ref(), &indices, None)
                .map_err(|_| internal("a column read along a path could not be taken"))?;
        }
        fields.push(Arc::new(arrow_schema::Field::new(
            &read.name,
            values.data_type().clone(),
            true,
        )));
        columns.push(values);
    }
    RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), columns)
        .map_err(|_| internal("rows with a column read along a path do not align"))
}

/// For each of the rows whose column `read.start` holds `start`, whether
/// some row its reference's path reaches meets `met` (SQL `EXISTS`): one
/// read for each step, by the keys held there, each (row, key) pair kept
/// once; a table of values costs no read. Plain true or false: a row
/// reaching no row, or none meeting `met`, is false. The rows reached are
/// read as they are now (`one-row-links.md`).
async fn some_row(
    asker: &Asker,
    times: &Times,
    read: &Extension<'_>,
    met: &Shape,
    start: &ArrayRef,
) -> Result<ArrayRef, CoreError> {
    let rows = start.len();
    let (mut keys, which) = distinct_keys(start)?;
    let mut pairs: Vec<(usize, usize)> = which
        .iter()
        .enumerate()
        .filter_map(|(row, key)| key.map(|key| (row, key)))
        .collect();
    let last = read.path.steps.len() - 1;
    for (at, step) in read.path.steps.iter().enumerate() {
        let by = (!step.up).then_some(&step.link);
        if at < last && step.up && step.through_values {
            // A table of values: the value held is its key.
            continue;
        }
        let table = read.reached[at]
            .ok_or_else(|| internal("a table of a reference is not in the graph"))?;
        if at < last {
            let column = link_column(&read.path.steps[at + 1])?;
            let (batch, of) = step_batch(
                asker,
                times,
                table,
                by,
                &keys,
                std::slice::from_ref(&column),
            )
            .await?;
            (keys, pairs) = paired_with_limit(
                &pairs,
                named(&batch, &column)?,
                &of,
                None,
                Some((&table.name, &column, route_key_limit(asker)?)),
            )?;
            continue;
        }
        let mut wanted = BTreeSet::new();
        met.entity_columns(&mut wanted);
        let wanted: Vec<String> = wanted.into_iter().collect();
        let (batch, of) = step_batch(asker, times, table, by, &keys, &wanted).await?;
        let truth = labels::truth(&row_condition(met, &batch)?)?;
        let mut key_holds = vec![false; keys.len()];
        for (row, key) in of.iter().enumerate() {
            if let Some(key) = key
                && truth.values[row]
                && truth.mask[row]
            {
                key_holds[*key] = true;
            }
        }
        let mut held = vec![false; rows];
        for (row, key) in pairs.iter() {
            held[*row] |= key_holds[*key];
        }
        return Ok(Arc::new(arrow_array::BooleanArray::from(held)));
    }
    Err(internal("a reference follows no link"))
}

/// The keys of the aggregated table's joining column that `fetch`'s route
/// reaches from each example, walked from the entity's table toward the
/// aggregated one with each dated intermediate row limited to its cutoff.
struct Walked {
    /// The distinct keys reached, of the column the aggregated table is
    /// read by.
    keys: ArrayRef,
    /// The group each example reaches its keys through, none where it
    /// reaches none: the key its climb ends at
    /// ([`JoinPath::climb_len`]), which every entity climbing to it shares;
    /// the entity itself where the route does not climb, or where an
    /// entity climbs to more than one key (a repeated key on the way).
    /// Dated routes keep one group per example, since cutoffs can differ.
    group_of: Vec<Option<usize>>,
    /// How many groups there are.
    groups: usize,
    /// Each (group, key) pair, once.
    pairs: Vec<(usize, usize)>,
    /// Whether each example has no label: its own leading steps, read from
    /// its side, go up to a parent, and break on a null or dangling link.
    unreached: Vec<bool>,
}

/// `fetch`'s route walked from `entities`, distinct keys of the entity's
/// table, to the aggregated table: one read per table on the way, once
/// for each distinct key, keeping each (example, key) pair once
/// (`routes-in-any-direction.md`, points 5 and 6). A step walked up from
/// the aggregated side reads the rows of its child whose link names the
/// keys held; one walked down reads the parent's rows those keys name. A
/// table of values costs no read: its key is the value held. A null at
/// any step reaches nothing. Past the climb, the keys are walked from the
/// key each climb ends at, not from each entity, so entities sharing a
/// parent hold their keys once between them. Dated routes retain examples
/// separately and check every intermediate row against their own cutoffs.
async fn walk(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    entities: &ArrayRef,
    of_example: &[Option<usize>],
    cutoffs: &[i64],
) -> Result<Walked, CoreError> {
    // The keys held at the table each hop reaches, of the column the next
    // joins on there, and the pairs: (entity, key) on the climb, (group,
    // key) past it.
    let mut current = Arc::clone(entities);
    let examples = of_example.len();
    let mut pairs: Vec<(usize, usize)> = of_example
        .iter()
        .enumerate()
        .filter_map(|(example, entity)| entity.map(|entity| (example, entity)))
        .collect();
    let mut unreached = vec![false; examples];
    // A dated bridge can connect two examples of the same entity to
    // different rows. Keep their groups separate through the full route.
    let mut grouped = fetch
        .timed_hops()
        .then(|| ((0..examples).map(Some).collect(), examples));
    for hop in fetch.hops()? {
        if !hop.climbing && grouped.is_none() {
            grouped = Some(turned(&mut pairs, examples, current.len()));
        }
        let mut availability = None;
        let (found, of) = match &hop.read {
            // A table of values: the value held is its key, and the only
            // column a step joins on there.
            None => (Arc::clone(&current), (0..current.len()).map(Some).collect()),
            Some(read)
                if read.table.name != fetch.table.name
                    && read.table.name != fetch.path.goal
                    && read.table.time_column.is_some() =>
            {
                let time = read.table.time_column.as_ref().unwrap();
                let columns = vec![hop.to.clone(), time.clone()];
                let (batch, of) =
                    step_batch(asker, times, read.table, read.by, &current, &columns).await?;
                availability = Some(times_ns(named(&batch, time)?, time)?);
                (Arc::clone(named(&batch, &hop.to)?), of)
            }
            Some(read) => step_rows(asker, times, read.table, read.by, &current, &hop.to).await?,
        };
        let table = hop
            .read
            .as_ref()
            .map_or(fetch.path.goal.as_str(), |read| read.table.name.as_str());
        (current, pairs) = paired_with_limit(
            &pairs,
            &found,
            &of,
            availability.as_deref().map(|times| (times, cutoffs)),
            Some((table, &hop.to, route_key_limit(asker)?)),
        )?;
        // On the climb, a null or dangling link leaves the entity
        // unlabelled, whatever rows a window holds.
        if hop.climbing {
            unreach(&pairs, &mut unreached);
        }
    }
    let (group_of, groups) = grouped.unwrap_or_else(|| turned(&mut pairs, examples, current.len()));
    Ok(Walked {
        keys: current,
        group_of,
        groups,
        pairs,
        unreached,
    })
}

/// Where a route's climb ends: each entity's group, and how many there
/// are, with `pairs` turned from (entity, key) to (group, key). Where each
/// entity holds one key of the `keys` held, the key is its group, which
/// the entities climbing to it share; where one holds more (a key repeated
/// on the climb), each entity is its own group, as a route that does not
/// climb has it.
fn turned(
    pairs: &mut Vec<(usize, usize)>,
    entities: usize,
    keys: usize,
) -> (Vec<Option<usize>>, usize) {
    let mut group_of: Vec<Option<usize>> = vec![None; entities];
    let mut single = true;
    for &(entity, key) in pairs.iter() {
        single &= group_of[entity].replace(key).is_none_or(|k| k == key);
    }
    if single {
        *pairs = (0..keys).map(|k| (k, k)).collect();
        (group_of, keys)
    } else {
        let mut group_of: Vec<Option<usize>> = vec![None; entities];
        for &(entity, _) in pairs.iter() {
            group_of[entity] = Some(entity);
        }
        (group_of, entities)
    }
}

/// Marks unreached each entity no pair of `pairs` holds.
fn unreach(pairs: &[(usize, usize)], unreached: &mut [bool]) {
    let mut reached = vec![false; unreached.len()];
    for &(entity, _) in pairs {
        reached[entity] = true;
    }
    for (flag, reached) in unreached.iter_mut().zip(reached) {
        *flag |= !reached;
    }
}

/// The value of `column` of each row of `table` the keys held reach, and,
/// for each, the position of its key: the rows whose link `by` names one of
/// `keys` (a step down to a child), or, with none, the rows keyed by them
/// (a step up to a parent). A key naming no row reaches nothing.
async fn step_rows(
    asker: &Asker,
    times: &Times,
    table: &Table,
    by: Option<&GraphLink>,
    keys: &ArrayRef,
    column: &str,
) -> Result<(ArrayRef, Vec<Option<usize>>), CoreError> {
    let columns = vec![column.to_owned()];
    let (rows, batch) = match (&times.frames, by) {
        (Some(frames), Some(edge)) => frames.linked(edge, keys, &columns)?,
        (Some(frames), None) => frames.keyed(table, keys, &columns)?,
        (None, Some(edge)) => {
            let rows = keyed_rows(asker, table, edge.column()?, &[column], keys).await?;
            let batch = batches(&rows, keys.len())?;
            (rows, batch)
        }
        (None, None) => {
            // A step up to a parent: one row per key, by a lookup of the
            // table's key; where a key the source does not enforce unique
            // is held by more than one row, every row holding it instead.
            let rows = match looked_up_rows(asker, table, column, keys).await? {
                Some(rows) => rows,
                None => keyed_rows(asker, table, &graph_key(table)?, &[column], keys).await?,
            };
            let batch = batches(&rows, keys.len())?;
            (rows, batch)
        }
    };
    // Apply the same time, boolean and exact-number conversions as a direct read.
    let rows = times.read(asker, table, rows)?;
    let found = Arc::clone(named(&rows, column)?);
    Ok((found, batch.into_iter().map(Some).collect()))
}

/// The `columns` of each row of `table` the keys held reach, and, for
/// each, the position of its key, as [`step_rows`] reads one column.
async fn step_batch(
    asker: &Asker,
    times: &Times,
    table: &Table,
    by: Option<&GraphLink>,
    keys: &ArrayRef,
    columns: &[String],
) -> Result<(RecordBatch, Vec<Option<usize>>), CoreError> {
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    let (rows, batch) = match (&times.frames, by) {
        // A step down from a table of values, which the frames do not
        // hold: the child's rows whose link column holds a key.
        (Some(frames), Some(edge)) if names::is_value_table(&edge.parent) => holding(
            &frames.admitted(&table.name)?,
            edge.column()?,
            keys,
            columns,
        )?,
        (Some(frames), Some(edge)) => frames.linked(edge, keys, columns)?,
        (Some(frames), None) => frames.keyed(table, keys, columns)?,
        (None, Some(edge)) => {
            let rows = keyed_rows(asker, table, edge.column()?, &names, keys).await?;
            let batch = batches(&rows, keys.len())?;
            (rows, batch)
        }
        (None, None) => {
            let rows = keyed_rows(asker, table, &graph_key(table)?, &names, keys).await?;
            let batch = batches(&rows, keys.len())?;
            (rows, batch)
        }
    };
    let rows = times.read(asker, table, rows)?;
    Ok((rows, batch.into_iter().map(Some).collect()))
}

/// The `columns` of the rows of `rows` whose `column` holds one of
/// `keys`, each with its key's position; a null holds none.
fn holding(
    rows: &RecordBatch,
    column: &str,
    keys: &ArrayRef,
    columns: &[String],
) -> Result<(RecordBatch, Vec<usize>), CoreError> {
    let held = named(rows, column)?;
    let field = arrow_row::SortField::new(keys.data_type().clone());
    let converter = arrow_row::RowConverter::new(vec![field])
        .map_err(|_| internal("keys could not be compared"))?;
    let held = arrow_cast::cast(held, keys.data_type())
        .map_err(|_| internal("a link column could not be read as its keys"))?;
    // Match the frame key index's numeric equality: either sign of zero
    // names one value, and NaN payloads name one value. Keep nulls missing;
    // these are join keys, not COUNT_DISTINCT inputs.
    let canonical = |array: &ArrayRef| -> ArrayRef {
        match array.data_type() {
            DataType::Float64 => Arc::new(arrow_array::Float64Array::from_iter(
                array.as_primitive::<Float64Type>().iter().map(|value| {
                    value.map(|value| {
                        if value.is_nan() {
                            f64::NAN
                        } else {
                            value + 0.0
                        }
                    })
                }),
            )),
            DataType::Float32 => Arc::new(arrow_array::Float32Array::from_iter(
                array.as_primitive::<Float32Type>().iter().map(|value| {
                    value.map(|value| {
                        if value.is_nan() {
                            f32::NAN
                        } else {
                            value + 0.0
                        }
                    })
                }),
            )),
            _ => Arc::clone(array),
        }
    };
    let wanted = converter
        .convert_columns(&[canonical(keys)])
        .map_err(|_| internal("keys could not be compared"))?;
    let have = converter
        .convert_columns(&[canonical(&held)])
        .map_err(|_| internal("keys could not be compared"))?;
    let mut at: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
    for key in 0..keys.len() {
        if keys.is_valid(key) {
            at.entry(wanted.row(key).as_ref().to_vec()).or_insert(key);
        }
    }
    let mut picked = Vec::new();
    let mut batch = Vec::new();
    for row in 0..held.len() {
        if held.is_valid(row)
            && let Some(&key) = at.get(have.row(row).as_ref())
        {
            picked.push(u32::try_from(row).map_err(|_| internal("too many rows"))?);
            batch.push(key);
        }
    }
    let indices = UInt32Array::from(picked);
    let mut fields = Vec::with_capacity(columns.len());
    let mut arrays = Vec::with_capacity(columns.len());
    for name in columns {
        let array = named(rows, name)?;
        fields.push(arrow_schema::Field::new(
            name,
            array.data_type().clone(),
            true,
        ));
        arrays.push(
            arrow_select::take::take(array.as_ref(), &indices, None)
                .map_err(|_| internal("rows could not be taken"))?,
        );
    }
    let out = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
        .map_err(|_| internal("rows taken do not align"))?;
    Ok((out, batch))
}

/// The pairs `pairs` reach through a step: each (entity, key) to each value
/// found for that key, `of` giving the key each value was found for; the
/// distinct values, nulls dropped, and the pairs over them, each once.
fn route_key_limit(asker: &Asker) -> Result<usize, CoreError> {
    let limits = if asker.data().is_some() {
        asker.fallback_limits()?
    } else {
        sdm_contract::data::FallbackLimits {
            max_rows: u64::MAX,
            max_bytes: asker.memory().map_or(u64::MAX, |memory| memory.available),
        }
    };
    // Each pair is held in a set then its output vector; allow for the
    // set's links as well as the two indices. Use existing budgets, not
    // an independent fixed cap that could reject an adequately sized run.
    let per_pair = (6 * std::mem::size_of::<usize>()) as u64;
    Ok(usize::try_from(limits.max_rows.min(limits.max_bytes / per_pair)).unwrap_or(usize::MAX))
}

fn route_limit(table: &str, column: &str, keys: usize, limit: usize) -> CoreError {
    CoreError::new(
        Sentence::RouteKeyLimit,
        "a route step exceeded its key budget",
    )
    .with_field("table", Detail::text(table))
    .with_field("column", Detail::text(column))
    .with_field("keys", count(keys))
    .with_field("limit", count(limit))
}

fn paired_with_limit(
    pairs: &[(usize, usize)],
    found: &ArrayRef,
    of: &[Option<usize>],
    availability: Option<(&[Option<i64>], &[i64])>,
    limit: Option<(&str, &str, usize)>,
) -> Result<(ArrayRef, Vec<(usize, usize)>), CoreError> {
    let (distinct, which) = distinct_keys(found)?;
    if let Some((table, column, limit)) = limit
        && distinct.len() > limit
    {
        return Err(route_limit(table, column, distinct.len(), limit));
    }
    let mut by_key: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row, key) in of.iter().enumerate() {
        if let (Some(key), Some(_)) = (key, which[row]) {
            by_key.entry(*key).or_default().push(row);
        }
    }
    let mut next = BTreeSet::new();
    for &(entity, key) in pairs {
        for &row in by_key.get(&key).into_iter().flatten() {
            if availability.is_none_or(|(times, cutoffs)| {
                times[row].is_some_and(|time| time <= cutoffs[entity])
            }) {
                next.insert((entity, which[row].unwrap()));
                if let Some((table, column, limit)) = limit
                    && next.len() > limit
                {
                    return Err(route_limit(table, column, next.len(), limit));
                }
            }
        }
    }
    Ok((distinct, next.into_iter().collect()))
}

/// A table's primary key, which each table a route steps up into has: a
/// table it only steps down into, such as a bridge, needs none.
fn graph_key(table: &Table) -> Result<String, CoreError> {
    table
        .primary_key
        .clone()
        .ok_or_else(|| internal("a table of a route has no key"))
}

/// `column` of the row of `table` keyed by each of `keys`, by one lookup
/// of the table's key, each with its key's position ([`batches`]); none
/// where some key is held by more than one row, which a lookup answers
/// with its first row alone.
async fn looked_up_rows(
    asker: &Asker,
    table: &Table,
    column: &str,
    keys: &ArrayRef,
) -> Result<Option<RecordBatch>, CoreError> {
    let seeds = sample::seeds(Arc::clone(keys), vec![])?;
    let rows = one_batch(
        &route_rows(
            asker,
            sample::by_pkey(table, vec![column.to_owned()], key_set(asker, seeds)?, true)?,
        )
        .await?,
    )?;
    let repeated = match rows.column_by_name(MATCHES_COLUMN) {
        None => false,
        Some(matches) => matches
            .as_primitive_opt::<Int64Type>()
            .ok_or_else(|| {
                crate::run::schema_mismatch("expected", Some(MATCHES_COLUMN), "not int64")
            })?
            .iter()
            .any(|count| count.is_some_and(|count| count > 1)),
    };
    Ok((!repeated).then_some(rows))
}

/// The rows of `table` whose `key` is one of `keys`, `columns` of them, by
/// one unwindowed read whatever their time; [`batches`] gives the key
/// each is for.
async fn keyed_rows(
    asker: &Asker,
    table: &Table,
    key: &str,
    columns: &[&str],
    keys: &ArrayRef,
) -> Result<RecordBatch, CoreError> {
    let mut wanted: Vec<String> = Vec::new();
    for column in columns {
        if !wanted.iter().any(|c| c == column) {
            wanted.push((*column).to_owned());
        }
    }
    let seeds = sample::seeds(Arc::clone(keys), vec![])?;
    one_batch(
        &route_rows(
            asker,
            sample::by_link(table, key, wanted, key_set(asker, seeds)?),
        )
        .await?,
    )
}

/// Bound source pages before the route builds its row indexes. This uses
/// the same row and byte allowance as scan fallback, including memory
/// already retained by enclosing operations.
async fn route_rows(asker: &Asker, request: DataRequest) -> Result<ArrowData, CoreError> {
    let limits = asker.fallback_limits()?;
    let budget = Budget {
        rows: limits.max_rows,
        bytes: limits.max_bytes,
        copies: 2,
        per_row: (4 * std::mem::size_of::<usize>()) as u64,
        past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    let name = request.name();
    crate::describe::data(asker.fetch_within(request, budget)?.await, name)
}

/// The rows of `fetch`'s aggregated table whose joining column, by the
/// route's first step, holds one of `keys`, after its seed's `starts`
/// (none bounding a window open to the past) and not after its `ends`,
/// each with its seed's position: the link's own column where the route
/// leaves the table up, its key where it leaves down (a bridge).
async fn windowed_rows(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    keys: ArrayRef,
    starts: Option<Vec<i64>>,
    ends: Vec<i64>,
) -> Result<Option<Read>, CoreError> {
    if let Some(frames) = &times.frames {
        let read = frames.fetch(fetch, &keys, starts.as_deref(), &ends)?;
        // Ordinary frame reads retain their existing behavior. A nested
        // read shares memory with live outer rows, just as a source read
        // below does, and must fit its remaining allowance before folding.
        if asker.has_retained_memory()
            && let Some(memory) = asker.memory()
        {
            let held = crate::memory::batch_bytes(&read.rows)?
                .saturating_mul(HELD_COPIES)
                .saturating_add((read.rows.num_rows() as u64).saturating_mul(HELD_PER_ROW));
            if held > memory.available {
                return Ok(None);
            }
        }
        return Ok(Some(read));
    }
    let seeds_asked = keys.len();
    let table = fetch.table;
    let time_column = table
        .time_column
        .clone()
        .ok_or_else(|| internal("the aggregated table has no time column"))?;
    let bounded = starts.is_some();
    let mut seed_times = vec![(SEED_END, ends)];
    seed_times.extend(starts.map(|starts| (SEED_START, starts)));
    let seeds = sample::seeds(keys, seed_times)?;
    let joined = fetch.joined(0, true)?;
    let request = times
        .windowed(
            asker,
            table,
            sample::by_time(
                table,
                &joined,
                table.ordered(&fetch.columns),
                key_set(asker, seeds)?,
                bounded,
            )?,
        )
        .await?;
    let answered = match asker.memory() {
        None => ask(asker, request).await?,
        Some(memory) => {
            // Held, as its pages arrive, to the memory the run may take,
            // counting what the label read goes on to hold for each row.
            let past = CoreError::new(Sentence::StepTooLarge, "past the memory the run may take");
            let budget = Budget {
                rows: u64::MAX,
                bytes: memory.available,
                copies: HELD_COPIES,
                per_row: HELD_PER_ROW,
                past_rows: past.clone(),
                past_bytes: past,
            };
            let name = request.name();
            match crate::describe::data(asker.fetch_within(request, budget)?.await, name) {
                Err(error) if error.sentence == Sentence::StepTooLarge => return Ok(None),
                answered => answered?,
            }
        }
    };
    let rows = times.read(asker, table, one_batch(&answered)?)?;
    Ok(Some(Read {
        seed: batches(&rows, seeds_asked)?,
        times: times_ns(named(&rows, &time_column)?, &time_column)?,
        rows,
    }))
}

/// At most two copies of a label read's Arrow data: as read, and
/// once more as the rows some window holds are kept ([`chunk_rows`]),
/// before the read is dropped.
const HELD_COPIES: u64 = 2;

/// The bytes a label read holds for each row read beyond its Arrow data,
/// by the vectors [`chunk_rows`] and [`labels::Groups::new`] build: the
/// row's seed and time as read (`usize`, `Option<i64>`), its position
/// among the timed rows (`usize`), the times and seeds `Groups::new` is
/// handed (`i64`, `usize`), its entry in the groups' order and their times
/// (`u32`, `i64`), whether a window holds it (`bool`), and its position
/// among the rows kept (`usize`).
const HELD_PER_ROW: u64 = (3 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Option<i64>>()
    + 2 * std::mem::size_of::<i64>()
    + std::mem::size_of::<u32>()
    + std::mem::size_of::<bool>()
    + std::mem::size_of::<usize>()) as u64;

/// Peak label-read buffers, including the memberships duplicated across
/// groups. Empty `seed_of` preflights the windows before their rows are
/// selected; the kept seeds then bound Groups::new's full allocation.
fn label_read_bytes(
    rows: &RecordBatch,
    seed_of: &[usize],
    seed_groups: &[Vec<usize>],
    groups: usize,
    examples: usize,
) -> Result<u64, CoreError> {
    let memberships = seed_of.iter().fold(0_u64, |held, &seed| {
        held.saturating_add(seed_groups[seed].len() as u64)
    });
    let per_group =
        (std::mem::size_of::<Vec<(i64, i64)>>() + 2 * std::mem::size_of::<usize>()) as u64;
    // Original and merged windows can coexist, with spare Vec capacity;
    // the caller's example groups and Groups::new's map also remain live.
    let per_example = (4 * std::mem::size_of::<(i64, i64)>()
        + std::mem::size_of::<Option<usize>>()
        + std::mem::size_of::<Option<u32>>()) as u64;
    let per_membership = (std::mem::size_of::<u32>() + std::mem::size_of::<i64>()) as u64;
    Ok(crate::memory::batch_bytes(rows)?
        .saturating_mul(HELD_COPIES)
        .saturating_add((rows.num_rows() as u64).saturating_mul(HELD_PER_ROW))
        .saturating_add((groups as u64).saturating_add(1).saturating_mul(per_group))
        .saturating_add((examples as u64).saturating_mul(per_example))
        .saturating_add(memberships.saturating_mul(per_membership)))
}

/// The distinct non-null values of `keys`, in the order first met, and
/// which of them each value is; none for a null.
fn distinct_keys(keys: &ArrayRef) -> Result<(ArrayRef, Vec<Option<usize>>), CoreError> {
    let converter =
        arrow_row::RowConverter::new(vec![arrow_row::SortField::new(keys.data_type().clone())])
            .map_err(|_| internal("keys could not be compared"))?;
    let rows = converter
        .convert_columns(std::slice::from_ref(keys))
        .map_err(|_| internal("keys could not be compared"))?;
    let mut seen: BTreeMap<arrow_row::Row<'_>, usize> = BTreeMap::new();
    let mut first = Vec::new();
    let mut which = Vec::with_capacity(keys.len());
    for at in 0..keys.len() {
        if keys.is_null(at) {
            which.push(None);
            continue;
        }
        let next = seen.len();
        let index = *seen.entry(rows.row(at)).or_insert_with(|| {
            first.push(at);
            next
        });
        which.push(Some(index));
    }
    Ok((take(keys, &first)?, which))
}

/// Each of `anchors` moved by `offset`, a time outside what nanoseconds
/// hold refused naming `field`.
fn shifted(anchors: &[i64], offset: Offset, field: &str) -> Result<Vec<i64>, CoreError> {
    anchors.iter().map(|a| offset.add_to(*a, field)).collect()
}

/// Each anchor moved by a window's `start`; none for a window open to the
/// past.
fn shifted_start(
    anchors: &[i64],
    start: Option<Offset>,
    field: &str,
) -> Result<Option<Vec<i64>>, CoreError> {
    start
        .map(|start| shifted(anchors, start, field))
        .transpose()
}

/// `windowed` over each of `examples` examples' rows of its table in
/// `fetched`: those its filter keeps, after its own window's start and
/// not after its end from the example's anchor (`execute_aggregation`).
fn aggregate(
    windowed: &Windowed,
    fetched: &Fetched,
    anchors: &[i64],
    examples: usize,
    field: &str,
) -> Result<labels::Aggregated, CoreError> {
    let ends = shifted(anchors, windowed.end, field)?;
    let starts = shifted_start(anchors, windowed.start, field)?;
    let values = match (&windowed.column, windowed.aggregation) {
        // A distinct count reads each row's value as a code, one per
        // distinct value, of any type.
        (Some(column), Some(labels::Aggregation::CountDistinct)) => {
            let array = named(&fetched.rows, column)?;
            // Keep the source's precision while using numeric equality for
            // zeros and the label engine's missing-value rule for NaN.
            let normalized: ArrayRef = match array.data_type() {
                DataType::Float64 => Arc::new(arrow_array::Float64Array::from(
                    array
                        .as_primitive::<Float64Type>()
                        .iter()
                        .map(|value| value.filter(|v| !v.is_nan()).map(|v| v + 0.0))
                        .collect::<Vec<_>>(),
                )),
                DataType::Float32 => Arc::new(arrow_array::Float32Array::from(
                    array
                        .as_primitive::<Float32Type>()
                        .iter()
                        .map(|value| value.filter(|v| !v.is_nan()).map(|v| v + 0.0))
                        .collect::<Vec<_>>(),
                )),
                _ => Arc::clone(array),
            };
            let (_, which) = distinct_keys(&normalized)?;
            labels::Values::Int(
                which
                    .into_iter()
                    .map(|code| code.and_then(|c| i64::try_from(c).ok()))
                    .collect(),
            )
        }
        // A count of a column counts the rows holding a value, whatever
        // the value's type (`aggregation-types.md`, rule 1).
        (Some(column), Some(labels::Aggregation::Count)) => {
            let array = named(&fetched.rows, column)?;
            let present = condition_column(array, &(0..array.len()).collect::<Vec<_>>())?;
            labels::Values::Int(
                (0..array.len())
                    .map(|row| column_present(&present, row).then_some(1))
                    .collect(),
            )
        }
        (Some(column), _) => label_values(named(&fetched.rows, column)?)?,
        (None, _) => labels::Values::Ones(fetched.rows.num_rows()),
    };
    let kept = match &windowed.filter {
        None => None,
        Some(filter) => Some(labels::truth(&row_condition(filter, &fetched.rows)?)?.values),
    };
    if fetched.groups.examples() != examples {
        return Err(internal(
            "an aggregation's rows were read for other examples",
        ));
    }
    let mut aggregated = labels::fold(
        windowed
            .aggregation
            .ok_or_else(|| internal("a link target reached scalar aggregation"))?,
        &fetched.groups,
        &values,
        labels::Bounds {
            starts: starts.as_deref(),
            ends: &ends,
        },
        kept.as_deref(),
    )?;
    // An entity that reaches no row of the shared parent has no label, not
    // a `SUM` or `COUNT` of 0.
    for &example in &fetched.unreached {
        aggregated.present[example] = false;
    }
    Ok(aggregated)
}

/// `windowed`, a `FIRST` or `LAST`, over each example's rows of its table in
/// `fetched`: the value of its window's earliest or latest row its filter
/// keeps and that holds a value (`execute_aggregation`'s rows), null where
/// there is none. Of rows at one time, the least value is the first and
/// the greatest the last ([`labels::Groups::edges`]).
fn edge_values(
    windowed: &Windowed,
    fetched: &Fetched,
    anchors: &[i64],
    field: &str,
) -> Result<ArrayRef, CoreError> {
    let column = windowed
        .column
        .as_ref()
        .ok_or_else(|| invariant(Invariant::AggregatesAColumn))?;
    let values = named(&fetched.rows, column)?;
    let ends = shifted(anchors, windowed.end, field)?;
    let starts = shifted_start(anchors, windowed.start, field)?;
    let kept = match &windowed.filter {
        None => None,
        Some(filter) => Some(labels::truth(&row_condition(filter, &fetched.rows)?)?.values),
    };
    let present = condition_column(values, &(0..values.len()).collect::<Vec<_>>())?;
    let taken: Vec<bool> = (0..values.len())
        .map(|row| column_present(&present, row) && kept.as_ref().is_none_or(|kept| kept[row]))
        .collect();
    // Each row's place among the values in order, which breaks a tie.
    let converter =
        arrow_row::RowConverter::new(vec![arrow_row::SortField::new(values.data_type().clone())])
            .map_err(|_| internal("values could not be compared"))?;
    let rows = converter
        .convert_columns(std::slice::from_ref(values))
        .map_err(|_| internal("values could not be compared"))?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| rows.row(a).cmp(&rows.row(b)));
    let mut rank = vec![0_u32; values.len()];
    for (place, &row) in order.iter().enumerate() {
        rank[row] = u32::try_from(place).unwrap_or(u32::MAX);
    }
    let edges = fetched.groups.edges(
        labels::Bounds {
            starts: starts.as_deref(),
            ends: &ends,
        },
        &taken,
        &rank,
        windowed.pick.unwrap_or(labels::Pick::First),
    )?;
    let mut picked = edges;
    for &example in &fetched.unreached {
        picked[example] = None;
    }
    let indices = UInt32Array::from(
        picked
            .iter()
            .map(|row| row.and_then(|r| u32::try_from(r).ok()))
            .collect::<Vec<_>>(),
    );
    arrow_select::take::take(values.as_ref(), &indices, None)
        .map_err(|_| internal("a first or last value could not be taken"))
}

/// Whether row `row` of a column read for a condition holds a value: not
/// null, and for a float not NaN.
fn column_present(column: &labels::Column, row: usize) -> bool {
    match column {
        labels::Column::Float(v) => v[row].is_some_and(|v| !v.is_nan()),
        labels::Column::Int(v) | labels::Column::Time(v) => v[row].is_some(),
        labels::Column::Bool(v) => v[row].is_some(),
        labels::Column::Text(v) => v[row].is_some(),
        labels::Column::Decimal { values, .. } => values[row].is_some(),
        labels::Column::UInt(v) => v[row].is_some(),
    }
}

/// The values a `FIRST` or `LAST` picked, one per example, as a target:
/// read as a static column is (`whole`, the whole target) or as a
/// condition's column.
fn edge_target(picked: &ArrayRef, whole: bool) -> Result<labels::Target, CoreError> {
    let rows: Vec<usize> = (0..picked.len()).collect();
    Ok(labels::Target::Column(if whole {
        static_column(picked, &rows)?
    } else {
        condition_column(picked, &rows)?
    }))
}

/// The link target `window`'s labels over `fetched`, one for each example
/// anchored at `anchors`: the distinct values of its column in the rows
/// its window holds and its filter keeps, in row order; none where there
/// are none.
fn link_labels(
    window: &Windowed,
    fetched: &Fetched,
    anchors: &[i64],
) -> Result<Vec<Option<Vec<sdm_engine::frame_labels::LinkValue>>>, CoreError> {
    let column = window
        .column
        .as_ref()
        .ok_or_else(|| internal("link target has no column"))?;
    let values = named(&fetched.rows, column)?;
    let kept = window
        .filter
        .as_ref()
        .map(|filter| labels::truth(&row_condition(filter, &fetched.rows)?).map(|v| v.values))
        .transpose()?;
    let starts = shifted_start(anchors, window.start, "anchor_time")?;
    let ends = shifted(anchors, window.end, "anchor_time")?;
    if fetched.groups.examples() != anchors.len() {
        return Err(internal("link target rows were read for other examples"));
    }
    let linked = sdm_engine::frame_labels::distinct_identifiers(
        &fetched.groups,
        values,
        labels::Bounds {
            starts: starts.as_deref(),
            ends: &ends,
        },
        kept.as_deref(),
    )?;
    let mut labels = linked.labels.into_iter();
    Ok(linked
        .mask
        .into_iter()
        .map(|has| if has { labels.next() } else { None })
        .collect())
}

/// `target` tested as `test` asks.
fn tested(target: labels::Target, test: &Test) -> labels::Target {
    let target = Box::new(target);
    match test {
        Test::Compare(op, constant) => labels::Target::Condition {
            target,
            op: *op,
            constant: constant.clone(),
        },
        Test::In(values) => labels::Target::Member {
            target,
            values: values.clone(),
        },
        Test::Text(op, value) => labels::Target::Text {
            target,
            op: *op,
            value: value.clone(),
        },
    }
}

/// A filter, over every row read of the table it filters.
fn row_condition(filter: &Shape, rows: &RecordBatch) -> Result<labels::Target, CoreError> {
    let every: Vec<usize> = (0..rows.num_rows()).collect();
    Ok(match filter {
        Shape::Column(column) => {
            labels::Target::Column(condition_column(named(rows, column)?, &every)?)
        }
        Shape::Condition { target, test } => tested(row_condition(target, rows)?, test),
        Shape::Not(inner) => labels::Target::Not(Box::new(row_condition(inner, rows)?)),
        Shape::Both { op, left, right } => labels::Target::Both {
            op: *op,
            left: Box::new(row_condition(left, rows)?),
            right: Box::new(row_condition(right, rows)?),
        },
        Shape::Aggregated(_) | Shape::Links(_) => {
            return Err(invariant(Invariant::FilterHoldsColumns));
        }
    })
}

/// The test-only `labels` operation's result: the context's examples, each
/// its entity's key (`entity`), its anchor (`anchor`, zone-less
/// nanoseconds) and its label (`target`, at the type the executor gives
/// it), attached as one Arrow batch.
#[cfg(feature = "test-ops")]
fn labels_result(
    asker: &Asker,
    keys: &ArrayRef,
    anchors: &[i64],
    labels: &labels::Labels,
) -> Result<OperationResult, CoreError> {
    use arrow_array::{BooleanArray, Float32Array, Int64Array, StringArray};
    let target: ArrayRef = match labels {
        labels::Labels::Float(v) => Arc::new(Float32Array::from(v.clone())),
        labels::Labels::Float64(v) => Arc::new(arrow_array::Float64Array::from(v.clone())),
        labels::Labels::Int(v) => Arc::new(Int64Array::from(v.clone())),
        labels::Labels::Bool(v) => Arc::new(BooleanArray::from(v.clone())),
        labels::Labels::Text(v) => Arc::new(StringArray::from(v.clone())),
    };
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("entity", keys.data_type().clone(), true),
        arrow_schema::Field::new(
            "anchor",
            DataType::Timestamp(ArrowUnit::Nanosecond, None),
            false,
        ),
        arrow_schema::Field::new("target", target.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::clone(keys),
            Arc::new(TimestampNanosecondArray::from(anchors.to_vec())),
            target,
        ],
    )
    .map_err(|_| internal("the labels do not make one batch"))?;
    let rows = batch.num_rows() as u64;
    let data = asker.attach(Attachment::Arrow(ArrowData::new(schema, vec![batch])))?;
    Ok(OperationResult::Test(sdm_contract::test_ops::TestResult {
        rows,
        data: Some(data),
        offset_seconds: None,
    }))
}

/// A text time reading's refusal, by its rule's name.
pub(crate) fn text_unread(unread: Unread) -> CoreError {
    match unread {
        Unread::Outside => not_yet("text_time"),
        Unread::Order => not_yet("text_time_order"),
        Unread::MixedZones => not_yet("text_time_zones"),
    }
}

/// `batch`, fetched from `table`, with each big-integer column in the tier
/// its column was described in, or refused by name (B-43,
/// [`crate::big_integer::conform`]), each column of numbers handed over
/// as their text in the type it was described as
/// ([`crate::exact_number::conform`]), and each boolean column a source
/// stores as integers ([`stored_booleans`]); and whether any column changed.
fn big_integers(table: &Table, batch: RecordBatch) -> Result<(RecordBatch, bool), CoreError> {
    let schema = batch.schema();
    let mut fields = Vec::with_capacity(schema.fields().len());
    let mut columns = Vec::with_capacity(schema.fields().len());
    let mut changed = false;
    for (field, array) in schema.fields().iter().zip(batch.columns()) {
        let conformed = match table.column(field.name()) {
            Some(described) => match stored_booleans(field, array, described.dtype)? {
                Some(conformed) => Some(conformed),
                None => {
                    let described = described.received.to_arrow();
                    match crate::big_integer::conform(field, array, &described)? {
                        Some(conformed) => Some(conformed),
                        None => crate::exact_number::conform(field, array, &described)?,
                    }
                }
            },
            None => None,
        };
        match conformed {
            Some((field, array)) => {
                changed = true;
                fields.push(field);
                columns.push(array);
            }
            None => {
                fields.push(field.as_ref().clone());
                columns.push(Arc::clone(array));
            }
        }
    }
    if !changed {
        return Ok((batch, false));
    }
    let schema = arrow_schema::Schema::new_with_metadata(fields, schema.metadata().clone());
    RecordBatch::try_new(Arc::new(schema), columns)
        .map(|batch| (batch, true))
        .map_err(|_| internal("a fetch's big integers do not read back into its rows"))
}

/// `array`, a column described as a boolean that its source stores as
/// integers (SQLite's `BOOLEAN`, held as 0 or 1), as booleans: 0 false,
/// any other true, as SQLite reads a number as a truth value. None for any
/// other column.
fn stored_booleans(
    field: &arrow_schema::Field,
    array: &ArrayRef,
    dtype: Dtype,
) -> Result<Option<(arrow_schema::Field, ArrayRef)>, CoreError> {
    if dtype != Dtype::Bool || !array.data_type().is_integer() {
        return Ok(None);
    }
    let read = arrow_cast::cast(array, &DataType::Boolean)
        .map_err(|_| internal("a stored boolean column does not read as booleans"))?;
    Ok(Some((
        field.clone().with_data_type(DataType::Boolean),
        read,
    )))
}

/// Apply the same target/filter rules to prediction context or standalone labels.
fn label_examples(
    asked: &Asked,
    labelling: &Labelling<'_>,
    fetched: BTreeMap<PathKey, Folded>,
    examples: &sample::Examples,
    nan_key: &BTreeSet<usize>,
) -> Result<PreparedLabelled, CoreError> {
    // The examples the entity filter and the assumption choose: each
    // condition's truth over the examples, and-ed (`execute`'s `mask`).
    let mut chosen: Option<Vec<bool>> = None;
    for shape in &asked.choosing {
        let holds = labels::truth(&labelling.build(shape, &fetched, false)?)?.values;
        chosen = Some(match chosen {
            None => holds,
            Some(before) => before.iter().zip(&holds).map(|(&a, &b)| a && b).collect(),
        });
    }
    let mut labelled = if let Shape::Links(window) = &asked.target {
        let linked = fetched
            .get(&window.key())
            .and_then(|folded| folded.links.as_ref())
            .ok_or_else(|| internal("link target rows were not read"))?;
        PreparedLabelled {
            mask: linked.iter().map(Option::is_some).collect(),
            labels: PreparedLabels::Links(linked.iter().flatten().cloned().collect()),
            losses: Losses::default(),
            passed: 0,
        }
    } else {
        let scalar = match (&asked.target, asked.task) {
            (Shape::Column(column), Task::Multiclass) => {
                class_column(named(labelling.sampled, column)?, labelling.entity_rows)?
            }
            (Shape::Aggregated(window), Task::Multiclass) if window.pick.is_some() => {
                let picked = fetched
                    .get(&window.key())
                    .and_then(|folded| folded.picked.get(&format!("{window:?}")))
                    .ok_or_else(|| internal("a categorical aggregation's rows were not read"))?;
                class_column(picked, &(0..picked.len()).collect::<Vec<_>>())?
            }
            _ => {
                let target = labelling.build(&asked.target, &fetched, true)?;
                if matches!(asked.task, Task::Multiclass) {
                    labels::label_classes(&target)?
                } else {
                    labels::label(&target)?
                }
            }
        };
        PreparedLabelled {
            mask: scalar.mask,
            labels: PreparedLabels::Scalar(scalar.labels),
            losses: Losses::default(),
            passed: 0,
        }
    };
    labelled.passed = match &chosen {
        Some(chosen) => chosen.iter().filter(|&&holds| holds).count(),
        None => labelled.mask.len(),
    };
    // The examples whose entity reaches no row along a path of the
    // target's, and which examples the target labels before the
    // conditions choose among them.
    let mut target_windows = Vec::new();
    asked.target.windowed(&mut target_windows);
    let unreached: BTreeSet<usize> = target_windows
        .iter()
        .filter_map(|windowed| fetched.get(&windowed.key()))
        .flat_map(|folded| folded.unreached.iter().copied())
        .collect();
    let answered = labelled.mask.clone();
    drop(fetched);
    null_compared(&asked.target, &labelled.mask)?;
    // The examples the entity filter or the assumption leaves out keep no
    // label (`out[mask[_mask]]`, `mask & _mask`).
    if let Some(chosen) = &chosen {
        let keep: Vec<bool> = (0..labelled.mask.len())
            .filter(|&row| labelled.mask[row])
            .map(|row| chosen[row])
            .collect();
        for (row, holds) in chosen.iter().enumerate() {
            labelled.mask[row] &= *holds;
        }
        labelled.labels = labelled.labels.kept(&keep);
    }
    // An example of an entity whose key is NaN is left out of the context
    // once labelled, as the reference leaves it out.
    if !nan_key.is_empty() {
        let keep: Vec<bool> = (0..labelled.mask.len())
            .filter(|&row| labelled.mask[row])
            .map(|row| !nan_key.contains(&examples.index[row]))
            .collect();
        for row in 0..labelled.mask.len() {
            labelled.mask[row] &= !nan_key.contains(&examples.index[row]);
        }
        labelled.labels = labelled.labels.kept(&keep);
    }
    for (row, &answered) in answered.iter().enumerate() {
        if labelled.mask[row] {
            continue;
        }
        let losses = &mut labelled.losses;
        if answered && chosen.as_ref().is_some_and(|chosen| !chosen[row]) {
            losses.filtered += 1;
        } else if !answered && unreached.contains(&row) {
            losses.unreached += 1;
        } else {
            losses.unanswered += 1;
        }
    }
    Ok(labelled)
}

/// Shared sampling boundary for PQL-derived and caller-supplied examples.
async fn walk_examples(
    walk: crate::subgraph::Walk<'_>,
    frames: Option<&frames::FrameGraph>,
    keys: &ArrayRef,
    entity_rows: RecordBatch,
    seed: Option<u128>,
) -> Result<crate::subgraph::Walked, CoreError> {
    let graph = walk.graph;
    let anchors = walk.anchors;
    let mut sampled = if let Some(frames) = frames {
        frames.walk(
            graph,
            frames::SeedRows {
                entity: walk.entity,
                keys,
                anchors,
            },
            walk.neighbors,
            walk.excluded,
            seed,
        )?
    } else {
        walk.run(entity_rows).await?
    };
    mask_future_end_times(graph, &mut sampled, anchors)?;
    Ok(sampled)
}

#[cfg(test)]
mod tests {

    #[test]
    fn dated_value_hops_match_both_signs_of_floating_zero() {
        for values in [
            Arc::new(arrow_array::Float64Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(1.0),
                Some(f64::NAN),
                Some(f64::from_bits(f64::NAN.to_bits() + 1)),
                None,
                Some(1.0 + f64::EPSILON),
            ])) as ArrayRef,
            Arc::new(arrow_array::Float32Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(1.0),
                Some(f32::NAN),
                Some(f32::from_bits(f32::NAN.to_bits() + 1)),
                None,
                Some(1.0 + f32::EPSILON),
            ])) as ArrayRef,
        ] {
            let rows = RecordBatch::try_from_iter([("value", values.clone())]).unwrap();
            for (key, expected) in [(0, 2), (1, 2), (2, 1), (3, 2), (5, 0), (6, 1)] {
                let keys = values.slice(key, 1);
                let (held, batches) = holding(&rows, "value", &keys, &["value".into()]).unwrap();
                assert_eq!(held.num_rows(), expected);
                assert_eq!(batches, vec![0; expected]);
            }
        }
    }

    #[test]
    fn label_chunks_bound_shared_memberships_before_building_groups() {
        use arrow_array::{Float64Array, Int64Array, StringArray, TimestampNanosecondArray};
        use sdm_contract::facts::{MemoryFact, MemoryReading};
        let mut run = crate::run::Run::new(|asker| async move {
            let description =
                sdm_schema::held::read(super::lifted::held_schema(true), &BTreeMap::new(), true)?
                    .description;
            let mut graph = Graph::new(&description)?;
            graph
                .tables
                .retain(|table| matches!(table.name.as_str(), "users" | "orders"));
            graph.edges.retain(|edge| edge.child == "orders");
            let rows = 5000;
            let orders = RecordBatch::try_from_iter([
                (
                    "order_id",
                    Arc::new(Int64Array::from_iter_values(0..rows as i64)) as ArrayRef,
                ),
                (
                    "user_id",
                    Arc::new(Int64Array::from(vec![1; rows])) as ArrayRef,
                ),
                (
                    "amount",
                    Arc::new(Float64Array::from(vec![1.0; rows])) as ArrayRef,
                ),
                (
                    "status",
                    Arc::new(StringArray::from(vec!["paid"; rows])) as ArrayRef,
                ),
                (
                    "ordered_at",
                    Arc::new(TimestampNanosecondArray::from(vec![1; rows])) as ArrayRef,
                ),
            ])
            .unwrap();
            let users = RecordBatch::try_from_iter([
                ("user_id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
                ("age", Arc::new(Int64Array::from(vec![20])) as ArrayRef),
            ])
            .unwrap();
            let mut times = Times::for_frames(Reader::new(2024));
            times.frames = Some(frames::FrameGraph::for_test(
                &graph,
                BTreeMap::from([("users".into(), users), ("orders".into(), orders)]),
            )?);
            let fetch = Fetch {
                table: graph.table("orders").unwrap(),
                path: orders_to_users(),
                tables: vec![
                    graph.table("orders").unwrap(),
                    graph.table("users").unwrap(),
                ],
                start: None,
                end: Offset::of(0, TimeUnit::Days),
                columns: BTreeSet::from(["ordered_at".into(), "amount".into()]),
                references: vec![],
            };
            let examples = 1000;
            let keys: ArrayRef = Arc::new(Int64Array::from(vec![1; examples]));
            let ends = vec![2; examples];
            let shared = seeded(&asker, &times, &fetch, &keys, &ends).await?;
            // An undated route walks one identity, however many anchors
            // reuse it, then maps that identity's group to every example.
            assert_eq!(shared.walked.group_of, [Some(0)]);
            assert_eq!(shared.group_of_example, vec![Some(0); examples]);
            // Dated routes can keep separate groups which all reach one
            // target key. Recreate that reached set at the chunk boundary.
            let separate = Seeded {
                walked: Walked {
                    keys: shared.walked.keys,
                    group_of: (0..examples).map(Some).collect(),
                    groups: examples,
                    pairs: (0..examples).map(|group| (group, 0)).collect(),
                    unreached: vec![false; examples],
                },
                examples_of_group: (0..examples).map(|example| vec![example]).collect(),
                group_of_example: (0..examples).map(Some).collect(),
                unreached: vec![],
            };
            let all: Vec<_> = (0..examples).collect();
            assert!(
                chunk_rows(&asker, &times, &fetch, &separate, &all, None, &ends)
                    .await?
                    .is_none()
            );
            let smaller = chunk_rows(&asker, &times, &fetch, &separate, &all[..100], None, &ends)
                .await?
                .expect("a smaller group read fits the memory allowance");
            let mut held = Vec::new();
            smaller.groups.rows_of(
                0,
                labels::Bounds {
                    starts: None,
                    ends: &ends,
                },
                &mut held,
            );
            assert_eq!(held.len(), rows);
            smaller.groups.rows_of(
                100,
                labels::Bounds {
                    starts: None,
                    ends: &ends,
                },
                &mut held,
            );
            assert!(held.is_empty());
            Ok(sdm_contract::ops::OperationResult::ValidateQuery(
                sdm_contract::ops::QueryValidation {
                    accepted: true,
                    diagnostics: vec![],
                    query: None,
                },
            ))
        })
        .held_to(Some(MemoryFact {
            available: 16 * 1024 * 1024,
            read_from: MemoryReading::Cgroup,
        }));
        assert!(matches!(
            run.next().unwrap(),
            sdm_contract::Step::Done { .. }
        ));
    }

    #[test]
    fn shared_target_rows_fit_only_when_group_memberships_are_chunked() {
        let rows = RecordBatch::try_from_iter([(
            "value",
            Arc::new(arrow_array::Int64Array::from(vec![1; 100_000])) as ArrayRef,
        )])
        .unwrap();
        let seed_of = vec![0; rows.num_rows()];
        let available = 256 * 1024 * 1024;
        // One thousand examples reach the same target key through a dated
        // bridge. Arrow rows fit, but their sorted group indexes do not.
        assert!(
            label_read_bytes(&rows, &seed_of, &[(0..1000).collect()], 1000, 1000).unwrap()
                > available
        );
        // The existing group chunking can label them in smaller reads.
        assert!(
            label_read_bytes(&rows, &seed_of, &[(0..100).collect()], 1000, 1000).unwrap()
                < available
        );
    }

    #[test]
    fn route_expansion_is_refused_at_the_configured_key_budget() {
        let found: ArrayRef = Arc::new(arrow_array::Int64Array::from(vec![10, 11, 12]));
        let pairs = [(0, 0), (1, 0)];
        let of = [Some(0); 3];
        let error =
            paired_with_limit(&pairs, &found, &of, None, Some(("bridge", "next", 5))).unwrap_err();
        assert_eq!(error.sentence, Sentence::RouteKeyLimit);
        assert_eq!(error.fields["table"], Detail::text("bridge"));
        assert_eq!(error.fields["column"], Detail::text("next"));
        assert_eq!(error.fields["keys"], count(6));
        assert_eq!(error.fields["limit"], count(5));
        let (_, within) =
            paired_with_limit(&pairs, &found, &of, None, Some(("bridge", "next", 6))).unwrap();
        assert_eq!(within, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]);
    }

    #[test]
    fn repeated_entity_examples_use_separate_inclusive_bridge_cutoffs() {
        let found: ArrayRef = Arc::new(arrow_array::Int64Array::from(vec![10, 20, 30]));
        let (_, pairs) = paired_with_limit(
            &[(0, 0), (1, 0)],
            &found,
            &[Some(0); 3],
            Some((&[Some(1), Some(2), None], &[1, 2])),
            Some(("bridge", "next", 10)),
        )
        .unwrap();
        assert_eq!(pairs, [(0, 0), (1, 0), (1, 1)]);
    }

    #[test]
    fn distinct_float_counts_merge_signed_zero_skip_nan_and_preserve_precision() {
        let values: Vec<ArrayRef> = vec![
            Arc::new(arrow_array::Float64Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(f64::NAN),
                None,
                Some(1.0),
                Some(1.0 + f64::EPSILON),
                Some(f64::INFINITY),
            ])),
            Arc::new(arrow_array::Float32Array::from(vec![
                Some(-0.0),
                Some(0.0),
                Some(f32::NAN),
                None,
                Some(1.0),
                Some(1.0 + f32::EPSILON),
                Some(f32::INFINITY),
            ])),
        ];
        for values in values {
            let rows = RecordBatch::try_from_iter([("value", values)]).unwrap();
            let fetched = Fetched {
                rows,
                groups: labels::Groups::new(&[1; 7], &[0; 7], &[vec![0]], &[Some(0)], 1).unwrap(),
                unreached: vec![],
            };
            let window = Windowed {
                aggregation: Some(labels::Aggregation::CountDistinct),
                pick: None,
                table: "orders".into(),
                path: orders_to_users(),
                column: Some("value".into()),
                filter: None,
                start: None,
                end: Offset::of(0, TimeUnit::Days),
                exists: vec![],
            };
            let answer = aggregate(&window, &fetched, &[2], 1, "anchor_time").unwrap();
            assert_eq!(answer.values, vec![4.0]);
            assert_eq!(answer.present, vec![true]);
        }
    }

    /// A row position past what 32 bits hold is taken by a 64-bit index,
    /// never wrapped to a row near the start.
    #[test]
    fn a_position_past_32_bits_is_never_wrapped() {
        use arrow_array::Array;
        let small = super::take_indices(&[0, 7, u32::MAX as usize]);
        assert_eq!(small.data_type(), &DataType::UInt32);
        let past = u32::MAX as usize + 2;
        let large = super::take_indices(&[3, past]);
        let large = large
            .as_any()
            .downcast_ref::<arrow_array::UInt64Array>()
            .expect("a 64-bit index");
        assert_eq!(large.values().to_vec(), vec![3, past as u64]);
    }

    /// An aggregate count is one row of one integer: a second row is the
    /// provider's answer not reading, never its first row taken (
    /// round 1; a catalog listing's first row is its dialect's to read).
    #[test]
    fn a_short_draw_is_drawn_again_sized_by_its_share_that_passed() {
        // 100 of 10,000 passed: 1,000 wanted at that share, a fifth over.
        assert_eq!(next_draw(10_000, 10_000, 100, 1_000, 10_000), Ok(120_000));
        // None passed: twice the last.
        assert_eq!(next_draw(10_000, 10_000, 0, 1_000, 10_000), Ok(20_000));
        // Always larger than the last, even where the share says less.
        assert_eq!(next_draw(10_000, 10_000, 999, 1_000, 10_000), Ok(12_013));
    }

    #[test]
    fn drawing_stops_full_exhausted_or_at_the_budget() {
        assert_eq!(
            next_draw(10_000, 10_000, 1_000, 1_000, 10_000),
            Err(ContextStop::Full)
        );
        assert_eq!(
            next_draw(10_000, 9_999, 10, 1_000, 9_999),
            Err(ContextStop::SourceExhausted)
        );
        // The next draw is cut to what the budget leaves, and none once it
        // leaves no more than the last.
        assert_eq!(
            next_draw(10_000, 10_000, 1, 1_000, MOST_DRAWN - 50_000),
            Ok(50_000)
        );
        assert_eq!(
            next_draw(10_000, 10_000, 1, 1_000, MOST_DRAWN - 5_000),
            Err(ContextStop::RowBudget)
        );
    }

    #[test]
    fn an_aggregate_count_is_exactly_one_row() {
        use arrow_array::Int64Array;
        let data = |values: Vec<i64>| {
            let schema =
                std::sync::Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                    "rows",
                    DataType::Int64,
                    false,
                )]));
            let batch = RecordBatch::try_new(
                std::sync::Arc::clone(&schema),
                vec![std::sync::Arc::new(Int64Array::from(values))],
            )
            .unwrap();
            ArrowData::new(schema, vec![batch])
        };
        assert_eq!(super::row_count(&data(vec![8])).unwrap(), 8);
        for answer in [data(vec![8, 9]), data(vec![])] {
            assert_eq!(
                super::row_count(&answer).unwrap_err().sentence,
                Sentence::ProviderSchemaMismatch
            );
        }
    }
    use super::*;

    #[test]
    fn frame_link_labels_preserve_list_groups_when_filtered_and_narrowed() {
        use sdm_engine::frame_labels::LinkValue::Int;
        let labels = PreparedLabels::Links(vec![vec![Int(1), Int(2)], vec![Int(3)], vec![Int(4)]]);
        let PreparedLabels::Links(groups) = labels.kept(&[true, false, true]).truncated(1) else {
            panic!("lost list labels")
        };
        assert_eq!(groups, vec![vec![Int(1), Int(2)]]);
    }

    use sdm_contract::ErrorCode;
    use sdm_contract::pql::TimeUnit;

    /// A filter over an unsigned 64-bit key whose values pass int64
    /// (`9223372036854775808::UBIGINT + order_id`): `order_id > 0` and
    /// `order_id != NULL` keep every row with a value, as the reference's
    /// executor and the filter before keep them, never refused as a
    /// target's type ( fix 2, round 2's finding).
    #[test]
    fn a_filter_tests_an_unsigned_key_past_int64() {
        let past = 1_u64 << 63;
        let keys: ArrayRef = Arc::new(arrow_array::UInt64Array::from(vec![
            Some(past),
            None,
            Some(u64::MAX),
            Some(5),
        ]));
        let rows = RecordBatch::try_from_iter([("order_id", keys)]).unwrap();
        let filter = |op, constant| Shape::Condition {
            target: Box::new(Shape::Column("order_id".to_owned())),
            test: Test::Compare(op, constant),
        };
        let kept = |shape: &Shape| {
            labels::truth(&row_condition(shape, &rows).unwrap())
                .unwrap()
                .values
        };
        let compared = filter(labels::RelOp::Gt, Some(labels::Constant::Int(0)));
        assert_eq!(kept(&compared), [true, false, true, true]);
        let past_int64 = filter(
            labels::RelOp::Ge,
            Some(labels::Constant::Int(i128::from(past))),
        );
        assert_eq!(kept(&past_int64), [true, false, true, false]);
        let present = filter(labels::RelOp::Ne, None);
        assert_eq!(kept(&present), [true, false, true, true]);
        let float = filter(labels::RelOp::Lt, Some(labels::Constant::Float(1e19)));
        assert_eq!(kept(&float), [true, false, false, true]);
        let member = Shape::Condition {
            target: Box::new(Shape::Column("order_id".to_owned())),
            test: Test::In(vec![
                labels::Constant::Int(i128::from(u64::MAX)),
                labels::Constant::Int(5),
            ]),
        };
        assert_eq!(kept(&member), [false, false, true, true]);
    }

    /// The path of `orders` up its link to `users`.
    fn orders_to_users() -> JoinPath {
        JoinPath::new(
            "orders",
            "users",
            vec![GraphLink::one("orders", "user_id", "users", "user_id")],
            vec![true],
            &|_| false,
        )
    }

    /// A plan holding [`orders_to_users`] alone.
    fn orders_plan() -> Plan {
        Plan {
            paths: vec![orders_to_users()],
            tables: vec![],
            link_warnings: vec![],
            choices: vec![],
            references: vec![],
            clocks: vec![],
        }
    }

    /// A count over the last 30 days, compared as `op 0`.
    fn counted(op: labels::RelOp) -> Shape {
        Shape::Condition {
            target: Box::new(Shape::Aggregated(Windowed {
                aggregation: Some(labels::Aggregation::Count),
                pick: None,
                table: "orders".to_owned(),
                path: orders_to_users(),
                column: None,
                filter: None,
                start: Some(Offset::of(0, TimeUnit::Days)),
                end: Offset::of(30, TimeUnit::Days),
                exists: Vec::new(),
            })),
            test: Test::Compare(op, Some(labels::Constant::Int(0))),
        }
    }

    /// The lags of `NOT (COUNT(...) > 0)` are those of `COUNT(...) > 0`, as
    /// the reference's `to_autoregressive_query` drops the whole target's
    /// `NOT` (measured against the reference: the lagged columns of
    /// the two queries are the same); a `NOT` inside the target stays.
    #[test]
    fn the_lags_of_a_negated_target_are_its_condition_s() {
        let negated = Shape::Not(Box::new(counted(labels::RelOp::Gt)));
        assert!(matches!(
            autoregressive(&negated),
            Shape::Condition {
                test: Test::Compare(labels::RelOp::Gt, _),
                ..
            }
        ));
        let inside = Shape::Both {
            op: labels::BoolOp::And,
            left: Box::new(negated),
            right: Box::new(counted(labels::RelOp::Ge)),
        };
        match autoregressive(&inside) {
            Shape::Both { left, .. } => assert!(matches!(*left, Shape::Not(_))),
            other => panic!("not kept whole: {other:?}"),
        }
        assert!(matches!(
            autoregressive(&counted(labels::RelOp::Gt)),
            Shape::Condition { .. }
        ));
    }

    /// The pools the reference's `min_date_offset` and `max_date_offset`
    /// give, read from it at 6298913c: one offset where it bounds the other
    /// at every anchor, the first of two that bound each other; a rigid
    /// span of seconds where neither does.
    #[test]
    fn a_table_s_windows_pool_as_the_reference_pools_them() {
        let of = Offset::of;
        assert_eq!(
            pooled(of(30, TimeUnit::Days), of(1, TimeUnit::Months), false),
            Offset {
                count: 2_678_400,
                unit: TimeUnit::Seconds
            }
        );
        assert_eq!(
            pooled(of(0, TimeUnit::Days), of(0, TimeUnit::Months), true),
            of(0, TimeUnit::Days)
        );
        assert_eq!(
            pooled(of(7, TimeUnit::Days), of(1, TimeUnit::Weeks), false),
            of(7, TimeUnit::Days)
        );
        assert_eq!(
            pooled(of(35, TimeUnit::Days), of(1, TimeUnit::Months), false),
            of(35, TimeUnit::Days)
        );
        assert_eq!(
            pooled(of(5, TimeUnit::Days), of(1, TimeUnit::Days), true),
            of(1, TimeUnit::Days)
        );
        assert_eq!(
            pooled(of(48, TimeUnit::Hours), of(1, TimeUnit::Days), false),
            of(48, TimeUnit::Hours)
        );
    }

    #[test]
    fn a_date_literal_reads_as_its_wall_clock_in_nanoseconds() {
        assert_eq!(
            time_constant("2024-01-04T06:00:00", None).unwrap(),
            1_704_348_000_000_000_000
        );
        assert_eq!(
            time_constant("2024-01-04T06:00:00", Some(3_600))
                .unwrap_err()
                .code,
            ErrorCode::InvalidRequest
        );
        // Past what a timestamp of nanoseconds holds: the caller's error.
        assert_eq!(
            time_constant("2263-01-01T00:00:00", None).unwrap_err().code,
            ErrorCode::InvalidRequest
        );
    }

    /// A node of `kind`, with nothing validation infers.
    fn node(kind: NodeKind) -> PqlNode {
        PqlNode {
            dtype: None,
            stype: None,
            range: None,
            span: None,
            kind,
        }
    }

    /// `COUNT(orders.*, start, 0, days)` of `users`' orders.
    fn count_of_orders(start: Option<i32>) -> PqlNode {
        let column = |table: &str, column: &str| sdm_contract::ops::ColumnRef {
            table: table.to_owned(),
            column: column.to_owned(),
        };
        node(NodeKind::Aggregation {
            aggregation: Aggregation::Count,
            target: Box::new(node(NodeKind::Column {
                column: column("orders", "*"),
            })),
            window: Some(sdm_contract::pql::Window {
                start,
                end: 0,
                unit: TimeUnit::Days,
            }),
            time_column: Some(column("orders", "ts")),
        })
    }

    /// An entity filter's window open to the past (`-INF`) shapes as a
    /// window with no start, never refused as one validation lets through.
    #[test]
    fn a_window_open_to_the_past_shapes_with_no_start() {
        let Shape::Aggregated(open) =
            shape(&count_of_orders(None), "users", &orders_plan()).unwrap()
        else {
            panic!("not an aggregation")
        };
        assert_eq!(open.start, None);
        assert_eq!(open.end, Offset::of(0, TimeUnit::Days));
        let Shape::Aggregated(bounded) =
            shape(&count_of_orders(Some(-30)), "users", &orders_plan()).unwrap()
        else {
            panic!("not an aggregation")
        };
        assert_eq!(bounded.start, Some(Offset::of(-30, TimeUnit::Days)));
    }

    /// A table's pooled start is none, the earliest of all, where any of
    /// its windows has none; two starts pool as [`pooled`] pools them.
    #[test]
    fn a_window_with_no_start_pools_as_the_earliest() {
        let of = Offset::of;
        assert_eq!(earliest(None, Some(of(-30, TimeUnit::Days))), None);
        assert_eq!(earliest(Some(of(-30, TimeUnit::Days)), None), None);
        assert_eq!(earliest(None, None), None);
        assert_eq!(
            earliest(Some(of(-30, TimeUnit::Days)), Some(of(-7, TimeUnit::Days))),
            Some(of(-30, TimeUnit::Days))
        );
    }
}

#[cfg(test)]
mod lifted {
    //! Each rule of the unsupported list a gathered query assumes: refused
    //! by every named profile before gathering, and, lifted, refused by
    //! gathering by that rule's name, never as a fault of this build.

    use std::collections::BTreeMap;

    use sdm_contract::facts::PlatformFacts;
    use sdm_contract::ops::{HeldSchema, ProfileName, ProfileSpec};
    use sdm_contract::pql::{TimeUnit, Window};
    use sdm_contract::{Detail, HostFacts, Scalar, Sentence, Unit};

    use super::{CoreError, Rule, Shape, asked, target_shape, target_span, temporal_target};
    use crate::profiles::{Capabilities, Code, Profile};

    struct NoZones;
    impl sdm_engine::time::Zones for NoZones {
        fn zone(&self, _: &str) -> Result<jiff::tz::TimeZone, sdm_engine::time::UnknownZone> {
            Err(sdm_engine::time::UnknownZone)
        }
    }

    /// Users who order, with a time, and like items, with none; or, with no
    /// times at all, only the likes.
    fn schema(timed: bool) -> sdm_contract::graph::SchemaGraph {
        sdm_schema::graph::from_held(&held_schema(timed)).unwrap()
    }

    pub(super) fn held_schema(timed: bool) -> HeldSchema {
        let id = |name: &str| serde_json::json!({"name": name, "dtype": "int", "stype": "ID"});
        let table = |name: &str, key: &str, time: Option<&str>, columns: Vec<serde_json::Value>| {
            serde_json::json!({"name": name, "source": {"source": [name]}, "primary_key": [key],
                "time_column": time, "end_time_column": null, "columns": columns})
        };
        let link = |child: &str, column: &str, parent: &str| serde_json::json!([{"table": child, "column": column}, {"table": parent, "column": column}]);
        let mut tables = vec![
            table(
                "users",
                "user_id",
                None,
                vec![
                    id("user_id"),
                    serde_json::json!({"name": "age", "dtype": "int", "stype": "numerical"}),
                ],
            ),
            table("items", "item", None, vec![id("item")]),
            table(
                "likes",
                "like_id",
                None,
                vec![id("like_id"), id("user_id"), id("item")],
            ),
        ];
        let mut links = vec![
            link("likes", "user_id", "users"),
            link("likes", "item", "items"),
        ];
        if timed {
            tables.push(table("orders", "order_id", Some("ordered_at"), vec![
                id("order_id"),
                id("user_id"),
                serde_json::json!({"name": "amount", "dtype": "float", "stype": "numerical"}),
                serde_json::json!({"name": "status", "dtype": "string", "stype": "categorical"}),
                serde_json::json!({"name": "ordered_at", "dtype": "time", "stype": "timestamp"}),
            ]));
            links.push(link("orders", "user_id", "users"));
        }
        serde_json::from_value(serde_json::json!({"tables": tables, "links": links})).unwrap()
    }

    fn facts() -> HostFacts {
        HostFacts {
            now: Scalar::Timestamp {
                unit: Unit::Us,
                zone: Some("UTC".into()),
                value: 0,
            },
            local_zone: None,
            zone_roots: vec![],
            platform: PlatformFacts {
                os: "linux".into(),
                strftime_pads_year: false,
            },
            date_literal_range: None,
            memory: None,
        }
    }

    /// `query` validated for the relational model, its capabilities with
    /// `lift` applied: the validated query, or the codes it is refused by.
    fn validated(
        query: &str,
        timed: bool,
        lift: fn(&mut Capabilities),
    ) -> Result<(sdm_contract::pql::CheckedQuery, sdm_contract::plan::Plan), Vec<String>> {
        let mut profile = Profile::resolve(&ProfileSpec {
            name: ProfileName::Relational,
            model: None,
            capabilities: Default::default(),
        });
        lift(&mut profile.capabilities);
        let validation =
            crate::pql::resolve(query, &schema(timed), &profile, &facts(), &NoZones).unwrap();
        match (validation.query, validation.plan) {
            (Some(query), Some(plan)) => Ok((query, plan)),
            _ => Err(validation.diagnostics.into_iter().map(|d| d.code).collect()),
        }
    }

    /// `query` is refused by `rule`'s code for the relational model, and
    /// validated with `lift`.
    fn lifted(
        query: &str,
        timed: bool,
        rule: Rule,
        lift: fn(&mut Capabilities),
    ) -> (sdm_contract::pql::CheckedQuery, sdm_contract::plan::Plan) {
        let Code::Pql(code) = rule.entry().code else {
            panic!("{rule:?} is no query diagnostic");
        };
        let refused = validated(query, timed, |_| ()).unwrap_err();
        assert!(refused.iter().any(|c| c == code), "{query}: {refused:?}");
        validated(query, timed, lift).unwrap_or_else(|codes| panic!("{query}: {codes:?}"))
    }

    fn refused_by(result: Result<impl Sized, CoreError>, rule: Rule) {
        let Err(error) = result else {
            panic!("{rule:?} was answered");
        };
        assert_eq!(error.sentence, Sentence::NotYetMaterialize, "{error:?}");
        assert_eq!(error.fields["rule"], Detail::text(rule.name()));
    }

    #[test]
    fn text_filters_are_evaluated_by_the_client() {
        let query = validated(
            "PREDICT COUNT(orders.* WHERE orders.status STARTS WITH 'a', 0, 30, days) \
             FOR EACH users.user_id",
            true,
            |_| (),
        )
        .unwrap();
        assert!(asked(&query.0, &query.1).is_ok());
    }

    #[test]
    fn a_list_with_no_window_is_refused_by_its_rule() {
        let query = lifted(
            "PREDICT LIST_DISTINCT(likes.item) RANK TOP 5 FOR EACH users.user_id",
            false,
            Rule::StaticLinkPrediction,
            |c| c.static_link_prediction = true,
        );
        refused_by(
            target_shape(&query.0.target, "users", &query.1),
            Rule::StaticLinkPrediction,
        );
    }

    // No profile lifts the time rules: their sites are read directly.

    #[test]
    fn a_window_with_no_start_is_refused_by_its_rule() {
        let window = Window {
            start: None,
            end: 30,
            unit: TimeUnit::Days,
        };
        refused_by(target_span(Some(&window)), Rule::PastWindow);
    }

    #[test]
    fn a_static_column_in_a_temporal_target_is_read_as_it_is_now() {
        let column = Shape::Column("age".into());
        let ages: arrow_array::ArrayRef =
            std::sync::Arc::new(arrow_array::Int64Array::from(vec![Some(30), None]));
        let statics = BTreeMap::from([("age".to_owned(), ages)]);
        let read = temporal_target(
            &column,
            &BTreeMap::new(),
            &statics,
            &[0, 0],
            2,
            "lag_timesteps",
        )
        .unwrap();
        assert_eq!(
            read,
            sdm_engine::labels::Target::Column(sdm_engine::labels::Column::Int(vec![
                Some(30),
                None
            ]))
        );
    }

    #[test]
    fn categorical_float64_keeps_identity_while_regression_keeps_its_width() {
        use super::{class_column, static_column};
        use arrow_array::ArrayRef;
        use sdm_engine::labels;
        use std::sync::Arc;

        let values: ArrayRef = Arc::new(arrow_array::Float64Array::from(vec![
            Some(16777217.0),
            Some(16777219.0),
            Some(16777221.0),
            Some(f64::NAN),
            None,
        ]));
        let rows = [0, 1, 2, 3, 4];
        let classes = class_column(&values, &rows).unwrap();
        assert_eq!(classes.mask, vec![true, true, true, false, false]);
        assert_eq!(
            classes.labels,
            labels::Labels::Float64(vec![16777217.0, 16777219.0, 16777221.0])
        );
        let regression = labels::label(&labels::Target::Column(
            static_column(&values, &rows).unwrap(),
        ))
        .unwrap();
        assert_eq!(
            regression.labels,
            labels::Labels::Float(vec![16777216.0, 16777220.0, 16777220.0])
        );
        let singles: ArrayRef = Arc::new(arrow_array::Float32Array::from(vec![1.25_f32, 2.5]));
        assert_eq!(
            class_column(&singles, &[0, 1]).unwrap().labels,
            labels::Labels::Float(vec![1.25, 2.5])
        );
    }
}
