// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The PQL adapter: the one module that names the PQL parser.
//!
//! Behind it is `sdm-pql`, this client's own parser. It
//! answers in the validated-query format ([`sdm_contract::pql`]), and the
//! model capability checks ([`crate::profiles`]) read that format, so
//! nothing past this module depends on the parser's own types.
//!
//! Date literals are read by the host's facts: two-digit years around the
//! current year in the host's local zone, and D4's day-first warning by the
//! platform's year padding (`date-rules.md`, "The PQL literal rules"). A
//! day-first literal whose format can be named gives a
//! [`DATE_LITERAL_DAY_FIRST`] warning, which a `validate_query` run gives on
//! its warnings channel, once per such literal.
//!
//! A query is validated as the reference's `predictive_query.validate`
//! validates it: parsed; refused if the model cannot answer a target with a
//! time range, which no schema changes; resolved against the schema, with the
//! two filter capabilities resolution consults; and refused for each
//! capability the resolved query needs and the model lacks.

mod preview;

use std::collections::BTreeSet;

use sdm_contract::facts::LocalZone;
use sdm_contract::graph::{GraphLink, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{
    ColumnRef, Dtype, PqlDiagnostic, QueryColumns, QueryFacts, QueryValidation, ResultQuery,
    ResultWindow, Severity, Span, Stype,
};
use sdm_contract::plan::{GroupPlan, JoinPath, Plan, Reference};
use sdm_contract::pql::{
    Aggregation, CheckedQuery, ConditionOp, Dated, EntityClause, HopKey, JoinHop, LogicalOp,
    NodeKind, NodeType, PqlLiteral, PqlNode, ProblemType, QueryMode, TimeUnit, ValueEntity, Window,
};
use sdm_contract::question::Question;
use sdm_contract::{
    CoreError, CoreWarning, Detail, HostFacts, RefusalReason, Scalar, Sentence, Unit, WarningCode,
};
use sdm_engine::time::offset::Offset;
use sdm_engine::time::{Instant, Zones};
use sdm_pql as parser;
use sdm_pql::ast::{self, ConstValue, Kind, NodeRef};
use sdm_pql::literal::Literal;
use sdm_pql::types as t;
pub(crate) use sdm_pql::validator::problem_type::MAX_TIMEFRAMES;

use crate::profiles::{
    Mode, Profile, QueryFeatures, check_capabilities, check_parsed_capabilities,
};

/// D4's warning's code: a date literal read day first.
pub const DATE_LITERAL_DAY_FIRST: &str = WarningCode::DateLiteralDayFirst.as_str();

/// A query's validation, with the validated query when it was accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Validation {
    /// Errors first, then warnings, each in the order PQL gave them.
    pub diagnostics: Vec<PqlDiagnostic>,
    /// The query, when it has no errors.
    pub query: Option<CheckedQuery>,
    /// The query, when it has no errors, written back as the reference's
    /// `ValidatedPredictiveQuery.to_string` writes it.
    pub text: Option<String>,
    /// The warnings of the literals read, in order, accepted or not.
    pub warnings: Vec<CoreWarning>,
    /// A forecast's plan, when it has no errors: how many steps it asks,
    /// and what each step's regression is written from ([`per_step`]),
    /// never the steps themselves, which a caller writes within its own
    /// bound ([`ForecastPlan::step`], fix 23).
    pub steps: Option<ForecastPlan>,
    /// A ranking's plan, when it has no errors: what each candidate's
    /// question is written from ([`per_candidate`]).
    pub ranking: Option<RankingPlan>,
    /// The entity filter's condition, when the query has no errors and
    /// filters its entity, written as the reference writes it
    /// (`str(query.entity_ast.condition)`), which its notices and its
    /// refusal of a sample left empty quote.
    pub entity_filter: Option<String>,
    /// The query's plan, when it has no errors: the path each aggregation
    /// follows and the tables of values it is answered with.
    pub plan: Option<Plan>,
    /// What a result says of the query, when it has no errors; its anchor
    /// is `materialize`'s to give.
    pub result_query: Option<ResultQuery>,
}

impl Validation {
    fn refused(diagnostics: Vec<PqlDiagnostic>, warnings: Vec<CoreWarning>) -> Self {
        Validation {
            diagnostics: diagnostics.into_iter().map(with_instead).collect(),
            query: None,
            text: None,
            warnings,
            steps: None,
            ranking: None,
            entity_filter: None,
            plan: None,
            result_query: None,
        }
    }

    /// The answer `validate_query` gives over `schema`: an accepted
    /// query's facts and its text as written back with it.
    pub fn to_result(&self, schema: &SchemaGraph) -> QueryValidation {
        QueryValidation {
            accepted: self.query.is_some(),
            diagnostics: self.diagnostics.clone(),
            query: self.facts(schema).map(|facts| QueryFacts {
                text: self.text.clone(),
                ..facts
            }),
        }
    }

    /// The facts of the accepted query a host reads ([`QueryFacts`],
    /// ); `None` when the query was refused.
    pub fn facts(&self, schema: &SchemaGraph) -> Option<QueryFacts> {
        let query = self.query.as_ref()?;
        let result_query = Box::new(self.result_query.clone()?);
        let features = features(query, self.plan.as_ref(), schema);
        Some(QueryFacts {
            preview: None,
            composite_entity: self.entity_parts().len() > 1,
            columns: match (&query.entity.kind, &through_join(&query.target).kind) {
                // Given for an entity of one column.
                (NodeKind::Key { key }, NodeKind::Column { column: target }) => {
                    match key.columns.as_slice() {
                        [entity] => schema
                            .table(&target.table)
                            .and_then(|table| table.column(&target.column))
                            .map(|column| {
                                Box::new(QueryColumns {
                                    entity: ColumnRef {
                                        table: key.table.clone(),
                                        column: entity.clone(),
                                    },
                                    target: target.clone(),
                                    target_stype: column.stype,
                                })
                            }),
                        _ => None,
                    }
                }
                _ => None,
            },
            entity_table: features.entity_table,
            problem_type: query.problem_type,
            windowed: features.temporal_target,
            num_forecasts: query.num_forecasts,
            text: None,
            result_query,
        })
    }

    /// The entity's key columns, in declared order, where the query
    /// predicts for a key of several columns; none otherwise.
    pub fn entity_parts(&self) -> Vec<String> {
        let Some(query) = &self.query else {
            return Vec::new();
        };
        let key = match &query.entity.kind {
            NodeKind::Filter { target, .. } => &target.kind,
            kind => kind,
        };
        match key {
            NodeKind::Key { key } if key.columns.len() > 1 => key.columns.clone(),
            _ => Vec::new(),
        }
    }

    /// The validation as the engine reads it: each key or link side
    /// `schema` folds as the hidden column a run folds it into
    /// ([`HiddenKeys`]), the entity's key as its column.
    pub fn for_engine(mut self, schema: &SchemaGraph) -> Validation {
        let hidden = HiddenKeys(&schema.folds);
        if let Some(query) = &mut self.query {
            hidden.query(query);
        }
        if let Some(plan) = &mut self.plan {
            hidden.plan(plan);
        }
        self
    }
}

/// Validates `query` against `schema` for `profile`.
///
/// Everything runs on the adapter's stack ([`on_adapter_stack`]): parsing,
/// resolving, building the answer and dropping the trees, so a query as
/// deep as the parser takes is answered and freed on a caller's thread of
/// any size.
pub fn validate(
    query: impl Into<Question>,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<(QueryValidation, Vec<CoreWarning>), CoreError> {
    let (validation, warnings) =
        validate_warned(query.into(), schema, profile, facts, zones, false);
    validation.map(|validation| (validation, warnings))
}

/// [`validate`], with D4's warnings for the day-first literals read beside
/// the outcome, whether the query was answered or the run ends with an
/// error (a packed literal, a two-digit year the run's zone cannot place):
/// the literals read before the error keep their warnings, as the
/// reference's reader gives each as it reads it (carried row U1).
pub fn validate_warned(
    query: impl Into<Question>,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
    preview: bool,
) -> (Result<QueryValidation, CoreError>, Vec<CoreWarning>) {
    let hidden = HiddenKeys(&schema.folds);
    let schema = &validated_graph(schema);
    on_adapter_stack(|| {
        let query = query.into();
        let resolved = resolve_here(&query, schema, &hidden, profile, facts, zones);
        match resolved {
            Ok(validation) => {
                let mut result = validation.to_result(schema);
                if preview
                    && let (Some(query), Some(facts)) = (&validation.query, &mut result.query)
                {
                    match preview::describe(query, &WrittenDates(schema)) {
                        Ok(description) => facts.preview = Some(Box::new(description)),
                        Err(error) => return (Err(error), validation.warnings),
                    }
                }
                (Ok(result), validation.warnings)
            }
            Err(Halted { error, warnings }) => (Err(*error), warnings),
        }
    })
}

/// A validation that ended with an error, and D4's warnings for the
/// day-first literals read before it.
struct Halted {
    error: Box<CoreError>,
    warnings: Vec<CoreWarning>,
}

impl From<CoreError> for Halted {
    fn from(error: CoreError) -> Self {
        Halted {
            error: Box::new(error),
            warnings: vec![],
        }
    }
}

/// `query` as the PQL library writes it back (its `to_string`, the text a
/// host sends materialize after validating, redundant parentheses dropped),
/// or `None` when it does not parse. Read for training with no current year,
/// on the adapter's stack ([`on_adapter_stack`]).
pub fn normalized(query: &str) -> Option<String> {
    on_adapter_stack(|| {
        let reader = parser::dates::Reader {
            year: None,
            pads_year: true,
        };
        let parse = parser::parse(query, parser::Mode::Training, reader);
        parse
            .outcome
            .ok()
            .map(|parsed| parsed.query.to_string_with(false, false))
    })
}

/// Mark refusals at the point where we know the query is at fault.
fn unsupported_query(rule: &'static str) -> CoreError {
    sdm_engine::not_yet(rule).with_field("field", Detail::text("query"))
}

/// The refusal of `FORECAST n TIMEFRAMES` asked with `ASSUMING`: each step
/// is a query of one window, written without the assumption, so the
/// clause would be dropped.
fn forecast_assuming() -> CoreError {
    CoreError::new(
        Sentence::ForecastAssuming,
        "a forecast's steps would be asked without its assumption",
    )
    .with_field("field", Detail::text("query"))
}

/// Refuses `text` where it asks a forecast with an assumption, before
/// anything is read. A query that does not parse is left to be refused
/// as itself.
pub(crate) fn refuse_forecast_assuming(
    text: &str,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<(), CoreError> {
    on_adapter_stack(|| {
        let reader = parser::dates::Reader {
            year: local_year(facts, zones).ok(),
            pads_year: facts.platform.strftime_pads_year,
        };
        let Ok(parsed) = parser::parse(text, parser::Mode::Inference, reader).outcome else {
            return Ok(());
        };
        let query = &parsed.query;
        match query.problem_type == Some(t::ProblemType::Forecast) && query.whatif_ast.is_some() {
            true => Err(forecast_assuming()),
            false => Ok(()),
        }
    })
}

pub(crate) fn candidate_query(
    text: &str,
    threshold: bool,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<String, CoreError> {
    on_adapter_stack(|| {
        let parsed = parser::parse(
            text,
            parser::Mode::Inference,
            parser::dates::Reader {
                year: local_year(facts, zones).ok(),
                pads_year: facts.platform.strftime_pads_year,
            },
        );
        let query = parsed
            .outcome
            .map_err(|_| {
                crate::ranking::invalid_prediction(
                    "Candidate prediction requires a valid temporal LIST_DISTINCT query.",
                )
            })?
            .query;
        if query.explain
            || query.evaluate
            || query.whatif_ast.is_some()
            || ast::aggr(&query.target_ast) != Some(t::AggregationType::ListDistinct)
        {
            return Err(crate::ranking::invalid_prediction(
                "Candidate prediction requires temporal LIST_DISTINCT without EXPLAIN, EVALUATE or ASSUMING.",
            ));
        }
        if query.problem_type == Some(t::ProblemType::Rank) {
            if threshold {
                return Err(crate::ranking::invalid_prediction(
                    "Use RANK TOP k without threshold, or unranked LIST_DISTINCT with threshold.",
                ));
            }
            return Ok(text.to_owned());
        }
        if !threshold || query.problem_type.is_some() || query.top_k.is_some() {
            return Err(crate::ranking::invalid_prediction(
                "Unranked LIST_DISTINCT requires an explicit threshold between 0 and 1.",
            ));
        }
        Ok(query.as_ranking(5000))
    })
}

/// The stack a validation runs on, as deep as the deepest query the parser
/// takes needs in a debug build; reserved, not committed, so only what a
/// query touches is used.
const STACK_BYTES: usize = 256 << 20;

/// Runs `f` on the stack the adapter validates on: grown once per adapter
/// call, here and nowhere else (the parser grows none of its own),
/// so parsing, resolving, reading the tree and dropping it all fit in it.
pub fn on_adapter_stack<R>(f: impl FnOnce() -> R) -> R {
    stacker::grow(STACK_BYTES, f)
}

/// Validates `query` against `schema` for `profile`, and gives the
/// validated query when it is accepted.
///
/// Parsing and resolving run on the adapter's stack ([`on_adapter_stack`]);
/// the validated query comes back to the caller, which drops it where it
/// drops it: a caller holding a deep one drops it on the adapter's stack
/// too, as [`validate`] does.
pub fn resolve(
    query: impl Into<Question>,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Validation, CoreError> {
    let hidden = HiddenKeys(&schema.folds);
    let schema = &validated_graph(schema);
    let query = query.into();
    on_adapter_stack(|| {
        resolve_here(&query, schema, &hidden, profile, facts, zones).map_err(|h| *h.error)
    })
}

fn resolve_here(
    query: &Question,
    schema: &SchemaGraph,
    hidden: &HiddenKeys<'_>,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Validation, Halted> {
    let query = query.text.as_str();
    // Resolve the current year up front; propagate a zone or clock error
    // only if a literal needs a two-digit year placed.
    let year = local_year(facts, zones);
    let reader = parser::dates::Reader {
        year: year.as_ref().ok().copied(),
        pads_year: facts.platform.strftime_pads_year,
    };
    let mode = match profile.mode {
        Mode::Training => parser::Mode::Training,
        Mode::Inference => parser::Mode::Inference,
    };
    let held = facts.date_literal_range.map(|range| parser::dates::Held {
        min_ns: range.min_ns,
        max_ns: range.max_ns,
    });
    let parse = parser::parse_held(query, mode, reader, held);
    let warnings: Vec<CoreWarning> = parse.warnings.iter().map(literal_warning).collect();
    // An error after a literal was read keeps the literal's warning (U1).
    let halted = |error: CoreError| Halted {
        error: Box::new(error),
        warnings: warnings.clone(),
    };
    let parsed = match parse.outcome {
        Ok(parsed) => parsed,
        Err(parser::Unparsed::Refused(response)) => {
            return Ok(Validation::refused(diagnostics(&response), warnings));
        }
        Err(parser::Unparsed::Packed(location, literal)) => {
            return Err(halted(packed(query, location, &literal)));
        }
        Err(parser::Unparsed::Unplaced) => {
            return Err(halted(year.err().unwrap_or_else(|| {
                internal("a two-digit year went unplaced with the current year known")
            })));
        }
    };
    let refused = check_parsed_capabilities(parsed.target_has_time_range(), profile);
    if !refused.is_empty() {
        return Ok(Validation::refused(refused, warnings));
    }
    let permits = permits(&profile.capabilities);
    if matches!(profile.mode, Mode::Inference)
        && !permits.key_references
        && let Some(column) = ast::column_name(&parsed.query.target_ast)
        && schema.table(&column.table_name).is_some_and(|table| {
            // A part of a key the run folds into one hidden column: a key of
            // several columns, or of one date.
            table.key.contains(&column.col_name)
                && schema
                    .folds
                    .iter()
                    .any(|fold| fold.table == table.name && fold.parts == table.key)
        })
    {
        return Ok(Validation::refused(
            vec![PqlDiagnostic {
                code: parser::codes::MODEL_NO_KEY_COLUMN_REFERENCE.into(),
                message: format!(
                    "Cannot predict {}.{} because it is part of that table's primary key and the ID would reveal the answer.",
                    column.table_name, column.col_name
                ),
                severity: Severity::Error,
                span: None,
                remedy: None,
                refusal_reason: refusal_reason(parser::codes::MODEL_NO_KEY_COLUMN_REFERENCE),
            }],
            warnings,
        ));
    }
    let definition = schema_definition(schema).map_err(halted)?;
    // What the entity names, and the tables of a column's values joined
    // into the schema, worked out once before the query is resolved.
    let dates = WrittenDates(schema);
    dates.read_copies(&parsed.query);
    // A group across tables joins the graph once its parts' paths are
    // resolved, over the schema alone.
    let mut planner = if parsed.query.group.is_some() {
        sdm_plan::Planner::for_group(schema)
    } else {
        sdm_plan::Planner::new(schema, &hop_key(&parsed.query.entity_key))
    };
    let joined = joined_definition(&planner).map_err(halted)?;
    let routes = PlannedRoutes {
        planner: &planner,
        failed: std::cell::RefCell::new(None),
    };
    let resolving = parser::Resolving {
        schema: &definition,
        joined: &joined,
        tables: planner
            .tables()
            .iter()
            .map(|t| parser::validator::values::ValueTable {
                name: t.name.clone(),
                key: t.key.clone(),
                columns: t.columns.iter().map(column_key).collect(),
                entity: t.entity.as_ref().map(|key| parser::ast::HopKey {
                    table: key.table.clone(),
                    columns: key.columns.clone(),
                }),
            })
            .collect(),
        routes: &routes,
    };
    let resolved = parser::resolve(parsed, resolving, mode, permits);
    // A path the validator could not be given is the core's own fault,
    // never a query's.
    if let Some(error) = routes.failed.take() {
        return Err(halted(error));
    }
    let validated = match resolved {
        parser::Resolved::Accepted(validated) => validated,
        parser::Resolved::Refused(response) => {
            return Ok(Validation::refused(diagnostics(&response), warnings));
        }
    };
    let group = match &validated.query.group {
        Some(group) => Some(GroupEntity::joined(&mut planner, group).map_err(halted)?),
        None => None,
    };
    let query = checked_query(&validated, group.as_ref()).map_err(halted)?;
    // The checked query keeps the copies; every text written back shows the
    // query as written.
    for written in std::iter::once(&validated.query).chain(validated.asked.as_deref()) {
        dates.give_back(written);
    }
    let mut found = diagnostics(&validated.validation_response);
    // The plan, made before the capabilities are checked, which read the
    // tables its paths pass: each aggregation's and each column of another
    // table's from its join's hops.
    let clocks = clocks(&query, &planner, schema, hidden).map_err(halted)?;
    for (i, clock) in clocks.iter().enumerate() {
        if clocks[..i]
            .iter()
            .any(|other| other.counted == clock.counted && other.written != clock.written)
        {
            let code = parser::codes::TIME_WINDOW_SEVERAL_CLOCKS;
            return Ok(Validation::refused(
                vec![PqlDiagnostic {
                    code: code.to_owned(),
                    message: format!(
                        "Use one date path for all windows counting rows of {}.",
                        clock.counted
                    ),
                    severity: Severity::Error,
                    span: None,
                    remedy: None,
                    refusal_reason: refusal_reason(code),
                }],
                warnings,
            ));
        }
    }
    let mut references = references(&query, &planner).map_err(halted)?;
    let mut paths = Vec::new();
    for (hops, aggregation) in aggregations(&query) {
        paths.push(planner.path(hops).map_err(halted)?);
        let NodeKind::Aggregation {
            target,
            dated: Dated::Route(turn, _),
            ..
        } = &aggregation.kind
        else {
            continue;
        };
        // Keep the exact links on both sides of this aggregation's turn.
        // Several windows can reach the same table through different events.
        let (events, up) = hops.split_at(*turn);
        let path = planner.path(events).map_err(halted)?;
        let clock = clocks
            .iter()
            .find(|c| c.counted == path.start && Some(c.table.as_str()) == aggregated_table(target))
            .ok_or_else(|| halted(internal("a route has no clock")))?;
        paths.push(path);
        for (table, column, joined) in read_up(target, clock) {
            let hops = [up, &joined].concat();
            let path = planner.read_path(&hops).map_err(halted)?;
            references.push(Reference {
                home: clock.counted.clone(),
                table,
                hops,
                path,
                columns: vec![column],
            });
        }
    }
    let mut plan = planner.plan(&paths, &references);
    plan.clocks = clocks;
    let refusals = check_capabilities(&features(&query, Some(&plan), schema), profile);
    if refusals.is_empty() {
        // A query rewritten onto a table of a column's values is written
        // back, planned in steps and quoted as the caller wrote it.
        let written = parser::ValidatedQuery {
            query: validated
                .asked
                .as_deref()
                .unwrap_or(&validated.query)
                .clone(),
            ..validated.clone()
        };
        let steps = per_step(&written).map_err(halted)?;
        let result_query = result_query(&validated, &dates).map_err(halted)?;
        return Ok(Validation {
            diagnostics: found,
            query: Some(query),
            text: Some(written.query.to_string_with(false, false)),
            warnings,
            steps,
            ranking: per_candidate(&written),
            entity_filter: entity_filter(&written),
            plan: Some(plan),
            result_query: Some(result_query),
        });
    }
    let later = found.split_off(found.iter().take_while(|d| is_error(d)).count());
    found.extend(refusals);
    found.extend(later);
    Ok(Validation::refused(found, warnings))
}

/// What the query validator permits of a model with `can`.
fn permits(can: &crate::profiles::Capabilities) -> parser::Permits {
    parser::Permits {
        key_columns: can.key_columns_in_filters,
        timestamp_columns: can.timestamp_columns_in_filters,
        static_multilabel: can.static_multilabel,
        multilabel: can.multilabel,
        static_link_prediction: can.static_link_prediction,
        text_order: can.text_order,
        any_column_in_filters: can.any_column_in_filters,
        non_numeric_aggregation: can.non_numeric_aggregation,
        list_distinct_anywhere: can.list_distinct_anywhere,
        nested_aggregation: can.nested_aggregation,
        key_references: can.key_references,
    }
}

/// `diagnostic`, an error of the unsupported list's, saying what to ask
/// instead where its entry says it ([`crate::profiles::UNSUPPORTED`]).
fn with_instead(mut diagnostic: PqlDiagnostic) -> PqlDiagnostic {
    if is_error(&diagnostic)
        && let Some(instead) = crate::profiles::UNSUPPORTED
            .iter()
            .find(|u| matches!(u.code, crate::profiles::Code::Pql(code) if code == diagnostic.code))
            .and_then(|u| u.instead)
    {
        diagnostic.message = format!("{} {instead}", diagnostic.message);
    }
    diagnostic
}

/// A forecast as the client's `_per_step` splits it, kept compact: how
/// many steps it asks, and the parts every step's regression is written
/// from. Nothing here grows with the step count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForecastPlan {
    explain: bool,
    /// `FORECAST n TIMEFRAMES`'s n, saturated at `u64::MAX`.
    pub count: u64,
    pub(crate) has_entity_list: bool,
    aggr: &'static str,
    target: TargetText,
    start: i128,
    end: i128,
    unit: &'static str,
    /// `ON` as written, its date last; none where none is written.
    on: Option<String>,
    entity: String,
}

impl ForecastPlan {
    /// Step `step`'s regression (from 1): the same aggregation of what it
    /// aggregates, filter and all, its window and every window nested in
    /// its filter moved along by `step - 1` times its span, and the same
    /// entity clause, filter and all, its windows as written.
    pub fn step(&self, step: u64) -> String {
        let span = self.end - self.start;
        let moved = i128::from(step.saturating_sub(1)) * span;
        format!(
            "{}PREDICT {}({}, {}, {}, {}{}) {}",
            if self.explain { "EXPLAIN " } else { "" },
            self.aggr,
            self.target.at(moved),
            self.start + moved,
            self.end + moved,
            self.unit,
            self.on
                .as_ref()
                .map_or_else(String::new, |on| format!(" ON {on}")),
            self.entity,
        )
    }
}

/// A forecast target's text as the query writes it, each window bound of
/// an aggregation nested in its filter held apart, so that each step moves
/// it with the outer window and asks the same question one window later.
/// An open start (`-INF`) stays open.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TargetText(Vec<Piece>);

/// A piece of a [`TargetText`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Text(String),
    /// A nested window's start or end, as written.
    Bound(i64),
}

impl TargetText {
    /// The outer aggregation's `target`, after its `path`; every nested
    /// window in `unit`, the outer window's, which validation holds them to.
    fn of(path: &[parser::ast::PathItem], target: &NodeRef, unit: &str) -> Result<Self, CoreError> {
        let mut text = TargetText(Vec::new());
        let prefix = written_path(path);
        if let Some(prefix) = &prefix {
            text.0.push(Piece::Text(prefix.clone()));
        }
        text.write(target, unit)?;
        let written = format!("{}{}", prefix.unwrap_or_default(), ast::to_string(target));
        if text.at(0) != written {
            return Err(internal(
                "a forecast's target is not written as the query writes it",
            ));
        }
        Ok(text)
    }

    /// `node` as [`ast::to_string`] writes it, the bounds of the windows
    /// in it held apart.
    fn write(&mut self, node: &NodeRef, unit: &str) -> Result<(), CoreError> {
        if !Self::nests(node) {
            self.0.push(Piece::Text(ast::to_string(node)));
            return Ok(());
        }
        let text = |text: &str| Piece::Text(text.to_owned());
        match &node.borrow().kind {
            Kind::Filter { target, condition } => {
                self.write(target, unit)?;
                self.0.push(text(" WHERE "));
                self.write(condition, unit)?;
            }
            Kind::Logical {
                left, right: None, ..
            } => {
                self.0.push(text("NOT ("));
                self.write(left, unit)?;
                self.0.push(text(")"));
            }
            Kind::Logical {
                left,
                op,
                right: Some(right),
            } => {
                self.0.push(text("("));
                self.write(left, unit)?;
                self.0.push(Piece::Text(format!(") {} (", op.value())));
                self.write(right, unit)?;
                self.0.push(text(")"));
            }
            Kind::Condition { target, .. } => {
                self.write(target, unit)?;
                // The test and its value, as the query writes them.
                let whole = ast::to_string(node);
                let test = whole
                    .strip_prefix(&ast::to_string(target))
                    .ok_or_else(|| internal("a condition is not written after its operand"))?;
                self.0.push(text(test));
            }
            Kind::Aggregation {
                target,
                aggr,
                aggr_time_range,
                path,
                on,
                ..
            } => {
                self.0.push(Piece::Text(format!(
                    "{}({}",
                    aggr.value(),
                    written_path(path).unwrap_or_default()
                )));
                self.write(target, unit)?;
                let Some(window) = aggr_time_range else {
                    self.0.push(text(")"));
                    return Ok(());
                };
                let window = window.borrow();
                if window.unit.value() != unit {
                    return Err(internal("a nested window's unit is not its forecast's"));
                }
                self.0.push(text(", "));
                self.0
                    .push(window.start.map_or_else(|| text("-INF"), Piece::Bound));
                self.0.push(text(", "));
                self.0.push(Piece::Bound(window.end));
                self.0.push(Piece::Text(format!(
                    ", {}{})",
                    window.unit.value(),
                    written_on(on).map_or_else(String::new, |on| format!(" ON {on}"))
                )));
            }
            Kind::Join { rhs_target, .. } => self.write(rhs_target, unit)?,
            Kind::Column { .. } | Kind::Constant { .. } => {
                self.0.push(Piece::Text(ast::to_string(node)));
            }
        }
        Ok(())
    }

    /// Whether `node` holds an aggregation.
    fn nests(node: &NodeRef) -> bool {
        ast::is_aggregation(node) || ast::children(node).iter().any(Self::nests)
    }

    /// The text, each nested window's bounds moved by `moved`.
    fn at(&self, moved: i128) -> String {
        self.0
            .iter()
            .map(|piece| match piece {
                Piece::Text(text) => text.clone(),
                Piece::Bound(bound) => (i128::from(*bound) + moved).to_string(),
            })
            .collect()
    }
}

/// A forecast's plan, the regressions the client's `_per_step` asks it as
///, written by [`ForecastPlan::step`]; none for a query that
/// is not a forecast. A forecast whose target ends in no aggregation the
/// reference cannot split (an `AttributeError`), refused by name, as the
/// regression it would ask is; one whose window has no start the query's
/// validation refuses first ("TARGET cannot have an aggregation in the
/// past"), so reaching it here is a fault of this build. Nothing is
/// written per step here.
fn per_step(validated: &parser::ValidatedQuery) -> Result<Option<ForecastPlan>, CoreError> {
    let query = &validated.query;
    if query.problem_type != Some(t::ProblemType::Forecast) {
        return Ok(None);
    }
    if query.whatif_ast.is_some() {
        return Err(forecast_assuming());
    }
    let aggregation = validated
        .get_final_target_aggregation()
        .ok_or_else(|| unsupported_query("problem_type"))?;
    // The aggregation's own window, not its merge with the nested ones.
    let window = ast::aggr_time_range(&aggregation)
        .ok_or_else(|| internal("a forecast's aggregation has no window"))?;
    let window = window.borrow();
    let start = i128::from(
        window
            .start
            .ok_or_else(|| internal("a forecast's window has no start"))?,
    );
    let unit = window.unit.value();
    let (aggr, target, on) = match &aggregation.borrow().kind {
        Kind::Aggregation {
            aggr,
            target,
            path,
            on,
            ..
        } => (
            aggr.value(),
            TargetText::of(path, target, unit)?,
            written_on(on),
        ),
        _ => return Err(internal("a final aggregation is not an aggregation")),
    };
    let count = query
        .num_forecasts
        .to_i64()
        .map_or(u64::MAX, |n| u64::try_from(n).unwrap_or(0));
    Ok(Some(ForecastPlan {
        explain: query.explain,
        count,
        has_entity_list: query.rfm_entity_ids.is_some(),
        aggr,
        target,
        start,
        end: i128::from(window.end),
        unit,
        on,
        entity: query.render_entity(false),
    }))
}

/// The items written before an aggregated column, each followed by `->`;
/// none where none is written.
fn written_path(path: &[parser::ast::PathItem]) -> Option<String> {
    (!path.is_empty()).then(|| {
        path.iter()
            .map(|item| format!("{} -> ", item.key.written()))
            .collect()
    })
}

/// `ON` as the query writes it, its date last; none where none is written.
fn written_on(on: &[parser::ast::PathItem]) -> Option<String> {
    (!on.is_empty()).then(|| {
        on.iter()
            .map(|item| item.key.written())
            .collect::<Vec<_>>()
            .join(" -> ")
    })
}

/// A ranking as the client's `_per_candidate` asks it: what every
/// candidate's binary question is written from, read off the validated
/// query; nothing is refused here, the core refusing in the client's order
/// what the client refuses as it writes the questions
/// (`sdm_request::ranking`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankingPlan {
    pub(crate) has_entity_list: bool,
    /// The query's own `TOP k`, its digits as written.
    pub top_k: Option<String>,
    /// The final aggregation the ranking is over; none where the target
    /// ends in none, which the client refuses.
    pub ranked: Option<sdm_request::ranking::Ranked>,
}

/// A ranking's plan ([`RankingPlan`]); none for a query that is not a
/// ranking.
fn per_candidate(validated: &parser::ValidatedQuery) -> Option<RankingPlan> {
    let query = &validated.query;
    if query.problem_type != Some(t::ProblemType::Rank) {
        return None;
    }
    let top_k = query.top_k.as_ref().map(ToString::to_string);
    let ranked = validated
        .get_final_target_aggregation()
        .and_then(|aggregation| {
            let Kind::Aggregation {
                target, path, on, ..
            } = &aggregation.borrow().kind
            else {
                return None;
            };
            let on = written_on(on);
            let path = (!path.is_empty()).then(|| {
                path.iter()
                    .map(|item| item.key.written())
                    .collect::<Vec<_>>()
                    .join(" -> ")
            });
            // The rows ranked may be chosen by a filter, whose condition
            // each candidate's question keeps.
            let (target, condition) = match &target.borrow().kind {
                Kind::Filter { target, condition } => {
                    (target.clone(), Some(ast::to_string(condition)))
                }
                _ => (target.clone(), None),
            };
            let text = ast::to_string(&target);
            // The table and the column ranked: the column node's own, held
            // apart; the text split at its first dot where the target
            // is no lone column, as the client splits it.
            let (table, column) = match &target.borrow().kind {
                Kind::Column { name, .. } => (name.table_name.clone(), name.col_name.clone()),
                _ => match text.split_once('.') {
                    Some((table, column)) => (table.to_owned(), column.to_owned()),
                    None => (text.clone(), String::new()),
                },
            };
            // The aggregation's own window, not its merge with the nested ones.
            let window = ast::aggr_time_range(&aggregation).map(|window| {
                let window = window.borrow();
                sdm_request::ranking::Window {
                    start: window.start,
                    end: window.end,
                    unit: window.unit.value().to_owned(),
                }
            });
            Some(sdm_request::ranking::Ranked {
                target: text,
                table,
                column,
                path,
                condition,
                window,
                on,
                entity: query.render_entity(false),
            })
        });
    Some(RankingPlan {
        top_k,
        ranked,
        has_entity_list: query.rfm_entity_ids.is_some(),
    })
}

/// The entity filter's condition as the reference writes it
/// (`str(query.entity_ast.condition)`), when the entity is filtered.
fn entity_filter(validated: &parser::ValidatedQuery) -> Option<String> {
    match &validated.query.entity_ast.borrow().kind {
        Kind::Filter { condition, .. } => Some(ast::to_string(condition)),
        _ => None,
    }
}

/// What a result says of `validated` ([`ResultQuery`]), each date by its
/// written name (`dates`); the anchor is `materialize`'s. A query rewritten
/// onto a table of values keeps its entity clause as written.
fn result_query(
    validated: &parser::ValidatedQuery,
    dates: &WrittenDates<'_>,
) -> Result<ResultQuery, CoreError> {
    let resolved = &validated.query;
    let read = match validated.asked.as_deref() {
        Some(asked) => parser::ParsedQuery {
            target_ast: resolved.target_ast.clone(),
            whatif_ast: resolved.whatif_ast.clone(),
            ..asked.clone()
        },
        None => resolved.clone(),
    };
    let writer = ast::Writer {
        rich: false,
        followed: true,
    };
    let mut filters: Vec<String> = match &read.entity_ast.borrow().kind {
        Kind::Filter { condition, .. } => vec![writer.node(condition)],
        _ => Vec::new(),
    };
    let mut windows = Vec::new();
    let mut on = Vec::new();
    for aggregation in validated.get_all_target_aggregations() {
        let node = aggregation.borrow();
        let Kind::Aggregation {
            target,
            aggr_time_range,
            time_col,
            ..
        } = &node.kind
        else {
            continue;
        };
        if let Kind::Filter { condition, .. } = &target.borrow().kind {
            filters.push(writer.node(condition));
        }
        let (Some(range), Some(date)) = (aggr_time_range, time_col) else {
            continue;
        };
        let Window { start, end, unit } = window(&range.borrow())?;
        windows.push(ResultWindow {
            // Validation refuses a target window reaching back.
            start: start.ok_or_else(|| internal("a target's window has no start"))?,
            end,
            unit,
        });
        on.push(ast::HopKey::column(&dates.written(date)).written());
    }
    // A group across tables as written: one part alone, several in
    // parentheses.
    let entity = match &read.group {
        Some(group) if group.parts.len() > 1 => format!("({})", group.written()),
        Some(group) => group.written(),
        None => read.entity_key.written(),
    };
    Ok(ResultQuery {
        text: read.read_as(),
        entity,
        filters,
        window: windows,
        on,
        anchor_time: None,
    })
}

fn is_error(diagnostic: &PqlDiagnostic) -> bool {
    diagnostic.severity == Severity::Error
}

/// The refusal of a date literal with a run of five digits or more (D8),
/// by name and where it is: the reference reads such a literal through
/// `dateutil`, or refuses it. It names the literal and the query, as the
/// caller wrote them (`literal`, `query`), as the reference's message does
/// (narrowing: a value of the caller's own call).
fn packed(query: &str, location: Option<ast::Location>, literal: &str) -> CoreError {
    let mut error = CoreError::new(
        Sentence::DateLiteralPacked,
        "a date literal with a run of five digits or more is refused",
    )
    .with_field("operation", Detail::text("validate_query"))
    .with_field("field", Detail::text("query"))
    .with_field("query", Detail::text(query))
    .with_field("literal", Detail::text(literal));
    if let Some(at) = location.and_then(parser::Span::at) {
        error = error
            .with_field("start_row", count(at.start_row))
            .with_field("start_col", count(at.start_col))
            .with_field("end_row", count(at.end_row))
            .with_field("end_col", count(at.end_col));
    }
    error
}

/// A count as a detail.
fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

fn internal(message: impl Into<String>) -> CoreError {
    CoreError::new(Sentence::Internal, message)
}

// --- Host facts --------------------------------------------------------------

/// Reading a deprecated string escape preserves its first diagnostic;
/// validation's warning channel, not the materializer, presents it.
fn literal_warning(warning: &parser::LiteralWarning) -> CoreWarning {
    match warning {
        parser::LiteralWarning::DayFirst(warning) => day_first_warning(warning),
        parser::LiteralWarning::InvalidStringEscape { location } => {
            let mut warning = CoreWarning::new(
                Sentence::InvalidStringEscape,
                "a string literal uses a deprecated escape",
            );
            warning
                .fields
                .insert("escape".to_owned(), Detail::text("\\/"));
            literal_location(&mut warning.fields, *location);
            warning
        }
    }
}

/// D4's warning for one literal, as the run gives it: the format and where
/// the literal is, never its text.
fn day_first_warning(warning: &parser::DateWarning) -> CoreWarning {
    let mut fields = std::collections::BTreeMap::new();
    fields.insert(
        "format".to_owned(),
        Detail::text(warning.day_first.format()),
    );
    literal_location(&mut fields, warning.location);
    // D4's warning: a date literal read day first, whose format, as
    // `strftime` writes it, is the `format` field, and whose place in the
    // query is `start_row`, `start_col`, `end_row` and `end_col`.
    let mut warning = CoreWarning::new(
        Sentence::DateLiteralDayFirst,
        "a date literal was read day first",
    );
    warning.fields = fields;
    warning
}

fn literal_location(
    fields: &mut std::collections::BTreeMap<String, Detail>,
    location: Option<parser::ast::Location>,
) {
    if let Some(at) = location.and_then(parser::Span::at) {
        let count = |n: usize| Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)));
        fields.insert("start_row".to_owned(), count(at.start_row));
        fields.insert("start_col".to_owned(), count(at.start_col));
        fields.insert("end_row".to_owned(), count(at.end_row));
        fields.insert("end_col".to_owned(), count(at.end_col));
    }
}

/// The current year in the host's local zone, which places a two-digit
/// year in a date literal, as the reference's `dateutil` places it by the
/// machine's local time: the clock, `facts.now`, in `facts.local_zone`,
/// resolved through the run's zones (an IANA name) or read as a POSIX `TZ`
/// string; in UTC where the host names no zone. A zone the run cannot
/// resolve is refused by name.
pub fn local_year(facts: &HostFacts, zones: &dyn Zones) -> Result<i16, CoreError> {
    let Scalar::Timestamp { unit, value, .. } = &facts.now else {
        return Err(internal("the host's clock is not a ts scalar"));
    };
    let unit = match unit {
        Unit::Ns => arrow_schema::TimeUnit::Nanosecond,
        Unit::Us => arrow_schema::TimeUnit::Microsecond,
    };
    let now = Instant::from_count(*value, unit);
    let unread = || {
        CoreError::new(
            Sentence::LocalZoneUnread,
            "the host's local zone is not one this run can read",
        )
        .with_field("field", Detail::text("facts.local_zone"))
    };
    let year = match &facts.local_zone {
        None => now.civil(0).year,
        Some(LocalZone::Iana(name)) => {
            let zone = zones.zone(name).map_err(|_| unread())?;
            now.to_local(&zone).civil.year
        }
        Some(LocalZone::Posix(text)) => {
            let zone = jiff::tz::TimeZone::posix(text).map_err(|_| unread())?;
            now.to_local(&zone).civil.year
        }
    };
    i16::try_from(year).map_err(|_| {
        CoreError::new(
            Sentence::ClockPastYears,
            "the host's clock is past the years a date literal can be read in",
        )
        .with_field("field", Detail::text("facts.now"))
    })
}

// --- The schema, into the parser's form ------------------------------------

/// A name, where an empty one means none, as the reference reads a schema.
fn name(value: &Option<String>) -> Option<String> {
    value.clone().filter(|v| !v.is_empty())
}

/// The graph a query is validated against: `schema` with each key and link
/// the run folds into a hidden column (`composite-keys.md`, `date-keys.md`)
/// on its own columns, as declared, whether `schema` is a host's or a
/// run's, whose description is folded; its folds kept.
fn validated_graph(schema: &SchemaGraph) -> SchemaGraph {
    let parts = |table: &str, columns: &[String]| {
        schema
            .folds
            .iter()
            .find(|f| f.table == table && columns == std::slice::from_ref(&f.column))
            .map(|f| f.parts.clone())
    };
    let mut graph = schema.clone();
    for table in &mut graph.tables {
        if let Some(key) = parts(&table.name, &table.key) {
            table.key = key;
        }
        let name = table.name.clone();
        table.columns.retain(|c| {
            !schema
                .folds
                .iter()
                .any(|f| f.table == name && f.column == c.name)
        });
    }
    for link in &mut graph.links {
        if let (Some(child), Some(parent)) = (
            parts(&link.child, &link.child_columns),
            parts(&link.parent, &link.parent_columns),
        ) {
            link.child_columns = child;
            link.parent_columns = parent;
        }
    }
    graph
}

/// The dates a query's `ON` names, over a schema whose times of text are
/// read on hidden copies: each read on its copy, and given back as written.
struct WrittenDates<'a>(&'a SchemaGraph);

impl WrittenDates<'_> {
    /// Reads a date `ON` names on the hidden copy the run reads that time by.
    fn read_copies(&self, query: &parser::ParsedQuery) {
        Self::each_date(query, |date| {
            let [column] = date.columns.as_mut_slice() else {
                return;
            };
            let copy = names::derived_time(column);
            if self
                .0
                .table(&date.table)
                .is_some_and(|t| t.time_column.as_deref() == Some(copy.as_str()))
            {
                *column = copy;
            }
        });
    }

    /// Gives each date read on its copy its written name back.
    fn give_back(&self, query: &parser::ParsedQuery) {
        Self::each_date(query, |date| {
            if let [column] = date.columns.as_mut_slice()
                && let Some(written) = self.written_name(&date.table, column)
            {
                *column = written;
            }
        });
    }

    /// `date`, by its written name where the run reads it on a copy.
    fn written(&self, date: &parser::schema::ColumnKey) -> parser::schema::ColumnKey {
        match self.written_name(&date.table_name, &date.col_name) {
            Some(written) => parser::schema::ColumnKey::new(&date.table_name, &written),
            None => date.clone(),
        }
    }

    /// The written name of `column` of `table`, where it is a copy the run
    /// reads a date on and the table holds the column copied.
    fn written_name(&self, table: &str, column: &str) -> Option<String> {
        names::derived_time_written(column).filter(|written| {
            self.0
                .table(table)
                .is_some_and(|t| t.column(written).is_some())
        })
    }

    /// Calls `visit` on the date each aggregation of `query` names with `ON`.
    fn each_date(query: &parser::ParsedQuery, mut visit: impl FnMut(&mut ast::HopKey)) {
        let mut nodes: Vec<NodeRef> = [
            Some(&query.entity_ast),
            Some(&query.target_ast),
            query.whatif_ast.as_ref(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        while let Some(node) = nodes.pop() {
            if let Kind::Aggregation { on, .. } = &mut node.borrow_mut().kind
                && let Some(date) = on.last_mut()
            {
                visit(&mut date.key);
            }
            nodes.extend(ast::children(&node));
        }
    }
}

fn schema_definition(schema: &SchemaGraph) -> Result<parser::SchemaDefinition, CoreError> {
    use parser::schema::{Column, TableDefinition};
    Ok(parser::SchemaDefinition {
        tables: schema
            .tables
            .iter()
            .map(|table| {
                let cols = table
                    .columns
                    .iter()
                    .map(|c| Column {
                        name: c.name.clone(),
                        stype: parser_stype(c.stype),
                        dtype: validated_dtype(c.dtype, c.stype),
                    })
                    .collect();
                let definition = TableDefinition {
                    cols,
                    key: table.key.clone(),
                    // A key of one date, which the run folds alone.
                    key_is_value: table.key.len() == 1
                        && schema
                            .folds
                            .iter()
                            .any(|fold| fold.table == table.name && fold.parts == table.key),
                    time_col: name(&table.time_column).filter(|time| !linked(table, time)),
                    later_time_cols: table.later_time_columns.clone(),
                    unique_cols: table.unique_columns.clone(),
                    end_time_col: name(&table.end_time_column),
                    values_of: None,
                };
                (table.name.clone(), definition)
            })
            .collect(),
        links: schema.links.iter().map(parser_link).collect(),
        left_out: schema
            .left_out
            .iter()
            .map(|l| parser::schema::LeftOut {
                table: l.table.clone(),
                column: l.column.clone(),
                dtype: l.dtype.clone(),
            })
            .collect(),
    })
}

/// A column's data type as the validator reads it: a column of text that
/// means a time is read as a time wherever the core reads it (`Times`), so
/// the validator types it as one, and a comparison of it with a date is
/// one of two times, as the reference reads such a column once its tables
/// are loaded.
fn validated_dtype(dtype: Dtype, stype: Stype) -> t::Dtype {
    match (dtype, stype) {
        (Dtype::String, Stype::Timestamp) => t::Dtype::Time,
        _ => parser_dtype(dtype),
    }
}

/// A link, as the validator holds it: its child's columns paired with its
/// parent's, in the order of the parent's key.
fn parser_link(link: &GraphLink) -> parser::schema::Link {
    parser::schema::Link {
        from: parser::ast::HopKey {
            table: link.child.clone(),
            columns: link.child_columns.clone(),
        },
        to: parser::ast::HopKey {
            table: link.parent.clone(),
            columns: link.parent_columns.clone(),
        },
    }
}

/// The validator's schema of the graph `planner` joined the tables of
/// values into, each naming the column whose values it holds.
fn joined_definition(planner: &sdm_plan::Planner) -> Result<parser::SchemaDefinition, CoreError> {
    let mut joined = schema_definition(planner.graph())?;
    for (name, table) in &mut joined.tables {
        if planner.is_value_table(name) {
            table.values_of = planner
                .tables()
                .iter()
                .find(|t| t.name == *name)
                .and_then(|t| t.columns.last())
                .map(column_key);
        }
    }
    Ok(joined)
}

/// A column, as the validator holds it.
fn column_key(column: &ColumnRef) -> parser::schema::ColumnKey {
    parser::schema::ColumnKey::new(&column.table, &column.column)
}

macro_rules! same_names {
    ($to:ident, $from:ident, $a:ty, $b:ty, [$($v:ident),+ $(,)?]) => {
        pub(crate) fn $to(value: $a) -> $b {
            match value {
                $(<$a>::$v => <$b>::$v,)+
            }
        }
        pub(crate) fn $from(value: $b) -> $a {
            match value {
                $(<$b>::$v => <$a>::$v,)+
            }
        }
    };
}

same_names!(
    parser_dtype,
    contract_dtype,
    Dtype,
    t::Dtype,
    [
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
    ]
);

same_names!(
    parser_stype,
    contract_stype,
    Stype,
    t::Stype,
    [
        Numerical,
        Categorical,
        Multicategorical,
        Id,
        Text,
        Timestamp,
        Sequence,
        Image,
        Unsupported,
    ]
);

// --- Diagnostics -------------------------------------------------------------

fn span(span: Option<parser::Span>) -> Option<Span> {
    let span = span?;
    let at = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
    Some(Span {
        start_row: at(span.start_row),
        start_col: at(span.start_col),
        end_row: at(span.end_row),
        end_col: at(span.end_col),
    })
}

/// The clock of each windowed aggregation of `query` dated by another
/// table's date, in the order the query names them: the rows of its
/// route's turn or its own, each dated by its own date or by the one row
/// its date's hops reach.
fn clocks(
    query: &CheckedQuery,
    planner: &sdm_plan::Planner,
    schema: &SchemaGraph,
    hidden: &HiddenKeys<'_>,
) -> Result<Vec<sdm_contract::plan::Clock>, CoreError> {
    let mut found = Vec::new();
    let mut failed = None;
    for part in [
        Some(&query.target),
        Some(&query.entity),
        query.assuming.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        walk(part, &mut |node| {
            let NodeKind::Join { target, hops, .. } = &node.kind else {
                return;
            };
            let NodeKind::Aggregation {
                target,
                window: Some(_),
                time_column: Some(date),
                dated,
                ..
            } = &target.kind
            else {
                return;
            };
            let Some(table) = aggregated_table(target) else {
                return;
            };
            // The key the run counts each row once by.
            let key = schema
                .table(table)
                .map(|t| hidden.columns(table, &t.key))
                .unwrap_or_default();
            let (counted, row) = match dated {
                Dated::Own => return,
                Dated::Route(hop, row) => match hop.checked_sub(1).and_then(|at| hops.get(at)) {
                    Some(hop) => (hop.end.table.clone(), row),
                    None => {
                        failed.get_or_insert_with(|| internal("a window counts off its route"));
                        return;
                    }
                },
                Dated::Row(row) => (table.to_owned(), row),
            };
            // The counted rows' own date, or the one row the hops reach from
            // each of them.
            let written = if row.is_empty() {
                None
            } else {
                match linked_date(planner, hidden, row, &date.column) {
                    Ok(Some(written)) => Some(written),
                    Ok(None) => {
                        failed.get_or_insert_with(|| unsupported_query("on_date_through_link"));
                        return;
                    }
                    Err(error) => {
                        failed.get_or_insert(error);
                        return;
                    }
                }
            };
            let clock = sdm_contract::plan::Clock {
                table: table.to_owned(),
                counted,
                timed: date.table.clone(),
                written,
                key,
            };
            if !found.contains(&clock) {
                found.push(clock);
            }
        });
    }
    match failed {
        Some(error) => Err(error),
        None => Ok(found),
    }
}

/// The date `column` of the one row `hops` reach from the aggregated row,
/// each a step up a link, written as a time read through links is
/// (`order_id.ordered_at`), a link of several columns by the hidden column
/// the run folds it into; none for a step down.
fn linked_date(
    planner: &sdm_plan::Planner,
    hidden: &HiddenKeys<'_>,
    hops: &[JoinHop],
    column: &str,
) -> Result<Option<String>, CoreError> {
    let path = planner.read_path(hops)?;
    let mut written = Vec::new();
    for step in &path.steps {
        match hidden.link(&step.link).child_columns.as_slice() {
            [link] if step.up => written.push(link.clone()),
            _ => return Ok(None),
        }
    }
    written.push(names::derived_time_written(column).unwrap_or_else(|| column.to_owned()));
    Ok(Some(written.join(".")))
}

/// Whether `time`, `table`'s time column, is a date the run reads through
/// links for one query ([`linked_date`]): none of the table's own.
fn linked(table: &sdm_contract::graph::GraphTable, time: &str) -> bool {
    names::derived_time_written(time).is_some_and(|written| table.column(&written).is_none())
}

/// The columns a window over `clock.table` reads, each read up from the
/// rows it counts (`clock.counted`), as (their table, the column, the hops
/// of its join from the aggregated rows; none for one of their own): the
/// aggregated column, its filter's columns read on the aggregated rows,
/// and the aggregated table's key, by which each of its rows counts once.
fn read_up(
    target: &PqlNode,
    clock: &sdm_contract::plan::Clock,
) -> Vec<(String, String, Vec<JoinHop>)> {
    fn own(
        node: &PqlNode,
        clock: &sdm_contract::plan::Clock,
        out: &mut Vec<(String, String, Vec<JoinHop>)>,
    ) {
        let read = match &node.kind {
            NodeKind::Join { target, hops, .. } => match &target.kind {
                // A column joined from the counted rows is read on them.
                NodeKind::Column { column }
                    if hops.first().is_some_and(|h| h.start.table == clock.table) =>
                {
                    (column.table.clone(), column.column.clone(), hops.clone())
                }
                _ => return,
            },
            NodeKind::Column { column }
                if column.table != clock.counted && column.column != "*" =>
            {
                (column.table.clone(), column.column.clone(), Vec::new())
            }
            _ => {
                for child in children(node) {
                    own(child, clock, out);
                }
                return;
            }
        };
        if !out.contains(&read) {
            out.push(read);
        }
    }
    let mut out = Vec::new();
    own(target, clock, &mut out);
    for key in &clock.key {
        let read = (clock.table.clone(), key.clone(), Vec::new());
        if !out.contains(&read) {
            out.push(read);
        }
    }
    out
}

/// The hops of each aggregation of `query` joined to another table, in the
/// order the query names them, outer first: what the plan's paths are.
fn aggregations(query: &CheckedQuery) -> Vec<(&[JoinHop], &PqlNode)> {
    let mut joins = Vec::new();
    for part in [
        Some(&query.entity),
        Some(&query.target),
        query.assuming.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        walk(part, &mut |node| {
            if let NodeKind::Join { target, hops, .. } = &node.kind
                && matches!(target.kind, NodeKind::Aggregation { .. })
            {
                joins.push((hops.as_slice(), target.as_ref()));
            }
        });
    }
    joins
}

/// Each column of another table `query` reads, in the order the query
/// names them, outer first, along its join's hops from the table it is
/// read on: the entity's; inside an aggregation's filter, the rows it
/// aggregates or counts (`data-model-design.md`, 2.5).
fn references(
    query: &CheckedQuery,
    planner: &sdm_plan::Planner,
) -> Result<Vec<Reference>, CoreError> {
    let mut joins = Vec::new();
    for part in [
        Some(&query.entity),
        Some(&query.target),
        query.assuming.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        walk(part, &mut |node| {
            if let NodeKind::Join { target, hops, .. } = &node.kind
                && let NodeKind::Column { column } = &target.kind
            {
                joins.push((column, hops));
            }
        });
    }
    joins
        .into_iter()
        .map(|(column, hops)| {
            let path = planner.read_path(hops)?;
            Ok(Reference {
                home: path.start.clone(),
                table: column.table.clone(),
                hops: hops.clone(),
                path,
                columns: vec![column.column.clone()],
            })
        })
        .collect()
}

/// The table an aggregation's rows are of: its column's, or the column a
/// filter of it chooses rows of.
fn aggregated_table(target: &PqlNode) -> Option<&str> {
    match &target.kind {
        NodeKind::Column { column } => Some(column.table.as_str()),
        NodeKind::Filter { target, .. } => aggregated_table(target),
        _ => None,
    }
}

/// Why a query refused with PQL's error `code` is refused
/// ([`parser::codes::UNSUPPORTED_THEME`]).
pub(crate) fn refusal_reason(code: &str) -> Option<RefusalReason> {
    parser::codes::UNSUPPORTED_THEME
        .contains(&code)
        .then_some(RefusalReason::UnsupportedTheme)
}

/// A response's errors, then its warnings.
fn diagnostics(response: &parser::ValidationResponse) -> Vec<PqlDiagnostic> {
    // Messages name tables of values as the caller's columns, never by
    // their internal names.
    let errors = response.errors.iter().map(|e| PqlDiagnostic {
        code: e.code.to_owned(),
        message: names::shown(&e.message),
        severity: Severity::Error,
        span: span(e.span),
        remedy: e.remedy.as_ref().map(|text| sdm_contract::ops::PqlRemedy {
            sentence: Sentence::QueryCorrection,
            fields: [("correction".to_owned(), Detail::text(names::shown(text)))].into(),
        }),
        refusal_reason: refusal_reason(e.code),
    });
    let warnings = response.warnings.iter().map(|w| PqlDiagnostic {
        code: w.code.to_owned(),
        message: names::shown(&w.message),
        severity: Severity::Warning,
        span: span(w.span),
        remedy: None,
        refusal_reason: None,
    });
    errors.chain(warnings).collect()
}

// --- The checked query -------------------------------------------------------

/// A group across tables as the checked query reads it: its table, the
/// entity, keyed by its parts; and the hops each aggregation of the summed
/// table follows from it, through the membership table.
struct GroupEntity {
    table: String,
    /// The table's columns holding each part, in the order of the parts.
    key: Vec<String>,
    /// Each part's column.
    parts: Vec<ColumnRef>,
    summed: String,
    hops: Vec<JoinHop>,
}

impl GroupEntity {
    /// `group`, joined into `planner`'s graph.
    fn joined(
        planner: &mut sdm_plan::Planner,
        group: &parser::query::Group,
    ) -> Result<GroupEntity, CoreError> {
        let parts: Vec<(ColumnRef, Vec<JoinHop>)> = group
            .parts
            .iter()
            .map(|p| (column_ref(&p.column), p.hops.iter().map(join_hop).collect()))
            .collect();
        let hops = planner.join_group(&group.summed, &parts)?;
        let table = planner
            .tables()
            .last()
            .ok_or_else(|| internal("a group was joined with no table"))?;
        Ok(GroupEntity {
            table: table.name.clone(),
            key: table.key.clone(),
            parts: table.columns.clone(),
            summed: group.summed.clone(),
            hops,
        })
    }

    /// `node` read on the group's table: each part's column as the
    /// table's column holding it, and each aggregation, of the summed
    /// table, joined to the group along [`GroupEntity::hops`].
    fn read(&self, node: &mut PqlNode) {
        match &mut node.kind {
            NodeKind::Column { column } => {
                if let Some(at) = self.parts.iter().position(|part| part == column) {
                    *column = ColumnRef {
                        table: self.table.clone(),
                        column: self.key[at].clone(),
                    };
                }
            }
            NodeKind::Aggregation { .. } => {
                let aggregation = node.clone();
                let (Some(first), Some(last)) = (self.hops.first(), self.hops.last()) else {
                    return;
                };
                node.kind = NodeKind::Join {
                    target: Box::new(aggregation),
                    lhs_key: first.start.clone(),
                    rhs_key: last.end.clone(),
                    hops: self.hops.clone(),
                };
            }
            NodeKind::Condition { target, value, .. } => {
                self.read(target);
                self.read(value);
            }
            NodeKind::Logical { left, right, .. } => {
                self.read(left);
                if let Some(right) = right {
                    self.read(right);
                }
            }
            NodeKind::Filter { target, condition } => {
                self.read(target);
                self.read(condition);
            }
            NodeKind::Join { .. } | NodeKind::Key { .. } | NodeKind::Constant { .. } => {}
        }
    }

    /// The entity, the group's table keyed by its parts, under `entity`'s
    /// filter read on it.
    fn entity(&self, mut entity: PqlNode) -> PqlNode {
        let key = NodeKind::Key {
            key: HopKey {
                table: self.table.clone(),
                columns: self.key.clone(),
            },
        };
        match &mut entity.kind {
            NodeKind::Filter { target, condition } => {
                target.kind = key;
                self.read(condition);
            }
            kind => *kind = key,
        }
        entity
    }

    fn value_entity(&self) -> ValueEntity {
        ValueEntity {
            table: self.table.clone(),
            entity: HopKey {
                table: self.summed.clone(),
                columns: Vec::new(),
            },
            parts: self.parts.clone(),
        }
    }
}

fn checked_query(
    validated: &parser::ValidatedQuery,
    group: Option<&GroupEntity>,
) -> Result<CheckedQuery, CoreError> {
    let q = &validated.query;
    let optional = |n: &Option<NodeRef>| n.as_ref().map(node).transpose();
    let (mut entity, mut target, mut assuming) = (
        entity_node(q)?,
        node(&q.target_ast)?,
        optional(&q.whatif_ast)?,
    );
    let mut value_entity = validated
        .values
        .iter()
        .find(|t| t.entity.is_some())
        .map(value_entity)
        .transpose()?;
    if let Some(group) = group {
        entity = group.entity(entity);
        group.read(&mut target);
        if let Some(assuming) = &mut assuming {
            group.read(assuming);
        }
        value_entity = Some(group.value_entity());
    }
    Ok(CheckedQuery {
        entity,
        target,
        assuming,
        entity_ids: optional(&q.rfm_entity_ids)?,
        problem_type: q.problem_type.map(|p| match p {
            t::ProblemType::Rank => ProblemType::Rank,
            t::ProblemType::Classify => ProblemType::Classify,
            t::ProblemType::Forecast => ProblemType::Forecast,
        }),
        top_k: q.top_k.as_ref().map(ToString::to_string),
        num_forecasts: q
            .num_forecasts
            .to_i64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| internal("a validated query forecasts past u32"))?,
        entity_clause: if q.for_each == parser::validator::model::FOR {
            EntityClause::For
        } else {
            EntityClause::ForEach
        },
        mode: if q.rfm_query {
            QueryMode::Inference
        } else {
            QueryMode::Training
        },
        evaluate: q.evaluate,
        explain: q.explain,
        value_entity,
    })
}

/// Each key or link side a run folds into a hidden column, a key of
/// several columns or of one date (`composite-keys.md`, `date-keys.md`),
/// as that column: what the engine reads of a query resolved on the key's
/// own columns. A side matches a fold of its table by the same columns in
/// the same order.
pub(crate) struct HiddenKeys<'a>(pub(crate) &'a [sdm_contract::graph::FoldedKey]);

impl HiddenKeys<'_> {
    /// `columns` of `table` as the engine reads them: the hidden column of
    /// the fold of exactly these columns, where the run folds them.
    fn columns(&self, table: &str, columns: &[String]) -> Vec<String> {
        match self
            .0
            .iter()
            .find(|f| f.table == table && f.parts == columns)
        {
            Some(fold) => vec![fold.column.clone()],
            None => columns.to_vec(),
        }
    }

    fn side(&self, side: &mut HopKey) {
        side.columns = self.columns(&side.table, &side.columns);
    }

    fn hops(&self, hops: &mut [JoinHop]) {
        for hop in hops {
            self.side(&mut hop.start);
            self.side(&mut hop.end);
        }
    }

    fn link(&self, link: &GraphLink) -> GraphLink {
        GraphLink {
            child: link.child.clone(),
            child_columns: self.columns(&link.child, &link.child_columns),
            parent: link.parent.clone(),
            parent_columns: self.columns(&link.parent, &link.parent_columns),
        }
    }

    fn path(&self, path: &mut JoinPath) {
        for step in &mut path.steps {
            step.link = self.link(&step.link);
        }
    }

    /// `node` and its children; the entity's key as its column.
    fn node(&self, node: &mut PqlNode) {
        if let NodeKind::Key { key } = &node.kind {
            let table = key.table.clone();
            if let [column] = self.columns(&table, &key.columns).as_slice() {
                let column = column.clone();
                node.kind = NodeKind::Column {
                    column: ColumnRef { table, column },
                };
            }
            return;
        }
        match &mut node.kind {
            NodeKind::Join {
                target,
                lhs_key,
                rhs_key,
                hops,
            } => {
                self.side(lhs_key);
                self.side(rhs_key);
                self.hops(hops);
                self.node(target);
            }
            NodeKind::Aggregation { target, dated, .. } => {
                if let Dated::Row(hops) | Dated::Route(_, hops) = dated {
                    self.hops(hops);
                }
                self.node(target);
            }
            NodeKind::Condition { target, value, .. } => {
                self.node(target);
                self.node(value);
            }
            NodeKind::Logical { left, right, .. } => {
                self.node(left);
                if let Some(right) = right {
                    self.node(right);
                }
            }
            NodeKind::Filter { target, condition } => {
                self.node(target);
                self.node(condition);
            }
            NodeKind::Column { .. } | NodeKind::Key { .. } | NodeKind::Constant { .. } => {}
        }
    }

    fn query(&self, query: &mut CheckedQuery) {
        for part in [
            Some(&mut query.entity),
            Some(&mut query.target),
            query.assuming.as_mut(),
            query.entity_ids.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            self.node(part);
        }
    }

    /// `plan`'s paths and references; its clocks hold the engine's keys
    /// already ([`clocks`]).
    fn plan(&self, plan: &mut Plan) {
        for path in &mut plan.paths {
            self.path(path);
        }
        for reference in &mut plan.references {
            self.hops(&mut reference.hops);
            self.path(&mut reference.path);
        }
        for group in plan.tables.iter_mut().filter_map(|t| t.group.as_mut()) {
            self.group(group);
        }
    }

    /// `group`'s paths as the engine reads them: each link of a key of
    /// several columns by its hidden column.
    pub(crate) fn group(&self, group: &mut GroupPlan) {
        for path in &mut group.paths {
            self.path(path);
        }
    }
}

/// The table of a column's values, or of several columns' combinations,
/// the query predicts for, in the checked-query format, its definition
/// being the plan's.
fn value_entity(table: &parser::validator::values::ValueTable) -> Result<ValueEntity, CoreError> {
    Ok(ValueEntity {
        table: table.name.clone(),
        entity: table
            .entity
            .as_ref()
            .map(hop_key)
            .ok_or_else(|| internal("a table of values predicted for names no column"))?,
        parts: Vec::new(),
    })
}

/// The routes the validator asks for, as the planner finds them; the
/// first route the planner could not read, an internal error the run ends
/// with.
struct PlannedRoutes<'p> {
    planner: &'p sdm_plan::Planner,
    failed: std::cell::RefCell<Option<CoreError>>,
}

impl parser::Routes for PlannedRoutes<'_> {
    fn candidates(&self, home: &str, table: &str) -> Vec<Vec<parser::ast::JoinHop>> {
        self.planner
            .candidates(home, table)
            .iter()
            .map(|hops| hops.iter().map(parser_hop).collect())
            .collect()
    }

    fn most_links(&self) -> usize {
        sdm_plan::MOST_LINKS
    }
}

/// A key as the validator writes it, in the validated-query format.
fn hop_key(key: &parser::ast::HopKey) -> HopKey {
    HopKey {
        table: key.table.clone(),
        columns: key.columns.clone(),
    }
}

/// A hop as the validator writes it, in the validated-query format.
fn join_hop(hop: &parser::ast::JoinHop) -> JoinHop {
    JoinHop {
        start: hop_key(&hop.start),
        end: hop_key(&hop.end),
    }
}

/// A hop of the validated-query format, as the validator holds it.
fn parser_hop(hop: &JoinHop) -> parser::ast::JoinHop {
    let side = |key: &HopKey| parser::ast::HopKey {
        table: key.table.clone(),
        columns: key.columns.clone(),
    };
    parser::ast::JoinHop {
        start: side(&hop.start),
        end: side(&hop.end),
    }
}

/// The entity's node: its key, in declared order, under its filter where
/// the query filters it.
fn entity_node(query: &parser::ParsedQuery) -> Result<PqlNode, CoreError> {
    let mut entity = node(&query.entity_ast)?;
    let key = NodeKind::Key {
        key: hop_key(&query.entity_key),
    };
    match &mut entity.kind {
        NodeKind::Filter { target, .. } => target.kind = key,
        kind => *kind = key,
    }
    Ok(entity)
}

fn column_ref(name: &parser::schema::ColumnKey) -> ColumnRef {
    ColumnRef {
        table: name.table_name.clone(),
        column: name.col_name.clone(),
    }
}

fn window(range: &parser::dor::DateOffsetRange) -> Result<Window, CoreError> {
    let narrow = |v: i64| i32::try_from(v).map_err(|_| internal("a window past int32"));
    Ok(Window {
        start: range.start.map(narrow).transpose()?,
        end: narrow(range.end)?,
        unit: match range.unit {
            t::TimeUnit::Seconds => TimeUnit::Seconds,
            t::TimeUnit::Minutes => TimeUnit::Minutes,
            t::TimeUnit::Hours => TimeUnit::Hours,
            t::TimeUnit::Days => TimeUnit::Days,
            t::TimeUnit::Weeks => TimeUnit::Weeks,
            t::TimeUnit::Months => TimeUnit::Months,
        },
    })
}

/// The window `target`'s own aggregations span together, merged as
/// validation merges a node's windows ([`parser::dor::DateOffsetRange::merge_ranges`]),
/// leaving out the windows nested in their filters; none where it
/// aggregates nothing. Validation's merged `range` on the target holds the
/// nested windows too.
pub(crate) fn own_window(target: &PqlNode) -> Result<Option<Window>, CoreError> {
    fn own<'a>(node: &'a PqlNode, into: &mut Vec<&'a Window>) {
        match &node.kind {
            NodeKind::Aggregation { window, .. } => into.extend(window),
            _ => {
                for child in children(node) {
                    own(child, into);
                }
            }
        }
    }
    let mut windows = Vec::new();
    own(target, &mut windows);
    let mut merged: Option<parser::dor::DorRef> = None;
    for window in windows {
        let range = parser::dor::DateOffsetRange::from_i64(
            window.start.map(i64::from),
            i64::from(window.end),
            language_unit(window.unit),
        )
        .map_err(|_| internal("an aggregation's window does not read back"))?;
        merged = Some(match merged {
            None => range,
            Some(before) => parser::dor::DateOffsetRange::merge_ranges(&before, &range)
                .map_err(|_| internal("a target's windows do not merge"))?,
        });
    }
    merged
        .map(|range| self::window(&range.borrow()))
        .transpose()
}

/// Keep the longest fixed span and the longest calendar span, including
/// nested filters. Their order depends on the anchor. The validator's
/// merged range approximates a month as 30 days when units differ.
pub(crate) fn window_ends(node: &PqlNode) -> Vec<Offset> {
    let mut fixed: Option<Offset> = None;
    let mut calendar: Option<Offset> = None;
    walk(node, &mut |child| {
        if let NodeKind::Aggregation {
            window: Some(window),
            ..
        } = &child.kind
        {
            let end = Offset::of(window.end, window.unit);
            if end.fixed_nanos().is_some() {
                if fixed.is_none_or(|old| end.fixed_nanos() > old.fixed_nanos()) {
                    fixed = Some(end);
                }
            } else if calendar.is_none_or(|old| end.count > old.count) {
                calendar = Some(end);
            }
        }
    });
    // Past-only nested filters cannot lengthen a forward target.
    fixed
        .into_iter()
        .chain(calendar)
        .filter(|end| end.count > 0)
        .collect()
}

/// `unit` as the language holds it.
fn language_unit(unit: TimeUnit) -> t::TimeUnit {
    match unit {
        TimeUnit::Seconds => t::TimeUnit::Seconds,
        TimeUnit::Minutes => t::TimeUnit::Minutes,
        TimeUnit::Hours => t::TimeUnit::Hours,
        TimeUnit::Days => t::TimeUnit::Days,
        TimeUnit::Weeks => t::TimeUnit::Weeks,
        TimeUnit::Months => t::TimeUnit::Months,
    }
}

fn condition_op(op: t::Op) -> ConditionOp {
    match op {
        t::Op::Rel(t::RelOp::Eq) => ConditionOp::Eq,
        t::Op::Rel(t::RelOp::Neq) => ConditionOp::Ne,
        t::Op::Rel(t::RelOp::Lt) => ConditionOp::Lt,
        t::Op::Rel(t::RelOp::Leq) => ConditionOp::Le,
        t::Op::Rel(t::RelOp::Gt) => ConditionOp::Gt,
        t::Op::Rel(t::RelOp::Geq) => ConditionOp::Ge,
        t::Op::Member(t::MemberOp::In) => ConditionOp::In,
        t::Op::Member(t::MemberOp::IsIn) => ConditionOp::IsIn,
        t::Op::Str(t::StrOp::StartsWith) => ConditionOp::StartsWith,
        t::Op::Str(t::StrOp::EndsWith) => ConditionOp::EndsWith,
        t::Op::Str(t::StrOp::Contains) => ConditionOp::Contains,
        t::Op::Str(t::StrOp::NotContains) => ConditionOp::NotContains,
    }
}

fn aggregation(aggr: t::AggregationType) -> Aggregation {
    match aggr {
        t::AggregationType::Sum => Aggregation::Sum,
        t::AggregationType::Avg => Aggregation::Avg,
        t::AggregationType::Min => Aggregation::Min,
        t::AggregationType::Max => Aggregation::Max,
        t::AggregationType::Count => Aggregation::Count,
        t::AggregationType::CountDistinct => Aggregation::CountDistinct,
        t::AggregationType::First => Aggregation::First,
        t::AggregationType::Last => Aggregation::Last,
        t::AggregationType::ListDistinct => Aggregation::ListDistinct,
    }
}

fn boxed(n: &NodeRef) -> Result<Box<PqlNode>, CoreError> {
    node(n).map(Box::new)
}

/// A constant's literal: its text read as its type gives it.
fn literal(n: &NodeRef, value: &ConstValue) -> Result<PqlLiteral, CoreError> {
    let text = match value {
        ConstValue::List(items) => {
            return Ok(PqlLiteral::Array {
                items: items.iter().map(node).collect::<Result<_, _>>()?,
            });
        }
        ConstValue::Text(text) => text,
    };
    let read = ast::typed_value(n)
        // The reader's text may quote the constant, which is input.
        .map_err(|_| internal("a validated constant could not be read as its type"))?;
    Ok(match read {
        Literal::Null => PqlLiteral::Null,
        Literal::Bool(value) => PqlLiteral::Bool { value },
        Literal::Int(value) => PqlLiteral::Int {
            value: value.to_string(),
        },
        Literal::Float(_) => PqlLiteral::Float { text: text.clone() },
        Literal::Str(value) => PqlLiteral::String { value },
        Literal::Time(stamp) => PqlLiteral::Time {
            text: text.clone(),
            value: stamp.at.to_string(),
            offset: stamp.offset,
        },
        Literal::List(_) => return Err(internal("a list constant written as text")),
    })
}

/// One node of the parser's tree, in the validated-query format.
fn node(n: &NodeRef) -> Result<PqlNode, CoreError> {
    let borrowed = n.borrow();
    let base = &borrowed.base;
    let kind = match &borrowed.kind {
        Kind::Column { name, .. } => NodeKind::Column {
            column: column_ref(name),
        },
        Kind::Constant { value, .. } => NodeKind::Constant {
            literal: literal(n, value)?,
        },
        Kind::Condition {
            target,
            op,
            value,
            input_op,
        } => NodeKind::Condition {
            target: boxed(target)?,
            op: condition_op(*op),
            value: boxed(value)?,
            from_like: input_op.is_some(),
        },
        Kind::Logical { left, op, right } => NodeKind::Logical {
            op: match op {
                t::BoolOp::And => LogicalOp::And,
                t::BoolOp::Or => LogicalOp::Or,
                t::BoolOp::Not => LogicalOp::Not,
            },
            left: boxed(left)?,
            right: right.as_ref().map(boxed).transpose()?,
        },
        Kind::Filter { target, condition } => NodeKind::Filter {
            target: boxed(target)?,
            condition: boxed(condition)?,
        },
        Kind::Aggregation {
            target,
            aggr,
            aggr_time_range,
            time_col,
            dated,
            ..
        } => NodeKind::Aggregation {
            aggregation: aggregation(*aggr),
            target: boxed(target)?,
            window: aggr_time_range
                .as_ref()
                .map(|r| window(&r.borrow()))
                .transpose()?,
            time_column: time_col.as_ref().map(column_ref),
            dated: match dated {
                ast::Dated::Own => Dated::Own,
                ast::Dated::Row(hops) => Dated::Row(hops.iter().map(join_hop).collect()),
                ast::Dated::Route(hop, hops) => {
                    Dated::Route(*hop, hops.iter().map(join_hop).collect())
                }
            },
        },
        Kind::Join {
            rhs_target,
            lhs_key,
            rhs_key,
            hops,
        } => NodeKind::Join {
            target: boxed(rhs_target)?,
            lhs_key: hop_key(lhs_key),
            rhs_key: hop_key(rhs_key),
            hops: hops.iter().map(join_hop).collect(),
        },
    };
    Ok(PqlNode {
        dtype: base.dtype.map(|d| match d {
            ast::NodeDtype::Plain(d) => NodeType::Value(contract_dtype(d)),
            ast::NodeDtype::Array(d) => NodeType::Array(contract_dtype(d)),
        }),
        stype: base.stype.map(contract_stype),
        range: base
            .date_offset_range
            .as_ref()
            .map(|r| window(&r.borrow()))
            .transpose()?,
        span: base.location.and_then(|l| span(parser::Span::at(l))),
        kind,
    })
}

// --- What a validated query needs of a model ---------------------------------

/// A node's children, in the order the reference's tree gives them; an
/// array's elements are not children.
fn children(node: &PqlNode) -> Vec<&PqlNode> {
    match &node.kind {
        NodeKind::Column { .. } | NodeKind::Key { .. } | NodeKind::Constant { .. } => Vec::new(),
        NodeKind::Condition { target, value, .. } => vec![target, value],
        NodeKind::Logical { left, right, .. } => {
            std::iter::once(&**left).chain(right.as_deref()).collect()
        }
        NodeKind::Filter { target, condition } => vec![target, condition],
        NodeKind::Aggregation { target, .. } | NodeKind::Join { target, .. } => vec![target],
    }
}

fn walk<'a>(node: &'a PqlNode, visit: &mut impl FnMut(&'a PqlNode)) {
    visit(node);
    for child in children(node) {
        walk(child, visit);
    }
}

/// The earlier start and the later end of two spans.
fn merge(a: Span, b: Span) -> Span {
    let (start_row, start_col) = (a.start_row, a.start_col).min((b.start_row, b.start_col));
    let (end_row, end_col) = (a.end_row, a.end_col).max((b.end_row, b.end_col));
    Span {
        start_row,
        start_col,
        end_row,
        end_col,
    }
}

/// Where a node is: its own span merged with its children's.
fn location(node: &PqlNode) -> Option<Span> {
    children(node)
        .into_iter()
        .fold(node.span, |at, child| match (at, location(child)) {
            (Some(a), Some(b)) => Some(merge(a, b)),
            (a, b) => a.or(b),
        })
}

/// The node a join reaches, or the node itself.
fn through_join(node: &PqlNode) -> &PqlNode {
    match &node.kind {
        NodeKind::Join { target, .. } => target,
        _ => node,
    }
}

/// What `query` needs of a model, read off the validated query and
/// `plan`, its plan: the paths its aggregations follow and those its
/// columns of other tables are read along.
pub fn features(query: &CheckedQuery, plan: Option<&Plan>, schema: &SchemaGraph) -> QueryFeatures {
    let parts = [
        Some(&query.entity),
        Some(&query.target),
        query.assuming.as_ref(),
    ];
    let mut tables = BTreeSet::new();
    let mut follows_foreign_key = false;
    for part in parts.into_iter().flatten() {
        walk(part, &mut |n| match &n.kind {
            NodeKind::Column { column } => {
                tables.insert(column.table.clone());
            }
            NodeKind::Key { key } => {
                tables.insert(key.table.clone());
            }
            NodeKind::Join { .. } => follows_foreign_key = true,
            _ => {}
        });
    }
    let references = plan.map_or(&[][..], |p| &p.references[..]);
    // A column of another table is read through its links.
    follows_foreign_key |= !references.is_empty();
    // The tables a path passes through are read too, a group's parts' too.
    let paths = plan.map_or(&[][..], |p| &p.paths[..]);
    let parts = plan
        .into_iter()
        .flat_map(|p| &p.tables)
        .filter_map(|t| t.group.as_ref())
        .flat_map(|g| &g.paths);
    for path in paths
        .iter()
        .chain(references.iter().map(|r| &r.path))
        .chain(parts)
    {
        for link in path.links() {
            tables.insert(link.child.clone());
            tables.insert(link.parent.clone());
        }
    }
    let entity_column = match &query.entity.kind {
        NodeKind::Filter { target, .. } => target,
        _ => &query.entity,
    };
    // A table of a column's values stands for the table holding the column.
    let entity_table = match &entity_column.kind {
        NodeKind::Key {
            key: HopKey { table, .. },
        }
        | NodeKind::Column {
            column: ColumnRef { table, .. },
        } => query
            .value_entity
            .as_ref()
            .filter(|v| &v.table == table)
            .map_or_else(|| table.clone(), |v| v.entity.table.clone()),
        _ => String::new(),
    };
    let target = through_join(&query.target);
    QueryFeatures {
        tables,
        entity_table,
        follows_foreign_key,
        temporal_target: query.target.range.is_some(),
        derived_target: !matches!(target.kind, NodeKind::Column { .. }),
        entity_filter: matches!(query.entity.kind, NodeKind::Filter { .. }),
        counterfactual: query.assuming.is_some(),
        ranks_foreign_key: ranks_foreign_key(target, schema),
        num_forecasts: query.num_forecasts,
        target_span: location(&query.target),
    }
}

/// Whether `target` is a `LIST_DISTINCT` over a linked column that is not
/// its table's primary key.
fn ranks_foreign_key(target: &PqlNode, schema: &SchemaGraph) -> bool {
    let NodeKind::Aggregation {
        aggregation: Aggregation::ListDistinct,
        target: aggregated,
        ..
    } = &target.kind
    else {
        return false;
    };
    let column = match &aggregated.kind {
        NodeKind::Column { column } => column,
        NodeKind::Filter { target, .. } => match &target.kind {
            NodeKind::Column { column } => column,
            _ => return false,
        },
        _ => return false,
    };
    let Some(table) = schema.table(&column.table) else {
        return false;
    };
    if table.single_key() == Some(column.column.as_str()) {
        return false;
    }
    schema.is_linked(&column.table, &column.column)
}

/// A name as the query language spells it, in backticks where a bare name
/// cannot (a ranking's questions name the ranked table so), from
/// here, the one module that names the parser.
pub(crate) fn quote_name(name: &str) -> String {
    parser::names::quote_name(name)
}

/// The text a float class is spelled in, as the reference spells it: the
/// parser's float text, the shortest digits that read back to the double
/// ([`sdm_pql::float_repr`]). The payload and the answer's layout take it
/// from here, the one module that names the parser.
pub fn float_text(x: f64) -> String {
    parser::float_repr::float_repr(x)
}

/// A view definition's value too large to quote: its text would pass
/// [`sdm_pql::conversions::LONGEST_TEXT`], or its nesting, through the
/// aliases of collections inside themselves, the depth a quote follows.
/// Python wrote such a text or ran out of memory; it is refused by name
/// (J-10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooLarge;

/// How deep a quote follows a value: twice the nesting a definition may
/// have, for the collections met again inside themselves.
const QUOTE_DEPTH: usize = 2 * sdm_schema::view::yaml::MAX_DEPTH;

/// What a quote may still spend, and the nodes it is inside. Each value
/// spends the fewest characters it can be written in (a text its own,
/// a date ten), so a quote that runs out would be longer than the bound;
/// the text itself is then written up to the bound exactly
/// ([`parser::float_repr::Shown::repr_within`]).
struct Quote {
    budget: usize,
    open: Vec<sdm_schema::view::yaml::NodeId>,
    on_path: BTreeSet<sdm_schema::view::yaml::NodeId>,
}

impl Quote {
    fn new() -> Quote {
        Quote {
            budget: parser::conversions::LONGEST_TEXT,
            open: Vec::new(),
            on_path: BTreeSet::new(),
        }
    }

    fn spend(&mut self, cost: usize) -> Result<(), TooLarge> {
        self.budget = self.budget.checked_sub(cost).ok_or(TooLarge)?;
        Ok(())
    }
}

/// A node of a view definition, as the parser's text helpers take it: a
/// collection met again inside itself is Python's `[...]` or `{...}`.
fn shown(
    document: &sdm_schema::view::yaml::Document,
    node: sdm_schema::view::yaml::NodeId,
    quote: &mut Quote,
) -> Result<parser::float_repr::Shown, TooLarge> {
    use parser::float_repr::Shown;
    use sdm_schema::view::yaml::Value;
    let value = document.value(node);
    if quote.on_path.contains(&node) {
        quote.spend(1)?;
        return Ok(Shown::Recursive(!matches!(value, Value::Map(_))));
    }
    if quote.open.len() >= QUOTE_DEPTH {
        return Err(TooLarge);
    }
    quote.spend(match value {
        Value::Str(text) => text.chars().count(),
        Value::Int(n) => n.text().len(),
        Value::Date(_) => 10,
        Value::Timestamp(_) => 19,
        _ => 1,
    })?;
    quote.open.push(node);
    quote.on_path.insert(node);
    let shown = match value {
        Value::Null => Shown::None,
        Value::Bool(flag) => Shown::Bool(*flag),
        Value::Int(n) => Shown::Int(n.text().to_owned()),
        Value::Float(x) => Shown::Float(*x),
        Value::Str(text) => Shown::Text(text.clone()),
        Value::Date(date) => Shown::Date {
            year: date.year,
            month: date.month,
            day: date.day,
        },
        Value::Timestamp(moment) => Shown::DateTime {
            year: moment.date.year,
            month: moment.date.month,
            day: moment.date.day,
            hour: moment.hour,
            minute: moment.minute,
            second: moment.second,
            microsecond: moment.microsecond,
            offset: moment.offset,
        },
        Value::Seq(items) => Shown::List(
            items
                .iter()
                .map(|n| shown(document, *n, quote))
                .collect::<Result<_, _>>()?,
        ),
        Value::Map(pairs) => Shown::Dict(
            pairs
                .iter()
                .map(|(k, v)| Ok((shown(document, *k, quote)?, shown(document, *v, quote)?)))
                .collect::<Result<_, _>>()?,
        ),
    };
    quote.open.pop();
    quote.on_path.remove(&node);
    Ok(shown)
}

/// The text the old client's messages quote a view definition's value by,
/// Python's `repr` of what PyYAML made of it ([`sdm_pql::float_repr`]),
/// from here, the one module that names the parser.
pub(crate) fn value_repr(
    document: &sdm_schema::view::yaml::Document,
    node: sdm_schema::view::yaml::NodeId,
) -> Result<String, TooLarge> {
    shown(document, node, &mut Quote::new())?
        .repr_within(parser::conversions::LONGEST_TEXT)
        .ok_or(TooLarge)
}

/// Python's `str` of a view definition's value, as the old client wrote
/// it into a message or a parameter's default.
pub(crate) fn value_text(
    document: &sdm_schema::view::yaml::Document,
    node: sdm_schema::view::yaml::NodeId,
) -> Result<String, TooLarge> {
    shown(document, node, &mut Quote::new())?
        .text_within(parser::conversions::LONGEST_TEXT)
        .ok_or(TooLarge)
}

/// Python's `repr` of a text, as the old client quotes a piece of an
/// expression or a name.
pub(crate) fn text_repr(text: &str) -> String {
    parser::float_repr::text_repr(text)
}

/// How a view definition's YAML is read: Python's limit on an integer's
/// digits, from the parser.
pub fn yaml_rules() -> sdm_schema::view::yaml::Rules {
    sdm_schema::view::yaml::Rules {
        most_digits: parser::conversions::MAX_STR_DIGITS,
        day_ordinal: parser::conversions::day_ordinal,
    }
}

/// Python's white space (`str.isspace`), the parser's one rule of it,
/// which the data layer's view checks read text by.
pub fn is_space(c: char) -> bool {
    parser::syntax::is_space(c)
}

/// `date.isoformat` of a view definition's date, from the parser's one
/// writer of it.
pub(crate) fn date_iso(date: &sdm_schema::view::yaml::Date) -> String {
    parser::conversions::date_iso(date.year, date.month, date.day)
}

/// `datetime.isoformat(separator)` of a view definition's date and time,
/// from the parser's one writer of it.
pub(crate) fn datetime_iso(moment: &sdm_schema::view::yaml::Timestamp, separator: char) -> String {
    parser::conversions::datetime_iso(
        (moment.date.year, moment.date.month, moment.date.day),
        parser::conversions::Clock {
            hour: moment.hour,
            minute: moment.minute,
            second: moment.second,
            microsecond: moment.microsecond,
        },
        moment.offset.map(|seconds| i64::from(seconds) * 1_000_000),
        separator,
    )
}

/// The conversions of a parameter's default, as the old client's Python
/// made them ([`sdm_pql::conversions`]): `text.strip`, `str(int(text))`,
/// `format(Decimal(text), 'f')`, and the ISO readers and writers.
pub(crate) mod conversions {
    pub(crate) use sdm_pql::conversions::{
        Unconverted, date_text, datetime_text, decimal_text, int_text, not_an_integer_text, strip,
        too_many_digits_text,
    };
}

// Compare string literals using PQL's lexer and decoder, not JSON's escape rules.
// Original text remains in session state and on the model wire.
pub(crate) fn explained_query(text: &str) -> Option<&str> {
    let (_, explain, query) = sdm_pql::visitor::query_prefix(text);
    explain.then_some(query)
}

pub(crate) fn explanation_outputs(
    query: &str,
    kind: &str,
    outputs: Option<Vec<String>>,
) -> Option<Vec<String>> {
    if explained_query(query).is_none() || outputs.as_ref().is_some_and(Vec::is_empty) {
        // Explicitly empty outputs must reach normal admission unchanged.
        return outputs;
    }
    let mut fields = outputs.unwrap_or_else(|| {
        sdm_request::predict::default_outputs(kind)
            .iter()
            .map(|v| (*v).into())
            .collect()
    });
    if !fields.iter().any(|v| v == "explanation") {
        fields.push("explanation".into());
    }
    Some(fields)
}

pub(crate) fn canonical_query(text: &str) -> String {
    let text = explained_query(text).unwrap_or(text);
    let chars: Vec<char> = text.chars().collect();
    let Ok(tokens) = sdm_pql::lexer::tokenize(&chars) else {
        return text.to_owned();
    };
    let mut lines = vec![0];
    for (at, ch) in chars.iter().enumerate() {
        if *ch == '\n' {
            lines.push(at + 1);
        }
    }
    let mut result = String::new();
    let mut last = 0;
    for token in tokens {
        if token.kind != sdm_pql::lexer::Kind::Str {
            continue;
        }
        let start = lines[token.line - 1] + token.column;
        let end = start + token.text.chars().count();
        let inner = &token.text[1..token.text.len() - 1];
        if let Ok(value) = sdm_pql::escapes::unescape(inner) {
            result.extend(chars[last..start].iter());
            result.push_str(&serde_json::to_string(&value).expect("string serialization"));
            last = end;
        }
    }
    result.extend(chars[last..].iter());
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdm_contract::ErrorCode;
    use sdm_contract::facts::PlatformFacts;
    use sdm_engine::time::UnknownZone;

    #[test]
    fn the_validator_knows_a_table_of_values_by_the_contract_s_name() {
        let name = names::value_table("orders", "item");
        assert!(parser::names::is_value_table(&name));
        assert!(!parser::names::is_value_table("orders"));
    }

    #[test]
    fn a_diagnostic_names_a_folded_key_by_its_columns() {
        // Registered in the CHANGELOG: the query's diagnostics name a key
        // of several columns by its columns, as run errors already did.
        let key = names::folded_key(&["a".into(), "b".into()]);
        let response = parser::ValidationResponse {
            errors: vec![parser::ValidationError::new(
                "title",
                format!("a message about t.{key}"),
                "PQL_SCHEMA_UNKNOWN_COLUMN",
                None,
            )],
            ..Default::default()
        };
        assert_eq!(
            diagnostics(&response)[0].message,
            "a message about t.(a, b)"
        );
    }

    /// Zones that hold only New York, from `jiff`'s bundled database.
    struct NewYork;

    impl Zones for NewYork {
        fn zone(&self, name: &str) -> Result<jiff::tz::TimeZone, UnknownZone> {
            if name != "America/New_York" {
                return Err(UnknownZone);
            }
            jiff::tz::TimeZone::posix("EST5EDT,M3.2.0,M11.1.0").map_err(|_| UnknownZone)
        }
    }

    fn facts(micros: i64, local_zone: Option<LocalZone>) -> HostFacts {
        HostFacts {
            now: Scalar::Timestamp {
                unit: Unit::Us,
                zone: Some("UTC".into()),
                value: micros,
            },
            local_zone,
            zone_roots: vec![],
            platform: PlatformFacts {
                os: "linux".into(),
                strftime_pads_year: false,
            },
            date_literal_range: None,
            memory: None,
        }
    }

    #[test]
    fn the_year_is_the_clock_in_the_local_zone() {
        // 2027-01-01T04:30Z is 2026-12-31T23:30 in New York.
        let new_year = 1_798_777_800_000_000;
        let iana = Some(LocalZone::Iana("America/New_York".into()));
        let posix = Some(LocalZone::Posix("EST5EDT,M3.2.0,M11.1.0".into()));
        assert_eq!(local_year(&facts(new_year, None), &NewYork).unwrap(), 2027);
        assert_eq!(local_year(&facts(new_year, iana), &NewYork).unwrap(), 2026);
        assert_eq!(local_year(&facts(new_year, posix), &NewYork).unwrap(), 2026);
        let unknown = Some(LocalZone::Iana("Mars/Olympus".into()));
        let refused = local_year(&facts(new_year, unknown), &NewYork).unwrap_err();
        assert_eq!(refused.fields["field"], Detail::text("facts.local_zone"));
        assert!(local_year(&facts(i64::MIN, None), &NewYork).is_err());
    }

    /// Carried row U1: a day-first literal read before the error a
    /// query then ends with (a packed literal, a two-digit year the run's
    /// zone cannot place) keeps its warning; one read after it is never
    /// read, as the reference's reader stops there too.
    #[test]
    fn a_day_first_literal_read_before_an_error_keeps_its_warning() {
        let held: sdm_contract::ops::HeldSchema = serde_json::from_value(serde_json::json!({
            "tables": [{"name": "t", "source": {"source": ["t"]}, "columns": [
                {"name": "id", "dtype": "int", "stype": "ID", "stype_before_key": null},
                {"name": "c", "dtype": "int", "stype": "categorical", "stype_before_key": null},
                {"name": "ts", "dtype": "time", "stype": "timestamp", "stype_before_key": null}],
             "primary_key": ["id"], "time_column": "ts"}],
            "links": [],
        }))
        .unwrap();
        let schema = sdm_schema::graph::from_held(&held).unwrap();
        let profile = Profile::resolve(&sdm_contract::ops::ProfileSpec {
            name: sdm_contract::ops::ProfileName::Relational,
            model: None,
            capabilities: Default::default(),
        });
        let known = facts(1_767_225_600_000_000, None);
        let unknown = facts(
            1_767_225_600_000_000,
            Some(LocalZone::Iana("Mars/Olympus".into())),
        );
        for (query, facts, rule, warned) in [
            (
                "PREDICT t.c FOR EACH t.id WHERE t.ts > 13/01/2024 AND t.ts < 20240101-01-01",
                &known,
                Some("date_literal_packed"),
                1,
            ),
            (
                "PREDICT t.c FOR EACH t.id WHERE t.ts > 13/01/2024 AND t.ts > 14/01/2024 \
                 AND t.ts < 20240101-01-01",
                &known,
                Some("date_literal_packed"),
                2,
            ),
            (
                "PREDICT t.c FOR EACH t.id WHERE t.ts > 20240101-01-01 AND t.ts < 13/01/2024",
                &known,
                Some("date_literal_packed"),
                0,
            ),
            (
                "PREDICT t.c FOR EACH t.id WHERE t.ts > 13/01/2024 AND t.ts < 1/2/76",
                &unknown,
                None,
                1,
            ),
        ] {
            let (outcome, warnings) =
                validate_warned(query, &schema, &profile, facts, &NewYork, false);
            let err = outcome.expect_err(query);
            assert_eq!(err.code, ErrorCode::InvalidRequest, "{query}");
            match rule {
                Some(rule) => assert_eq!(err.fields["rule"], Detail::text(rule), "{query}"),
                None => assert_eq!(err.fields["field"], Detail::text("facts.local_zone")),
            }
            assert_eq!(warnings.len(), warned, "{query}");
            assert!(
                warnings.iter().all(|w| w.code == DATE_LITERAL_DAY_FIRST),
                "{query}"
            );
            // `validate` ends with the same error.
            let plain = validate(query, &schema, &profile, facts, &NewYork).unwrap_err();
            assert_eq!(plain, err, "{query}");
        }
    }
}
