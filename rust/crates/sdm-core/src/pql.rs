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

use std::collections::BTreeSet;

use sdm_contract::facts::LocalZone;
use sdm_contract::graph::SchemaGraph;
use sdm_contract::names;
use sdm_contract::ops::{
    ColumnRef, Dtype, PqlDiagnostic, PqlRemedy, QueryColumns, QueryFacts, QueryValidation,
    Severity, Span, Stype,
};
use sdm_contract::pql::{
    Aggregation, ConditionOp, EntityClause, Link, LogicalOp, NamedLink, NodeKind, NodeType,
    PqlLiteral, PqlNode, ProblemType, QueryMode, TimeUnit, ValidatedQuery, ValueTable, Window,
};
use sdm_contract::{
    CoreError, CoreWarning, Detail, HostFacts, Scalar, Sentence, Unit, WarningCode,
};
use sdm_engine::time::{Instant, Zones};
use sdm_pql as parser;
use sdm_pql::ast::{self, ConstValue, Kind, NodeRef};
use sdm_pql::literal::Literal;
use sdm_pql::types as t;
use sdm_pql::validator::join::Followed;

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
    pub query: Option<ValidatedQuery>,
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
    /// For each aggregation whose table reaches the entity's by more than
    /// one route, or only through a parent the two share, every route
    /// found, in the validator's order ([`routes`]): a run that gathers
    /// labels chooses among them and says which.
    pub routes: Vec<RouteChoice>,
    /// Where the entity names a link that an aggregation does not follow,
    /// the warning a run that gathers labels gives for each such
    /// aggregation ([`routes`]).
    pub link_warnings: Vec<CoreWarning>,
}

/// The routes by which an aggregated table reaches the entity's, when there
/// is more than one or the one meets the entity at a shared parent: every
/// route found, in the order the validator gives them
/// ([`parser::validator::join::JoinValidator::routes`]), the first the one
/// the validated query carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteChoice {
    pub routes: Vec<Route>,
}

/// One route of a [`RouteChoice`], as the validated query carries it: its
/// links in the order walked from the aggregated table, and whether each
/// is walked up, from the table its column is in to the table it points at
/// (`routes-in-any-direction.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub links: Vec<Link>,
    pub up: Vec<bool>,
}

impl Route {
    /// How many links the whole route follows.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Whether the route follows no link.
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// How many steps the route takes, a pass through a table of values,
    /// up into it and straight down out of it, counted as one, as the
    /// validator counts it.
    pub fn steps_len(&self) -> usize {
        let mut steps = 0;
        let mut at = 0;
        while at < self.links.len() {
            let through = self.up[at]
                && names::is_value_table(&self.links[at].to.table)
                && self.up.get(at + 1) == Some(&false)
                && self.links[at + 1].to.table == self.links[at].to.table;
            steps += 1;
            at += if through { 2 } else { 1 };
        }
        steps
    }

    /// Whether the route walks any link down.
    pub fn turns(&self) -> bool {
        self.up.iter().any(|up| !up)
    }

    /// The parent the aggregated rows and the entity's share, for a route
    /// going up then down; none otherwise.
    pub fn shared_parent(&self) -> Option<&str> {
        let turn = self.up.iter().position(|up| !up)?;
        let shaped = turn > 0 && self.up[turn..].iter().all(|up| !up);
        shaped.then(|| self.links[turn].to.table.as_str())
    }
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
            routes: Vec::new(),
            link_warnings: Vec::new(),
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
        let features = features(query, schema);
        Some(QueryFacts {
            columns: match (&query.entity.kind, &query.target.kind) {
                (NodeKind::Column { column: entity }, NodeKind::Column { column: target }) => {
                    schema
                        .table(&target.table)
                        .and_then(|table| table.column(&target.column))
                        .map(|column| {
                            Box::new(QueryColumns {
                                entity: entity.clone(),
                                target: target.clone(),
                                target_stype: column.stype,
                            })
                        })
                }
                _ => None,
            },
            entity_table: features.entity_table,
            problem_type: query.problem_type,
            windowed: features.temporal_target,
            num_forecasts: query.num_forecasts,
            text: None,
        })
    }
}

/// Validates `query` against `schema` for `profile`.
///
/// Everything runs on the adapter's stack ([`on_adapter_stack`]): parsing,
/// resolving, building the answer and dropping the trees, so a query as
/// deep as the parser takes is answered and freed on a caller's thread of
/// any size.
pub fn validate(
    query: &str,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<(QueryValidation, Vec<CoreWarning>), CoreError> {
    let (validation, warnings) = validate_warned(query, schema, profile, facts, zones);
    validation.map(|validation| (validation, warnings))
}

/// [`validate`], with D4's warnings for the day-first literals read beside
/// the outcome, whether the query was answered or the run ends with an
/// error (a packed literal, a two-digit year the run's zone cannot place):
/// the literals read before the error keep their warnings, as the
/// reference's reader gives each as it reads it (carried row U1).
pub fn validate_warned(
    query: &str,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> (Result<QueryValidation, CoreError>, Vec<CoreWarning>) {
    // Each key of several columns folded into its one column, as a run reads
    // the schema (`composite-keys.md`).
    let schema = &sdm_schema::graph::folded(schema);
    on_adapter_stack(|| {
        let resolved = resolve_here(query, schema, profile, facts, zones);
        match resolved {
            Ok(validation) => (Ok(validation.to_result(schema)), validation.warnings),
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
    query: &str,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Validation, CoreError> {
    let schema = &sdm_schema::graph::folded(schema);
    on_adapter_stack(|| resolve_here(query, schema, profile, facts, zones).map_err(|h| *h.error))
}

fn resolve_here(
    query: &str,
    schema: &SchemaGraph,
    profile: &Profile,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Validation, Halted> {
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
    let definition = schema_definition(schema).map_err(halted)?;
    let validated = match parser::resolve(parsed, &definition, mode, permits) {
        parser::Resolved::Accepted(validated) => validated,
        parser::Resolved::Refused(response) => {
            return Ok(Validation::refused(
                with_link_remedy(diagnostics(&response), schema),
                warnings,
            ));
        }
    };
    let query = validated_query(&validated).map_err(halted)?;
    let mut found = diagnostics(&validated.validation_response);
    let refusals = check_capabilities(&features(&query, schema), profile);
    if refusals.is_empty() {
        // A query rewritten onto a table of a column's values is written
        // back, planned in steps and quoted as the caller wrote it; its
        // routes are found in the schema the tables were added to.
        let written = parser::ValidatedQuery {
            query: validated
                .asked
                .as_deref()
                .unwrap_or(&validated.query)
                .clone(),
            ..validated.clone()
        };
        let steps = per_step(&written).map_err(halted)?;
        let (routes, link_warnings) =
            routes(&query, validated.schema.as_deref().unwrap_or(&definition));
        return Ok(Validation {
            diagnostics: found,
            query: Some(query),
            text: Some(written.query.to_string_with(false, false)),
            warnings,
            steps,
            ranking: per_candidate(&written),
            entity_filter: entity_filter(&written),
            routes,
            link_warnings,
        });
    }
    let later = found.split_off(found.iter().take_while(|d| is_error(d)).count());
    found.extend(refusals);
    found.extend(later);
    Ok(Validation::refused(
        with_link_remedy(found, schema),
        warnings,
    ))
}

/// What the query validator permits of a model with `can`.
fn permits(can: &crate::profiles::Capabilities) -> parser::Permits {
    parser::Permits {
        key_columns: can.key_columns_in_filters,
        timestamp_columns: can.timestamp_columns_in_filters,
        static_multilabel: can.static_multilabel,
        multilabel: can.multilabel,
        static_link_prediction: can.static_link_prediction,
        implicit_joins: can.implicit_joins,
        text_order: can.text_order,
        any_column_in_filters: can.any_column_in_filters,
        first_last_count_distinct: can.first_last_count_distinct,
        non_numeric_aggregation: can.non_numeric_aggregation,
        list_distinct_anywhere: can.list_distinct_anywhere,
        nested_aggregation: can.nested_aggregation,
        key_references: can.key_references,
        long_entity_lists: can.long_entity_lists,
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
    aggr: &'static str,
    target: String,
    start: i128,
    end: i128,
    unit: &'static str,
    entity: String,
}

impl ForecastPlan {
    /// Step `step`'s regression (from 1): the same aggregation of what it
    /// aggregates, filter and all, its window moved along by `step - 1`
    /// times its span, and the same entity clause, filter and all.
    pub fn step(&self, step: u64) -> String {
        let span = self.end - self.start;
        let moved = i128::from(step.saturating_sub(1)) * span;
        format!(
            "{}PREDICT {}({}, {}, {}, {}) {}",
            if self.explain { "EXPLAIN " } else { "" },
            self.aggr,
            self.target,
            self.start + moved,
            self.end + moved,
            self.unit,
            self.entity,
        )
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
    let aggregation = validated
        .get_final_target_aggregation()
        .ok_or_else(|| sdm_engine::not_yet("problem_type"))?;
    let (aggr, target) = match &aggregation.borrow().kind {
        Kind::Aggregation { aggr, target, .. } => (aggr.value(), ast::to_string(target)),
        _ => return Err(internal("a final aggregation is not an aggregation")),
    };
    let window = ast::date_offset_range(&aggregation)
        .ok_or_else(|| internal("a forecast's aggregation has no window"))?;
    let window = window.borrow();
    let start = i128::from(
        window
            .start
            .ok_or_else(|| internal("a forecast's window has no start"))?,
    );
    let count = query
        .num_forecasts
        .to_i64()
        .map_or(u64::MAX, |n| u64::try_from(n).unwrap_or(0));
    Ok(Some(ForecastPlan {
        explain: query.explain,
        count,
        aggr,
        target,
        start,
        end: i128::from(window.end),
        unit: window.unit.value(),
        entity: query.render_entity(false),
    }))
}

/// A ranking as the client's `_per_candidate` asks it: what every
/// candidate's binary question is written from, read off the validated
/// query; nothing is refused here, the core refusing in the client's order
/// what the client refuses as it writes the questions
/// (`sdm_request::ranking`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankingPlan {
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
            let Kind::Aggregation { target, .. } = &aggregation.borrow().kind else {
                return None;
            };
            let text = ast::to_string(target);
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
            let window = ast::date_offset_range(&aggregation).map(|window| {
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
                window,
                entity: format!("{} {}", query.for_each, ast::to_string(&query.entity_ast)),
            })
        });
    Some(RankingPlan { top_k, ranked })
}

/// The entity filter's condition as the reference writes it
/// (`str(query.entity_ast.condition)`), when the entity is filtered.
fn entity_filter(validated: &parser::ValidatedQuery) -> Option<String> {
    match &validated.query.entity_ast.borrow().kind {
        Kind::Filter { condition, .. } => Some(ast::to_string(condition)),
        _ => None,
    }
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

/// The validator's schema of `schema`, folded: every link is of one
/// column, and one that is not is the core's own fault.
fn schema_definition(schema: &SchemaGraph) -> Result<parser::SchemaDefinition, CoreError> {
    use parser::schema::{Column, ColumnKey, TableDefinition};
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
                        dtype: parser_dtype(c.dtype),
                    })
                    .collect();
                let definition = TableDefinition {
                    cols,
                    pkey: table.single_key().map(str::to_owned),
                    time_col: name(&table.time_column),
                    end_time_col: name(&table.end_time_column),
                    values_of: None,
                };
                (table.name.clone(), definition)
            })
            .collect(),
        links: schema
            .links
            .iter()
            .map(|link| {
                let (child, parent) = link.single().ok_or_else(|| {
                    internal("a link of several columns reached the validator unfolded")
                })?;
                Ok(parser::schema::Link {
                    from: ColumnKey::new(&link.child, child),
                    to: ColumnKey::new(&link.parent, parent),
                })
            })
            .collect::<Result<_, CoreError>>()?,
        left_out: schema
            .left_out
            .iter()
            .map(|l| parser::schema::LeftOut {
                table: l.table.clone(),
                column: l.column.clone(),
                dtype: l.dtype.clone(),
            })
            .collect(),
        value_tables: schema
            .value_tables
            .iter()
            .map(|t| parser::schema::ValueTableDefinition {
                name: t.name.clone(),
                key: t.key.clone(),
                columns: t
                    .columns
                    .iter()
                    .map(|c| ColumnKey::new(&c.table, &c.column))
                    .collect(),
            })
            .collect(),
        naming: parser::schema::Naming {
            value_table: names::value_table,
            rows: names::VALUE_ROWS,
            first: names::VALUE_FIRST,
        },
    })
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

/// For each aggregation of `query` whose table reaches the entity's by more
/// than one route of links, or only through a parent the two share, every
/// route found, in the validator's order; where the entity names a link
/// ([`ValidatedQuery::link`]), each route ends with it. And the warning of
/// each aggregation that does not follow that link.
fn routes(
    query: &ValidatedQuery,
    schema: &parser::SchemaDefinition,
) -> (Vec<RouteChoice>, Vec<CoreWarning>) {
    let named = query.link.as_ref().map(|l| parser::schema::Link {
        from: parser::schema::ColumnKey::new(&l.from.table, &l.from.column),
        to: parser::schema::ColumnKey::new(&l.to.table, &l.to.column),
    });
    let joins = parser::validator::join::JoinValidator::with_link(schema, named);
    let mut choices: Vec<RouteChoice> = Vec::new();
    let mut warnings: Vec<CoreWarning> = Vec::new();
    // Whether an aggregation follows the link the entity names.
    let mut used = false;
    for part in [
        Some(&query.entity),
        Some(&query.target),
        query.assuming.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        walk(part, &mut |node| {
            let NodeKind::Aggregation { route, target, .. } = &node.kind else {
                return;
            };
            if route.is_empty() {
                return;
            }
            // The aggregated table, and the entity's: where the route,
            // walked from it, ends.
            let Some(aggregated) = aggregated_table(target) else {
                return;
            };
            let entity = route_end(aggregated, route);
            let (found, followed) = joins.entity_routes(aggregated, &entity);
            used |= followed == Followed::Named;
            if let (Some(named), Followed::NotFollowed) = (query.link.as_ref(), followed) {
                let warning = link_warning(Sentence::RouteLinkNotFollowed, named)
                    .with_field("aggregated", Detail::text(aggregated));
                if !warnings.contains(&warning) {
                    warnings.push(warning);
                }
            }
            // A route that walks a link down is always said, as is a
            // choice among several.
            if found.len() < 2 && found.iter().all(|r| r.up.iter().all(|up| *up)) {
                return;
            }
            let choice = RouteChoice {
                routes: found
                    .iter()
                    .map(|r| Route {
                        links: r.links.iter().map(link).collect(),
                        up: r.up.clone(),
                    })
                    .collect(),
            };
            if !choices.contains(&choice) {
                choices.push(choice);
            }
        });
    }
    if let Some(named) = query.link.as_ref()
        && !used
        && warnings.is_empty()
    {
        warnings.push(link_warning(Sentence::RouteLinkNotUsed, named));
    }
    (choices, warnings)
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

/// The table `route` ends at, walked from `start`: a link leaving the
/// table reached is walked up, one arriving at it down.
pub(crate) fn route_end(start: &str, route: &[Link]) -> String {
    let mut at = start.to_string();
    for link in route {
        at = if link.from.table == at {
            link.to.table.clone()
        } else {
            link.from.table.clone()
        };
    }
    at
}

/// Whether each link of `route` is walked up, walked from `start`.
pub(crate) fn route_directions(start: &str, route: &[Link]) -> Vec<bool> {
    let mut at = start.to_string();
    route
        .iter()
        .map(|link| {
            let up = link.from.table == at;
            at = if up {
                link.to.table.clone()
            } else {
                link.from.table.clone()
            };
            up
        })
        .collect()
}

/// The warning `sentence` that the link the entity names, `named`, is not
/// followed: nothing the query reads goes through it
/// ([`Sentence::RouteLinkNotUsed`]), or an aggregated table reaches no row
/// of the table it leaves ([`Sentence::RouteLinkNotFollowed`], whose
/// caller names that table).
fn link_warning(sentence: Sentence, named: &NamedLink) -> CoreWarning {
    let message = match sentence {
        Sentence::RouteLinkNotUsed => {
            "the query reads nothing through the link the entity names, so it does not apply"
        }
        _ => {
            "the aggregated table does not reach the table the entity's link leaves, so the link \
             is not followed"
        }
    };
    CoreWarning::new(sentence, message).with_fields([
        (
            "link",
            Detail::text(format!("{}.{}", named.from.table, named.from.column)),
        ),
        ("linking", Detail::text(&named.from.table)),
        ("entity", Detail::text(&named.to.table)),
        ("key", Detail::text(&named.to.column)),
    ])
}

/// `found`, the first refusal of a link that is not unique given how to
/// keep one of the links in the caller's schema: the pair of tables the
/// refusals name, among those one table reaches another by more than one
/// column, or the only such pair; nothing where none can be named.
fn with_link_remedy(mut found: Vec<PqlDiagnostic>, schema: &SchemaGraph) -> Vec<PqlDiagnostic> {
    let Some(at) = found
        .iter()
        .position(|d| is_error(d) && d.message.contains("is not unique"))
    else {
        return found;
    };
    let reasons: Vec<&str> = found
        .iter()
        .filter(|d| is_error(d))
        .map(|d| d.message.as_str())
        .collect();
    let reasons = reasons.join("; ");
    // Each pair of tables, in the order its first link is held, and the
    // columns through which one reaches the other.
    let mut ways: Vec<((&str, &str), Vec<&str>)> = Vec::new();
    for link in &schema.links {
        // The caller's relationships: links of one column, not the links
        // between keys of several the schema folds into one.
        let Some((column, _)) = link
            .single()
            .filter(|(column, _)| !column.starts_with(names::FOLDED_PREFIX))
        else {
            continue;
        };
        let pair = (link.child.as_str(), link.parent.as_str());
        match ways.iter_mut().find(|(held, _)| *held == pair) {
            Some((_, columns)) => columns.push(column),
            None => ways.push((pair, vec![column])),
        }
    }
    let ambiguous: Vec<((&str, &str), Vec<&str>)> = ways
        .into_iter()
        .filter(|(_, columns)| columns.len() > 1)
        .map(|(pair, mut columns)| {
            columns.sort_unstable();
            (pair, columns)
        })
        .collect();
    let crossed: Vec<&((&str, &str), Vec<&str>)> = ambiguous
        .iter()
        .filter(|((source, target), _)| {
            reasons.contains(&format!("table {source} "))
                && reasons.contains(&format!("table {target} "))
        })
        .collect();
    if ambiguous.is_empty() || (ambiguous.len() > 1 && crossed.is_empty()) {
        return found;
    }
    let chosen = if crossed.is_empty() {
        ambiguous.iter().collect::<Vec<_>>()
    } else {
        crossed
    };
    let Some(((source, target), columns)) = chosen.into_iter().min() else {
        return found;
    };
    let texts = |names: &[&str]| {
        Detail::List(
            names
                .iter()
                .map(|n| Scalar::Utf8((*n).to_owned()))
                .collect(),
        )
    };
    found[at].remedy = Some(PqlRemedy {
        sentence: Sentence::LinkAmbiguousRemedy,
        fields: [
            ("source_table", Detail::text(*source)),
            ("target_table", Detail::text(*target)),
            ("columns", texts(columns)),
            ("kept", Detail::text(columns[0])),
            ("others", texts(&columns[1..])),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect(),
    });
    found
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
        remedy: None,
    });
    let warnings = response.warnings.iter().map(|w| PqlDiagnostic {
        code: w.code.to_owned(),
        message: names::shown(&w.message),
        severity: Severity::Warning,
        span: span(w.span),
        remedy: None,
    });
    errors.chain(warnings).collect()
}

// --- The validated query -----------------------------------------------------

fn validated_query(validated: &parser::ValidatedQuery) -> Result<ValidatedQuery, CoreError> {
    let q = &validated.query;
    let optional = |n: &Option<NodeRef>| n.as_ref().map(node).transpose();
    Ok(ValidatedQuery {
        entity: node(&q.entity_ast)?,
        target: node(&q.target_ast)?,
        assuming: optional(&q.whatif_ast)?,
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
        values: validated
            .values
            .iter()
            .map(value_table)
            .collect::<Result<_, _>>()?,
        link: validated.link.as_deref().map(named_link).transpose()?,
    })
}

/// A table of a column's values, in the validated-query format.
fn value_table(table: &parser::validator::values::ValueTable) -> Result<ValueTable, CoreError> {
    Ok(ValueTable {
        name: table.name.clone(),
        key: table.key.clone(),
        columns: table.columns.iter().map(column_ref).collect(),
        entity: table.entity.as_ref().map(column_ref),
        member: table.member.as_ref().map(node).transpose()?,
        lifted: table.lifted.iter().map(column_ref).collect(),
    })
}

/// A link named as the entity, in the validated-query format.
fn named_link(named: &parser::validator::links::NamedLink) -> Result<NamedLink, CoreError> {
    Ok(NamedLink {
        from: column_ref(&named.link.from),
        to: column_ref(&named.link.to),
        member: named.member.as_ref().map(node).transpose()?,
        lifted: named.lifted.iter().map(column_ref).collect(),
    })
}

/// The parser holds a column's table and column apart, as the contract
/// does, so neither is ever split on a dot.
/// A validator's link, in the validated-query format.
fn link(link: &parser::schema::Link) -> Link {
    Link {
        from: column_ref(&link.from),
        to: column_ref(&link.to),
    }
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
            route,
            time_col,
        } => NodeKind::Aggregation {
            aggregation: aggregation(*aggr),
            target: boxed(target)?,
            window: aggr_time_range
                .as_ref()
                .map(|r| window(&r.borrow()))
                .transpose()?,
            route: route.iter().map(link).collect(),
            time_column: time_col.as_ref().map(column_ref),
        },
        Kind::Join {
            rhs_target,
            lhs_key,
            rhs_key,
        } => NodeKind::Join {
            target: boxed(rhs_target)?,
            lhs_key: column_ref(lhs_key),
            rhs_key: column_ref(rhs_key),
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
        NodeKind::Column { .. } | NodeKind::Constant { .. } => Vec::new(),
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

/// What `query` needs of a model, read off the validated query.
pub fn features(query: &ValidatedQuery, schema: &SchemaGraph) -> QueryFeatures {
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
            NodeKind::Join { .. } => follows_foreign_key = true,
            // The tables a route passes through are read too.
            NodeKind::Aggregation { route, .. } => {
                for link in route {
                    tables.insert(link.from.table.clone());
                    tables.insert(link.to.table.clone());
                }
            }
            _ => {}
        });
    }
    let entity_column = match &query.entity.kind {
        NodeKind::Filter { target, .. } => target,
        _ => &query.entity,
    };
    // A table of a column's values stands for the table holding the column.
    let entity_table = match &entity_column.kind {
        NodeKind::Column { column } => query
            .values
            .iter()
            .find(|v| v.name == column.table)
            .and_then(|v| v.entity.as_ref())
            .map_or_else(|| column.table.clone(), |held| held.table.clone()),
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
            let (outcome, warnings) = validate_warned(query, &schema, &profile, facts, &NewYork);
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

/// While the route search moves from the query validator to the planner:
/// for every schema here, every entity column and every pair of tables, the
/// planner resolves the entity, joins the tables of values in and finds the
/// routes, in order, exactly as the validator does. Deleted with the
/// validator's search.
#[cfg(test)]
mod plan_equality {
    use super::*;
    use parser::schema::{ColumnKey, Link, SchemaDefinition};
    use parser::validator::join::{self, JoinValidator};
    use parser::validator::{links, values};
    use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaValueTable};
    use sdm_contract::plan::{EntityPlan, Followed};
    use sdm_plan::Planner;

    /// The validator's schema of `graph`, as the adapter makes it, each table
    /// of values naming the column whose values it holds.
    fn definition(
        graph: &SchemaGraph,
        values_of: &dyn Fn(&str) -> Option<ColumnKey>,
    ) -> SchemaDefinition {
        let mut definition = schema_definition(graph).unwrap();
        for (name, table) in &mut definition.tables {
            table.values_of = values_of(name);
        }
        definition
    }

    fn key(column: &ColumnRef) -> ColumnKey {
        ColumnKey::new(&column.table, &column.column)
    }

    fn text(link: &GraphLink) -> String {
        let (child, parent) = link.single().unwrap();
        format!("{}.{}->{}.{}", link.child, child, link.parent, parent)
    }

    fn link_text(link: &Link) -> String {
        format!("{}->{}", link.from, link.to)
    }

    fn followed(old: join::Followed) -> Followed {
        match old {
            join::Followed::Unnamed => Followed::Unnamed,
            join::Followed::Named => Followed::Named,
            join::Followed::NotUsed => Followed::NotUsed,
            join::Followed::NotFollowed => Followed::NotFollowed,
        }
    }

    /// The planner and the validator agree over `graph`, folded, for the
    /// entity `entity`: how it resolves, the tables of values and the graph
    /// they join, and every route between every two tables.
    fn agree(graph: &SchemaGraph, entity: &ColumnRef) -> usize {
        let graph = sdm_schema::graph::folded(graph);
        let plain = definition(&graph, &|_| None);
        let at = key(entity);
        let planner = Planner::new(&graph, entity).unwrap();
        let what = format!("{}.{}", entity.table, entity.column);
        // The entity.
        let old = values::resolve_entity(&plain, &at);
        let named = match old {
            values::Entity::Link => links::named(&plain, &at),
            _ => None,
        };
        match (old, planner.entity()) {
            (values::Entity::Key, EntityPlan::Key)
            | (values::Entity::Unresolved, EntityPlan::Unresolved)
            | (values::Entity::Values, EntityPlan::Values(_)) => {}
            (values::Entity::Link, EntityPlan::Link(link)) => {
                assert_eq!(named.as_ref().map(link_text), Some(text(link)), "{what}");
            }
            (old, new) => panic!("{what}: {old:?} against {new:?}"),
        }
        // The tables of values, and the graph they join.
        let values_entity = old == values::Entity::Values;
        let (augmented, tables) = values::augment(&plain, values_entity.then_some(&at));
        let old_tables: Vec<_> = tables
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    t.key.clone(),
                    t.columns
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                    t.entity.as_ref().map(ToString::to_string),
                )
            })
            .collect();
        let new_tables: Vec<_> = planner
            .tables()
            .iter()
            .map(|t| {
                (
                    t.name.clone(),
                    t.key.clone(),
                    t.columns
                        .iter()
                        .map(|c| key(c).to_string())
                        .collect::<Vec<_>>(),
                    t.entity.as_ref().map(|c| key(c).to_string()),
                )
            })
            .collect();
        assert_eq!(old_tables, new_tables, "{what}");
        let resolving = augmented.unwrap_or_else(|| plain.clone());
        let joined = definition(planner.graph(), &|name| {
            planner
                .is_value_table(name)
                .then(|| planner.tables().iter().find(|t| t.name == name))
                .flatten()
                .and_then(|t| t.columns.last())
                .map(key)
        });
        assert_eq!(resolving.tables, joined.tables, "{what}");
        assert_eq!(resolving.links, joined.links, "{what}");
        // Every route between every two tables, and the upward route a
        // refusal names.
        let joins = JoinValidator::with_link(&resolving, named);
        let mut pairs = 0;
        for (start, _) in &resolving.tables {
            for (goal, _) in &resolving.tables {
                let (routes, how) = joins.entity_routes(start, goal);
                let (paths, now) = planner.routes(start, goal);
                assert_eq!(followed(how), now, "{what}: {start} to {goal}");
                let old: Vec<(Vec<String>, Vec<bool>)> = routes
                    .iter()
                    .map(|r| (r.links.iter().map(link_text).collect(), r.up.clone()))
                    .collect();
                let new: Vec<(Vec<String>, Vec<bool>)> = paths
                    .iter()
                    .map(|p| (p.links().map(text).collect(), p.up()))
                    .collect();
                assert_eq!(old, new, "{what}: {start} to {goal}");
                for (route, path) in routes.iter().zip(&paths) {
                    assert_eq!(path.start, *start);
                    assert_eq!(path.goal, *goal);
                    assert_eq!(
                        path.tables().last().copied(),
                        Some(goal.as_str()),
                        "{what}: {start} to {goal}"
                    );
                    let passes: Vec<bool> = path.steps.iter().map(|s| s.through_values).collect();
                    let counted = passes.iter().filter(|p| **p).count();
                    assert_eq!(path.steps_len(), route.len() - counted, "{what}");
                }
                assert_eq!(
                    joins.route_between(start, goal),
                    planner.up_path(start, goal),
                    "{what}: {start} to {goal}"
                );
                pairs += 1;
            }
        }
        pairs
    }

    /// `agree` for every column of every table of `graph` as the entity.
    fn agree_everywhere(graph: &SchemaGraph) -> usize {
        let mut pairs = 0;
        for table in &graph.tables {
            for column in &table.columns {
                pairs += agree(
                    graph,
                    &ColumnRef {
                        table: table.name.clone(),
                        column: column.name.clone(),
                    },
                );
            }
        }
        pairs += agree(
            graph,
            &ColumnRef {
                table: "nowhere".into(),
                column: "nothing".into(),
            },
        );
        pairs
    }

    /// A schema of `tables`, each `(name, key, time, columns)`, every column an
    /// integer key but those named, and `links`, `child.column -> parent.column`.
    fn shape(tables: &[(&str, &str, Option<&str>, &[&str])], links: &[&str]) -> SchemaGraph {
        let column = |name: &str| {
            let (dtype, stype) = match name {
                "amount" => (Dtype::Float, Stype::Numerical),
                "city" | "status" | "name" => (Dtype::String, Stype::Categorical),
                "tags" => (Dtype::Stringlist, Stype::Multicategorical),
                "blob" => (Dtype::Binary, Stype::Unsupported),
                _ => (Dtype::Int, Stype::Id),
            };
            GraphColumn {
                name: name.into(),
                dtype,
                stype,
            }
        };
        let split = |text: &str| {
            let (table, column) = text.split_once('.').unwrap();
            (table.to_owned(), column.to_owned())
        };
        let graph = SchemaGraph {
            tables: tables
                .iter()
                .map(|(name, key, time, columns)| {
                    let mut all = vec![column(key)];
                    all.extend(columns.iter().map(|c| column(c)));
                    if let Some(time) = time {
                        all.push(GraphColumn {
                            name: (*time).into(),
                            dtype: Dtype::Time,
                            stype: Stype::Timestamp,
                        });
                    }
                    GraphTable {
                        name: (*name).into(),
                        columns: all,
                        key: vec![(*key).into()],
                        time_column: time.map(Into::into),
                        end_time_column: None,
                    }
                })
                .collect(),
            links: links
                .iter()
                .map(|l| {
                    let (from, to) = l.split_once("->").unwrap();
                    let (child, column) = split(from);
                    let (parent, parent_column) = split(to);
                    GraphLink::one(child, column, parent, parent_column)
                })
                .collect(),
            ..SchemaGraph::default()
        };
        sdm_schema::graph::with_hidden(graph)
    }

    /// The shapes routes in any direction take: a chain, a bridge, a shared parent beside a hub, a
    /// link to a column that is not a key, an extension table, links from a
    /// table to itself and several links between two tables.
    fn schemas() -> Vec<SchemaGraph> {
        let mut all: Vec<SchemaGraph> = Vec::new();
        all.push(shape(
            &[
                ("users", "user_id", None, &["name"]),
                (
                    "events",
                    "event_id",
                    Some("at"),
                    &["k01", "k00", "user_id", "amount"],
                ),
            ],
            &[
                "events.k01->users.user_id",
                "events.user_id->users.user_id",
                "events.k00->users.user_id",
            ],
        ));
        all.push(shape(
            &[
                ("territories", "tid", None, &["name"]),
                ("orders", "oid", Some("at"), &["tid", "status"]),
                ("details", "did", Some("at"), &["oid", "amount"]),
            ],
            &["orders.tid->territories.tid", "details.oid->orders.oid"],
        ));
        all.push(shape(
            &[
                ("countries", "country_id", None, &["name"]),
                ("customers", "customer_id", None, &["country_id", "city"]),
                ("cards", "card_id", Some("at"), &["customer_id", "city"]),
                ("merchants", "merchant_id", None, &["country_id"]),
                (
                    "transactions",
                    "tx_id",
                    Some("at"),
                    &["customer_id", "merchant_id", "amount"],
                ),
                ("promotions", "promotion_id", Some("at"), &["country_id"]),
                ("sales", "sale_id", Some("at"), &["amount", "status"]),
                (
                    "sale_promotions",
                    "sp_id",
                    Some("at"),
                    &["sale_id", "promotion_id"],
                ),
            ],
            &[
                "customers.country_id->countries.country_id",
                "cards.customer_id->customers.customer_id",
                "merchants.country_id->countries.country_id",
                "transactions.customer_id->customers.customer_id",
                "transactions.merchant_id->merchants.merchant_id",
                "promotions.country_id->countries.country_id",
                "sale_promotions.sale_id->sales.sale_id",
                "sale_promotions.promotion_id->promotions.promotion_id",
            ],
        ));
        let mut values = shape(
            &[
                ("regions", "region_id", None, &["name"]),
                ("shops", "shop_id", None, &["city", "region_id"]),
                (
                    "facts",
                    "fact_id",
                    Some("at"),
                    &["city", "amount", "tags", "blob"],
                ),
            ],
            &[
                "shops.region_id->regions.region_id",
                "facts.city->shops.city",
            ],
        );
        values.value_tables = vec![SchemaValueTable {
            name: names::value_table("shops", "city"),
            key: "city".into(),
            columns: vec![
                ColumnRef {
                    table: "facts".into(),
                    column: "city".into(),
                },
                ColumnRef {
                    table: "shops".into(),
                    column: "city".into(),
                },
            ],
        }];
        all.push(values);
        all.push(shape(
            &[
                ("users", "user_id", None, &["name"]),
                ("profiles", "user_id", None, &["city"]),
                ("events", "event_id", Some("at"), &["user_id", "amount"]),
            ],
            &[
                "profiles.user_id->users.user_id",
                "events.user_id->profiles.user_id",
            ],
        ));
        all.push(shape(
            &[
                ("addresses", "address_id", None, &["region_id", "city"]),
                (
                    "orders",
                    "order_id",
                    Some("placed"),
                    &["bill_to", "ship_to", "status"],
                ),
                (
                    "details",
                    "detail_id",
                    Some("at"),
                    &["a_order_id", "b_order_id", "amount"],
                ),
                ("regions", "region_id", Some("opened"), &["name"]),
                ("stock", "stock_id", Some("at"), &["region_id"]),
                ("employees", "employee_id", None, &["manager_id"]),
                ("events", "event_id", Some("at"), &["employee_id"]),
            ],
            &[
                "orders.bill_to->addresses.address_id",
                "orders.ship_to->addresses.address_id",
                "details.a_order_id->orders.order_id",
                "details.b_order_id->orders.order_id",
                "addresses.region_id->regions.region_id",
                "stock.region_id->regions.region_id",
                "employees.manager_id->employees.employee_id",
                "events.employee_id->employees.employee_id",
            ],
        ));
        all
    }

    #[test]
    fn the_planner_finds_the_routes_the_validator_finds() {
        let mut pairs = 0;
        for schema in schemas() {
            pairs += agree_everywhere(&schema);
        }
        assert!(pairs > 0);
    }
}
