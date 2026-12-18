// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time windows: where they are needed, where allowed, and which way they
//! may look (`validator/time_range_validator.py`).

use crate::ast::{self, JoinHop, Kind, NodeRef, PathItem};
use crate::codes;
use crate::dor::DateOffsetRange;
use crate::profiles::Mode;
use crate::query::ParsedQuery;
use crate::response::{Span, ValidationError, ValidationResponse, ValidationWarning};
use crate::routes::Routes;
use crate::schema::{ColumnKey, SchemaDefinition, TableDefinition};
use crate::types::{AggregationType, ProblemType, Stype};

use super::join::JoinValidator;
use super::type_validator::validate_int64;

pub const ENTITY: &str = "ENTITY";
pub const TARGET: &str = "TARGET";
pub const ASSUMPTION: &str = "ASSUMPTION";

/// What a part of the query may do with time.
#[derive(Clone, Copy)]
pub struct Allow {
    pub future_looking: bool,
    pub past_looking: bool,
    pub static_: bool,
}

impl Default for Allow {
    fn default() -> Self {
        Allow {
            future_looking: true,
            past_looking: true,
            static_: true,
        }
    }
}

pub struct TimeRangeValidator<'a> {
    pub schema: &'a SchemaDefinition,
    pub mode: Mode,
    /// The table the query predicts for: no window counts by its date.
    pub(crate) entity_table: String,
}

fn loc_start(node: &NodeRef) -> String {
    ast::get_location(node).message_start()
}

fn span(node: &NodeRef) -> Option<Span> {
    Span::at(ast::get_location(node))
}

impl TimeRangeValidator<'_> {
    /// What to ask instead, when the aggregated table has no time column.
    fn instead_of_aggregating(&self, target_col: &ColumnKey) -> String {
        if target_col.is_wildcard() {
            return ". There is no static form of this query to fall back on: a wildcard is \
                    only legal inside COUNT, so ask about a column of the entity table instead"
                .to_string();
        }
        if self.mode == Mode::Inference {
            return ", or ask about a column of the entity table instead of an aggregation"
                .to_string();
        }
        format!(
            " or remove the aggregation and turn this into a static prediction problem with \
             \"PREDICT {}\"",
            crate::names::fqn(target_col)
        )
    }

    /// What to do instead of a static aggregation, for this mode, over a
    /// table of `dates`.
    fn static_advice(&self, dates: &[ColumnKey]) -> String {
        if self.mode == Mode::Inference {
            // A window over a table of several dates names one.
            let on = match dates {
                [first, _, ..] => format!(" ON {}", crate::names::fqn(first)),
                _ => String::new(),
            };
            return format!(
                "A foundation model has no static aggregation at all: every aggregation it \
                 answers is over a window, so give this one a time range such as (0, 30, \
                 days{on}). That needs a time column on the aggregated table; without one, ask \
                 about a column of the entity instead of an aggregation."
            );
        }
        "At the moment, static usage aggregations is only supported for LIST_DISTINCT combined \
         with RANK."
            .to_string()
    }

    /// `validate_tree`: the windows of a subtree, whose aggregations are
    /// evaluated for `home`'s rows.
    pub fn validate_tree(
        &self,
        node: &NodeRef,
        home: &str,
        query_name: &str,
        problem_type: Option<ProblemType>,
        allow: Allow,
        is_label: bool,
    ) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        if let Kind::Filter { target, condition } = &node.borrow().kind {
            response = response.merge(self.validate_tree(
                target,
                home,
                query_name,
                problem_type,
                allow,
                false,
            ));
            let condition_allow = Allow {
                past_looking: true,
                static_: true,
                ..allow
            };
            // A filter's aggregations are evaluated for the rows it filters.
            let filtered = ast::column_name(target).map(|c| c.table_name);
            return response.merge(self.validate_tree(
                condition,
                filtered.as_deref().unwrap_or(home),
                query_name,
                problem_type,
                condition_allow,
                false,
            ));
        }
        // A window compared with a constant still defines the target's clock.
        // Conditions inside aggregation filters entered above with is_label=false.
        let carries_label = ast::is_join(node)
            || (ast::is_condition(node) && ast::date_offset_range(node).is_some());
        for child in ast::children(node) {
            response = response.merge(self.validate_tree(
                &child,
                home,
                query_name,
                problem_type,
                allow,
                is_label && carries_label,
            ));
        }
        if ast::is_aggregation(node) {
            response = response.merge(self.validate_aggr(
                node,
                home,
                query_name,
                problem_type,
                allow,
                is_label,
            ));
        }
        if ast::is_condition(node) {
            response = response.merge(self.validate_condition(node, query_name, allow));
        }
        response
    }

    fn validate_aggr(
        &self,
        node: &NodeRef,
        home: &str,
        query_name: &str,
        problem_type: Option<ProblemType>,
        allow: Allow,
        is_label: bool,
    ) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let target_col_key =
            ast::get_target_column_name(node).unwrap_or_else(|| ColumnKey::new("", ""));
        let target_table_name = target_col_key.table_name.clone();
        let window = ast::aggr_time_range(node);
        let node_text = ast::to_string(node);
        let table = self.schema.table_or_empty(&target_table_name);
        let own = dates(&target_table_name, &table);
        let on = match &node.borrow().kind {
            Kind::Aggregation { on, .. } => on.clone(),
            _ => Vec::new(),
        };
        let date = match window
            .is_some()
            .then(|| self.date(node, home, &target_col_key, &own, &on))
        {
            Some(Ok(date)) => Some(date),
            Some(Err(refused)) => return response.merge(refused),
            None => None,
        };
        let Some(window) = window else {
            let aggr = ast::aggr(node);
            let is_target_list_distinct =
                query_name == TARGET && aggr == Some(AggregationType::ListDistinct);
            let column = target_col_key.col_name.clone();
            let (target_is_fkey, target_is_categorical_col, is_ranking, target_col) =
                if target_col_key.is_wildcard() {
                    (false, false, false, None)
                } else {
                    let mut is_fkey = self.schema.all_keys().contains(&target_col_key);
                    if table.key_column() == Some(column.as_str()) {
                        is_fkey = false;
                    }
                    let target_col = table.cols.iter().find(|c| c.name == column).cloned();
                    let categorical = target_col
                        .as_ref()
                        .is_some_and(|c| c.stype == Stype::Categorical);
                    (
                        is_fkey,
                        categorical,
                        problem_type != Some(ProblemType::Classify),
                        target_col,
                    )
                };
            let valid_static_list_distinct =
                is_target_list_distinct && is_label && target_is_fkey && is_ranking;
            if !valid_static_list_distinct {
                if !is_target_list_distinct {
                    response.errors.push(ValidationError::new(
                        "Aggregation missing a time range",
                        format!(
                            "{}: {query_name} aggregation {node_text} is missing a time range. {}",
                            loc_start(node),
                            self.static_advice(&own)
                        ),
                        codes::TIME_AGGREGATION_NEEDS_RANGE,
                        span(node),
                    ));
                } else if !is_ranking {
                    response.errors.push(ValidationError::new(
                        "Aggregation missing a time range",
                        format!(
                            "{}: {query_name} aggregation {node_text} is missing a time range. At \
                             the moment, static usage of LIST_DISTINCT is only possible for RANK \
                             problems.",
                            loc_start(node)
                        ),
                        codes::TIME_LIST_DISTINCT_NEEDS_RANGE_FOR_RANK,
                        span(node),
                    ));
                } else if target_is_categorical_col {
                    response.errors.push(ValidationError::new(
                        "Aggregation missing a time range",
                        format!(
                            "{}: {query_name} aggregation {node_text} is missing a time range. At \
                             the moment, static usage of LIST_DISTINCT is only possible for the \
                             target clause with a foreign key. (Currently using LIST_DISTINCT in \
                             {query_name}). If you want to use LIST_DISTINCT in a filter please \
                             make sure to add a time range.",
                            loc_start(node)
                        ),
                        codes::TIME_LIST_DISTINCT_NEEDS_RANGE_IN_TARGET,
                        span(node),
                    ));
                } else {
                    let stype = target_col.map_or("None", |c| c.stype.value());
                    let fkey = if target_is_fkey { "True" } else { "False" };
                    response.errors.push(ValidationError::new(
                        "Aggregation missing a time range",
                        format!(
                            "{}: {query_name} aggregation {node_text} is missing a time range. At \
                             the moment, static usage of LIST_DISTINCT is only possible for the \
                             target clause with a foreign key or categorical target. (Currently \
                             using LIST_DISTINCT in {query_name}). If you want to use \
                             LIST_DISTINCT in a filter please make sure to add a time range. If \
                             you want to use LIST_DISTINCT with a column, change its semantic type \
                             to cateogrical (currently {stype} (foreign key: {fkey})",
                            loc_start(node)
                        ),
                        codes::TIME_LIST_DISTINCT_NEEDS_RANGE_OR_FOREIGN_KEY,
                        span(node),
                    ));
                }
            }
            return response;
        };
        let (start, end, is_open) = {
            let w = window.borrow();
            (w.start, w.end, w.is_open())
        };
        response = response.merge(validate_int64(&crate::pyint::PyInt::from_i64(end)));
        if let Some(start) = start {
            response = response.merge(validate_int64(&crate::pyint::PyInt::from_i64(start)));
        }
        if end > 0 && !allow.future_looking {
            response.errors.push(ValidationError::new(
                "Future-looking time range not allowed",
                format!(
                    "{}: {node_text} within the {query_name} contains a future-looking time \
                     range. This is not allowed as it would fail during batch prediction due to \
                     unavailable future data. Consider using the ASSUMING clause for future \
                     scenarios instead.",
                    loc_start(node)
                ),
                codes::TIME_FUTURE_NOT_ALLOWED,
                span(node),
            ));
        }
        if (is_open || start.is_some_and(|s| s < 0)) && !allow.past_looking {
            // The count shown runs by the aggregated table's own date alone.
            let example = match &date {
                Some(date) if date.table_name == target_table_name => {
                    let on = match on.as_slice() {
                        [] => String::new(),
                        _ => format!(" ON {}", crate::names::fqn(date)),
                    };
                    format!(", such as WHERE COUNT({target_table_name}.*, -30, 0, days{on}) > 0")
                }
                _ => String::new(),
            };
            response.errors.push(ValidationError::new(
                "Invalid time range",
                // What the window means and what to write instead: a
                // window reaching before the prediction time reads rows
                // already in the data, so it has no answer to predict.
                format!(
                    "{}: {node_text} looks back from the prediction time, so its answer is \
                     already in the data and there is nothing to predict. To forecast, give it \
                     a window that starts at 0 or later, such as 0, 30, days. To choose the \
                     entities by their recent activity, put it in WHERE instead{example}.",
                    loc_start(node)
                ),
                codes::TIME_PAST_NOT_ALLOWED,
                span(node),
            ));
        }
        if let Some(date) = date
            && let Kind::Aggregation { time_col: slot, .. } = &mut node.borrow_mut().kind
        {
            *slot = Some(date);
        }
        response
    }

    /// The date `node`'s window counts by: the date its `ON` names, else
    /// the aggregated table's one date, of `own`.
    fn date(
        &self,
        node: &NodeRef,
        home: &str,
        aggregated: &ColumnKey,
        own: &[ColumnKey],
        on: &[PathItem],
    ) -> Result<ColumnKey, ValidationResponse> {
        let table = &aggregated.table_name;
        let Some(named) = on.last() else {
            return match own {
                [one] => Ok(one.clone()),
                [] => Err(ValidationResponse::error(
                    self.no_date(node, home, aggregated),
                )),
                several => Err(ValidationResponse::error(several_dates(
                    node, table, several,
                ))),
            };
        };
        let at = named
            .location
            .map_or_else(|| loc_start(node), |l| l.message_start());
        let not_a_candidate = |title: &str, message: String| {
            ValidationResponse::error(ValidationError::new(
                title,
                format!("{at}: {message}"),
                codes::TIME_WINDOW_ON_NOT_A_CANDIDATE,
                named.location.and_then(Span::at),
            ))
        };
        let holding = &named.key.table;
        let theirs = self
            .schema
            .table(holding)
            .map(|t| dates(holding, t))
            .unwrap_or_default();
        let Some(date) = named.key.single().filter(|date| theirs.contains(date)) else {
            let held = match theirs.as_slice() {
                [] => format!("Table {holding} has no date."),
                some => format!("Its dates are {}.", listed(some)),
            };
            return Err(not_a_candidate(
                "Not a date",
                format!("ON {} names no date of table {holding}. {held}", named.key),
            ));
        };
        if date.table_name == *table {
            return Ok(date);
        }
        if !own.is_empty() {
            return Err(not_a_candidate(
                "Window date of another table",
                format!(
                    "Table {table} has a date of its own, so its windows count by one of its own \
                     dates: {}.",
                    listed(own)
                ),
            ));
        }
        if date.table_name == self.entity_table {
            return Err(not_a_candidate(
                "Window date of the entity",
                format!(
                    "ON {date} names a date of table {}, the entity's own table, which no window \
                     counts by.",
                    date.table_name
                ),
            ));
        }
        Ok(date)
    }

    /// The refusal of `node`'s window, over a table with no date and no
    /// `ON`, with a date `ON` can name where one resolves and runs.
    fn no_date(&self, node: &NodeRef, home: &str, aggregated: &ColumnKey) -> ValidationError {
        let table = &aggregated.table_name;
        let fix = match self.date_to_name(node, home, table) {
            Some(date) => format!(
                "To fix this, name it with ON, such as '{}', or update your schema to include a \
                 \"Create date\" column in {table}",
                with_on(node, &date)
            ),
            None => format!(
                "To fix this, you can update your schema to include a \"Create date\" column in \
                 {table}"
            ),
        };
        ValidationError::new(
            "Table missing a time column",
            format!(
                "{}: Missing a \"Create date\" column in the table '{table}'. A \"Create date\" \
                 column is required to use a time range since it defines a temporal prediction; \
                 without one, the window must name the date of another table with ON. {fix}{}",
                loc_start(node),
                self.instead_of_aggregating(aggregated)
            ),
            codes::TIME_TABLE_HAS_NO_TIME_COLUMN,
            span(node),
        )
    }

    /// A date `ON` can name for `node`, over `table` for `home`'s rows, that
    /// resolves as the joins read it and runs.
    fn date_to_name(&self, node: &NodeRef, home: &str, table: &str) -> Option<ColumnKey> {
        JoinValidator::new(self.schema, &Unrouted, None).date_to_name(
            node,
            home,
            table,
            &self.entity_table,
        )
    }

    fn validate_condition(
        &self,
        node: &NodeRef,
        query_name: &str,
        allow: Allow,
    ) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        if ast::date_offset_range(node).is_none() && !allow.static_ {
            if query_name == TARGET {
                // Read as it is now at every anchor, as an entity filter
                // reads a column of the entity's row (D4, owner, 3 Dec).
                response.warnings.push(ValidationWarning::new(
                    "Potential data leakage",
                    format!(
                        "{}: Target condition {} reads a column of the entity's row as it is \
                         now, at every example's anchor, so a value that changed after an \
                         anchor is seen in that example's label. To read it as it was, keep \
                         the value on the aggregated table's rows and filter on it inside the \
                         aggregation.",
                        loc_start(node),
                        ast::to_string(node)
                    ),
                    codes::TIME_POTENTIAL_LEAKAGE,
                    span(node),
                ));
            } else {
                response.errors.push(ValidationError::new(
                    "Static condition not allowed",
                    format!(
                        "{}: {query_name} condition {} has no time range but a temporal \
                         aggregation is required.",
                        loc_start(node),
                        ast::to_string(node)
                    ),
                    codes::TIME_STATIC_CONDITION_NOT_ALLOWED,
                    span(node),
                ));
            }
        }
        response
    }

    /// What applies to a query whose target has no window.
    pub fn static_query_validations(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let entity_table = query.entity_table();
        if self.schema.table_or_empty(&entity_table).time_col.is_none() {
            let with_time: Vec<ColumnKey> = query
                .all_query_columns()
                .into_iter()
                .filter(|c| {
                    self.schema
                        .table(&c.table_name)
                        .is_some_and(|t| t.time_col.is_some())
                })
                .collect();
            if !with_time.is_empty() {
                let listed: Vec<String> = with_time.iter().map(|c| format!("'{c}'")).collect();
                response.warnings.push(ValidationWarning::new(
                    "Potential data leakage",
                    format!(
                        "{}: Entity table {entity_table} does not have a \"Create date\", but \
                         several other columns in the query do: [{}]. Training/validation/test \
                         data split will be done at random, potentially resulting in data \
                         leakage. To prevent this and remove this message, add a \"Create date\" \
                         column to your entity table, corresponding to the time when the \
                         prediction would have been done.",
                        loc_start(&query.entity_ast),
                        listed.join(", ")
                    ),
                    codes::TIME_POTENTIAL_LEAKAGE,
                    None,
                ));
            }
        }
        if let Some(whatif) = &query.whatif_ast {
            response.errors.push(ValidationError::new(
                "ASSUMING not allowed for static queries",
                format!(
                    "{}: Target {} contains no temporal aggregations. ASSUMING is not allowed for \
                     such queries.",
                    loc_start(whatif),
                    ast::to_string(&query.target_ast)
                ),
                codes::TIME_ASSUMING_REQUIRES_TEMPORAL,
                None,
            ));
        }
        response
    }

    /// `validate_time_ranges`: the entity may not look ahead, and the
    /// target and `ASSUMING` may not look back.
    pub fn validate_time_ranges(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let mut allow_static_target = true;
        if query.target_timeframe().is_none() {
            response = response.merge(self.static_query_validations(query));
        } else {
            allow_static_target = false;
        }
        response = response.merge(self.validate_tree(
            &query.entity_ast,
            &self.entity_table,
            ENTITY,
            query.problem_type,
            // A windowed aggregation in the entity filter of a static query
            // counts up to each example's anchor (Q6, owner, 2 Dec).
            Allow {
                future_looking: false,
                ..Allow::default()
            },
            false,
        ));
        response = response.merge(self.validate_tree(
            &query.target_ast,
            &self.entity_table,
            TARGET,
            query.problem_type,
            Allow {
                past_looking: false,
                static_: allow_static_target,
                ..Allow::default()
            },
            true,
        ));
        response = response.merge(nested_windows(&query.target_ast));
        if let Some(whatif) = &query.whatif_ast {
            response = response.merge(self.validate_tree(
                whatif,
                &self.entity_table,
                ASSUMPTION,
                query.problem_type,
                Allow {
                    past_looking: false,
                    static_: false,
                    ..Allow::default()
                },
                false,
            ));
        }
        response.merge(one_date_each(query))
    }
}

/// Routes listing none: a suggested date is read along the written route.
struct Unrouted;

impl Routes for Unrouted {
    fn candidates(&self, _: &str, _: &str) -> Vec<Vec<JoinHop>> {
        Vec::new()
    }

    fn most_links(&self) -> usize {
        0
    }
}

/// `table`'s dates, named `name`, the first first.
pub(super) fn dates(name: &str, table: &TableDefinition) -> Vec<ColumnKey> {
    table
        .time_col
        .iter()
        .chain(&table.later_time_cols)
        .map(|column| ColumnKey::new(name, column))
        .collect()
}

/// `columns` as a message lists them.
pub(super) fn listed(columns: &[ColumnKey]) -> String {
    let names: Vec<String> = columns.iter().map(ToString::to_string).collect();
    names.join(", ")
}

/// `node`, a windowed aggregation, written with `ON date`.
fn with_on(node: &NodeRef, date: &ColumnKey) -> String {
    let text = ast::to_string(node);
    match text.strip_suffix(')') {
        Some(head) => format!("{head} ON {})", crate::names::fqn(date)),
        None => text,
    }
}

/// The refusal of `node`'s window over `table`, which has `several` dates
/// and no `ON`.
fn several_dates(node: &NodeRef, table: &str, several: &[ColumnKey]) -> ValidationError {
    ValidationError::new(
        "Window date not named",
        format!(
            "{}: Table {table} has several dates: {}. Write the one the window of {} counts by, \
             such as '{}'.",
            loc_start(node),
            listed(several),
            ast::to_string(node),
            with_on(node, &several[0])
        ),
        codes::TIME_WINDOW_SEVERAL_CLOCKS,
        span(node),
    )
}

/// Whether `node`, an aggregation, adds up its rows' values: each row must
/// then count once.
pub(super) fn adds(node: &NodeRef) -> bool {
    match ast::aggr(node) {
        Some(AggregationType::Sum | AggregationType::Avg) => true,
        Some(AggregationType::Count) => {
            ast::get_target_column_name(node).is_some_and(|column| !column.is_wildcard())
        }
        _ => false,
    }
}

/// The windows in the filters of the target's aggregations, each against the
/// window of the aggregation whose filter holds it: in the same unit, and
/// covering it. A forecast's later steps are not checked here.
fn nested_windows(target: &NodeRef) -> ValidationResponse {
    let mut pairs = Vec::new();
    nested_pairs(target, None, &mut pairs);
    let mut response = ValidationResponse::default();
    for (node, window, outer) in &pairs {
        if window.unit != outer.unit {
            response.errors.push(units_differ(node, window, outer));
        }
    }
    // Covering compares bounds in one unit.
    if response.ok() {
        uncovered(target, None, &mut response);
    }
    response
}

/// Each aggregation under `node` with its window and the window of the
/// aggregation whose filter holds it, `outer`, both as written.
fn nested_pairs(
    node: &NodeRef,
    outer: Option<DateOffsetRange>,
    out: &mut Vec<(NodeRef, DateOffsetRange, DateOffsetRange)>,
) {
    let mut holder = outer;
    if ast::is_aggregation(node) {
        holder = ast::written_range(node);
        if let (Some(window), Some(outer)) = (holder, outer) {
            out.push((node.clone(), window, outer));
        }
    }
    for child in ast::children(node) {
        nested_pairs(&child, holder, out);
    }
}

/// Refuses each aggregation under `node` whose window does not cover
/// `outer`, the window of the aggregation whose filter holds it. Nothing
/// under a refused one is checked: the text it is given widens those too.
fn uncovered(node: &NodeRef, outer: Option<DateOffsetRange>, response: &mut ValidationResponse) {
    let mut holder = outer;
    if ast::is_aggregation(node) {
        holder = ast::written_range(node);
        if let (Some(window), Some(outer)) = (holder, outer)
            && !window.covers(&outer)
        {
            response.errors.push(not_covered(node, &window, &outer));
            return;
        }
    }
    for child in ast::children(node) {
        uncovered(&child, holder, response);
    }
}

/// The refusal of `node`, whose `window` does not cover `outer`, the window
/// of the aggregation whose filter holds it, with the text to write instead.
fn not_covered(
    node: &NodeRef,
    window: &DateOffsetRange,
    outer: &DateOffsetRange,
) -> ValidationError {
    let bound = |start: Option<i64>| start.map_or_else(|| "-INF".to_owned(), |s| s.to_string());
    let mut wrong = Vec::new();
    if !window.starts_by(outer) {
        wrong.push(format!(
            "starts at {}, after {}",
            bound(window.start),
            bound(outer.start)
        ));
    }
    if window.end < outer.end {
        wrong.push(format!("ends at {}, before {}", window.end, outer.end));
    }
    ValidationError::new(
        "Nested window does not cover",
        format!(
            "{}: '{}' is in the filter of an aggregation whose window is ({outer}), so its own \
             window must cover that one: start at or before {} and end at or after {}. Its \
             window {}. Write '{}' instead.",
            loc_start(node),
            written_text(node, None),
            bound(outer.start),
            outer.end,
            wrong.join(" and "),
            written_text(node, Some(*outer))
        ),
        codes::TIME_NESTED_WINDOW_NOT_COVERED,
        span(node),
    )
}

/// The refusal of `node`, whose `window` is in another unit than `outer`,
/// the window of the aggregation whose filter holds it.
fn units_differ(
    node: &NodeRef,
    window: &DateOffsetRange,
    outer: &DateOffsetRange,
) -> ValidationError {
    let (unit, other) = (window.unit.value(), outer.unit.value());
    ValidationError::new(
        "Nested window in another unit",
        format!(
            "{}: The window of '{}' is in {unit}, and the window of the aggregation whose filter \
             holds it is in {other}. In the target, an aggregation in another's filter takes the \
             unit of that one's window. Write both windows in {other}, or both in {unit}.",
            loc_start(node),
            written_text(node, None)
        ),
        codes::TIME_NESTED_WINDOW_UNITS_DIFFER,
        span(node),
    )
}

/// `node` as the query writes it, each window widened, where `outer` is
/// given, to cover the window of the aggregation whose filter holds it:
/// `node`'s to cover `outer`.
fn written_text(node: &NodeRef, outer: Option<DateOffsetRange>) -> String {
    match ast::copy(node, &|_| None) {
        Ok(copied) => {
            rewindow(&copied, outer, outer.is_some());
            ast::to_string(&copied)
        }
        Err(_) => ast::to_string(node),
    }
}

/// Sets each window under `node`, a copy, to the one the query writes,
/// widened where `widen` to cover `outer`, the window of the aggregation
/// whose filter holds it.
fn rewindow(node: &NodeRef, outer: Option<DateOffsetRange>, widen: bool) {
    let mut holder = outer;
    if ast::is_aggregation(node) {
        holder = match (ast::written_range(node), outer) {
            (Some(written), Some(outer)) if widen => Some(written.covering(&outer)),
            (written, _) => written,
        };
        if let (Some(window), Some(range)) = (holder, ast::aggr_time_range(node)) {
            *range.borrow_mut() = window;
        }
    }
    for child in ast::children(node) {
        rewindow(&child, holder, widen);
    }
}

/// A table with no date of its own is counted by one date in a query: which
/// date makes its rows known is not decided.
fn one_date_each(query: &ParsedQuery) -> ValidationResponse {
    let mut borrowed: Vec<(String, ColumnKey, NodeRef)> = Vec::new();
    for part in [&query.entity_ast, &query.target_ast]
        .into_iter()
        .chain(query.whatif_ast.as_ref())
    {
        borrowed_dates(part, &mut borrowed);
    }
    for (at, (table, date, node)) in borrowed.iter().enumerate() {
        if let Some((_, first, _)) = borrowed[..at]
            .iter()
            .find(|(other, dated, _)| other == table && dated != date)
        {
            return ValidationResponse::error(ValidationError::new(
                "Several dates for one table",
                format!(
                    "{}: Table {table} has no date of its own, and this query counts its rows by \
                     {first} and by {date}. A query counts such a table by one date.",
                    loc_start(node)
                ),
                codes::TIME_WINDOW_SEVERAL_CLOCKS,
                span(node),
            ));
        }
    }
    ValidationResponse::default()
}

/// Each aggregation under `node` whose window counts by another table's
/// date, with the table it aggregates and that date.
fn borrowed_dates(node: &NodeRef, out: &mut Vec<(String, ColumnKey, NodeRef)>) {
    if let Kind::Aggregation {
        time_col: Some(date),
        ..
    } = &node.borrow().kind
        && let Some(column) = ast::get_target_column_name(node)
        && column.table_name != date.table_name
    {
        out.push((column.table_name, date.clone(), node.clone()));
    }
    for child in ast::children(node) {
        borrowed_dates(&child, out);
    }
}
