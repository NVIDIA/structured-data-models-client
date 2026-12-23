// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a query must satisfy to be asked of a pretrained model
//! (`validator/model_validator.py`).

use crate::ast::{self, Kind, Location, NodeRef};
use crate::codes;
use crate::literal::Literal;
use crate::profiles::{Mode, Permits};
use crate::query::ParsedQuery;
use crate::response::{Span, ValidationError, ValidationResponse};
use crate::schema::{ColumnKey, SchemaDefinition};
use crate::types::{AggregationType, Dtype, MemberOp, Op, ProblemType, RelOp, Stype};

use super::type_validator::typed;

pub const FOR: &str = "FOR";
pub const FOR_EACH: &str = "FOR EACH";

pub struct ModelValidator<'a> {
    pub schema: &'a SchemaDefinition,
    pub mode: Mode,
    pub permits: Permits,
    /// The columns of a group's parts, which hold its values.
    pub values: Vec<ColumnKey>,
}

fn loc_start(node: &NodeRef) -> String {
    ast::get_location(node).message_start()
}

fn span(node: &NodeRef) -> Option<Span> {
    Span::at(ast::get_location(node))
}

/// What to write instead of `FOR` entity IDs given with the wrong
/// operator, as a sentence that starts with a space: a list after `=` is
/// written with `IN`, one ID after `IN` with `=`. None for any other.
pub(super) fn entity_ids_written(ids: &NodeRef) -> Option<String> {
    let (target, op, value) = match &ids.borrow().kind {
        Kind::Condition {
            target, op, value, ..
        } => (target.clone(), *op, value.clone()),
        _ => return None,
    };
    let column = ast::to_string(&target);
    let written = match (op, typed(&value)) {
        (Op::Rel(RelOp::Eq), list @ Literal::List(_)) => {
            let list = list.to_string().replace('[', "(").replace(']', ")");
            format!("FOR {column} IN {list}")
        }
        (Op::Member(MemberOp::In), one) if !matches!(one, Literal::List(_)) => {
            format!("FOR {column} = {one}")
        }
        _ => return None,
    };
    Some(format!(" Write {written} instead."))
}

fn structure(message: String, code: &'static str) -> ValidationError {
    ValidationError::new("Invalid query structure", message, code, None)
}

/// Whether `aggr` of `target` orders a category or an ID held as text or as
/// a boolean, whose text order is not its order. Every mode refuses it.
fn orders_text(aggr: AggregationType, target: &NodeRef) -> bool {
    matches!(aggr, AggregationType::Min | AggregationType::Max)
        && matches!(ast::stype(target), Some(Stype::Categorical | Stype::Id))
        && !ast::dtype(target).is_some_and(|d| d.is_numerical())
}

/// The refusal of `node`, an aggregation of `target`, for its column.
fn unsupported_aggregation(node: &NodeRef, target: &NodeRef) -> ValidationError {
    ValidationError::new(
        "Unsupported aggregation",
        format!(
            "{}: Aggregations of {} columns are not supported in the foundation model queries.",
            loc_start(node),
            ast::stype(target).map_or("None", Stype::value)
        ),
        codes::MODEL_UNSUPPORTED_AGGREGATION_COLUMN,
        span(node),
    )
}

/// The aggregations in `node` that [`orders_text`].
fn find_text_orders(node: &NodeRef) -> ValidationResponse {
    let mut response = ValidationResponse::default();
    if let Some(aggr) = ast::aggr(node) {
        let target = ast::target(node).expect("an aggregation has a target");
        if orders_text(aggr, &target) {
            response.errors.push(unsupported_aggregation(node, &target));
        }
    }
    for child in ast::children(node) {
        response = response.merge(find_text_orders(&child));
    }
    response
}

impl ModelValidator<'_> {
    /// Every reason a pretrained model refuses the query.
    pub fn validate(&self, query: &ParsedQuery) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let parts: Vec<NodeRef> = std::iter::once(query.entity_ast.clone())
            .chain(std::iter::once(query.target_ast.clone()))
            .chain(query.whatif_ast.clone())
            .collect();
        if self.mode == Mode::Training {
            if query.for_each == FOR {
                response.errors.push(structure(
                    "\"FOR\" clause is only supported for a pretrained model, use FOR EACH when \
                     training your own model."
                        .to_string(),
                    codes::MODEL_FOR_REQUIRES_PRETRAINED,
                ));
            }
            if query.rfm_entity_ids.is_some() {
                response.errors.push(structure(
                    "Specifying entities is only supported for a pretrained model, not when \
                     training your own model."
                        .to_string(),
                    codes::MODEL_ENTITY_IDS_REQUIRE_PRETRAINED,
                ));
            }
            // No model's rule binds training, but text order is no
            // category's order in either mode.
            for part in &parts {
                response = response.merge(find_text_orders(part));
            }
            return response;
        }
        let mut target = query.target_ast.clone();
        if let Some(rhs) = ast::is_join(&target)
            .then(|| ast::target(&target))
            .flatten()
        {
            target = rhs;
        }
        if ast::is_column(&target)
            && query.problem_type == Some(ProblemType::Classify)
            && !self.permits.static_multilabel
        {
            response.errors.push(ValidationError::new(
                "Unsupported query structure",
                "Foundation Model queries do not support static multilabel classification.",
                codes::MODEL_NO_STATIC_MULTILABEL,
                None,
            ));
        }
        if ast::aggr(&target) == Some(AggregationType::ListDistinct) {
            let (_, target_is_fkey) = ast::get_target_column_name(&target)
                .map_or((false, false), |aggregated| self.is_key_col(&aggregated));
            // A ranking is answered one candidate at a time by the client, a
            // yes or no each, whatever column it lists (`aggregation-types.md`).
            let ranked = query.problem_type == Some(ProblemType::Rank);
            if query.problem_type == Some(ProblemType::Classify)
                || (ast::stype(&target) == Some(Stype::Multicategorical)
                    && !target_is_fkey
                    && !ranked)
            {
                if !self.permits.multilabel {
                    response.errors.push(ValidationError::new(
                        "Unsupported query structure",
                        "Foundation Model queries do not support multilabel tasks. Use \
                         `LIST_DISTINCT` on a foreign key column to make a link prediction \
                         query.",
                        codes::MODEL_NO_MULTILABEL,
                        None,
                    ));
                }
            } else {
                if ast::is_static(&target) && !self.permits.static_link_prediction {
                    response.errors.push(ValidationError::new(
                        "Static Link Prediction not supported",
                        "LIST_DISTINCT without a time range is not supported by the foundation \
                         model. Give it a time range such as (0, 30, days), which needs a time \
                         column on the aggregated table.",
                        codes::MODEL_NO_STATIC_LINK_PREDICTION,
                        None,
                    ));
                }
                // `RANK TOP k` is answered only by ranking the call's
                // candidates, which the client does itself, so `k` is any
                // number of them (owner, 1 Dec); the model's own limit binds
                // a ranking the model makes.
            }
        }
        for part in &parts {
            response = response.merge(self.find_disabled_ops(part));
        }
        // An aggregation may be in another's filter in the entity filter and
        // in the target, not in `ASSUMING`.
        response = response.merge(self.find_disabled_aggrs(&query.entity_ast, false, None, true));
        response = response.merge(self.find_disabled_aggrs(&query.target_ast, true, None, true));
        if let Some(whatif) = &query.whatif_ast {
            response = response.merge(self.find_disabled_aggrs(whatif, false, None, false));
        }
        // The entity's own key is never refused: only its filter is read.
        if let Kind::Filter { condition, .. } = &query.entity_ast.borrow().kind {
            response = response.merge(self.find_key_cols(condition, false, false, false));
        }
        let category_target = ast::column_name(&query.target_ast)
            .is_some_and(|column| column.table_name == query.entity_table());
        response =
            response.merge(self.find_key_cols(&query.target_ast, true, category_target, false));
        if let Some(whatif) = &query.whatif_ast {
            response = response.merge(self.find_key_cols(whatif, false, false, false));
        }
        if query.for_each == FOR {
            let Some(ids) = &query.rfm_entity_ids else {
                response.errors.push(structure(
                    "When using \"FOR\" in foundation model queries, you must specify one or \
                     multiple entities to make the prediction for (e.g., \"FOR table.column = \
                     <ID>\")"
                        .to_string(),
                    codes::MODEL_FOR_REQUIRES_ENTITY_IDS,
                ));
                return response;
            };
            let message = loc_start(ids);
            let (op, value) = match &ids.borrow().kind {
                Kind::Condition { op, value, .. } => (*op, value.clone()),
                _ => return response,
            };
            let entity_ids = typed(&value);
            if op == Op::Rel(RelOp::Eq) {
                if let Literal::List(_) = entity_ids {
                    let text = entity_ids.to_string().replace('[', "(").replace(']', ")");
                    let instead = entity_ids_written(ids).unwrap_or_default();
                    response.errors.push(structure(
                        format!(
                            "{message}: Expected a single entity ID, but got a list: \
                             {text}.{instead}"
                        ),
                        codes::MODEL_ENTITY_ID_LIST_NOT_ALLOWED,
                    ));
                    return response;
                }
            } else if op == Op::Member(MemberOp::In) {
                if !matches!(entity_ids, Literal::List(_)) {
                    response.errors.push(structure(
                        format!(
                            "{message}: Expected a list of entity IDs, but got {entity_ids}.{}",
                            entity_ids_written(ids).unwrap_or_default()
                        ),
                        codes::MODEL_ENTITY_ID_LIST_REQUIRED,
                    ));
                }
            } else {
                response.errors.push(structure(
                    format!(
                        "{message}: Expected entity IDs, with operators IN or =, but got {}. \
                         Valid syntax for specifying entity IDs is \"FOR table.column = <ID>\" or \
                         \"FOR table.column IN (<ID>, <ID>, ...)\".",
                        op.value()
                    ),
                    codes::MODEL_ENTITY_ID_OPERATOR,
                ));
            }
        } else if let Some(ids) = &query.rfm_entity_ids {
            response.errors.push(structure(
                format!(
                    "{}: Entity IDs are not expected when `FOR EACH` syntax is used. Got {}.",
                    loc_start(ids),
                    ast::to_string(ids)
                ),
                codes::MODEL_ENTITY_IDS_WITH_FOR_EACH,
            ));
        }
        response
    }

    /// `_is_key_col`: whether a column is a primary key, and whether a
    /// foreign key.
    pub fn is_key_col(&self, column: &ColumnKey) -> (bool, bool) {
        // A table of values' key, and a column linked to one, hold values,
        // which a query compares and filters on as on any other column.
        if super::values::is_value_column(self.schema, column) || self.values.contains(column) {
            return (false, false);
        }
        // A unique column a link points at is its table's key for that link.
        let is_pkey = self
            .schema
            .table(&column.table_name)
            .is_some_and(|t| t.key_column() == Some(column.col_name.as_str()))
            || self.schema.is_pointed_at(column);
        let is_fkey = self.schema.all_keys().contains(column) && !is_pkey;
        (is_pkey, is_fkey)
    }

    fn find_disabled_ops(&self, node: &NodeRef) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let condition = match &node.borrow().kind {
            Kind::Condition {
                target,
                op,
                value,
                input_op,
            } => Some((target.clone(), *op, value.clone(), input_op.clone())),
            _ => None,
        };
        if let Some((target, op, value, input_op)) = condition {
            let string_value = ast::dtype(&value) == Some(ast::NodeDtype::Plain(Dtype::String));
            let unsupported =
                matches!(op, Op::Rel(RelOp::Leq | RelOp::Geq | RelOp::Lt | RelOp::Gt));
            if string_value && unsupported && !self.permits.text_order {
                let op_rep = input_op.unwrap_or_else(|| op.value().to_string());
                response.errors.push(ValidationError::new(
                    "Unsupported operation",
                    format!(
                        "{}: Operation {op_rep} between strings is not supported in the \
                         foundation model queries.",
                        loc_start(node)
                    ),
                    codes::MODEL_NO_STRING_COMPARISON,
                    span(node),
                ));
            }
            // A column of another table is read through its join.
            let target = match ast::is_join(&target).then(|| ast::target(&target)) {
                Some(Some(column)) => column,
                _ => target,
            };
            let target_stype = ast::stype(&target);
            let (is_pkey, is_fkey) =
                ast::column_name(&target).map_or((false, false), |column| self.is_key_col(&column));
            if ast::is_column(&target)
                && target_stype == Some(Stype::Id)
                && (is_pkey || is_fkey)
                && !self.permits.key_columns
            {
                response.errors.push(ValidationError::new(
                    "Unsupported operation",
                    format!(
                        "{}: Operations on primary key and foreign key columns are not supported \
                         in the foundation model queries.",
                        loc_start(node)
                    ),
                    codes::MODEL_NO_KEY_COLUMN_FILTER,
                    span(node),
                ));
            } else if !(matches!(target_stype, Some(Stype::Numerical | Stype::Categorical))
                || (target_stype == Some(Stype::Timestamp) && self.permits.timestamp_columns)
                || target_stype == Some(Stype::Id)
                || target_stype == Some(Stype::Text)
                || self.permits.any_column_in_filters)
            {
                response.errors.push(ValidationError::new(
                    "Unsupported operation",
                    format!(
                        "{}: Operations on a {} column are not supported in the foundation model \
                         queries yet.",
                        loc_start(node),
                        target_stype.map_or("None", Stype::value)
                    ),
                    codes::MODEL_UNSUPPORTED_COLUMN_OPERATION,
                    span(node),
                ));
            }
        }
        for child in ast::children(node) {
            response = response.merge(self.find_disabled_ops(&child));
        }
        response
    }

    fn find_disabled_aggrs(
        &self,
        node: &NodeRef,
        mut permit_list_distinct: bool,
        mut parent: Option<AggregationType>,
        nesting: bool,
    ) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        if let Some(aggr) = ast::aggr(node) {
            let target = ast::target(node).expect("an aggregation has a target");
            let numerical = ast::dtype(&target).is_some_and(|d| d.is_numerical());
            // A target predicts a number, a category or an ID; a count is a
            // number. A condition computes its value from any column.
            let predicted = matches!(
                ast::stype(&target),
                Some(Stype::Numerical | Stype::Categorical | Stype::Id)
            );
            let in_target = permit_list_distinct && parent.is_none();
            let any_predicted = !in_target
                || match aggr {
                    AggregationType::Count | AggregationType::CountDistinct => true,
                    AggregationType::First
                    | AggregationType::Last
                    | AggregationType::Min
                    | AggregationType::Max => predicted,
                    _ => false,
                };
            if orders_text(aggr, &target)
                || (!numerical
                    && aggr != AggregationType::ListDistinct
                    && !any_predicted
                    && !self.permits.non_numeric_aggregation)
            {
                response.errors.push(unsupported_aggregation(node, &target));
            }
            if aggr == AggregationType::ListDistinct
                && !permit_list_distinct
                && !self.permits.list_distinct_anywhere
            {
                response.errors.push(ValidationError::new(
                    "Unsupported aggregation",
                    format!(
                        "{}: Aggregation {aggr} is not supported in the foundation model queries \
                         except for foreign key targets.",
                        loc_start(node)
                    ),
                    codes::MODEL_AGGREGATION_NEEDS_FOREIGN_KEY,
                    span(node),
                ));
            }
            if parent.is_some() && !nesting && !self.permits.nested_aggregation {
                response.errors.push(ValidationError::new(
                    "Unsupported nested aggregation",
                    format!(
                        "{}: '{}' is in the filter of another aggregation, in ASSUMING. An \
                         aggregation can be in another's filter in the entity filter and in the \
                         target, not in ASSUMING. Write that filter with conditions on columns \
                         only.",
                        loc_start(node),
                        ast::to_string(node)
                    ),
                    codes::MODEL_NO_NESTED_AGGREGATION,
                    span(node),
                ));
            }
            parent = Some(aggr);
        }
        if ast::is_condition(node) {
            permit_list_distinct = false;
        }
        for child in ast::children(node) {
            response = response.merge(self.find_disabled_aggrs(
                &child,
                permit_list_distinct,
                parent,
                nesting,
            ));
        }
        response
    }

    fn find_key_cols(
        &self,
        node: &NodeRef,
        mut permit_list_distinct: bool,
        mut permit_fkey: bool,
        mut permit_pkey: bool,
    ) -> ValidationResponse {
        let mut response = ValidationResponse::default();
        let aggr = ast::aggr(node);
        if aggr == Some(AggregationType::ListDistinct) && permit_list_distinct {
            permit_fkey = true;
        }
        if matches!(
            aggr,
            Some(AggregationType::Count | AggregationType::CountDistinct)
        ) {
            permit_fkey = true;
            permit_pkey = true;
        }
        // The first or last row's foreign key is one of the keys it holds,
        // a class (owner, 1 Dec).
        if matches!(aggr, Some(AggregationType::First | AggregationType::Last)) {
            permit_fkey = true;
        }
        if ast::is_condition(node) {
            permit_list_distinct = false;
            permit_fkey = self.permits.key_columns;
            permit_pkey = self.permits.key_columns;
        }
        if let Some(column) = ast::column_name(node).filter(|c| !c.is_wildcard()) {
            let (is_pkey, is_fkey) = self.is_key_col(&column);
            if ((is_pkey && !permit_pkey) || (is_fkey && !permit_fkey))
                && !self.permits.key_references
            {
                response.errors.push(ValidationError::new(
                    "Unsupported column reference",
                    format!(
                        "{}: References to primary keys and foreign keys are not supported in the \
                         foundation model queries except for foreign key targets in COUNT and \
                         LIST_DISTINCT targets.",
                        loc_start(node)
                    ),
                    codes::MODEL_NO_KEY_COLUMN_REFERENCE,
                    span(node),
                ));
            }
        }
        if let Kind::Filter { target, condition } = &node.borrow().kind {
            response =
                response.merge(self.find_key_cols(condition, permit_list_distinct, false, false));
            return response.merge(self.find_key_cols(
                target,
                permit_list_distinct,
                permit_fkey,
                permit_pkey,
            ));
        }
        for child in ast::children(node) {
            response = response.merge(self.find_key_cols(
                &child,
                permit_list_distinct,
                permit_fkey,
                permit_pkey,
            ));
        }
        response
    }

    /// Shifts every location right by a stripped `EXPLAIN` or `EVALUATE`
    /// prefix. A node reached twice is shifted twice, as in Python.
    pub fn update_location_interval(&self, query: &ParsedQuery) {
        let mut offset = 0;
        if query.explain {
            offset += "EXPLAIN ".len();
        }
        if query.evaluate {
            offset += "EVALUATE ".len();
        }
        if offset == 0 {
            return;
        }
        shift(&query.target_ast, offset);
        shift(&query.entity_ast, offset);
        if let Some(ids) = &query.rfm_entity_ids {
            shift(ids, offset);
        }
        if let Some(whatif) = &query.whatif_ast {
            shift(whatif, offset);
        }
    }
}

fn shift(node: &NodeRef, offset: usize) {
    {
        let mut n = node.borrow_mut();
        if let Some(mut location) = n.base.location
            && location.data_available
        {
            if location.start_row == 1 {
                location = Location::new(
                    location.start_row,
                    location.start_col + offset,
                    location.end_row,
                    location.end_col,
                );
                n.base.location = Some(location);
            }
            if location.end_row == 1 {
                location = Location::new(
                    location.start_row,
                    location.start_col,
                    location.end_row,
                    location.end_col + offset,
                );
                n.base.location = Some(location);
            }
        }
    }
    // An array's elements are not its children, so they keep their
    // locations, as in Python.
    for child in ast::children(node) {
        shift(&child, offset);
    }
}
