// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public column identities and operations, before folding keys for the engine.

use sdm_contract::CoreError;
use sdm_contract::ops::{ColumnRef, QueryExpression, QueryPreview};
use sdm_contract::pql::{
    Aggregation, CheckedQuery, ConditionOp, HopKey, LogicalOp, NodeKind, PqlLiteral, PqlNode,
};

use super::{WrittenDates, column_key, column_ref, internal};

pub(super) fn describe(
    query: &CheckedQuery,
    dates: &WrittenDates<'_>,
) -> Result<QueryPreview, CoreError> {
    let (entity, filter) = unfiltered(&query.entity);
    let NodeKind::Key { key } = &entity.kind else {
        return Err(internal("a validated entity has no key"));
    };
    let columns = match &query.value_entity {
        Some(group) if !group.parts.is_empty() => group.parts.clone(),
        Some(group) => columns_of(&group.entity),
        None => columns_of(key),
    };
    let mut builder = Builder {
        dates,
        key,
        columns,
        expressions: Vec::new(),
    };
    let entity_filter = filter.map(|node| builder.push(node)).transpose()?;
    let entity_ids = query
        .entity_ids
        .as_ref()
        .map(|node| builder.push(node))
        .transpose()?;
    let target = builder.push(&query.target)?;
    let assuming = query
        .assuming
        .as_ref()
        .map(|node| builder.push(node))
        .transpose()?;
    Ok(QueryPreview {
        columns: builder.columns,
        expressions: builder.expressions,
        entity_filter,
        entity_ids,
        target,
        assuming,
        top_k: query.top_k.clone(),
    })
}

fn columns_of(key: &HopKey) -> Vec<ColumnRef> {
    key.columns
        .iter()
        .map(|name| ColumnRef {
            table: key.table.clone(),
            column: name.clone(),
        })
        .collect()
}

fn unfiltered(node: &PqlNode) -> (&PqlNode, Option<&PqlNode>) {
    match &node.kind {
        NodeKind::Filter { target, condition } => (target, Some(condition)),
        _ => (node, None),
    }
}

struct Builder<'a> {
    dates: &'a WrittenDates<'a>,
    key: &'a HopKey,
    columns: Vec<ColumnRef>,
    expressions: Vec<QueryExpression>,
}

impl Builder<'_> {
    // The validator rewrites group filters onto the virtual key. Map each
    // part back by position, even when two tables use the same column name.
    fn source(&self, column: &ColumnRef) -> ColumnRef {
        if column.table == self.key.table
            && let Some(i) = self.key.columns.iter().position(|c| c == &column.column)
            && let Some(source) = self.columns.get(i)
        {
            return source.clone();
        }
        column.clone()
    }

    fn push(&mut self, node: &PqlNode) -> Result<usize, CoreError> {
        let mut expr = QueryExpression {
            operation: String::new(),
            column: None,
            time_column: None,
            window: None,
            value: None,
            arguments: Vec::new(),
            condition: None,
        };
        let operation = match &node.kind {
            NodeKind::Join { target, .. } => return self.push(target),
            NodeKind::Column { column } => {
                expr.column = Some(self.source(column));
                "COLUMN"
            }
            NodeKind::Aggregation {
                aggregation,
                target,
                window,
                time_column,
                ..
            } => {
                let (input, filter) = unfiltered(target);
                let NodeKind::Column { column } = &super::through_join(input).kind else {
                    return Err(internal("a validated aggregation has no input column"));
                };
                expr.column = Some(self.source(column));
                expr.window = *window;
                expr.time_column = time_column
                    .as_ref()
                    .map(|column| column_ref(&self.dates.written(&column_key(column))));
                expr.condition = filter.map(|n| self.push(n)).transpose()?;
                match aggregation {
                    Aggregation::Sum => "SUM",
                    Aggregation::Avg => "AVG",
                    Aggregation::Min => "MIN",
                    Aggregation::Max => "MAX",
                    Aggregation::Count => "COUNT",
                    Aggregation::CountDistinct => "COUNT_DISTINCT",
                    Aggregation::First => "FIRST",
                    Aggregation::Last => "LAST",
                    Aggregation::ListDistinct => "LIST_DISTINCT",
                }
            }
            NodeKind::Condition {
                target, op, value, ..
            } => {
                expr.arguments = vec![self.push(target)?, self.push(value)?];
                match op {
                    ConditionOp::Eq => "=",
                    ConditionOp::Ne => "!=",
                    ConditionOp::Lt => "<",
                    ConditionOp::Le => "<=",
                    ConditionOp::Gt => ">",
                    ConditionOp::Ge => ">=",
                    ConditionOp::In => "IN",
                    ConditionOp::IsIn => "IS IN",
                    ConditionOp::StartsWith => "STARTS WITH",
                    ConditionOp::EndsWith => "ENDS WITH",
                    ConditionOp::Contains => "CONTAINS",
                    ConditionOp::NotContains => "NOT CONTAINS",
                }
            }
            NodeKind::Logical { op, left, right } => {
                expr.arguments.push(self.push(left)?);
                if let Some(right) = right {
                    expr.arguments.push(self.push(right)?);
                }
                match op {
                    LogicalOp::And => "AND",
                    LogicalOp::Or => "OR",
                    LogicalOp::Not => "NOT",
                }
            }
            NodeKind::Constant { literal } => {
                let (kind, value) = match literal {
                    PqlLiteral::Null => ("NULL", None),
                    PqlLiteral::Bool { value } => ("BOOLEAN", Some(value.to_string())),
                    PqlLiteral::Int { value } => ("INTEGER", Some(value.clone())),
                    PqlLiteral::Float { text } => ("FLOAT", Some(text.clone())),
                    PqlLiteral::String { value } => ("STRING", Some(value.clone())),
                    PqlLiteral::Time { text, .. } => ("TIME", Some(text.clone())),
                    PqlLiteral::Array { items } => {
                        for item in items {
                            expr.arguments.push(self.push(item)?);
                        }
                        ("ARRAY", None)
                    }
                };
                expr.value = value;
                kind
            }
            NodeKind::Key { .. } | NodeKind::Filter { .. } => {
                return Err(internal("unexpected key or filter in a target expression"));
            }
        };
        expr.operation = operation.to_owned();
        let index = self.expressions.len();
        self.expressions.push(expr);
        Ok(index)
    }
}
