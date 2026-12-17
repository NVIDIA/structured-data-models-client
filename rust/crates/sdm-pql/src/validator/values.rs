// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables of a column's values (`docs/development/designs/per-value-entities.md`).
//!
//! `FOR EACH T.c`, where `c` is not `T`'s primary key,
//! predicts once per distinct value of `c`: the entity is a table of the
//! values, `V(T.c)`, which joins the schema a query is
//! resolved against, with a link `T.c -> V`. A link the schema holds to a
//! column that is not its table's key (issue 5) goes through the same kind
//! of table: `A.x -> V(B.y)` and `B.y -> V(B.y)`, so a value no row of `B`
//! holds still has a row of its own.
//!
//! The caller resolves `FOR EACH T.c` and joins the tables of values into
//! the schema before the query is resolved (`sdm-plan`), and hands both in
//! ([`crate::Resolving`]): the query is resolved against the joined
//! schema, whose tables of values name the column they hold
//! ([`crate::schema::TableDefinition::values_of`]).
//!
//! A query on a table of values is rewritten onto it ([`rewrite`]): the
//! entity is the table's key, and the entity filter splits into its value
//! part, which chooses the values predicted, and its member part, which
//! chooses the rows of `T` that count toward each value and which the
//! table carries instead of the query. A condition mixing both in one `OR`
//! or `NOT` is read at the value's level: each member term is lifted to
//! "some member row holds it" (`COUNT(T.* WHERE term, -INF, 0, days) > 0`)
//! and no member filter applies.

use crate::ast::{self, ConstValue, HopKey, Kind, NodeDtype, NodeRef, PathItem};
use crate::codes;
use crate::dates::Reader;
use crate::dor::DateOffsetRange;
use crate::query::ParsedQuery;
use crate::response::{Span, ValidationError, ValidationResponse};
use crate::schema::{ColumnKey, SchemaDefinition};
use crate::types::{AggregationType, BoolOp, Dtype, TimeUnit};

use super::type_validator::TypeValidator;

/// One table of values a request adds to its graph.
#[derive(Clone, Debug)]
pub struct ValueTable {
    pub name: String,
    /// The table's key: the values, under the name of the column holding
    /// them.
    pub key: String,
    /// The columns linked to the table, each of whose distinct values is a
    /// row of it: the entity's column alone, or both ends of a link to a
    /// column that is not unique, the referenced end last. The last
    /// column's rows are the members its size feature counts.
    pub columns: Vec<ColumnKey>,
    /// The entity's column, where the query predicts for each value.
    pub entity: Option<ColumnKey>,
    /// The member part of the entity filter, over the entity's table,
    /// typed: which of its rows count toward a value.
    pub member: Option<NodeRef>,
    /// The member columns a condition mixing both parts lifted to the
    /// value's level, in the order the query names them.
    pub lifted: Vec<ColumnKey>,
}

impl ValueTable {
    /// The table's key, as a column of the schema.
    pub fn key_column(&self) -> ColumnKey {
        ColumnKey::new(&self.name, &self.key)
    }
}

/// Whether `column` holds values rather than identities: a table of
/// values' key, or a column linked to one. A query may compare and filter
/// on it as on any other value.
pub fn is_value_column(schema: &SchemaDefinition, column: &ColumnKey) -> bool {
    schema.is_value_table(&column.table_name)
        || schema.col_groups().iter().any(|group| {
            group.columns.contains(column)
                && group
                    .columns
                    .iter()
                    .any(|c| schema.is_value_table(&c.table_name))
        })
}

/// Which part of an entity filter a condition is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// On the value itself, or on an aggregation along a route.
    Value,
    /// On the other columns of the entity's table.
    Member,
    /// Both, in one `OR` or `NOT`.
    Mixed,
}

fn part_of(node: &NodeRef, entity: &ColumnKey) -> Part {
    let n = node.borrow();
    match &n.kind {
        Kind::Condition { target, .. } => match ast::column_name(target) {
            Some(column) if column.table_name == entity.table_name && column != *entity => {
                Part::Member
            }
            _ => Part::Value,
        },
        Kind::Logical { left, right, .. } => {
            let mut parts = vec![part_of(left, entity)];
            parts.extend(right.as_ref().map(|r| part_of(r, entity)));
            if parts.iter().all(|p| *p == Part::Value) {
                Part::Value
            } else if parts.iter().all(|p| *p == Part::Member) {
                Part::Member
            } else {
                Part::Mixed
            }
        }
        _ => Part::Value,
    }
}

/// The conditions `node` and-s together, in order.
fn conjuncts(node: &NodeRef, into: &mut Vec<NodeRef>) {
    let both = match &node.borrow().kind {
        Kind::Logical {
            left,
            op: BoolOp::And,
            right: Some(right),
        } => Some((left.clone(), right.clone())),
        _ => None,
    };
    match both {
        Some((left, right)) => {
            conjuncts(&left, into);
            conjuncts(&right, into);
        }
        None => into.push(node.clone()),
    }
}

fn and_all(parts: Vec<NodeRef>) -> Result<Option<NodeRef>, ValidationResponse> {
    let mut parts = parts.into_iter();
    let Some(mut all) = parts.next() else {
        return Ok(None);
    };
    for part in parts {
        all = ast::and(all, part).map_err(built)?;
    }
    Ok(Some(all))
}

fn built(error: ast::BuildError) -> ValidationResponse {
    ValidationResponse::error(ValidationError::new(
        "Invalid syntax",
        error.message().to_owned(),
        codes::PARSE_SYNTAX,
        None,
    ))
}

/// Every column `node` names outside an aggregation, in order.
fn member_columns(node: &NodeRef, into: &mut Vec<ColumnKey>) {
    if ast::is_aggregation(node) {
        return;
    }
    if let Some(column) = ast::column_name(node)
        && !into.contains(&column)
    {
        into.push(column);
    }
    for child in ast::children(node) {
        member_columns(&child, into);
    }
}

/// `node` read at the value's level: each member term lifted to "some
/// member row holds it", `COUNT(T.* WHERE term, -INF, 0, days) > 0`, each
/// value term written onto the table's key. `on` is the count's `ON`.
fn lifted(
    node: &NodeRef,
    entity: &ColumnKey,
    rename: &dyn Fn(&ColumnKey) -> Option<ColumnKey>,
    on: &[PathItem],
    columns: &mut Vec<ColumnKey>,
) -> Result<NodeRef, ValidationResponse> {
    match part_of(node, entity) {
        Part::Value => ast::copy(node, rename).map_err(built),
        Part::Member => {
            member_columns(node, columns);
            let location = Some(ast::get_location(node)).filter(|l| l.data_available);
            let star = ast::column(
                ColumnKey::new(&entity.table_name, "*"),
                Vec::new(),
                location,
            )
            .map_err(built)?;
            let term = ast::copy(node, &|_| None).map_err(built)?;
            let rows = ast::filter(star, term, location).map_err(built)?;
            let window = DateOffsetRange::from_i64(None, 0, TimeUnit::Days).map_err(|message| {
                ValidationResponse::error(ValidationError::new(
                    "Invalid syntax",
                    message,
                    codes::PARSE_SYNTAX,
                    None,
                ))
            })?;
            let count = ast::aggregation(
                rows,
                AggregationType::Count,
                Some(window),
                Vec::new(),
                on.to_vec(),
                location,
            )
            .map_err(built)?;
            let zero = ast::constant(
                ConstValue::Text("0".to_owned()),
                Some(NodeDtype::Plain(Dtype::Int)),
                location,
                Reader {
                    year: None,
                    pads_year: true,
                },
            )
            .map_err(built)?;
            ast::condition(count, ">", zero, location).map_err(built)
        }
        Part::Mixed => {
            let (left, op, right) = match &node.borrow().kind {
                Kind::Logical { left, op, right } => (left.clone(), *op, right.clone()),
                _ => return ast::copy(node, rename).map_err(built),
            };
            let location = node.borrow().base.location;
            let left = lifted(&left, entity, rename, on, columns)?;
            let right = right
                .map(|r| lifted(&r, entity, rename, on, columns))
                .transpose()?;
            ast::logical(left, op, right, location).map_err(built)
        }
    }
}

/// `query`, which predicts for each value of `table`'s entity column,
/// rewritten onto `table`; the member part of its entity filter, typed
/// against `schema`, and the columns a mixed condition lifted, written
/// into `table`.
pub fn rewrite(
    query: &ParsedQuery,
    schema: &SchemaDefinition,
    table: &mut ValueTable,
) -> Result<ParsedQuery, ValidationResponse> {
    let Some(entity) = table.entity.clone() else {
        return Ok(query.clone());
    };
    let split = split(query, schema, &entity, &table.key_column())?;
    table.member = split.member;
    for column in split.lifted {
        if !table.lifted.contains(&column) {
            table.lifted.push(column);
        }
    }
    Ok(split.query)
}

/// A query rewritten from a column of a table onto the key of another, and
/// its entity filter split ([`split`]).
pub struct Split {
    /// The query, its entity the key, holding the value part of the
    /// entity filter.
    pub query: ParsedQuery,
    /// The member part of the entity filter, over the column's table,
    /// typed: which of its rows count toward each entity.
    pub member: Option<NodeRef>,
    /// The member columns a condition mixing both parts lifted to the
    /// entity's level, in the order the query names them.
    pub lifted: Vec<ColumnKey>,
}

/// `query`, whose entity is `entity`, rewritten onto `key`: the entity,
/// each reference to `entity` in the value part of the entity filter, and
/// the entities `FOR` names. The member part, the conditions on the other
/// columns of `entity`'s table, is split off and typed against `schema`; a
/// condition mixing both in one `OR` or `NOT` is lifted to the key's
/// level.
pub fn split(
    query: &ParsedQuery,
    schema: &SchemaDefinition,
    entity: &ColumnKey,
    key: &ColumnKey,
) -> Result<Split, ValidationResponse> {
    let entity = entity.clone();
    let key = key.clone();
    let mut lifted_columns: Vec<ColumnKey> = Vec::new();
    let rename = |column: &ColumnKey| (*column == entity).then(|| key.clone());
    let column_node = query.entity_column_obj();
    let location = column_node.borrow().base.location;
    let condition = match &query.entity_ast.borrow().kind {
        Kind::Filter { condition, .. } => Some(condition.clone()),
        _ => None,
    };
    let mut value_parts = Vec::new();
    let mut member_parts = Vec::new();
    if let Some(condition) = &condition {
        let mut all = Vec::new();
        conjuncts(condition, &mut all);
        for part in all {
            match part_of(&part, &entity) {
                Part::Value => value_parts.push(ast::copy(&part, &rename).map_err(built)?),
                Part::Member => member_parts.push(ast::copy(&part, &|_| None).map_err(built)?),
                Part::Mixed => {
                    let holding = schema.table(&entity.table_name);
                    let timed = holding.is_some_and(|t| t.time_col.is_some());
                    // With several dates, the count names the first: when a row is known.
                    let on: Vec<PathItem> = holding
                        .filter(|t| !t.later_time_cols.is_empty())
                        .and_then(|t| t.time_col.as_ref())
                        .map(|first| PathItem {
                            key: HopKey::column(&ColumnKey::new(&entity.table_name, first)),
                            location: None,
                        })
                        .into_iter()
                        .collect();
                    if !timed {
                        return Err(ValidationResponse::error(ValidationError::new(
                            "Table missing a time column",
                            format!(
                                "{}: The condition {} mixes the other columns of table '{}' \
                                 with the value of {entity}, so it is read as some member row \
                                 holding it by the anchor time, which needs a time column on \
                                 table '{}'. Split the condition with AND, or give the table \
                                 a time column.",
                                ast::get_location(&part).message_start(),
                                ast::to_string(&part),
                                entity.table_name,
                                entity.table_name,
                            ),
                            codes::TIME_TABLE_HAS_NO_TIME_COLUMN,
                            Span::at(ast::get_location(&part)),
                        )));
                    }
                    let mut columns = Vec::new();
                    value_parts.push(lifted(&part, &entity, &rename, &on, &mut columns)?);
                    for column in columns {
                        if !lifted_columns.contains(&column) {
                            lifted_columns.push(column);
                        }
                    }
                }
            }
        }
    }
    let mut member_filter = None;
    if let Some(member) = and_all(member_parts)? {
        let holding = schema.table(&entity.table_name);
        for column in ast::all_query_columns(&member) {
            if !holding.is_some_and(|t| t.cols.iter().any(|c| c.name == column.col_name)) {
                return Err(ValidationResponse::error(ValidationError::new(
                    "Unknown column name",
                    schema.absent_column(&column.table_name, &column.col_name),
                    codes::SCHEMA_UNKNOWN_COLUMN,
                    None,
                )));
            }
        }
        let types = TypeValidator {
            schema,
            allow_array_targets: false,
        };
        let response = types.check(&member);
        if !response.ok() {
            return Err(response);
        }
        member_filter = Some(member);
    }
    let column = ast::column(key.clone(), Vec::new(), location).map_err(built)?;
    let entity_ast = match and_all(value_parts)? {
        Some(condition) => ast::filter(column, condition, query.entity_ast.borrow().base.location)
            .map_err(built)?,
        None => column,
    };
    let none = |_: &ColumnKey| None;
    let copied = |node: &NodeRef, rename: &dyn Fn(&ColumnKey) -> Option<ColumnKey>| {
        ast::copy(node, rename).map_err(built)
    };
    let query = ParsedQuery {
        entity_ast,
        entity_key: HopKey::column(&key),
        target_ast: copied(&query.target_ast, &none)?,
        whatif_ast: query
            .whatif_ast
            .as_ref()
            .map(|w| copied(w, &none))
            .transpose()?,
        rfm_entity_ids: query
            .rfm_entity_ids
            .as_ref()
            .map(|ids| copied(ids, &rename))
            .transpose()?,
        ..query.clone()
    };
    Ok(Split {
        query,
        member: member_filter,
        lifted: lifted_columns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Column, Link, TableDefinition};
    use crate::types::Stype;

    #[test]
    fn a_column_linked_to_a_table_of_values_holds_values() {
        let column = |name: &str, stype| Column {
            name: name.to_owned(),
            stype,
            dtype: Dtype::String,
        };
        let table = |cols, key: &str, values_of| TableDefinition {
            cols,
            key: vec![key.to_owned()],
            key_is_value: false,
            unique_cols: Vec::new(),
            time_col: None,
            later_time_cols: Vec::new(),
            end_time_col: None,
            values_of,
        };
        let city = ColumnKey::new("customers", "city");
        let schema = SchemaDefinition {
            tables: vec![
                (
                    "customers".to_owned(),
                    table(
                        vec![column("cid", Stype::Id), column("city", Stype::Categorical)],
                        "cid",
                        None,
                    ),
                ),
                (
                    "orders".to_owned(),
                    table(
                        vec![column("oid", Stype::Id), column("cid", Stype::Id)],
                        "oid",
                        None,
                    ),
                ),
                (
                    "cities".to_owned(),
                    table(vec![column("city", Stype::Id)], "city", Some(city.clone())),
                ),
            ],
            links: vec![
                Link {
                    from: HopKey::column(&ColumnKey::new("orders", "cid")),
                    to: HopKey::column(&ColumnKey::new("customers", "cid")),
                },
                Link {
                    from: HopKey::column(&city),
                    to: HopKey::column(&ColumnKey::new("cities", "city")),
                },
            ],
            left_out: vec![],
        };
        assert!(is_value_column(&schema, &city));
        assert!(is_value_column(&schema, &ColumnKey::new("cities", "city")));
        assert!(!is_value_column(&schema, &ColumnKey::new("orders", "cid")));
    }
}
