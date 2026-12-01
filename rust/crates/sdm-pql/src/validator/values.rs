// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables of a column's values (`docs/development/designs/per-value-entities.md`).
//!
//! `FOR EACH T.c`, where `c` is neither `T`'s primary key nor a link,
//! predicts once per distinct value of `c`: the entity is a table of the
//! values, `V(T.c)`, which this module adds to the schema a query is
//! resolved against, with a link `T.c -> V`. A link the schema holds to a
//! column that is not its table's key (issue 5) goes through the same kind
//! of table: `A.x -> V(B.y)` and `B.y -> V(B.y)`, so a value no row of `B`
//! holds still has a row of its own. Route enumeration, the carried route
//! (`aggregation-along-a-chain.md`) and its tie rules see these links like
//! any other.
//!
//! [`resolve_entity`] resolves `FOR EACH T.c` once, before routes are
//! enumerated, in the order of `ambiguous-links.md`, Decision 1: the
//! primary key first, then a single-column foreign key, which names the
//! rows it refers to ([`super::links`]), then a table of values, which also
//! covers a link to a non-unique column.
//!
//! A query on a table of values is rewritten onto it ([`rewrite`]): the
//! entity is the table's key, and the entity filter splits into its value
//! part, which chooses the values predicted, and its member part, which
//! chooses the rows of `T` that count toward each value and which the
//! table carries instead of the query. A condition mixing both in one `OR`
//! or `NOT` is read at the value's level: each member term is lifted to
//! "some member row holds it" (`COUNT(T.* WHERE term, -INF, 0, days) > 0`)
//! and no member filter applies.

use crate::ast::{self, ConstValue, Kind, NodeDtype, NodeRef};
use crate::codes;
use crate::dates::Reader;
use crate::dor::DateOffsetRange;
use crate::query::ParsedQuery;
use crate::response::{Span, ValidationError, ValidationResponse};
use crate::schema::{Column, ColumnKey, ColumnKeyGroup, SchemaDefinition, TableDefinition};
use crate::types::{AggregationType, BoolOp, Dtype, Stype, TimeUnit};

use super::type_validator::TypeValidator;

/// The prefix of a table of values' name.
pub const PREFIX: &str = "__kumo_values_";
/// A table of values' size feature: how many member rows hold the value.
pub const ROWS: &str = "__kumo_rows";
/// A table of values' time column: the earliest time of a member row
/// holding the value.
pub const FIRST: &str = "__kumo_first";

/// The name of the table of `table.column`'s values: the prefix, then the
/// hexadecimal of each name's UTF-8, joined by `_`, as a folded key's name
/// is written.
pub fn table_name(table: &str, column: &str) -> String {
    let hex = |s: &str| s.bytes().map(|b| format!("{b:02x}")).collect::<String>();
    format!("{PREFIX}{}_{}", hex(table), hex(column))
}

/// The table and column whose values the table of values `name` holds,
/// read back from its name ([`table_name`]); `None` for any other table.
pub fn decoded(name: &str) -> Option<(String, String)> {
    let hex = name.strip_prefix(PREFIX)?;
    let (table, column) = hex.split_once('_')?;
    let text = |hex: &str| -> Option<String> {
        let bytes: Option<Vec<u8>> = (0..hex.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok())
            .collect();
        String::from_utf8(bytes?).ok()
    };
    Some((text(table)?, text(column)?))
}

/// A table as a message names it: a table of values as the values of the
/// column it holds, never by its internal name; any other as itself.
pub fn shown(name: &str) -> String {
    match decoded(name) {
        Some((table, column)) => format!("values of {table}.{column}"),
        None => name.to_owned(),
    }
}

/// `text` with every table of values it names written as [`shown`] writes
/// it, and its key column (`<table of values>.<column>`) as the column it
/// holds the values of: the one place an internal name is turned back into
/// the caller's, for every message that leaves the validator.
pub fn spoken(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(PREFIX) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let end = PREFIX.len()
            + tail[PREFIX.len()..]
                .find(|c: char| !(c.is_ascii_hexdigit() || c == '_'))
                .unwrap_or(tail.len() - PREFIX.len());
        let name = &tail[..end];
        rest = &tail[end..];
        match decoded(name) {
            Some((table, column)) => {
                let key = format!(".{column}");
                if let Some(after) = rest.strip_prefix(&key) {
                    out.push_str(&format!("{table}.{column}"));
                    rest = after;
                } else {
                    out.push_str(&format!("values of {table}.{column}"));
                }
            }
            None => out.push_str(name),
        }
    }
    out.push_str(rest);
    out
}

/// Whether `name` names a table of values.
pub fn is_value_table(name: &str) -> bool {
    name.starts_with(PREFIX)
}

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

/// What `FOR EACH T.c` names (`ambiguous-links.md`, Decision 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entity {
    /// (a) `c` is `T`'s primary key: the rows of `T`, as ever.
    Key,
    /// (b) `c` is a single-column foreign key: the rows it refers to,
    /// reached through it alone ([`super::links`]).
    Link,
    /// (c) any other column: a table of its values.
    Values,
    /// A table or column the schema does not hold, or one no value of
    /// which can key a table: left to the checks that name it.
    Unresolved,
}

/// How the entity `column` resolves against `schema`.
pub fn resolve_entity(schema: &SchemaDefinition, column: &ColumnKey) -> Entity {
    let Some(table) = schema.table(&column.table_name) else {
        return Entity::Unresolved;
    };
    let Some(held) = table.cols.iter().find(|c| c.name == column.col_name) else {
        return Entity::Unresolved;
    };
    if table.pkey.as_ref() == Some(&column.col_name) {
        return Entity::Key;
    }
    if is_value_table(&column.table_name) || element_dtype(held.dtype).is_none() {
        return Entity::Unresolved;
    }
    let refers_to_a_key = schema.col_groups.iter().any(|group| {
        group.columns.contains(column)
            && group.columns.iter().any(|other| {
                other != column
                    && schema
                        .table(&other.table_name)
                        .and_then(|t| t.pkey.as_ref())
                        == Some(&other.col_name)
            })
    });
    if refers_to_a_key {
        return Entity::Link;
    }
    Entity::Values
}

/// The type of a table of values' key over a column of `dtype`: its own,
/// or its elements' for a list, each of whose elements is a value; `None`
/// for a type no value of which keys a table.
fn element_dtype(dtype: Dtype) -> Option<Dtype> {
    match dtype {
        Dtype::Floatlist => Some(Dtype::Float),
        Dtype::Intlist => Some(Dtype::Int),
        Dtype::Stringlist => Some(Dtype::String),
        Dtype::Binary | Dtype::Unsupported | Dtype::Timedelta => None,
        other => Some(other),
    }
}

/// Whether a group of linked columns links to a column that is not its
/// table's key: no column of it is its table's key, and none is a table
/// of values'.
fn links_to_a_value(schema: &SchemaDefinition, group: &ColumnKeyGroup) -> bool {
    group.columns.len() > 1
        && group.columns.iter().all(|c| {
            !is_value_table(&c.table_name)
                && schema.table(&c.table_name).is_some_and(|t| {
                    t.pkey.as_ref() != Some(&c.col_name)
                        && t.cols.iter().any(|h| h.name == c.col_name)
                })
        })
}

/// `schema` with a table of values for each link to a column that is not
/// its table's key, and one for `entity` where the query predicts for each
/// of its values (shared with such a link's table where the column is one
/// of its ends), each linked to the columns holding its values; and those
/// tables. `None` for the schema where it needs none.
pub fn augment(
    schema: &SchemaDefinition,
    entity: Option<&ColumnKey>,
) -> (Option<SchemaDefinition>, Vec<ValueTable>) {
    let mut tables: Vec<ValueTable> = Vec::new();
    let mut groups = Vec::new();
    for group in &schema.col_groups {
        if !links_to_a_value(schema, group) {
            groups.push(group.clone());
            continue;
        }
        let Some(referenced) = group.columns.last() else {
            continue;
        };
        let name = table_name(&referenced.table_name, &referenced.col_name);
        match tables.iter_mut().find(|t| t.name == name) {
            Some(table) => {
                for column in &group.columns {
                    if !table.columns.contains(column) {
                        let at = table.columns.len() - 1;
                        table.columns.insert(at, column.clone());
                    }
                }
            }
            None => tables.push(ValueTable {
                name,
                key: referenced.col_name.clone(),
                columns: group.columns.clone(),
                entity: None,
                member: None,
                lifted: Vec::new(),
            }),
        }
    }
    if let Some(entity) = entity {
        match tables.iter_mut().find(|t| t.columns.contains(entity)) {
            Some(table) => table.entity = Some(entity.clone()),
            None => tables.push(ValueTable {
                name: table_name(&entity.table_name, &entity.col_name),
                key: entity.col_name.clone(),
                columns: vec![entity.clone()],
                entity: Some(entity.clone()),
                member: None,
                lifted: Vec::new(),
            }),
        }
    }
    if tables.is_empty() {
        return (None, tables);
    }
    let mut augmented = SchemaDefinition {
        tables: schema.tables.clone(),
        col_groups: groups,
        left_out: schema.left_out.clone(),
    };
    for table in &tables {
        let holding = table.columns.last().and_then(|c| {
            let definition = schema.table(&c.table_name)?;
            let column = definition.cols.iter().find(|h| h.name == c.col_name)?;
            Some((definition, column))
        });
        let Some((definition, column)) = holding else {
            continue;
        };
        let timed = table.columns.len() == 1 && definition.time_col.is_some();
        let mut cols = vec![
            Column {
                name: table.key.clone(),
                stype: Stype::Id,
                dtype: element_dtype(column.dtype).unwrap_or(column.dtype),
            },
            Column {
                name: ROWS.to_owned(),
                stype: Stype::Numerical,
                dtype: Dtype::Int,
            },
        ];
        if timed {
            cols.push(Column {
                name: FIRST.to_owned(),
                stype: Stype::Timestamp,
                dtype: Dtype::Date,
            });
        }
        augmented.tables.push((
            table.name.clone(),
            TableDefinition {
                cols,
                pkey: Some(table.key.clone()),
                time_col: timed.then(|| FIRST.to_owned()),
                end_time_col: None,
            },
        ));
        let mut columns = table.columns.clone();
        columns.push(table.key_column());
        augmented.col_groups.push(ColumnKeyGroup { columns });
    }
    (Some(augmented), tables)
}

/// Whether `column` holds values rather than identities: a table of
/// values' key, or a column linked to one. A query may compare and filter
/// on it as on any other value.
pub fn is_value_column(schema: &SchemaDefinition, column: &ColumnKey) -> bool {
    is_value_table(&column.table_name)
        || schema.col_groups.iter().any(|group| {
            group.columns.contains(column)
                && group.columns.iter().any(|c| is_value_table(&c.table_name))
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
/// value term written onto the table's key.
fn lifted(
    node: &NodeRef,
    entity: &ColumnKey,
    rename: &dyn Fn(&ColumnKey) -> Option<ColumnKey>,
    columns: &mut Vec<ColumnKey>,
) -> Result<NodeRef, ValidationResponse> {
    match part_of(node, entity) {
        Part::Value => ast::copy(node, rename).map_err(built),
        Part::Member => {
            member_columns(node, columns);
            let location = Some(ast::get_location(node)).filter(|l| l.data_available);
            let star =
                ast::column(ColumnKey::new(&entity.table_name, "*"), location).map_err(built)?;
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
            let count = ast::aggregation(rows, AggregationType::Count, Some(window), location)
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
            let left = lifted(&left, entity, rename, columns)?;
            let right = right
                .map(|r| lifted(&r, entity, rename, columns))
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
                    let timed = schema
                        .table(&entity.table_name)
                        .is_some_and(|t| t.time_col.is_some());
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
                    value_parts.push(lifted(&part, &entity, &rename, &mut columns)?);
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
            allow_timestamp_arrays: true,
        };
        let response = types.check(&member);
        if !response.ok() {
            return Err(response);
        }
        member_filter = Some(member);
    }
    let column = ast::column(key.clone(), location).map_err(built)?;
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

    fn schema() -> SchemaDefinition {
        let column = |name: &str, dtype| Column {
            name: name.to_owned(),
            stype: Stype::Categorical,
            dtype,
        };
        SchemaDefinition {
            tables: vec![
                (
                    "customers".to_owned(),
                    TableDefinition {
                        cols: vec![
                            column("cid", Dtype::Int),
                            column("city", Dtype::String),
                            column("joined", Dtype::Date),
                        ],
                        pkey: Some("cid".to_owned()),
                        time_col: Some("joined".to_owned()),
                        end_time_col: None,
                    },
                ),
                (
                    "orders".to_owned(),
                    TableDefinition {
                        cols: vec![column("oid", Dtype::Int), column("cid", Dtype::Int)],
                        pkey: Some("oid".to_owned()),
                        time_col: None,
                        end_time_col: None,
                    },
                ),
            ],
            col_groups: vec![ColumnKeyGroup {
                columns: vec![
                    ColumnKey::new("orders", "cid"),
                    ColumnKey::new("customers", "cid"),
                ],
            }],
            left_out: vec![],
        }
    }

    #[test]
    fn a_message_names_a_table_of_values_by_the_callers_column() {
        let name = table_name("customers", "city");
        assert_eq!(
            spoken(&format!(
                "Entity '{name}.city' cannot reach '{name}' from 'orders'."
            )),
            "Entity 'customers.city' cannot reach 'values of customers.city' from 'orders'."
        );
        assert_eq!(spoken("nothing hidden here"), "nothing hidden here");
    }

    #[test]
    fn a_column_resolves_as_a_key_a_link_or_values() {
        let schema = schema();
        let at = |t: &str, c: &str| resolve_entity(&schema, &ColumnKey::new(t, c));
        assert_eq!(at("customers", "cid"), Entity::Key);
        assert_eq!(at("orders", "cid"), Entity::Link);
        assert_eq!(at("customers", "city"), Entity::Values);
        assert_eq!(at("customers", "nowhere"), Entity::Unresolved);
    }

    #[test]
    fn a_table_of_values_is_keyed_by_the_column_and_linked_to_it() {
        let schema = schema();
        let city = ColumnKey::new("customers", "city");
        let (augmented, tables) = augment(&schema, Some(&city));
        let augmented = augmented.unwrap();
        let [table] = tables.as_slice() else {
            panic!("{tables:?}")
        };
        assert_eq!(table.name, table_name("customers", "city"));
        let definition = augmented.table(&table.name).unwrap();
        assert_eq!(definition.pkey.as_deref(), Some("city"));
        assert_eq!(definition.time_col.as_deref(), Some(FIRST));
        assert!(is_value_column(&augmented, &city));
        assert!(!is_value_column(
            &augmented,
            &ColumnKey::new("orders", "cid")
        ));
    }
}
