// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables of a column's values (`docs/development/designs/per-value-entities.md`).
//!
//! `FOR EACH T.c`, where `c` is not `T`'s primary key,
//! predicts once per distinct value of `c`: the entity is a table of the
//! values, `V(T.c)`, which joins the schema a query is
//! resolved against, with a link `T.c -> V`. `FOR EACH T.(a, b)` predicts
//! once per distinct combination, keyed in the order written, linked by
//! pairs `T.(a, b) -> V`.
//!
//! The caller resolves `FOR EACH T.c` and joins the tables of values into
//! the schema before the query is resolved (`sdm-plan`), and hands both in
//! ([`crate::Resolving`]): the query is resolved against the joined
//! schema, whose tables of values name the column they hold
//! ([`crate::schema::TableDefinition::values_of`]).
//!
//! A query on a table of values is rewritten onto it ([`rewrite`]): the
//! entity, and each of its columns where the entity filter and `FOR` name
//! it, become the table's key. The entity filter only picks values: a
//! condition on another column of `T` stays as written and is refused as a
//! column many rows hold.

use crate::ast::{self, HopKey, NodeRef};
use crate::codes;
use crate::query::ParsedQuery;
use crate::response::{ValidationError, ValidationResponse};
use crate::schema::{ColumnKey, SchemaDefinition};

/// One table of values a request adds to its graph.
#[derive(Clone, Debug)]
pub struct ValueTable {
    pub name: String,
    /// The table's key: the values, under the names of the columns holding
    /// them, in the order of [`ValueTable::entity`].
    pub key: Vec<String>,
    /// The columns linked to the table, whose distinct combinations are its
    /// rows: the entity's.
    pub columns: Vec<ColumnKey>,
    /// The entity's columns, where the query predicts for each value or
    /// combination of values, in the order the query writes them.
    pub entity: Option<HopKey>,
}

impl ValueTable {
    /// The table's key, as a key of the schema.
    pub fn hop_key(&self) -> HopKey {
        HopKey {
            table: self.name.clone(),
            columns: self.key.clone(),
        }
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

fn built(error: ast::BuildError) -> ValidationResponse {
    ValidationResponse::error(ValidationError::new(
        "Invalid syntax",
        error.message().to_owned(),
        codes::PARSE_SYNTAX,
        None,
    ))
}

/// `query`, which predicts for each value of `table`'s entity columns,
/// rewritten onto `table`'s key: the entity, and each of its columns where
/// the entity filter and `FOR` name it, as the key's column in its place.
/// Every other condition stays as written.
pub fn rewrite(query: &ParsedQuery, table: &ValueTable) -> Result<ParsedQuery, ValidationResponse> {
    let Some(entity) = &table.entity else {
        return Ok(query.clone());
    };
    let key = table.hop_key();
    let entity = entity.column_keys();
    let rename = |column: &ColumnKey| {
        let at = entity.iter().position(|c| c == column)?;
        Some(ColumnKey::new(&key.table, key.columns.get(at)?))
    };
    let none = |_: &ColumnKey| None;
    let copied = |node: &NodeRef, rename: &dyn Fn(&ColumnKey) -> Option<ColumnKey>| {
        ast::copy(node, rename).map_err(built)
    };
    Ok(ParsedQuery {
        entity_ast: copied(&query.entity_ast, &rename)?,
        entity_key: key.clone(),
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Column, Link, TableDefinition};
    use crate::types::{Dtype, Stype};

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
