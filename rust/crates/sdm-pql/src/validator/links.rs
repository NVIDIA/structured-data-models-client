// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link named as the entity (`docs/development/designs/ambiguous-links.md`).
//!
//! `FOR EACH T.c`, where `c` is a single-column foreign key of `T` to the
//! primary key of `P`, predicts for the rows of `P`, and the labels follow
//! that link and no other: the link `L` is `T.c -> P.key`. The query is
//! rewritten onto `P.key` ([`rewrite`]), so every check that reads the
//! entity sees `P`, and the validated query carries `L`. An aggregation
//! reaching `P` follows a route up to `T` and then `L`
//! ([`super::join::JoinValidator::entity_routes`]).

use crate::ast::NodeRef;
use crate::query::ParsedQuery;
use crate::response::ValidationResponse;
use crate::schema::{ColumnKey, Link, SchemaDefinition};

/// The link `column` names, where it is a single-column foreign key: from
/// the column to the primary key of the table it refers to. The referenced
/// table is the first in the schema's order whose key the column's group
/// holds, other than the column itself.
pub fn named(schema: &SchemaDefinition, column: &ColumnKey) -> Option<Link> {
    schema
        .col_groups()
        .iter()
        .filter(|group| group.columns.contains(column))
        .find_map(|group| {
            group
                .columns
                .iter()
                .find(|other| {
                    *other != column
                        && schema
                            .table(&other.table_name)
                            .and_then(|t| t.pkey.as_ref())
                            == Some(&other.col_name)
                })
                .map(|key| Link {
                    from: column.clone(),
                    to: key.clone(),
                })
        })
}

/// A link named as the entity, as the validated query carries it.
#[derive(Clone, Debug)]
pub struct NamedLink {
    /// From the named column to the key it refers to.
    pub link: Link,
    /// The member part of the entity filter, over the link's table, typed:
    /// which of its rows reach the entity through the link. The link's
    /// column is read as null in every other row.
    pub member: Option<NodeRef>,
    /// The columns of the link's table a condition mixing both parts of the
    /// entity filter lifted to the entity's level, in the order the query
    /// names them.
    pub lifted: Vec<ColumnKey>,
}

/// `query`, which names `link` as its entity, rewritten onto the key the
/// link refers to: the entity, the entity filter's references to the
/// link's column, and the entities `FOR` names. The entity filter splits
/// as for a table of values (`per-value-entities.md`): a condition on
/// another column of the link's table chooses which of its rows reach the
/// entity through the link ([`NamedLink::member`]); any other chooses
/// which entities are predicted.
pub fn rewrite(
    query: &ParsedQuery,
    schema: &SchemaDefinition,
    link: Link,
) -> Result<(ParsedQuery, NamedLink), ValidationResponse> {
    let split = super::values::split(query, schema, &link.from, &link.to)?;
    Ok((
        split.query,
        NamedLink {
            link,
            member: split.member,
            lifted: split.lifted,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Column, TableDefinition};
    use crate::types::{Dtype, Stype};

    fn table(columns: &[&str], key: &str) -> TableDefinition {
        TableDefinition {
            cols: columns
                .iter()
                .map(|name| Column {
                    name: (*name).to_owned(),
                    stype: Stype::Id,
                    dtype: Dtype::Int,
                })
                .collect(),
            pkey: Some(key.to_owned()),
            time_col: None,
            end_time_col: None,
            values_of: None,
        }
    }

    #[test]
    fn a_link_column_names_the_key_it_refers_to() {
        let schema = SchemaDefinition {
            tables: vec![
                ("addresses".to_owned(), table(&["aid"], "aid")),
                ("orders".to_owned(), table(&["oid", "ship", "bill"], "oid")),
                ("employees".to_owned(), table(&["eid", "manager"], "eid")),
            ],
            links: vec![
                Link {
                    from: ColumnKey::new("orders", "ship"),
                    to: ColumnKey::new("addresses", "aid"),
                },
                Link {
                    from: ColumnKey::new("orders", "bill"),
                    to: ColumnKey::new("addresses", "aid"),
                },
                Link {
                    from: ColumnKey::new("employees", "manager"),
                    to: ColumnKey::new("employees", "eid"),
                },
            ],
            left_out: vec![],
            value_tables: vec![],
            naming: crate::schema::tests::naming(),
        };
        let ship = ColumnKey::new("orders", "ship");
        assert_eq!(
            named(&schema, &ship),
            Some(Link {
                from: ship,
                to: ColumnKey::new("addresses", "aid"),
            })
        );
        let manager = ColumnKey::new("employees", "manager");
        assert_eq!(
            named(&schema, &manager).map(|l| l.to),
            Some(ColumnKey::new("employees", "eid"))
        );
        assert_eq!(named(&schema, &ColumnKey::new("orders", "oid")), None);
    }
}
