// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link named as the entity (`docs/development/designs/ambiguous-links.md`).
//!
//! `FOR EACH T.c`, where `c` is a single-column foreign key of `T` to the
//! primary key of `P`, predicts for the rows of `P`, and the labels follow
//! that link and no other: the link `L` is `T.c -> P.key`. The query is
//! rewritten onto `P.key` ([`rewrite`]), so every check that reads the
//! entity sees `P`, and the validated query carries `L`. The caller finds
//! `L` and hands it in ([`crate::Resolving`]). An aggregation
//! reaching `P` follows a route up to `T` and then `L`, as the caller's
//! routes give it ([`crate::Routes`]).

use crate::ast::NodeRef;
use crate::query::ParsedQuery;
use crate::response::ValidationResponse;
use crate::schema::{ColumnKey, Link, SchemaDefinition};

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
