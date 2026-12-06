// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Advice for accepted temporal queries that filter supplied, undated values.
//! Hosts retain the configuration key on their query/materializer, independently
//! of sampling state, so labels and materialization share one notice lifetime.

use sdm_contract::graph::SchemaGraph;
use sdm_contract::names::derived_time_written;
use sdm_contract::pql::{CheckedQuery, NodeKind, PqlNode};
use sdm_contract::question::Question;
use sdm_contract::{CoreWarning, Detail, Sentence};

pub(crate) fn notice(
    query: &CheckedQuery,
    schema: &SchemaGraph,
    question: &Question,
    canonical: &str,
) -> Option<CoreWarning> {
    if query.target.range.is_none()
        || !(reads_undated(&query.entity, schema, false)
            || reads_undated(&query.target, schema, false)
            || query
                .assuming
                .as_ref()
                .is_some_and(|n| reads_undated(n, schema, true))
            || query
                .link
                .as_ref()
                .and_then(|l| l.member.as_ref())
                .is_some_and(|n| reads_undated(n, schema, true))
            || query
                .value_entity
                .as_ref()
                .and_then(|v| v.member.as_ref())
                .is_some_and(|n| reads_undated(n, schema, true)))
    {
        return None;
    }
    // Configuration only: no source values, scoring rows, batch sizes, draw
    // counts or anchors. A changed query, link choice or schema/time assignment
    // gets its own notice; unchanged sampling and coverage retries do not.
    // Runtime clock normalization (including a SQL source's stored text) adds
    // hidden columns. Key their original spelling, not those execution details.
    let tables: Vec<_> = schema
        .tables
        .iter()
        .map(|t| {
            let columns: Vec<_> = t
                .columns
                .iter()
                .filter(|c| derived_time_written(&c.name).is_none())
                .map(|c| (&c.name, c.dtype, c.stype))
                .collect();
            let original =
                |name: &String| derived_time_written(name).unwrap_or_else(|| name.clone());
            (
                &t.name,
                &t.key,
                t.time_column.as_ref().map(original),
                t.end_time_column.as_ref().map(original),
                columns,
            )
        })
        .collect();
    let links: Vec<_> = schema
        .links
        .iter()
        .map(|l| (&l.child, &l.child_columns, &l.parent, &l.parent_columns))
        .collect();
    let bytes =
        serde_json::to_vec(&(canonical, &question.via, &question.window_on, tables, links)).ok()?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(CoreWarning::new(
        Sentence::UndatedFilterValues,
        "This filter uses supplied values for all dates. Historical values are not reconstructed.",
    ).with_field("configuration", Detail::text(format!("undated_filter:{hash:016x}"))))
}

fn reads_undated(node: &PqlNode, schema: &SchemaGraph, filtering: bool) -> bool {
    match &node.kind {
        NodeKind::Column { column } => {
            filtering
                && schema
                    .table(&column.table)
                    .is_some_and(|t| t.time_column.is_none())
        }
        NodeKind::Filter { target, condition } => {
            reads_undated(target, schema, filtering) || reads_undated(condition, schema, true)
        }
        NodeKind::Condition { target, value, .. } => {
            reads_undated(target, schema, filtering) || reads_undated(value, schema, filtering)
        }
        NodeKind::Logical { left, right, .. } => {
            reads_undated(left, schema, filtering)
                || right
                    .as_ref()
                    .is_some_and(|n| reads_undated(n, schema, filtering))
        }
        NodeKind::Aggregation { target, .. } | NodeKind::Join { target, .. } => {
            reads_undated(target, schema, filtering)
        }
        NodeKind::Constant { .. } => false,
    }
}
