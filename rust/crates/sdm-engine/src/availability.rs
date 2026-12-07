// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Historical availability uses the nearest configured clock on every parent
//! branch. A branch stops at its first clock; revisiting a table ends a cycle.
//! Clock-free branches do not invent a time or make an otherwise dated row fail.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::GraphLink;

use crate::graph::Graph;

pub type ClockPath = Vec<GraphLink>;

/// Paths are topology-only and are shared by the source and frame samplers.
/// An empty path means the row has its own clock; no paths means unknown.
pub fn clock_paths(graph: &Graph) -> BTreeMap<String, Vec<ClockPath>> {
    fn visit(
        graph: &Graph,
        name: &str,
        seen: &mut BTreeSet<String>,
        path: &mut ClockPath,
        out: &mut Vec<ClockPath>,
    ) {
        if !seen.insert(name.to_owned()) {
            return;
        }
        if graph
            .table(name)
            .is_some_and(|table| table.time_column.is_some())
        {
            out.push(path.clone());
        } else {
            for edge in graph.edges.iter().filter(|edge| edge.child == name) {
                path.push(edge.clone());
                visit(graph, &edge.parent, seen, path, out);
                path.pop();
            }
        }
        seen.remove(name);
    }
    graph
        .tables
        .iter()
        .map(|table| {
            let mut out = Vec::new();
            visit(
                graph,
                &table.name,
                &mut BTreeSet::new(),
                &mut Vec::new(),
                &mut out,
            );
            (table.name.clone(), out)
        })
        .collect()
}

/// Every applicable clock must exist. The maximum is the first instant at
/// which all those clocks are available; this does not reorder sampled rows.
pub fn combine(left: Option<i64>, right: Option<i64>) -> Option<i64> {
    left.zip(right).map(|(left, right)| left.max(right))
}

/// Ambiguous scalar parent keys cannot establish historical availability.
pub fn repeated(table: &crate::graph::Table, duplicates: u64) -> sdm_contract::CoreError {
    use sdm_contract::{CoreError, Detail, Scalar, Sentence, names};
    let key = table.primary_key.as_deref().unwrap_or("");
    let key = match names::decode(key) {
        Some(names::Hidden::FoldedKey(parts)) => format!("({})", parts.join(", ")),
        _ => key.to_owned(),
    };
    CoreError::new(
        Sentence::RelationshipTargetRepeated,
        "availability parent key is not unique",
    )
    .with_field("target", Detail::text(format!("{}.{key}", table.name)))
    .with_field("duplicates", Detail::Scalar(Scalar::UInt64(duplicates)))
}

/// Keep explicitly requested entity identities intact when their model inputs
/// cannot be shown to exist at the examples' cutoffs.
pub fn unavailable_entity(table: &str, rows: usize) -> sdm_contract::CoreError {
    use sdm_contract::{CoreError, Detail, Scalar, Sentence};
    CoreError::new(
        Sentence::HistoricalEntityUnavailable,
        "entity historical availability is not established",
    )
    .with_field("table", Detail::text(table))
    .with_field("rows", Detail::Scalar(Scalar::UInt64(rows as u64)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Table;
    use sdm_contract::data::Relation;

    fn graph() -> Graph {
        Graph {
            tables: ["items", "orders", "customers", "clocks", "static"]
                .into_iter()
                .map(|name| Table {
                    name: name.into(),
                    source: Relation::named(name),
                    columns: vec![],
                    primary_key: None,
                    time_column: ["orders", "clocks"].contains(&name).then(|| "at".into()),
                    end_time_column: None,
                })
                .collect(),
            edges: [
                ("items", "orders"),
                ("orders", "clocks"),
                ("items", "customers"),
                ("customers", "items"),
                ("customers", "clocks"),
                ("items", "static"),
            ]
            .into_iter()
            .map(|(child, parent)| GraphLink {
                child: child.into(),
                parent: parent.into(),
                child_columns: vec!["fk".into()],
                parent_columns: vec!["id".into()],
            })
            .collect(),
        }
    }

    #[test]
    fn nearest_clocks_stop_at_timed_parents_and_cycles_terminate() {
        let paths = clock_paths(&graph());
        let paths: Vec<Vec<_>> = paths["items"]
            .iter()
            .map(|path| path.iter().map(|edge| edge.parent.as_str()).collect())
            .collect();
        assert_eq!(paths, [vec!["orders"], vec!["customers", "clocks"]]);
    }

    #[test]
    fn a_clock_free_branch_is_unknown_and_all_known_clocks_are_required() {
        assert!(clock_paths(&graph())["static"].is_empty());
        assert_eq!(combine(Some(3), Some(8)), Some(8));
        assert_eq!(combine(Some(3), None), None);
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;
    use crate::frames::Snapshot;
    use crate::graph::Table;
    use crate::random::Mt19937;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, TimestampNanosecondArray};
    use std::sync::Arc;

    fn ints(values: Vec<i64>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    #[test]
    fn frame_inputs_require_both_parent_clocks_at_each_examples_cutoff_before_sampling() {
        let graph = Graph {
            tables: ["products", "items", "orders", "policies"]
                .into_iter()
                .map(|name| Table {
                    name: name.into(),
                    source: name.into(),
                    columns: vec![],
                    primary_key: Some("id".into()),
                    time_column: ["orders", "policies"].contains(&name).then(|| "at".into()),
                    end_time_column: None,
                })
                .collect(),
            edges: [
                GraphLink::one("items", "product", "products", "id"),
                GraphLink::one("items", "order", "orders", "id"),
                GraphLink::one("items", "policy", "policies", "id"),
            ]
            .into(),
        };
        let clock = |times| {
            RecordBatch::try_from_iter([
                ("id", ints((0..5).collect())),
                (
                    "at",
                    Arc::new(TimestampNanosecondArray::from(times)) as ArrayRef,
                ),
            ])
            .unwrap()
        };
        let snapshot = Snapshot::new(
            &graph,
            BTreeMap::from([
                (
                    "products".into(),
                    RecordBatch::try_from_iter([("id", ints(vec![0]))]).unwrap(),
                ),
                (
                    "items".into(),
                    RecordBatch::try_from_iter([
                        ("id", ints((0..6).collect())),
                        ("product", ints(vec![0; 6])),
                        ("order", ints(vec![0, 1, 2, 3, 4, 99])),
                        ("policy", ints(vec![0, 1, 2, 3, 4, 4])),
                    ])
                    .unwrap(),
                ),
                (
                    "orders".into(),
                    clock(vec![Some(20), Some(5), None, Some(10), Some(5)]),
                ),
                (
                    "policies".into(),
                    clock(vec![Some(5), Some(20), Some(5), Some(10), Some(5)]),
                ),
            ]),
        )
        .unwrap();
        let walked = snapshot
            .walk_resolved(
                &graph,
                "products",
                &[0, 0],
                &[10, 5],
                &[2],
                &mut Mt19937::seeded(7),
            )
            .unwrap();
        let items = walked
            .tables
            .iter()
            .find(|table| table.name == "items")
            .unwrap();
        let mut pairs: Vec<_> = items
            .batch
            .iter()
            .copied()
            .zip(items.source_rows.iter().copied())
            .collect();
        pairs.sort();
        assert_eq!(pairs, [(0, 3), (0, 4), (1, 4)]);
    }
}
