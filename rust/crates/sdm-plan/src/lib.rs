// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A checked query's plan ([`sdm_contract::plan`]): what the entity names,
//! the tables of a column's values the query is answered with, and the path
//! each aggregation's rows follow to the table they are aggregated for.
//!
//! Pure: it reads no rows and writes no SQL. Nothing chooses a path: each
//! comes from a join's hops. The core is its only caller; the query
//! validator asks it for routes through the core's adapter, never directly.

#![forbid(unsafe_code)]

mod clock;
mod entity;
mod hops;
mod order;
mod search;

use std::collections::BTreeSet;

use sdm_contract::graph::{GraphLink, SchemaGraph};
use sdm_contract::ops::ColumnRef;
use sdm_contract::plan::{EntityPlan, JoinPath, Plan, QueryTable, Reference};
use sdm_contract::pql::{HopKey, JoinHop};
use sdm_contract::{CoreError, Sentence};

pub use clock::clock;
pub use hops::{End, Hop, hops};
pub use search::MOST_LINKS;

/// The plan of one query over one schema: its entity resolved, and the
/// search that lists the routes between its tables.
pub struct Planner {
    entity: EntityPlan,
    graph: SchemaGraph,
    tables: Vec<QueryTable>,
    values: BTreeSet<String>,
    view: search::View,
}

impl Planner {
    /// The plan of a query predicting for each `entity` over `graph`,
    /// folded so every link is of one column (`composite-keys.md`).
    pub fn new(graph: &SchemaGraph, entity: &ColumnRef) -> Result<Planner, CoreError> {
        if graph.links.iter().any(|l| l.single().is_none()) {
            return Err(CoreError::new(
                Sentence::Internal,
                "a link of several columns reached the planner unfolded",
            ));
        }
        let resolved = entity::entity(graph, entity);
        let values: BTreeSet<String> = resolved.values.iter().cloned().collect();
        let keys = resolved
            .graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), t.single_key().map(str::to_owned)))
            .collect();
        let links = resolved
            .graph
            .links
            .iter()
            .filter_map(|l| {
                let (child, parent) = l.single()?;
                Some(search::Link {
                    from: ColumnRef {
                        table: l.child.clone(),
                        column: child.to_owned(),
                    },
                    to: ColumnRef {
                        table: l.parent.clone(),
                        column: parent.to_owned(),
                    },
                })
            })
            .collect();
        Ok(Planner {
            entity: resolved.entity,
            view: search::View::new(keys, links, values.clone()),
            graph: resolved.graph,
            tables: resolved.tables,
            values,
        })
    }

    /// What the entity names.
    pub fn entity(&self) -> &EntityPlan {
        &self.entity
    }

    /// The graph the query is resolved against: the schema's, with its
    /// tables of values joined in, each in place of the links between the
    /// columns holding its values.
    pub fn graph(&self) -> &SchemaGraph {
        &self.graph
    }

    /// The tables of a column's values the query is answered with: the
    /// schema's, in its order, the entity's merged into the one holding its
    /// column, or last.
    pub fn tables(&self) -> &[QueryTable] {
        &self.tables
    }

    /// Whether `table` is a table of values [`Planner::graph`] holds.
    pub fn is_value_table(&self, table: &str) -> bool {
        self.values.contains(table)
    }

    /// The path a join node's `hops` make, read from the aggregated table;
    /// no search. Each hop must be one link of the graph, either way round.
    pub fn path(&self, hops: &[JoinHop]) -> Result<JoinPath, CoreError> {
        let internal = |why: &str| CoreError::new(Sentence::Internal, why.to_owned());
        let (Some(first), Some(last)) = (hops.first(), hops.last()) else {
            return Err(internal("a join follows no hop"));
        };
        let joins = |link: &GraphLink, child: &HopKey, parent: &HopKey| {
            link.child == child.table
                && link.child_columns == child.columns
                && link.parent == parent.table
                && link.parent_columns == parent.columns
        };
        let mut links = Vec::with_capacity(hops.len());
        let mut up = Vec::with_capacity(hops.len());
        for hop in hops.iter().rev() {
            // Walked from the aggregated side, a hop ending at a link's
            // child goes up it; one starting there goes down.
            let (link, walked_up) = self
                .graph
                .links
                .iter()
                .find_map(|link| {
                    if joins(link, &hop.end, &hop.start) {
                        Some((link, true))
                    } else if joins(link, &hop.start, &hop.end) {
                        Some((link, false))
                    } else {
                        None
                    }
                })
                .ok_or_else(|| internal("a hop of a join is no link of the schema"))?;
            links.push(link.clone());
            up.push(walked_up);
        }
        let keyed = |link: &GraphLink| {
            link.child_columns.len() == 1
                && self.graph.table(&link.child).and_then(|t| t.single_key())
                    == Some(link.child_columns[0].as_str())
        };
        Ok(
            JoinPath::new(&last.end.table, &first.start.table, links, up, &|table| {
                self.values.contains(table)
            })
            .with_keyed(&keyed),
        )
    }

    /// The path a column join's `hops` make, read from the table the column
    /// is read on; no search. Each hop leads to one row: a foreign key up to
    /// its key, or down a link whose child columns are the child's key.
    pub fn read_path(&self, hops: &[JoinHop]) -> Result<JoinPath, CoreError> {
        // Read the other way round, the hops are an aggregation's.
        let reversed: Vec<JoinHop> = hops
            .iter()
            .rev()
            .map(|hop| JoinHop {
                start: hop.end.clone(),
                end: hop.start.clone(),
            })
            .collect();
        let path = self.path(&reversed)?;
        if path
            .steps
            .iter()
            .any(|s| s.through_values || !(s.up || s.keyed))
        {
            return Err(CoreError::new(
                Sentence::Internal,
                "a hop of a column's join reaches many rows",
            ));
        }
        Ok(path)
    }

    /// Every route the search finds from `table` to `home`, of every kind,
    /// as hops from `home`'s side: what a refusal lists as paths to write.
    pub fn candidates(&self, home: &str, table: &str) -> Vec<Vec<JoinHop>> {
        let mut found = self.view.all_routes(table, home);
        found.sort_by_cached_key(|path| (order::kind(path), order::order_key(path)));
        found.iter().map(JoinPath::hops).collect()
    }

    /// The part of `path` between two of the tables it passes, walked from
    /// `from` to `to`; none where it passes either not.
    pub fn segment(&self, path: &JoinPath, from: &str, to: &str) -> Option<JoinPath> {
        let tables = path.tables();
        let at = |table: &str| tables.iter().position(|t| *t == table);
        let (a, b) = (at(from)?, at(to)?);
        let (start, end) = (a.min(b), a.max(b));
        let segment = JoinPath {
            start: tables[start].to_owned(),
            goal: tables[end].to_owned(),
            steps: path.steps[start..end].to_vec(),
        };
        Some(if a > b {
            self.view.reverse(&segment)
        } else {
            segment
        })
    }

    /// The plan of the checked query: each of `paths` once, in their
    /// order; and `references`, one for each table read on, table held and
    /// hops, their columns together, in their order.
    pub fn plan(&self, paths: &[JoinPath], references: &[Reference]) -> Plan {
        let mut kept: Vec<JoinPath> = Vec::new();
        for path in paths {
            if !kept.contains(path) {
                kept.push(path.clone());
            }
        }
        let mut read: Vec<Reference> = Vec::new();
        for reference in references {
            let held = read.iter_mut().find(|r| {
                r.home == reference.home && r.table == reference.table && r.hops == reference.hops
            });
            match held {
                Some(held) => {
                    for column in &reference.columns {
                        if !held.columns.contains(column) {
                            held.columns.push(column.clone());
                        }
                    }
                }
                None => read.push(reference.clone()),
            }
        }
        Plan {
            paths: kept,
            tables: self.tables.clone(),
            references: read,
            clocks: Vec::new(),
        }
    }
}
