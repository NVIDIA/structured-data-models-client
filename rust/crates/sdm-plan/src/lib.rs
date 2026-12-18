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

mod entity;
mod hops;
mod order;
mod search;

use std::collections::BTreeSet;

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, GroupPlan, JoinPath, Plan, QueryTable, Reference};
use sdm_contract::pql::{HopKey, JoinHop};
use sdm_contract::{CoreError, Sentence};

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
    /// The plan of a query predicting for each `entity`, a table's columns
    /// as `FOR EACH` names them, over `graph`, links of several columns
    /// included.
    pub fn new(graph: &SchemaGraph, entity: &HopKey) -> Planner {
        Planner::resolved(entity::entity(graph, entity))
    }

    /// The plan of a query predicting for each group across tables, over
    /// `graph`: its parts' routes are searched over the schema alone, and
    /// the group joins it once they are known ([`Planner::join_group`]).
    pub fn for_group(graph: &SchemaGraph) -> Planner {
        Planner::resolved(entity::Entity {
            entity: EntityPlan::Unresolved,
            graph: graph.clone(),
            tables: Vec::new(),
            values: Vec::new(),
        })
    }

    fn resolved(resolved: entity::Entity) -> Planner {
        let values: BTreeSet<String> = resolved.values.iter().cloned().collect();
        let keys = resolved
            .graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), t.key.clone()))
            .collect();
        let links = resolved
            .graph
            .links
            .iter()
            .map(|l| search::Link {
                from: HopKey {
                    table: l.child.clone(),
                    columns: l.child_columns.clone(),
                },
                to: HopKey {
                    table: l.parent.clone(),
                    columns: l.parent_columns.clone(),
                },
            })
            .collect();
        Planner {
            entity: resolved.entity,
            view: search::View::new(keys, links, values.clone()),
            graph: resolved.graph,
            tables: resolved.tables,
            values,
        }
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
            self.graph
                .table(&link.child)
                .is_some_and(|t| same_columns(&t.key, &link.child_columns))
        };
        Ok(JoinPath::new(&last.end.table, &first.start.table, links, up).with_keyed(&keyed))
    }

    /// The path `hops` make, walked from the first hop's start to the last
    /// hop's end; no search. Each hop must be one link of the graph, either
    /// way round.
    pub fn route(&self, hops: &[JoinHop]) -> Result<JoinPath, CoreError> {
        // Read the other way round, the hops are an aggregation's.
        let reversed: Vec<JoinHop> = hops
            .iter()
            .rev()
            .map(|hop| JoinHop {
                start: hop.end.clone(),
                end: hop.start.clone(),
            })
            .collect();
        self.path(&reversed)
    }

    /// The path a column join's `hops` make, read from the table the column
    /// is read on; no search. Each hop leads to one row: a foreign key up to
    /// its key, or down a link whose child columns are the child's key.
    pub fn read_path(&self, hops: &[JoinHop]) -> Result<JoinPath, CoreError> {
        let path = self.route(hops)?;
        if path.steps.iter().any(|s| !(s.up || s.keyed)) {
            return Err(CoreError::new(
                Sentence::Internal,
                "a hop of a column's join reaches many rows",
            ));
        }
        Ok(path)
    }

    /// The group across tables whose rows are those of `summed`, its parts
    /// `parts`, each a column and the hops from `summed` to it, in the
    /// order the query writes them, joined into the graph: the table of
    /// its combinations, keyed by its one part or by its parts folded, and
    /// holding each part where there are several; and its membership
    /// table, keyed by a row number, holding the summed row's key and the
    /// group's, dated as `summed` is, linked to both. The hops each
    /// aggregation of `summed` follows from the group's table.
    pub fn join_group(
        &mut self,
        summed: &str,
        parts: &[(ColumnRef, Vec<JoinHop>)],
    ) -> Result<Vec<JoinHop>, CoreError> {
        let internal = |why: &str| CoreError::new(Sentence::Internal, why.to_owned());
        let paths = parts
            .iter()
            .map(|(_, hops)| match hops.as_slice() {
                [] => Ok(JoinPath::new(summed, summed, Vec::new(), Vec::new())),
                hops => self.route(hops),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let named: Vec<(String, String)> = parts
            .iter()
            .map(|(c, _)| (c.table.clone(), c.column.clone()))
            .collect();
        let (name, members) = (names::group_table(&named), names::member_table(&named));
        let key = names::group_key(&named);
        let summed_table = self
            .graph
            .table(summed)
            .ok_or_else(|| internal("the summed table is not the graph's"))?;
        // The summed table's key as a run reads it: its one column, or the
        // column its columns fold into.
        let summed_key = match summed_table.key.as_slice() {
            [one] => one.clone(),
            several => self
                .graph
                .folds
                .iter()
                .find(|f| f.table == summed && f.parts == several)
                .map(|f| f.column.clone())
                .ok_or_else(|| internal("the summed table has no key"))?,
        };
        let summed_dtype = summed_table
            .column(&summed_key)
            .map_or(Dtype::String, |c| c.dtype);
        let held = parts
            .iter()
            .zip(names::group_key_parts(&named))
            .map(|((column, _), part)| {
                let held = self
                    .graph
                    .table(&column.table)
                    .and_then(|t| t.column(&column.column))
                    .ok_or_else(|| internal("a group's part is not the graph's"))?;
                Ok(GraphColumn {
                    name: part,
                    ..held.clone()
                })
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let key_column = match held.as_slice() {
            [one] => GraphColumn {
                stype: Stype::Id,
                ..one.clone()
            },
            _ => GraphColumn {
                name: key.clone(),
                dtype: Dtype::String,
                stype: Stype::Id,
            },
        };
        let id = |name: &str, dtype| GraphColumn {
            name: name.to_owned(),
            dtype,
            stype: Stype::Id,
        };
        let mut member_columns = vec![
            id(names::MEMBER_KEY, Dtype::Int),
            id(names::MEMBER_ROW, summed_dtype),
            id(names::MEMBER_GROUP, key_column.dtype),
        ];
        let time = summed_table.time_column.clone();
        if let Some(time) = &time {
            member_columns.push(summed_table.column(time).cloned().unwrap_or(GraphColumn {
                name: time.clone(),
                dtype: Dtype::Time,
                stype: Stype::Timestamp,
            }));
        }
        let mut group_columns = vec![key_column];
        if held.len() > 1 {
            group_columns.extend(held);
        }
        let table = |name: &str, columns, key: &str, time| GraphTable {
            name: name.to_owned(),
            columns,
            key: vec![key.to_owned()],
            time_column: time,
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
        };
        self.graph
            .tables
            .push(table(&name, group_columns, &key, None));
        self.graph
            .tables
            .push(table(&members, member_columns, names::MEMBER_KEY, time));
        self.graph.links.push(GraphLink::one(
            &members,
            names::MEMBER_ROW,
            summed,
            &summed_key,
        ));
        self.graph
            .links
            .push(GraphLink::one(&members, names::MEMBER_GROUP, &name, &key));
        self.tables.push(QueryTable {
            name: name.clone(),
            key: names::group_key_parts(&named),
            columns: parts.iter().map(|(c, _)| c.clone()).collect(),
            entity: Some(HopKey {
                table: summed.to_owned(),
                columns: Vec::new(),
            }),
            group: Some(GroupPlan {
                summed: summed.to_owned(),
                members: members.clone(),
                paths,
            }),
        });
        self.values.extend([name.clone(), members.clone()]);
        self.entity = EntityPlan::Group(name.clone());
        let side = |table: &str, column: &str| HopKey {
            table: table.to_owned(),
            columns: vec![column.to_owned()],
        };
        Ok(vec![
            JoinHop {
                start: side(&name, &key),
                end: side(&members, names::MEMBER_GROUP),
            },
            JoinHop {
                start: side(&members, names::MEMBER_ROW),
                end: side(summed, &summed_key),
            },
        ])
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

/// Whether `a` and `b` name the same columns, in any order: a key, and the
/// columns a link pairs with it.
pub(crate) fn same_columns(a: &[String], b: &[String]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter().all(|c| b.contains(c))
        && b.iter().all(|c| a.contains(c))
}
