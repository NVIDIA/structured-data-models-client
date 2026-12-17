// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A checked query's plan ([`sdm_contract::plan`]): what the entity names,
//! the tables of a column's values the query is answered with, and the path
//! each aggregation's rows follow to the table they are aggregated for.
//!
//! Pure: it reads no rows and writes no SQL. Where a choice among paths
//! depends on the data, it says what it needs to know and the core answers.
//! The core is its only caller; the query validator asks it for routes
//! through the core's adapter, never directly.

#![forbid(unsafe_code)]

mod ambiguity;
mod choose;
mod clock;
mod entity;
mod hops;
mod order;
mod search;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::{GraphLink, SchemaGraph};
use sdm_contract::ops::ColumnRef;
use sdm_contract::plan::{Choice, EntityPlan, JoinPath, Plan, QueryTable, Reference, Use};
use sdm_contract::pql::{HopKey, JoinHop};
use sdm_contract::{CoreError, Sentence};

pub use choose::{choose_references, reach_needed};
pub use clock::clock;
pub use hops::{End, Hop, hops};
pub use search::MOST_LINKS;

/// The routes found between two tables, by the two.
type Found = BTreeMap<(String, String), Vec<JoinPath>>;

/// The plan of one query over one schema: its entity resolved, and the
/// routes between its tables, each search kept once it is made.
pub struct Planner {
    entity: EntityPlan,
    graph: SchemaGraph,
    tables: Vec<QueryTable>,
    values: BTreeSet<String>,
    view: search::View,
    routes: RefCell<Found>,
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
            routes: RefCell::new(BTreeMap::new()),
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

    /// Every path by which the rows of `start` reach those of `goal`, of
    /// the first kind any is, in the order the rules that read the schema
    /// alone put them.
    pub fn routes(&self, start: &str, goal: &str) -> Vec<JoinPath> {
        let key = (start.to_owned(), goal.to_owned());
        if let Some(found) = self.routes.borrow().get(&key) {
            return found.clone();
        }
        let paths = self.view.entity_routes(start, goal);
        self.routes.borrow_mut().insert(key, paths.clone());
        paths
    }

    /// The refusal of routes found so far that differ only by parallel
    /// links between the same two tables; none where there are none.
    pub fn parallel_links_refusal(&self) -> Option<String> {
        self.routes
            .borrow()
            .values()
            .find_map(|paths| ambiguity::refusal(paths))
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

    /// Every route the search finds from `table` to `home`, of every kind,
    /// as hops from `home`'s side: what a refusal lists as paths to write.
    pub fn candidates(&self, home: &str, table: &str) -> Vec<Vec<JoinHop>> {
        let mut found = self.view.all_routes(table, home);
        found.sort_by_cached_key(|path| (order::kind(path), order::order_key(path)));
        found.iter().map(JoinPath::hops).collect()
    }

    /// A target window counted on an intermediate table follows the same
    /// links as its original path, both to the entity and to values read
    /// from the counted rows: each segment is the one route kept between
    /// its two tables.
    pub fn inherit_clock_path(&self, path: &JoinPath, counted: &str) {
        let tables = path.tables();
        let Some(at) = tables.iter().position(|table| *table == counted) else {
            return;
        };
        let mut routes = self.routes.borrow_mut();
        for (i, table) in tables.iter().enumerate().filter(|(i, _)| *i != at) {
            let (start, end) = (i.min(at), i.max(at));
            let segment = JoinPath {
                start: tables[start].to_owned(),
                goal: tables[end].to_owned(),
                steps: path.steps[start..end].to_vec(),
            };
            let segment = if i < at {
                self.view.reverse(&segment)
            } else {
                segment
            };
            routes.insert((counted.to_owned(), (*table).to_owned()), vec![segment]);
        }
    }

    /// The shortest route of links followed child to parent from `start` to
    /// `goal`, however long, as the tables it passes; empty where there is
    /// none. A refusal names it.
    pub fn up_path(&self, start: &str, goal: &str) -> Vec<String> {
        self.view.route_between(start, goal)
    }

    /// How a column of `table` is read on the rows of `home`: along the
    /// path of the first kind that reaches it, chosen by the rules that
    /// read the schema alone (OWNER DECISION D1, [`order::decide`]); none
    /// where no path reaches it.
    pub fn reference(&self, home: &str, table: &str) -> Option<Reference> {
        let paths = self.routes(home, table);
        if paths.is_empty() {
            return None;
        }
        let choice = Choice { paths };
        let path = order::decide(&choice, None).0.clone();
        Some(Reference {
            home: home.to_owned(),
            table: table.to_owned(),
            uses: Use::of(&path),
            path,
            columns: Vec::new(),
            found: choice.paths,
        })
    }

    /// The plan of the checked query whose join nodes' hops make `joins`,
    /// each once, in the order the query names them, outer first. Then the
    /// path of each of `aggregations`, (the counted table, the table it is
    /// counted for), that no path already joins: the first of its routes.
    /// And each of `references`, (the table a column is read on, the table
    /// holding it, the column), in the order the query names them, one
    /// reference for each pair of tables: where the pair is also a path's,
    /// along that path.
    pub fn plan(
        &self,
        joins: &[JoinPath],
        aggregations: &[(String, String)],
        references: &[(String, String, String)],
    ) -> Plan {
        let mut paths: Vec<JoinPath> = Vec::new();
        for path in joins {
            if !paths.contains(path) {
                paths.push(path.clone());
            }
        }
        for (start, goal) in aggregations {
            if paths.iter().any(|p| p.start == *start && p.goal == *goal) {
                continue;
            }
            if let Some(first) = self.routes(start, goal).into_iter().next() {
                paths.push(first);
            }
        }
        let mut read: Vec<Reference> = Vec::new();
        for (home, table, column) in references {
            if let Some(held) = read
                .iter_mut()
                .find(|r| r.home == *home && r.table == *table)
            {
                if !held.columns.contains(column) {
                    held.columns.push(column.clone());
                }
                continue;
            }
            let Some(mut reference) = self.reference(home, table) else {
                continue;
            };
            if let Some(path) = paths.iter().find(|p| p.start == *home && p.goal == *table) {
                reference.path = path.clone();
                reference.uses = Use::of(path);
            }
            reference.columns.push(column.clone());
            read.push(reference);
        }
        Plan {
            paths,
            tables: self.tables.clone(),
            references: read,
            clocks: Vec::new(),
        }
    }
}
