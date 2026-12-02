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

mod entity;
mod search;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::{GraphLink, SchemaGraph};
use sdm_contract::ops::ColumnRef;
use sdm_contract::plan::{EntityPlan, Followed, JoinPath, QueryTable};
use sdm_contract::{CoreError, Sentence};

pub use search::MOST_LINKS;

/// The routes found between two tables, by the two, and how the link the
/// entity names was used.
type Found = BTreeMap<(String, String), (Vec<JoinPath>, Followed)>;

/// The plan of one query over one schema: its entity resolved, and the
/// routes between its tables, each search kept once it is made.
pub struct Planner {
    entity: EntityPlan,
    graph: SchemaGraph,
    tables: Vec<QueryTable>,
    values: BTreeSet<String>,
    view: search::View,
    named: Option<search::Link>,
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
        let named = match &resolved.entity {
            EntityPlan::Link(link) => link.single().map(|(child, parent)| search::Link {
                from: ColumnRef {
                    table: link.child.clone(),
                    column: child.to_owned(),
                },
                to: ColumnRef {
                    table: link.parent.clone(),
                    column: parent.to_owned(),
                },
            }),
            _ => None,
        };
        Ok(Planner {
            entity: resolved.entity,
            view: search::View::new(keys, links, values.clone()),
            graph: resolved.graph,
            tables: resolved.tables,
            values,
            named,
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

    /// Every path by which the rows of `start` reach those of `goal`, the
    /// first the one an aggregation follows where the data does not choose
    /// another, and how the link the entity names was used.
    pub fn routes(&self, start: &str, goal: &str) -> (Vec<JoinPath>, Followed) {
        let key = (start.to_owned(), goal.to_owned());
        if let Some(found) = self.routes.borrow().get(&key) {
            return found.clone();
        }
        let (routes, followed) = self.view.entity_routes(self.named.as_ref(), start, goal);
        let paths: Vec<JoinPath> = routes
            .into_iter()
            .map(|route| {
                let links = route
                    .links
                    .iter()
                    .map(|l| {
                        GraphLink::one(&l.from.table, &l.from.column, &l.to.table, &l.to.column)
                    })
                    .collect();
                JoinPath::new(start, goal, links, route.up, &|t| self.values.contains(t))
            })
            .collect();
        self.routes
            .borrow_mut()
            .insert(key, (paths.clone(), followed));
        (paths, followed)
    }

    /// The path an aggregation of `start` follows to `goal` where the data
    /// does not choose another; none where none reaches it.
    pub fn first(&self, start: &str, goal: &str) -> (Option<JoinPath>, Followed) {
        let (paths, followed) = self.routes(start, goal);
        (paths.into_iter().next(), followed)
    }

    /// The shortest route of links followed child to parent from `start` to
    /// `goal`, however long, as the tables it passes; empty where there is
    /// none. A refusal names it.
    pub fn up_path(&self, start: &str, goal: &str) -> Vec<String> {
        self.view.route_between(start, goal)
    }
}
