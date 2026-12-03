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

mod choose;
mod entity;
mod hops;
mod order;
mod search;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::graph::SchemaGraph;
use sdm_contract::ops::ColumnRef;
use sdm_contract::plan::{
    Choice, EntityPlan, Followed, JoinPath, Plan, QueryTable, Reference, Use,
};
use sdm_contract::{CoreError, CoreWarning, Detail, Sentence};

pub use choose::{choose, counts_needed, reference_warnings};
pub use hops::{End, Hop, hops};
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
        let (paths, followed) = self.view.entity_routes(self.named.as_ref(), start, goal);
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

    /// How a column of `table` is read on the rows of `home`: along the
    /// path of the first kind that reaches it, chosen by the rules that
    /// read the schema alone (OWNER DECISION D1, [`order::decide`]); none
    /// where no path reaches it.
    pub fn reference(&self, home: &str, table: &str) -> Option<Reference> {
        let (paths, _) = self.routes(home, table);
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

    /// The plan of the checked query whose aggregations are
    /// `aggregations`, each (the aggregated table, the table it is
    /// aggregated for), in the order the query names them, outer first:
    /// each pair's path; every path of each pair that reaches the other by
    /// more than one, or by one walking a link down, each once; and, where
    /// the entity names a link, the warning of each aggregated table that
    /// cannot follow it, or that no aggregation follows it. And each of
    /// `references`, (the table a column is read on, the table holding
    /// it, the column), in the order the query names them, one reference
    /// for each pair of tables: where the pair is also an aggregation's,
    /// along the aggregation's path.
    pub fn plan(
        &self,
        aggregations: &[(String, String)],
        references: &[(String, String, String)],
    ) -> Plan {
        let mut paths: Vec<JoinPath> = Vec::new();
        let mut choices: Vec<Choice> = Vec::new();
        let mut link_warnings: Vec<CoreWarning> = Vec::new();
        // Whether an aggregation follows the link the entity names.
        let mut used = false;
        for (start, goal) in aggregations {
            let (found, followed) = self.routes(start, goal);
            used |= followed == Followed::Named;
            if let (Some(named), Followed::NotFollowed) = (&self.named, followed) {
                let warning = link_warning(Sentence::RouteLinkNotFollowed, named)
                    .with_field("aggregated", Detail::text(start));
                if !link_warnings.contains(&warning) {
                    link_warnings.push(warning);
                }
            }
            if let Some(first) = found.first()
                && !paths.iter().any(|p| p.start == *start && p.goal == *goal)
            {
                paths.push(first.clone());
            }
            // A path that walks a link down is always said, as is a
            // choice among several.
            if found.len() < 2 && found.iter().all(|p| !p.turns()) {
                continue;
            }
            let choice = Choice { paths: found };
            if !choices.contains(&choice) {
                choices.push(choice);
            }
        }
        if let Some(named) = &self.named
            && !used
            && link_warnings.is_empty()
        {
            link_warnings.push(link_warning(Sentence::RouteLinkNotUsed, named));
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
            link_warnings,
            choices,
            references: read,
        }
    }
}

/// The warning `sentence` that the link the entity names, `named`, is not
/// followed: nothing the query reads goes through it
/// ([`Sentence::RouteLinkNotUsed`]), or an aggregated table reaches no row
/// of the table it leaves ([`Sentence::RouteLinkNotFollowed`], whose
/// caller names that table).
fn link_warning(sentence: Sentence, named: &search::Link) -> CoreWarning {
    let message = match sentence {
        Sentence::RouteLinkNotUsed => {
            "the query reads nothing through the link the entity names, so it does not apply"
        }
        _ => {
            "the aggregated table does not reach the table the entity's link leaves, so the link \
             is not followed"
        }
    };
    CoreWarning::new(sentence, message).with_fields([
        ("link", Detail::text(search::text(&named.from))),
        ("linking", Detail::text(&named.from.table)),
        ("entity", Detail::text(&named.to.table)),
        ("key", Detail::text(&named.to.column)),
    ])
}
