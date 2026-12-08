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
use sdm_contract::plan::{
    Choice, EntityPlan, Followed, JoinPath, Plan, QueryTable, Reference, Use,
};
use sdm_contract::{CoreError, CoreWarning, Detail, Sentence, names};

pub use choose::{choose, choose_references, reach_needed};
pub use clock::clock;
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
    /// The links the query's `via` names, each as written and, where it
    /// names a link of the graph, that link (`path-choice.md`).
    via: Vec<(String, Option<GraphLink>)>,
    /// What the routes found made of `via`.
    via_seen: RefCell<ViaSeen>,
    routes: RefCell<Found>,
}

/// What the routes of one query made of its `via`: the links used, the
/// links two of which no single route uses together, and every link column
/// some route of the query passes, which a refusal lists.
#[derive(Default)]
struct ViaSeen {
    used: BTreeSet<usize>,
    apart: Option<Vec<usize>>,
    usable: BTreeSet<String>,
}

impl Planner {
    /// The plan of a query predicting for each `entity` over `graph`,
    /// folded so every link is of one column (`composite-keys.md`), whose
    /// paths must use the links `via` names, each `table.column`, where a
    /// path of the query can (`path-choice.md`).
    pub fn new(
        graph: &SchemaGraph,
        entity: &ColumnRef,
        via: &[String],
    ) -> Result<Planner, CoreError> {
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
        let via = via
            .iter()
            .map(|written| {
                let link = written.split_once('.').and_then(|(table, column)| {
                    resolved
                        .graph
                        .links
                        .iter()
                        .find(|l| {
                            (l.child == table
                                && l.single().is_some_and(|(child, _)| child == column))
                                || names::shown(&order::column_text(l)) == *written
                        })
                        .cloned()
                });
                (written.clone(), link)
            })
            .collect();
        Ok(Planner {
            entity: resolved.entity,
            via,
            via_seen: RefCell::new(ViaSeen::default()),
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
        let (paths, followed) = self
            .via_routes(start, goal)
            .unwrap_or_else(|| self.view.entity_routes(self.named.as_ref(), start, goal));
        self.routes
            .borrow_mut()
            .insert(key, (paths.clone(), followed));
        (paths, followed)
    }

    /// The routes from `start` to `goal` that use every link of `via` some
    /// route between them can use, of the first kind among them; none
    /// where `via` names no such link, or where no one route uses them
    /// all, which [`Planner::via_refusal`] then says.
    fn via_routes(&self, start: &str, goal: &str) -> Option<(Vec<JoinPath>, Followed)> {
        if self.via.is_empty() {
            return None;
        }
        let (all, followed) = self
            .view
            .all_entity_routes(self.named.as_ref(), start, goal);
        let uses = |path: &JoinPath, link: &GraphLink| path.steps.iter().any(|s| s.link == *link);
        let mut seen = self.via_seen.borrow_mut();
        for path in &all {
            for link in path.links() {
                seen.usable.insert(names::shown(&format!(
                    "{}.{}",
                    link.child,
                    link.child_columns.join(", ")
                )));
            }
        }
        let applicable: Vec<usize> = self
            .via
            .iter()
            .enumerate()
            .filter_map(|(at, (_, link))| {
                let link = link.as_ref()?;
                all.iter().any(|p| uses(p, link)).then_some(at)
            })
            .collect();
        if applicable.is_empty() {
            return None;
        }
        let kept: Vec<JoinPath> = all
            .iter()
            .filter(|p| {
                applicable
                    .iter()
                    .all(|&at| self.via[at].1.as_ref().is_some_and(|l| uses(p, l)))
            })
            .cloned()
            .collect();
        if kept.is_empty() {
            seen.apart.get_or_insert(applicable);
            return None;
        }
        seen.used.extend(applicable);
        Some((order::first_kind(kept), followed))
    }

    /// Why the query's `via` cannot be used, once its routes are found: a
    /// column that is no link, a link no route of the query uses, or links
    /// no single route uses together; and the link columns its routes use.
    /// Also refuses parallel relationships left ambiguous after `via`.
    pub fn via_refusal(&self) -> Option<String> {
        let seen = self.via_seen.borrow();
        let quoted = |at: &usize| format!("'{}'", self.via[*at].0);
        let mut why = Vec::new();
        for (at, (written, link)) in self.via.iter().enumerate() {
            if link.is_none() {
                why.push(format!("'{written}' is not a link column"));
            } else if !seen.used.contains(&at)
                && seen.apart.as_ref().is_none_or(|a| !a.contains(&at))
            {
                why.push(format!("no route of this query uses the link '{written}'"));
            }
        }
        if let Some(apart) = &seen.apart {
            let named: Vec<String> = apart.iter().map(quoted).collect();
            why.push(format!(
                "no single route uses the links {} together",
                named.join(" and ")
            ));
        }
        if why.is_empty() {
            return self
                .routes
                .borrow()
                .values()
                .find_map(|(paths, _)| ambiguity::refusal(paths));
        }
        let usable: Vec<String> = seen.usable.iter().map(|l| format!("'{l}'")).collect();
        let listed = if usable.is_empty() {
            "none".to_owned()
        } else {
            usable.join(", ")
        };
        Some(format!(
            "via cannot be used: {}. Link columns the routes of this query use: {listed}.",
            why.join("; ")
        ))
    }

    /// The path an aggregation of `start` follows to `goal` where the data
    /// does not choose another; none where none reaches it.
    pub fn first(&self, start: &str, goal: &str) -> (Option<JoinPath>, Followed) {
        let (paths, followed) = self.routes(start, goal);
        (paths.into_iter().next(), followed)
    }

    /// A target window counted on an intermediate table follows the same
    /// links as its original path, both to the entity and to values read
    /// from the counted rows. Reapplying a query-wide via to either half
    /// in isolation could route that half through a different event table.
    pub fn inherit_clock_path(&self, path: &JoinPath, counted: &str) {
        let tables = path.tables();
        let Some(at) = tables.iter().position(|table| *table == counted) else {
            return;
        };
        let (_, followed) = self.routes(&path.start, &path.goal);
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
            let link = if *table == path.goal {
                followed
            } else {
                Followed::Unnamed
            };
            routes.insert(
                (counted.to_owned(), (*table).to_owned()),
                (vec![segment], link),
            );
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
        if home != table && self.named.as_ref().is_some_and(|l| l.to.table == home) {
            let (paths, followed) = self.routes(table, home);
            if followed == Followed::Named {
                let paths = paths.iter().map(|p| self.view.reverse(p)).collect();
                self.routes.borrow_mut().insert(
                    (home.to_owned(), table.to_owned()),
                    (order::first_kind(paths), followed),
                );
            }
        }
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
            clocks: Vec::new(),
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
