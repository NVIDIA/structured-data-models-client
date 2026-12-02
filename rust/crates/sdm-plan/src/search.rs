// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The search for the routes by which one table's rows reach another's
//! (`routes-in-any-direction.md`), over the schema with its tables of values
//! joined in ([`crate::entity`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use sdm_contract::ops::ColumnRef;

/// The most links a route of an aggregation follows: the client's hop
/// limit (`num_hops` is at most 6), so a route is never longer than the
/// graph a model is shown. A route ending with the link to a table of
/// values does not count that link, so it may follow one more: the model
/// is shown one hop more for a table of values
/// (`per-value-entities.md`, Decision 6).
pub const MOST_LINKS: usize = 6;

/// One link followed from a child table up to its parent: `from`, a column
/// of the child, holds values of the parent's key `to`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Link {
    pub from: ColumnRef,
    pub to: ColumnRef,
}

/// `table.column`, as a message names a column.
pub(crate) fn text(column: &ColumnRef) -> String {
    format!("{}.{}", column.table, column.column)
}

/// The graph a search walks: each table's key, in the schema's order, the
/// tables of values after; the links, of one column each; and which
/// tables are tables of values.
pub(crate) struct View {
    pub keys: Vec<(String, Option<String>)>,
    pub links: Vec<Link>,
    pub values: BTreeSet<String>,
    /// The links as groups of linked columns, read once.
    groups: Vec<Vec<ColumnRef>>,
}

impl View {
    pub fn new(
        keys: Vec<(String, Option<String>)>,
        links: Vec<Link>,
        values: BTreeSet<String>,
    ) -> View {
        let mut view = View {
            keys,
            links,
            values,
            groups: Vec::new(),
        };
        view.groups = view.col_groups();
        view
    }

    /// The key of the first table named `table`.
    fn pkey(&self, table: &str) -> Option<&str> {
        self.keys
            .iter()
            .find(|(name, _)| name == table)
            .and_then(|(_, key)| key.as_deref())
    }

    fn is_key(&self, column: &ColumnRef) -> bool {
        self.pkey(&column.table) == Some(column.column.as_str())
    }

    /// The links as groups of linked columns, in order: each link its two
    /// ends, but the links into one table of values' key, which make one
    /// group of every column holding its values, the key last.
    fn col_groups(&self) -> Vec<Vec<ColumnRef>> {
        let mut groups: Vec<Vec<ColumnRef>> = Vec::new();
        for link in &self.links {
            if self.values.contains(&link.to.table)
                && let Some(group) = groups.iter_mut().find(|g| g.last() == Some(&link.to))
            {
                let at = group.len() - 1;
                group.insert(at, link.from.clone());
                continue;
            }
            groups.push(vec![link.from.clone(), link.to.clone()]);
        }
        groups
    }

    /// The shortest route of foreign keys, child to parent, from one table
    /// to another, as the tables it passes; none where there is none.
    pub fn route_between(&self, start: &str, goal: &str) -> Vec<String> {
        let mut points_at: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for group in &self.groups {
            let tables: BTreeSet<String> = group.iter().map(|c| c.table.clone()).collect();
            let parents: Vec<&String> = tables
                .iter()
                .filter(|t| {
                    self.pkey(t).is_some_and(|pkey| {
                        group.contains(&ColumnRef {
                            table: (*t).clone(),
                            column: pkey.to_owned(),
                        })
                    })
                })
                .collect();
            if parents.len() != 1 {
                continue;
            }
            let parent = parents[0].clone();
            for child in tables.iter().filter(|t| **t != parent) {
                points_at
                    .entry(child.clone())
                    .or_default()
                    .insert(parent.clone());
            }
        }
        let mut seen = BTreeSet::from([start.to_string()]);
        let mut queue = VecDeque::from([vec![start.to_string()]]);
        while let Some(route) = queue.pop_front() {
            let last = route.last().cloned().unwrap_or_default();
            for parent in points_at.get(&last).cloned().unwrap_or_default() {
                if parent == goal {
                    let mut found = route.clone();
                    found.push(parent);
                    return found;
                }
                if seen.insert(parent.clone()) {
                    let mut next = route.clone();
                    next.push(parent);
                    queue.push_back(next);
                }
            }
        }
        Vec::new()
    }

    /// Every link a query may follow, child to parent: each column of a
    /// group whose one key is the parent's, other than that key; and, from
    /// `start` to `goal`, each column of a group holding `goal`'s key, a
    /// group holding more than one key included.
    fn links(&self, start: &str, goal: &str) -> Vec<Link> {
        let mut links: Vec<Link> = Vec::new();
        for group in &self.groups {
            let parents: Vec<ColumnRef> =
                group.iter().filter(|c| self.is_key(c)).cloned().collect();
            if let [parent] = parents.as_slice() {
                for column in group.iter().filter(|c| *c != parent) {
                    links.push(Link {
                        from: column.clone(),
                        to: parent.clone(),
                    });
                }
            } else if let [from, to] = group.as_slice()
                && parents.len() == 2
            {
                // Both ends are keys, a one-to-one extension table: the
                // link as declared, its foreign key first, says which table
                // extends which.
                links.push(Link {
                    from: from.clone(),
                    to: to.clone(),
                });
            }
            let Some(goal_key) = self.pkey(goal).map(|k| ColumnRef {
                table: goal.to_owned(),
                column: k.to_owned(),
            }) else {
                continue;
            };
            if !group.contains(&goal_key) {
                continue;
            }
            for column in group.iter().filter(|c| c.table == start && **c != goal_key) {
                let link = Link {
                    from: column.clone(),
                    to: goal_key.clone(),
                };
                if !links.contains(&link) {
                    links.push(link);
                }
            }
        }
        links
    }

    /// Every route by which the rows of `start` reach those of `goal`, of
    /// the first kind that has one ([`RouteKind`]), in the order the rules
    /// that need no data choose among them: fewest links; then fewest role
    /// links, a link whose column is not named as the key it points to
    /// (`return_order_id` to `orders.order_id`); then by the columns its
    /// links follow (`table.column`, in the route's order from `start`),
    /// and their directions, compared as text. Never in the order the
    /// schema gives the links. What a run reads of the data may choose
    /// among the shortest first.
    pub fn routes(&self, start: &str, goal: &str) -> Vec<Route> {
        let most = MOST_LINKS + usize::from(self.values.contains(goal));
        let links = self.links(start, goal);
        first_kind(walks(&links, start, goal, most, &self.values))
    }

    /// The routes by which the rows of `start` reach those of `goal`, and
    /// how `named`, the link the entity names, was used.
    ///
    /// Where the entity names a link `L` from `T` to `goal`, each route
    /// runs to `T`, by a route of any kind, and then takes `L`; where
    /// `start` is `T` itself, `L` alone, so a link from `T` to itself is
    /// followed once. Where `start` is `goal` itself, `L` does not apply;
    /// where no route reaches `T`, `L` cannot be followed: both take the
    /// routes to `goal` as if the entity named no link.
    pub fn entity_routes(
        &self,
        named: Option<&Link>,
        start: &str,
        goal: &str,
    ) -> (Vec<Route>, Followed) {
        let Some(link) = named.filter(|l| l.to.table == goal) else {
            return (self.routes(start, goal), Followed::Unnamed);
        };
        let linking = link.from.table.as_str();
        let prefixes: Vec<Route> = if start == linking {
            vec![Route::new(start, Vec::new(), &self.values)]
        } else if start == goal {
            return (self.routes(start, goal), Followed::NotUsed);
        } else {
            let links = self.links(start, linking);
            // A route to `T` must not pass the entity's table on its way,
            // which `L` reaches last; `T` may be it, for a link from a
            // table to itself.
            walks(&links, start, linking, MOST_LINKS - 1, &self.values)
                .into_iter()
                .filter(|r| !r.passed(start).contains(goal))
                .collect()
        };
        if prefixes.is_empty() {
            return (self.routes(start, goal), Followed::NotFollowed);
        }
        let routes = prefixes
            .into_iter()
            .map(|prefix| {
                let mut links = prefix.links;
                links.push(link.clone());
                Route::new(start, links, &self.values)
            })
            .collect();
        (first_kind(routes), Followed::Named)
    }
}

pub(crate) use sdm_contract::plan::Followed;

/// The kind of a route, by the directions its links are walked from the
/// aggregated table, searched in this order: up only; down only; one turn
/// (up then down, meeting at a shared parent; or down then up, through a
/// bridge); two turns (up, down, up).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RouteKind {
    Up,
    Down,
    OneTurn,
    TwoTurns,
}

/// A route by which an aggregated table's rows reach the entity's: its
/// links in the order walked from the aggregated table, each up (from the
/// table its column is in to the table it points at) or down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Route {
    /// The links in the order walked from the aggregated table.
    pub links: Vec<Link>,
    /// Whether each link is walked up.
    pub up: Vec<bool>,
    /// Whether each link points at a table of values.
    pub into_values: Vec<bool>,
}

impl Route {
    /// The route `links` walked from `start`, the tables of values among
    /// the tables it reaches named by `values`.
    fn new(start: &str, links: Vec<Link>, values: &BTreeSet<String>) -> Self {
        let up = directions(start, &links);
        let into_values = links.iter().map(|l| values.contains(&l.to.table)).collect();
        Route {
            links,
            up,
            into_values,
        }
    }

    /// The directions the route turns by: each link's, but a pass through
    /// a table of values, up into it and straight down out of it, is one
    /// step up, as the link to a repeated column it stands for is one link
    /// (`routes-in-any-direction.md`, point 2).
    fn steps(&self) -> Vec<bool> {
        let mut steps = Vec::with_capacity(self.up.len());
        let mut at = 0;
        while at < self.up.len() {
            let through = self.up[at]
                && self.into_values[at]
                && self.up.get(at + 1) == Some(&false)
                && self.links[at + 1].to.table == self.links[at].to.table;
            steps.push(self.up[at]);
            at += if through { 2 } else { 1 };
        }
        steps
    }

    /// How many steps the route takes, a pass through a table of values
    /// counted as one.
    fn steps_len(&self) -> usize {
        self.steps().len()
    }

    /// The route's kind; none for a shape no kind holds.
    fn kind(&self) -> Option<RouteKind> {
        let mut runs: Vec<bool> = Vec::new();
        for up in self.steps() {
            if runs.last() != Some(&up) {
                runs.push(up);
            }
        }
        match runs.as_slice() {
            [] | [true] => Some(RouteKind::Up),
            [false] => Some(RouteKind::Down),
            [true, false] | [false, true] => Some(RouteKind::OneTurn),
            [true, false, true] => Some(RouteKind::TwoTurns),
            _ => None,
        }
    }

    /// The tables the route passes before the one it ends at, walked from
    /// `start`, `start` included.
    fn passed(&self, start: &str) -> BTreeSet<String> {
        let mut at = start.to_string();
        let mut passed = BTreeSet::new();
        for (link, up) in self.links.iter().zip(&self.up) {
            passed.insert(at.clone());
            at = if *up {
                link.to.table.clone()
            } else {
                link.from.table.clone()
            };
        }
        passed
    }
}

/// Whether each of `links` is walked up, walked from `start`: a link
/// leaving the table reached is walked up, one arriving at it down; a link
/// from a table to itself is walked up.
fn directions(start: &str, links: &[Link]) -> Vec<bool> {
    let mut at = start.to_string();
    let mut up = Vec::with_capacity(links.len());
    for link in links {
        if link.from.table == at {
            up.push(true);
            at.clone_from(&link.to.table);
        } else {
            up.push(false);
            at.clone_from(&link.from.table);
        }
    }
    up
}

/// Every route of `links` from `start` to `goal`, each link walked up or
/// down, no table twice, at most `most` long, of a shape a [`RouteKind`]
/// holds. A link from `start` to itself is a route of its own where
/// `start` is `goal`.
fn walks(
    links: &[Link],
    start: &str,
    goal: &str,
    most: usize,
    values: &BTreeSet<String>,
) -> Vec<Route> {
    /// A search under way: what it searches, and what it holds so far.
    struct Search<'a> {
        links: &'a [Link],
        values: &'a BTreeSet<String>,
        goal: &'a str,
        most: usize,
        route: Vec<Link>,
        up: Vec<bool>,
        seen: BTreeSet<String>,
        found: Vec<Route>,
    }
    impl Search<'_> {
        fn route(&self) -> Route {
            Route {
                links: self.route.clone(),
                up: self.up.clone(),
                into_values: self
                    .route
                    .iter()
                    .map(|l| self.values.contains(&l.to.table))
                    .collect(),
            }
        }

        fn walk(&mut self, at: &str) {
            let taken = self.route();
            if taken.steps_len() >= self.most {
                return;
            }
            for link in self.links {
                let (next, going_up) = if link.from.table == at {
                    (link.to.table.clone(), true)
                } else if link.to.table == at {
                    (link.from.table.clone(), false)
                } else {
                    continue;
                };
                if next == at {
                    continue;
                }
                self.route.push(link.clone());
                self.up.push(going_up);
                let shaped = self.route().kind().is_some();
                if shaped {
                    if next == self.goal {
                        let found = self.route();
                        self.found.push(found);
                    } else if self.seen.insert(next.clone()) {
                        self.walk(&next);
                        self.seen.remove(&next);
                    }
                }
                self.route.pop();
                self.up.pop();
            }
        }
    }
    if start == goal {
        return links
            .iter()
            .filter(|l| l.from.table == start && l.to.table == start)
            .map(|link| Route::new(start, vec![link.clone()], values))
            .collect();
    }
    let mut search = Search {
        links,
        values,
        goal,
        most,
        route: Vec::new(),
        up: Vec::new(),
        seen: BTreeSet::from([start.to_string()]),
        found: Vec::new(),
    };
    search.walk(start);
    search.found
}

/// The routes of the first kind any of `routes` is, in the order the rules
/// that need no data choose among them.
fn first_kind(routes: Vec<Route>) -> Vec<Route> {
    let Some(kind) = routes.iter().filter_map(Route::kind).min() else {
        return Vec::new();
    };
    let mut found: Vec<Route> = routes
        .into_iter()
        .filter(|r| r.kind() == Some(kind))
        .collect();
    found.sort_by_cached_key(|route| {
        let steps: Vec<(String, bool)> = route
            .links
            .iter()
            .zip(&route.up)
            .map(|(l, up)| (text(&l.from), !*up))
            .collect();
        (route.steps_len(), role_links(&route.links), steps)
    });
    found
}

/// How many links of `route` are role links: a column not named as the
/// key it points to.
fn role_links(route: &[Link]) -> usize {
    route
        .iter()
        .filter(|l| l.from.column != l.to.column)
        .count()
}
