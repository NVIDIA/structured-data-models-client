// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The search for the routes by which one table's rows reach another's
//! (`routes-in-any-direction.md`), over the schema with its tables of values
//! joined in ([`crate::entity`]).

use std::collections::BTreeSet;

use sdm_contract::graph::GraphLink;
use sdm_contract::plan::JoinPath;
use sdm_contract::pql::HopKey;

use crate::order::kind;

/// The most links a route of an aggregation follows: the client's hop
/// limit (`num_hops` is at most 6), so a route is never longer than the
/// graph a model is shown. A route ending with the link to a table of
/// values does not count that link, so it may follow one more: the model
/// is shown one hop more for a table of values
/// (`per-value-entities.md`, Decision 6).
pub const MOST_LINKS: usize = 6;

/// One link followed from a child table up to its parent: `from`, columns
/// of the child, holds values of `to`, the parent's key or a column of it
/// declared unique, pair by pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Link {
    pub from: HopKey,
    pub to: HopKey,
}

/// The graph a search walks: each table's key, in the schema's order, the
/// tables of values after; the links; and which tables are tables of
/// values.
pub(crate) struct View {
    pub keys: Vec<(String, Vec<String>)>,
    pub links: Vec<Link>,
    pub values: BTreeSet<String>,
    /// The links as groups of linked columns, read once.
    groups: Vec<Vec<HopKey>>,
}

impl View {
    pub fn new(
        keys: Vec<(String, Vec<String>)>,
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

    /// The key of the first table named `table`; none where it has none.
    fn pkey(&self, table: &str) -> Option<HopKey> {
        self.keys
            .iter()
            .find(|(name, _)| name == table)
            .filter(|(_, key)| !key.is_empty())
            .map(|(name, key)| HopKey {
                table: name.clone(),
                columns: key.clone(),
            })
    }

    /// Whether `side` is its table's key, its columns in any order.
    fn is_key(&self, side: &HopKey) -> bool {
        self.pkey(&side.table)
            .is_some_and(|key| crate::same_columns(&key.columns, &side.columns))
    }

    /// Whether `link`'s child columns are its child's key: the link leads
    /// down to one row.
    fn keyed(&self, link: &GraphLink) -> bool {
        self.pkey(&link.child)
            .is_some_and(|key| crate::same_columns(&key.columns, &link.child_columns))
    }

    /// The links as groups of linked columns, in order: each link its two
    /// ends, but the links into one table of values' key, which make one
    /// group of every column holding its values, the key last.
    fn col_groups(&self) -> Vec<Vec<HopKey>> {
        let mut groups: Vec<Vec<HopKey>> = Vec::new();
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

    /// Every link a query may follow, child to parent: a link to a column
    /// declared unique, as declared; each column of a group whose one key
    /// is the parent's, other than that key; and, from `start` to `goal`,
    /// each column of a group holding `goal`'s key, a group holding more
    /// than one key included.
    fn links(&self, start: &str, goal: &str) -> Vec<Link> {
        let mut links: Vec<Link> = Vec::new();
        for group in &self.groups {
            let parents: Vec<HopKey> = group.iter().filter(|c| self.is_key(c)).cloned().collect();
            if let [from, to] = group.as_slice()
                && !self.is_key(to)
            {
                links.push(Link {
                    from: from.clone(),
                    to: to.clone(),
                });
            } else if let [parent] = parents.as_slice() {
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
            let Some(goal_key) = group
                .iter()
                .find(|side| side.table == goal && self.is_key(side))
                .cloned()
            else {
                continue;
            };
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

    /// Every route of any kind by which the rows of `start` reach those of
    /// `goal`, in no order.
    pub fn all_routes(&self, start: &str, goal: &str) -> Vec<JoinPath> {
        let most = MOST_LINKS + usize::from(self.values.contains(goal));
        let links = self.links(start, goal);
        walks(&links, start, goal, most)
            .into_iter()
            .map(|route| self.path(start, goal, &route))
            .filter(|path| kind(path).is_some())
            .collect()
    }

    /// The path of `links`, walked from `start` to `goal`.
    fn path(&self, start: &str, goal: &str, links: &[Link]) -> JoinPath {
        path(start, goal, links).with_keyed(&|link| self.keyed(link))
    }

    /// The same relationship path read from its other end.
    pub fn reverse(&self, path: &JoinPath) -> JoinPath {
        JoinPath::new(
            &path.goal,
            &path.start,
            path.steps.iter().rev().map(|s| s.link.clone()).collect(),
            path.steps.iter().rev().map(|s| !s.up).collect(),
        )
        .with_keyed(&|link| self.keyed(link))
    }
}

/// The path of `links` walked from `start` to `goal`.
fn path(start: &str, goal: &str, links: &[Link]) -> JoinPath {
    let graph_links = links
        .iter()
        .map(|l| GraphLink {
            child: l.from.table.clone(),
            child_columns: l.from.columns.clone(),
            parent: l.to.table.clone(),
            parent_columns: l.to.columns.clone(),
        })
        .collect();
    JoinPath::new(start, goal, graph_links, directions(start, links))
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

/// Every route of `links` from `start` to `goal`, as its links in the
/// order walked, each walked up or down, no table twice, at most `most`
/// steps long, of a shape a [`crate::order::RouteKind`] holds. A link
/// from `start` to itself is a route of its own where `start` is `goal`.
fn walks(links: &[Link], start: &str, goal: &str, most: usize) -> Vec<Vec<Link>> {
    /// A search under way: what it searches, and what it holds so far.
    struct Search<'a> {
        links: &'a [Link],
        start: &'a str,
        goal: &'a str,
        most: usize,
        route: Vec<Link>,
        seen: BTreeSet<String>,
        found: Vec<Vec<Link>>,
    }
    impl Search<'_> {
        /// The path taken so far, to `at`.
        fn taken(&self, at: &str) -> JoinPath {
            path(self.start, at, &self.route)
        }

        fn walk(&mut self, at: &str) {
            if self.taken(at).steps_len() >= self.most {
                return;
            }
            for link in self.links {
                let next = if link.from.table == at {
                    link.to.table.clone()
                } else if link.to.table == at {
                    link.from.table.clone()
                } else {
                    continue;
                };
                if next == at {
                    continue;
                }
                self.route.push(link.clone());
                if kind(&self.taken(&next)).is_some() {
                    if next == self.goal {
                        self.found.push(self.route.clone());
                    } else if self.seen.insert(next.clone()) {
                        self.walk(&next);
                        self.seen.remove(&next);
                    }
                }
                self.route.pop();
            }
        }
    }
    if start == goal {
        return links
            .iter()
            .filter(|l| l.from.table == start && l.to.table == start)
            .map(|link| vec![link.clone()])
            .collect();
    }
    let mut search = Search {
        links,
        start,
        goal,
        most,
        route: Vec::new(),
        seen: BTreeSet::from([start.to_string()]),
        found: Vec::new(),
    };
    search.walk(start);
    search.found
}
