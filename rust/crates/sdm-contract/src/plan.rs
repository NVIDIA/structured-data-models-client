// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A checked query's plan: the path of links each aggregation's rows follow
//! to the table they are aggregated for, and the tables of a column's values
//! the query is answered with.
//!
//! `sdm-plan` makes it from the schema's graph ([`crate::graph`]); the core
//! reads it to check what a model is asked and to gather. Like the graph, it
//! never crosses the wire and carries no serialized form.

use crate::graph::GraphLink;
use crate::ops::ColumnRef;

/// The path an aggregated table's rows follow to another table's: its
/// steps, in the order walked from the aggregated table, `start`, to
/// `goal` (`routes-in-any-direction.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinPath {
    pub start: String,
    pub goal: String,
    pub steps: Vec<PathStep>,
}

/// One step of a [`JoinPath`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathStep {
    /// The link, child to parent, of one column.
    pub link: GraphLink,
    /// Whether the step walks the link up, from the child to the parent;
    /// down otherwise.
    pub up: bool,
    /// Whether the step goes up into a table of values and the next goes
    /// straight down out of it: the two count as one step, as the link to a
    /// repeated column they stand for is one link.
    pub through_values: bool,
    /// How many rows the step reads; none until a plan is costed.
    pub estimate: Option<RowEstimate>,
}

/// How many rows a step of a path reads: the rows it starts from, the rows
/// it reaches, and the distinct keys it joins on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowEstimate {
    pub rows_in: u64,
    pub rows_out: u64,
    pub keys: u64,
}

/// What the rows read along a path are kept by: its links, in the order
/// walked from the aggregated table, and whether each is walked up.
pub type PathKey = (Vec<GraphLink>, Vec<bool>);

impl JoinPath {
    /// The path of `links` walked from `start` to `goal`, `up` saying how
    /// each is walked and `values` which tables are tables of values.
    pub fn new(
        start: &str,
        goal: &str,
        links: Vec<GraphLink>,
        up: Vec<bool>,
        values: &dyn Fn(&str) -> bool,
    ) -> JoinPath {
        let through: Vec<bool> = (0..links.len())
            .map(|at| {
                up[at]
                    && values(&links[at].parent)
                    && up.get(at + 1) == Some(&false)
                    && links[at + 1].parent == links[at].parent
            })
            .collect();
        JoinPath {
            start: start.to_owned(),
            goal: goal.to_owned(),
            steps: links
                .into_iter()
                .zip(up)
                .zip(through)
                .map(|((link, up), through_values)| PathStep {
                    link,
                    up,
                    through_values,
                    estimate: None,
                })
                .collect(),
        }
    }

    /// How many links the whole path follows.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the path follows no link.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The links, in the order walked.
    pub fn links(&self) -> impl Iterator<Item = &GraphLink> {
        self.steps.iter().map(|s| &s.link)
    }

    /// Whether each link is walked up.
    pub fn up(&self) -> Vec<bool> {
        self.steps.iter().map(|s| s.up).collect()
    }

    /// How many steps the path takes, a pass through a table of values, up
    /// into it and straight down out of it, counted as one.
    pub fn steps_len(&self) -> usize {
        let mut steps = 0;
        let mut at = 0;
        while at < self.steps.len() {
            steps += 1;
            at += if self.steps[at].through_values { 2 } else { 1 };
        }
        steps
    }

    /// Whether the path walks any link down.
    pub fn turns(&self) -> bool {
        self.steps.iter().any(|s| !s.up)
    }

    /// The parent the aggregated rows and the goal's share, for a path
    /// going up then down; none otherwise.
    pub fn shared_parent(&self) -> Option<&str> {
        let turn = self.steps.iter().position(|s| !s.up)?;
        let shaped = turn > 0 && self.steps[turn..].iter().all(|s| !s.up);
        shaped.then(|| self.steps[turn].link.parent.as_str())
    }

    /// The tables the path passes, `start` first and `goal` last.
    pub fn tables(&self) -> Vec<&str> {
        let mut tables = vec![self.start.as_str()];
        for step in &self.steps {
            tables.push(if step.up {
                step.link.parent.as_str()
            } else {
                step.link.child.as_str()
            });
        }
        tables
    }

    /// What the rows read along the path are kept by.
    pub fn key(&self) -> PathKey {
        (self.links().cloned().collect(), self.up())
    }
}

/// How the link the entity names was used for one aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Followed {
    /// The entity names no link, or names one pointing elsewhere.
    Unnamed,
    /// Every path ends with the link.
    Named,
    /// The aggregated table is the one the link points to, so the link
    /// does not apply.
    NotUsed,
    /// No path reaches the link's own table, so the paths reach the table
    /// it points to without it.
    NotFollowed,
}

/// A table of a column's values a query is answered with
/// (`per-value-entities.md`): the distinct non-null values of the columns
/// linked to it, keyed by the value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryTable {
    pub name: String,
    /// The key: the values, under the name of the column holding them.
    pub key: String,
    /// The columns linked to the table, each of whose distinct values is a
    /// row of it: the entity's column alone, or both ends of a link to a
    /// column that is not unique, the referenced end last. The last
    /// column's rows are the members its size feature counts.
    pub columns: Vec<ColumnRef>,
    /// The entity's column, where the query predicts for each value.
    pub entity: Option<ColumnRef>,
}

/// What the entity of `FOR EACH T.c` names (`ambiguous-links.md`,
/// Decision 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntityPlan {
    /// `c` is `T`'s key: the rows of `T`.
    Key,
    /// `c` is a link of one column: the rows it refers to, reached through
    /// it alone.
    Link(GraphLink),
    /// Any other column: the table of its values, by its name among the
    /// plan's tables.
    Values(String),
    /// A table or column the schema does not hold, or one no value of
    /// which can key a table: left to the checks that name it.
    Unresolved,
}
