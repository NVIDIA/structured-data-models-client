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

use crate::CoreWarning;
use crate::graph::GraphLink;
use crate::ops::ColumnRef;

/// A checked query's plan: the path each aggregation follows, the tables of
/// values it is answered with, and what a run that gathers labels says and
/// chooses about the paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// The path each aggregated table follows to the table it is aggregated
    /// for, one for each pair of the two, in the order the query names the
    /// aggregations, outer first: the first the rules that need no data
    /// give, until a run that reads the data chooses another.
    pub paths: Vec<JoinPath>,
    /// The tables of a column's values the query is answered with.
    pub tables: Vec<QueryTable>,
    /// Where the entity names a link that an aggregation does not follow,
    /// the warning a run that gathers labels gives for each such
    /// aggregation.
    pub link_warnings: Vec<CoreWarning>,
    /// For each pair whose aggregated table reaches the other by more than
    /// one path, or by a path that walks a link down, every path found.
    pub choices: Vec<Choice>,
    /// Each column of another table the query reads outside an
    /// aggregation's own rows, one for each pair of the table it is read
    /// on and the table holding it, in the order the query names them
    /// (`data-model-design.md`, 2.5).
    pub references: Vec<Reference>,
    /// The clock of each windowed aggregation of the target, in the order
    /// the query names them (`window-clock.md`).
    pub clocks: Vec<Clock>,
}

/// The clock of one windowed aggregation (`window-clock.md`): the table
/// whose rows the window counts, and the table whose time it counts them
/// by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Clock {
    /// The aggregated table the query names.
    pub table: String,
    /// The table whose rows the window counts: the aggregated table, or
    /// the last table its path reaches going down from the entity.
    pub counted: String,
    /// The table holding the clock, as the caller names it.
    pub timed: String,
    /// The time `counted` is read by, written as a time column is
    /// (`order_id.order_date`); none where it is `counted`'s own.
    pub written: Option<String>,
    /// The aggregated table's key, by which each of its rows counts once
    /// where the window counts another table's rows.
    pub key: Vec<String>,
}

/// Why a window has no clock (`window-clock.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoClock {
    /// No table on the path has a time.
    None,
    /// Several do; `window_on` picks one.
    Several { candidates: Vec<String> },
    /// `window_on` names no table on the path with a time.
    NotACandidate {
        asked: String,
        candidates: Vec<String>,
    },
    /// The clock picked is not reached going up from the counted rows.
    NotUpward {
        timed: String,
        candidates: Vec<String>,
    },
    /// The counted rows have a time of their own, and another is picked.
    OwnTimeElsewhere { counted: String, timed: String },
}

impl Plan {
    /// The path the rows of `start` follow to `goal`.
    pub fn path(&self, start: &str, goal: &str) -> Option<&JoinPath> {
        self.paths
            .iter()
            .find(|p| p.start == start && p.goal == goal)
    }

    /// The reference read on the rows of `home` for a column of `table`,
    /// and its place among [`Plan::references`].
    pub fn reference(&self, home: &str, table: &str) -> Option<(usize, &Reference)> {
        self.references
            .iter()
            .enumerate()
            .find(|(_, r)| r.home == home && r.table == table)
    }
}

/// How a column of another table is read on the rows of the table it is
/// asked of (`data-model-design.md`, 2.1 and 2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Every step of the path reaches at most one row: up a link (not
    /// through a table of values), or down a link to a child whose key it
    /// is (a one-to-one table); so the column has one value, null where a
    /// link on the way is null or dangling.
    Read,
    /// The path walks a link down to a child not keyed by it, or through
    /// a table of values: a row may reach many, so the column has no one
    /// value; read as whether some row reached meets a condition.
    Exists,
}

/// A column of `table` read on the rows of `home`: the aggregated table,
/// inside an aggregation's filter; else the entity's table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    pub home: String,
    pub table: String,
    /// The path from `home` to `table`, chosen by the rules that read the
    /// schema alone; where the two are an aggregation's pair, the path
    /// the aggregation follows.
    pub path: JoinPath,
    pub uses: Use,
    /// The columns of `table` the query reads through it, in the order it
    /// names them.
    pub columns: Vec<String>,
    /// Every path of the kind chosen, in the order the rules put them,
    /// which a warning lists where there is more than one.
    pub found: Vec<JoinPath>,
}

impl Use {
    /// How a column at the end of `path` is read: one value where every
    /// step reaches at most one row, a step up a link (not into a table of
    /// values) or down a link to a child keyed by it.
    pub fn of(path: &JoinPath) -> Use {
        if path
            .steps
            .iter()
            .all(|s| (s.up && !s.through_values) || (!s.up && s.keyed))
        {
            Use::Read
        } else {
            Use::Exists
        }
    }
}

/// The paths between one pair of tables a run chooses among, in the order
/// the rules that need no data put them: the first is the one the plan
/// holds until a run chooses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub paths: Vec<JoinPath>,
}

/// What a run chose for one [`Choice`]: the path the plan held, the one it
/// follows instead, and the warning that says so, given at once or, for a
/// path through a shared parent, once the labels are read and how many
/// entities reach no parent is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub validated: PathKey,
    pub chosen: JoinPath,
    pub warning: CoreWarning,
    pub after_labels: bool,
}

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
    /// Whether the step, walked down, reaches at most one child row: the
    /// link's child columns are the child table's whole key (a one-to-one
    /// table). Never set on a step walked up.
    pub keyed: bool,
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
                    keyed: false,
                    estimate: None,
                })
                .collect(),
        }
    }

    /// The path with each step walked down marked [`PathStep::keyed`]
    /// where `keyed` says the link's child columns are its child's key.
    #[must_use]
    pub fn with_keyed(mut self, keyed: &dyn Fn(&GraphLink) -> bool) -> JoinPath {
        for step in &mut self.steps {
            step.keyed = !step.up && keyed(&step.link);
        }
        self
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

    /// How many of the path's links, read from the entity's end, lead up
    /// to a parent before the first that leads down to a child: the climb
    /// on which a null or dangling link leaves an entity unlabelled. The
    /// whole path where it never leads down.
    pub fn climb_len(&self) -> usize {
        self.steps.iter().rev().take_while(|s| !s.up).count()
    }

    /// Whether each link is walked up.
    pub fn up(&self) -> Vec<bool> {
        self.steps.iter().map(|s| s.up).collect()
    }

    /// How many steps the path takes, a pass through a table of values, up
    /// into it and straight down out of it, counted as one.
    pub fn steps_len(&self) -> usize {
        self.step_directions().len()
    }

    /// Whether each step of the path is walked up, a pass through a table
    /// of values, up into it and straight down out of it, one step up.
    pub fn step_directions(&self) -> Vec<bool> {
        let mut steps = Vec::with_capacity(self.steps.len());
        let mut at = 0;
        while at < self.steps.len() {
            steps.push(self.steps[at].up);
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

    /// The table a path going down and then up turns at: the last table it
    /// reaches by a link down, from each of whose rows the links after it
    /// reach one row; none for a path ending down or never going down.
    pub fn turn(&self) -> Option<&str> {
        let last = self.steps.iter().rposition(|s| !s.up)?;
        (last + 1 < self.steps.len()).then(|| self.steps[last].link.child.as_str())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn link(child: &str, parent: &str) -> GraphLink {
        GraphLink {
            child: child.to_owned(),
            child_columns: vec![format!("{parent}_id")],
            parent: parent.to_owned(),
            parent_columns: vec![format!("{parent}_id")],
        }
    }

    /// The climb is the links read from the entity's end that lead up, up
    /// to the first leading down: none for a route up to the entity, the
    /// shared parent's link for a route through one, the whole route for
    /// one down to the entity.
    #[test]
    fn the_climb_is_the_entity_ends_links_up_to_a_parent() {
        let no = |_: &str| false;
        let up = JoinPath::new(
            "facts",
            "branches",
            vec![link("facts", "accounts"), link("accounts", "branches")],
            vec![true, true],
            &no,
        );
        assert_eq!(up.climb_len(), 0);
        let shared = JoinPath::new(
            "facts",
            "cards",
            vec![
                link("facts", "accounts"),
                link("accounts", "branches"),
                link("cards", "branches"),
            ],
            vec![true, true, false],
            &no,
        );
        assert_eq!(shared.climb_len(), 1);
        let down = JoinPath::new(
            "accounts",
            "facts",
            vec![link("facts", "accounts")],
            vec![false],
            &no,
        );
        assert_eq!(down.climb_len(), 1);
    }
}
