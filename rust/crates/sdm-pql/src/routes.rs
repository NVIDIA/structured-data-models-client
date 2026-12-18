// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes an aggregation's rows follow to the table they are
//! aggregated for, and those a column of another table is read along,
//! which the caller finds (`routes-in-any-direction.md`,
//! `data-model-design.md`, 2.5): the validator asks for the one an
//! aggregation takes or a column is read along and refuses where there
//! is none, but never searches the schema itself.

use crate::schema::Link;

/// How the link the entity names was used for one aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Followed {
    /// The entity names no link, or names one pointing elsewhere.
    Unnamed,
    /// Every route ends with the link.
    Named,
    /// The aggregated table is the one the link points to, so the link
    /// does not apply.
    NotUsed,
    /// No route reaches the link's own table, so the routes reach the
    /// table it points to without it.
    NotFollowed,
}

/// How a column of another table is reached from the table it is read
/// on, by the path the caller chooses (`data-model-design.md`, 2.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reached {
    /// Up links alone: one value for each row.
    Read,
    /// A link down, a turn, or a table of values on the way: a condition
    /// on it holds where some row reached meets it.
    Exists,
    /// No path within the links a query follows.
    Missing,
}

/// The routes between a query's tables, as the caller finds them.
pub trait Routes {
    /// The last link of the route an aggregation of `start` follows to
    /// `goal`, the one that reaches it; none where no route reaches it.
    /// And how the link the entity names was used.
    fn first(&self, start: &str, goal: &str) -> (Option<Link>, Followed);

    /// The event rows a target window filters when its original path
    /// counts another table's rows. Otherwise filter the aggregated table.
    fn window_rows(&self, _table: &str, _entity: &str) -> Option<String> {
        None
    }

    /// The shortest route of links followed child to parent from `start`
    /// to `goal`, however long, as the tables it passes; empty where there
    /// is none. A refusal names it.
    fn up_path(&self, start: &str, goal: &str) -> Vec<String>;

    /// The most links a route follows, which a refusal names.
    fn most_links(&self) -> usize;

    /// How a column of `table` is reached from the rows of `home`.
    fn reference(&self, home: &str, table: &str) -> Reached;

    /// The table the route from `home` to `table` turns at, where it goes
    /// down and then up: the last table it reaches going down, from each of
    /// whose rows `table` is one row. None where it does not turn so.
    fn turn(&self, _home: &str, _table: &str) -> Option<String> {
        None
    }
}
