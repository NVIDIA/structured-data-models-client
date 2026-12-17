// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the caller's route search finds between a query's tables; the
//! validator never searches the schema itself (`data-model-design.md`, 2.5).

use crate::ast::JoinHop;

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
    /// The routes the caller's search finds from `home` to `table`, each as
    /// its hops from `home`'s side; read only to list them in a refusal.
    fn candidates(&self, home: &str, table: &str) -> Vec<Vec<JoinHop>>;

    /// The event rows a target window filters when its route, `hops`,
    /// counts another table's rows. Otherwise filter the aggregated table.
    fn window_rows(&self, _hops: &[JoinHop]) -> Option<String> {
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
