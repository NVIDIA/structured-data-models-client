// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes an aggregation's rows follow to the table they are
//! aggregated for, which the caller finds (`routes-in-any-direction.md`):
//! the validator asks for the one an aggregation takes and refuses an
//! aggregation that has none, but never searches the schema itself.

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

/// The routes between a query's tables, as the caller finds them.
pub trait Routes {
    /// The links of the route an aggregation of `start` follows to `goal`,
    /// in the order walked from `start`; none where no route reaches it.
    /// And how the link the entity names was used.
    fn first(&self, start: &str, goal: &str) -> (Option<Vec<Link>>, Followed);

    /// The shortest route of links followed child to parent from `start`
    /// to `goal`, however long, as the tables it passes; empty where there
    /// is none. A refusal names it.
    fn up_path(&self, start: &str, goal: &str) -> Vec<String>;

    /// The most links a route follows, which a refusal names.
    fn most_links(&self) -> usize;
}
