// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every rule by which one path is chosen among several, in one place
//! (`path-choice.md`).
//!
//! OWNER DECISION D1 (4 Dec): a path is chosen in this order: its kind
//! ([`RouteKind`]: up, down, one turn, two turns, then down-up-down); the
//! fewest links; then, among the paths still tied, the most rows of the
//! counted table reaching an entity along it (its reach, which the core
//! reads and hands in); then its steps as text. The first two read the
//! schema alone, so data never changes a path's kind or length. A `via`
//! given with the query leaves only the paths using its links before any
//! of these rules ([`crate::Planner::new`]).

use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::plan::{Choice, JoinPath};

/// The kind of a path, by the directions its links are walked from the
/// table it starts at, searched in this order: up only; down only; one
/// turn (up then down, meeting at a shared parent; or down then up,
/// through a bridge); two turns (up, down, up); down, up, down (a bridge,
/// then down to a child of the table it links). The turning kinds keep
/// this order whatever their length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RouteKind {
    Up,
    Down,
    OneTurn,
    TwoTurns,
    DownUpDown,
}

/// The kind of `path`; none for a shape no kind holds. A pass through a
/// table of values, up into it and straight down out of it, is one step
/// up, as the link to a repeated column it stands for is one link
/// (`routes-in-any-direction.md`, point 2).
pub(crate) fn kind(path: &JoinPath) -> Option<RouteKind> {
    let mut runs: Vec<bool> = Vec::new();
    for up in path.step_directions() {
        if runs.last() != Some(&up) {
            runs.push(up);
        }
    }
    match runs.as_slice() {
        [] | [true] => Some(RouteKind::Up),
        [false] => Some(RouteKind::Down),
        [true, false] | [false, true] => Some(RouteKind::OneTurn),
        [true, false, true] => Some(RouteKind::TwoTurns),
        [false, true, false] => Some(RouteKind::DownUpDown),
        _ => None,
    }
}

/// The order the rules that read the schema alone put paths of one kind
/// in: fewest links; then by the columns its links follow (`table.column`,
/// in the path's order) and their directions, compared as text.
pub(crate) fn order_key(path: &JoinPath) -> (usize, Vec<(String, bool)>) {
    let steps = path
        .steps
        .iter()
        .map(|s| {
            let column = s.link.child_columns.join(",");
            (format!("{}.{column}", s.link.child), !s.up)
        })
        .collect();
    (path.steps_len(), steps)
}

/// The paths of the first kind any of `paths` is, in the order the rules
/// that read the schema alone put them ([`order_key`]).
pub(crate) fn first_kind(paths: Vec<JoinPath>) -> Vec<JoinPath> {
    let Some(first) = paths.iter().filter_map(kind).min() else {
        return Vec::new();
    };
    let mut found: Vec<JoinPath> = paths
        .into_iter()
        .filter(|p| kind(p) == Some(first))
        .collect();
    found.sort_by_cached_key(order_key);
    found
}

/// The rule that left one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rule {
    FewestLinks,
    Reach,
    Alphabetical,
    /// There was one path, through a shared parent.
    Only,
}

impl Rule {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Rule::FewestLinks => "fewest_links",
            Rule::Reach => "reach",
            Rule::Alphabetical => "alphabetical",
            Rule::Only => "only",
        }
    }

    pub(crate) fn said(self) -> &'static str {
        match self {
            Rule::FewestLinks => "it has the fewest links",
            Rule::Reach => {
                "more of the counted table's rows reach a row of the other table along it than \
                 along the other routes as short"
            }
            Rule::Alphabetical => {
                "its link columns come first in alphabetical order among the routes as short that \
                 reach as many rows"
            }
            Rule::Only => "it is the only route found",
        }
    }
}

/// The paths of `choice` with the fewest links.
pub(crate) fn shortest(choice: &Choice) -> Vec<&JoinPath> {
    let fewest = choice
        .paths
        .iter()
        .map(JoinPath::steps_len)
        .min()
        .unwrap_or(0);
    choice
        .paths
        .iter()
        .filter(|r| r.steps_len() == fewest)
        .collect()
}

/// A link's column, `table.column`, as a message names it.
pub(crate) fn column_text(link: &GraphLink) -> String {
    format!("{}.{}", link.child, link.child_columns.join(", "))
}

/// The path the rules leave of `choice`, whose paths are in
/// [`first_kind`]'s order, and the rule that left it alone. `reach`, the
/// rows of the counted table each path brings to a row of the other,
/// decides among the paths as short; none, before the data is read, leaves
/// the schema alone to choose (OWNER DECISION D1).
pub(crate) fn decide<'c>(
    choice: &'c Choice,
    reach: Option<&dyn Fn(&JoinPath) -> u64>,
) -> (&'c JoinPath, Rule) {
    let mut left = shortest(choice);
    if choice.paths.len() == 1 {
        return (left[0], Rule::Only);
    }
    if left.len() == 1 {
        return (left[0], Rule::FewestLinks);
    }
    if let Some(reach) = reach {
        let best = left.iter().map(|r| reach(r)).max().unwrap_or(0);
        left.retain(|r| reach(r) == best);
        if left.len() == 1 {
            return (left[0], Rule::Reach);
        }
    }
    // The paths are ordered by their link columns; a link of a key of
    // several columns is ordered by its real columns, never by the hidden
    // column it is folded into (`composite-keys.md`, point 10).
    let folded = |route: &&JoinPath| {
        route.links().any(|l| {
            l.child_columns
                .iter()
                .any(|c| c.starts_with(names::FOLDED_PREFIX))
        })
    };
    if left.iter().any(folded) {
        left.sort_by_key(|route| {
            route
                .links()
                .map(|l| names::shown(&column_text(l)))
                .collect::<Vec<_>>()
        });
    }
    (left[0], Rule::Alphabetical)
}
