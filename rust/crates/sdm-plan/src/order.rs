// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every rule by which one path is chosen among several, in one place
//! (`data-model-design.md`, 2.6).
//!
//! OWNER DECISION D1 (`data-model-design.md`, 2.6 and 5.1): a path is
//! chosen by rules that read the schema alone, in this order: its kind
//! ([`RouteKind`]: up, down, one turn, two turns, then down-up-down); the
//! fewest links; the fewest role links; its steps as text. Until the
//! owner answers D1, an aggregation also applies coverage after the fewest
//! links: a path whose links hold a key on clearly fewer rows than the
//! best's is left aside ([`CLEARLY`]). Answering D1 changes this module
//! and nothing else of the choice.

use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::plan::{Choice, JoinPath};

/// The difference in coverage, as a share of rows, that decides among an
/// aggregation's paths (OWNER DECISION D1).
const CLEARLY: f64 = 0.10;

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

/// How many links of `path` are role links: a column not named as the
/// key it points to (`return_order_id` to `orders.order_id`).
pub(crate) fn role_links(path: &JoinPath) -> usize {
    path.links()
        .filter(|l| l.child_columns != l.parent_columns)
        .count()
}

/// The order the rules that read the schema alone put paths of one kind
/// in: fewest links; then fewest role links; then by the columns its links
/// follow (`table.column`, in the path's order) and their directions,
/// compared as text.
pub(crate) fn order_key(path: &JoinPath) -> (usize, usize, Vec<(String, bool)>) {
    let steps = path
        .steps
        .iter()
        .map(|s| {
            let column = s.link.child_columns.join(",");
            (format!("{}.{column}", s.link.child), !s.up)
        })
        .collect();
    (path.steps_len(), role_links(path), steps)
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
    Coverage,
    PlainName,
    Alphabetical,
    /// There was one path, through a shared parent.
    Only,
}

impl Rule {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Rule::FewestLinks => "fewest_links",
            Rule::Coverage => "coverage",
            Rule::PlainName => "plain_name",
            Rule::Alphabetical => "alphabetical",
            Rule::Only => "only",
        }
    }

    pub(crate) fn said(self) -> &'static str {
        match self {
            Rule::FewestLinks => "it has the fewest links",
            Rule::Coverage => {
                "its links hold a key on clearly more rows than those of the other routes as short"
            }
            Rule::PlainName => {
                "its link columns are named as the keys they point to, where those of the other \
                 routes as short are not"
            }
            Rule::Alphabetical => {
                "its link columns come first in alphabetical order among the routes as short"
            }
            Rule::Only => "it is the only route found",
        }
    }
}

/// The links of `path` it walks up, which coverage is read over: a link
/// walked down says nothing of how many rows reach the entity.
pub(crate) fn up_links(path: &JoinPath) -> impl Iterator<Item = &GraphLink> {
    path.steps.iter().filter(|s| s.up).map(|s| &s.link)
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
/// [`first_kind`]'s order, and the rule that left it alone. `shares`, each
/// link's share of its table's rows that hold a key, applies coverage
/// after the fewest links; none, for a column read through a link, leaves
/// the schema alone to choose (OWNER DECISION D1).
pub(crate) fn decide<'c>(
    choice: &'c Choice,
    shares: Option<&dyn Fn(&GraphLink) -> f64>,
) -> (&'c JoinPath, Rule) {
    let mut left = shortest(choice);
    if choice.paths.len() == 1 {
        return (left[0], Rule::Only);
    }
    if left.len() == 1 {
        return (left[0], Rule::FewestLinks);
    }
    if let Some(share) = shares {
        // The share of the first table's rows that reach the entity, were
        // each link's keys missing independently of the others'.
        let covered = |route: &JoinPath| up_links(route).map(share).product::<f64>();
        let best = left.iter().map(|r| covered(r)).fold(f64::MIN, f64::max);
        left.retain(|r| best - covered(r) < CLEARLY);
        if left.len() == 1 {
            return (left[0], Rule::Coverage);
        }
    }
    let fewest = left.iter().map(|r| role_links(r)).min().unwrap_or(0);
    left.retain(|r| role_links(r) == fewest);
    if left.len() == 1 {
        return (left[0], Rule::PlainName);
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
