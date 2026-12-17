// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The order routes are listed in (`path-choice.md`): their kind
//! ([`RouteKind`]: up, down, one turn, two turns, then down-up-down); the
//! fewest links; then their steps as text. Each reads the schema alone.

use sdm_contract::plan::JoinPath;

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
