// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path an aggregation, or a column read on another table, follows
//! when its table reaches the other by more than one: the planner chooses
//! (`sdm_plan::choose`, `sdm_plan::choose_references`), by rules that read
//! how many rows each path brings to the other table, its reach
//! (`path-choice.md`). This module reads the reach, once per request, of
//! the paths the plan names alone (`sdm_plan::reach_needed`), through
//! [`super::reach`]. It then makes each windowed aggregation follow the
//! path chosen, and gives each choice's warning: at once, or, for a path
//! through a shared parent, once the labels are read and how many of the
//! entity's rows reach no parent is known ([`SharedWarning`]).

use sdm_contract::plan::{PathKey, Plan};

use super::*;
use crate::FrameGraph;

/// The warning of a path through a shared parent, given once the labels
/// are read, when how many of the entity's rows reach no parent is known.
pub(super) struct SharedWarning {
    /// The path followed.
    pub(super) route: PathKey,
    warning: CoreWarning,
}

impl SharedWarning {
    /// The warning, counting `unlabelled` rows of the entity's table that
    /// the labels read and that reach no row of the parent.
    pub(super) fn said(self, unlabelled: usize) -> CoreWarning {
        self.warning.with_field("unlabelled", count(unlabelled))
    }
}

pub(super) fn unreached(
    fetched: &BTreeMap<PathKey, Folded>,
    examples: &sample::Examples,
    entity_key: &ArrayRef,
) -> Result<BTreeMap<PathKey, usize>, CoreError> {
    fetched
        .iter()
        .filter(|(key, _)| key.1.iter().any(|up| !up))
        .map(|(key, rows)| {
            let indices: Vec<_> = rows
                .unreached
                .iter()
                .map(|&row| examples.index[row])
                .collect();
            let (distinct, _) = distinct_keys(&take(entity_key, &indices)?)?;
            Ok((key.clone(), distinct.len()))
        })
        .collect()
}

pub(super) fn warn_shared(
    asker: &Asker,
    pending: Vec<SharedWarning>,
    nested: &NestedUnreached,
    counts: &BTreeMap<PathKey, usize>,
) {
    let missing = nested.lock().unwrap_or_else(PoisonError::into_inner);
    for pending in pending {
        let count = missing
            .keys
            .get(&pending.route)
            .map(BTreeSet::len)
            .or_else(|| counts.get(&pending.route).copied())
            .unwrap_or(0);
        asker.warn(pending.said(count));
    }
}

/// Each windowed aggregation of `asked` whose path the plan chose among
/// several made to follow the path the planner's rules choose, `plan` made
/// to hold it, and a warning for each such choice: given here for a path
/// going only upward, and handed back for one through a shared parent, to
/// be given once the labels are read. Then the warnings of the columns
/// the query reads of other tables ([`sdm_plan::reference_warnings`]).
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    plan: &mut Plan,
) -> Result<Vec<SharedWarning>, CoreError> {
    let reach = super::reach::reach(asker, frames, graph, &sdm_plan::reach_needed(plan)).await?;
    let shared = chosen(asker, asked, plan, &reach);
    for warning in sdm_plan::choose_references(plan, &reach) {
        asker.warn(warning);
    }
    for warning in read_as_now(asked, plan) {
        asker.warn(warning);
    }
    Ok(shared)
}

/// The warning of each column of another table the entity filter or the
/// assumption reads on the entity's row, in the order of the plan's
/// references: read as the row it reaches is now, whatever the anchor
/// (OWNER DECISION D4, `data-model-design.md`, 2.5).
fn read_as_now(asked: &Asked, plan: &Plan) -> Vec<CoreWarning> {
    let mut read = BTreeSet::new();
    for shape in &asked.choosing {
        shape.entity_columns(&mut read);
    }
    let indices: BTreeSet<usize> = read
        .iter()
        .filter_map(|name| match names::decode(name) {
            Some(names::Hidden::Reference { index, .. }) => Some(index),
            _ => None,
        })
        .collect();
    indices
        .into_iter()
        .filter_map(|index| plan.references.get(index))
        .map(|reference| {
            let table = names::shown_table(&reference.table);
            let column = reference
                .columns
                .iter()
                .map(|c| format!("{table}.{c}"))
                .collect::<Vec<_>>()
                .join(", ");
            CoreWarning::new(
                Sentence::ReferenceReadAsNow,
                "a filter on the entity reads a column of another table as it is now",
            )
            .with_fields([
                ("home", Detail::text(names::shown_table(&reference.home))),
                ("table", Detail::text(&table)),
                ("column", Detail::text(&column)),
            ])
        })
        .collect()
}

fn chosen(asker: &Asker, asked: &mut Asked, plan: &mut Plan, reach: &[u64]) -> Vec<SharedWarning> {
    let mut shared = Vec::new();
    for decision in sdm_plan::choose(plan, reach) {
        // A column read on the aggregated rows of the table the
        // aggregation reaches follows the path it follows, where it is
        // read the same way along it.
        for reference in &mut plan.references {
            if reference.home == decision.chosen.start
                && reference.table == decision.chosen.goal
                && sdm_contract::plan::Use::of(&decision.chosen) == reference.uses
            {
                reference.path = decision.chosen.clone();
            }
        }
        let mut choose = |windowed: &mut Windowed| {
            if windowed.key() == decision.validated {
                windowed.path = decision.chosen.clone();
            }
        };
        asked.target.visit_windows_mut(&mut choose);
        for shape in &mut asked.choosing {
            shape.visit_windows_mut(&mut choose);
        }
        if decision.after_labels {
            shared.push(SharedWarning {
                route: decision.chosen.key(),
                warning: decision.warning,
            });
        } else {
            asker.warn(decision.warning);
        }
    }
    shared
}
