// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path a column read on another table follows when its table
//! reaches the other by more than one: the planner chooses
//! (`sdm_plan::choose_references`), by rules that read how many rows each
//! path brings to the other table, its reach (`path-choice.md`). This
//! module reads the reach, once per request, of the paths the plan names
//! alone (`sdm_plan::reach_needed`), through [`super::reach`], and gives
//! each choice's warning.

use sdm_contract::plan::Plan;

use super::*;
use crate::FrameGraph;

/// Each column the query reads of another table reached by more than one
/// path made to follow the path the planner's rules choose, `plan` made to
/// hold it, and the warning of each such choice
/// ([`sdm_plan::choose_references`]); then the warnings of the columns the
/// entity filter or the assumption reads as they are now.
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    plan: &mut Plan,
) -> Result<(), CoreError> {
    let reach = super::reach::reach(asker, frames, graph, &sdm_plan::reach_needed(plan)).await?;
    for warning in sdm_plan::choose_references(plan, &reach) {
        asker.warn(warning);
    }
    for warning in read_as_now(asked, plan) {
        asker.warn(warning);
    }
    Ok(())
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
