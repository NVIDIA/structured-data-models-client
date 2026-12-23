// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The notice of each column of another table the entity filter or the
//! assumption reads as it is now (`data-model-design.md`, 2.5).

use sdm_contract::plan::Plan;

use super::*;

/// The warning of each column of another table the entity filter or the
/// assumption reads on the entity's row, in the order of the plan's
/// references: read as the row it reaches is now, whatever the anchor
/// (OWNER DECISION D4, `data-model-design.md`, 2.5).
pub(super) fn read_as_now(asked: &Asked, plan: &Plan) -> Vec<CoreWarning> {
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
