// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path an aggregation follows when its table reaches the entity's
//! by more than one: the planner chooses (`sdm_plan::choose`), by rules
//! that read each link's share of rows holding a key. This module reads
//! those shares, once per request, for the links the plan names alone
//! (`sdm_plan::counts_needed`): by one `key_counts` request on a source, or
//! from the frames in memory. It then makes each windowed aggregation
//! follow the path chosen, and gives each choice's warning: at once, or,
//! for a path through a shared parent, once the labels are read and how
//! many of the entity's rows reach no parent is known ([`SharedWarning`]).

use sdm_contract::data::TableKey;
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

/// Each windowed aggregation of `asked` whose path the plan chose among
/// several made to follow the path the planner's rules choose, `plan` made
/// to hold it, and a warning for each such choice: given here for a path
/// going only upward, and handed back for one through a shared parent, to
/// be given once the labels are read.
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    plan: &mut Plan,
) -> Result<Vec<SharedWarning>, CoreError> {
    let mut shared = Vec::new();
    if plan.choices.is_empty() {
        return Ok(shared);
    }
    let shares = coverage(asker, frames, graph, &sdm_plan::counts_needed(plan)).await?;
    for decision in sdm_plan::choose(plan, &shares) {
        let mut windows = Vec::new();
        asked.target.windowed_mut(&mut windows);
        for shape in &mut asked.choosing {
            shape.windowed_mut(&mut windows);
        }
        for windowed in windows {
            if windowed.key() == decision.validated {
                windowed.path = decision.chosen.clone();
            }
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
    Ok(shared)
}

/// The share of each of `links`' table's rows that hold a value of its
/// column: from the frames, or by one `key_counts` request of the source.
async fn coverage(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    links: &[GraphLink],
) -> Result<Vec<f64>, CoreError> {
    let share = |rows: u64, present: u64| {
        if rows == 0 {
            0.0
        } else {
            present as f64 / rows as f64
        }
    };
    if links.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(frames) = frames {
        return links
            .iter()
            .map(|l| {
                let (rows, present) = frames.non_null(&l.child, l.column()?)?;
                Ok(share(rows as u64, present as u64))
            })
            .collect();
    }
    let keys = links
        .iter()
        .map(|l| {
            let table = graph
                .table(&l.child)
                .ok_or_else(|| internal("a table of a route is not in the graph"))?;
            Ok(TableKey {
                table: table.source.clone(),
                columns: vec![l.column()?.to_owned()],
                label: None,
                unique: false,
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let answered = ask(asker, DataRequest::KeyCounts { keys }).await?;
    let counts = sdm_schema::catalog::key_counts(&answered.batches)?;
    let mut shares = vec![None; links.len()];
    for count in counts {
        let at = usize::try_from(count.position)
            .ok()
            .filter(|at| *at < links.len())
            .ok_or_else(|| {
                crate::run::schema_mismatch("expected", None, "a key count names no key asked")
            })?;
        let rows = u64::try_from(count.rows).unwrap_or(0);
        let missing = u64::try_from(count.missing).unwrap_or(0);
        shares[at] = Some(share(rows, rows.saturating_sub(missing)));
    }
    shares
        .into_iter()
        .map(|s| {
            s.ok_or_else(|| {
                crate::run::schema_mismatch("expected", None, "a key asked was not counted")
            })
        })
        .collect()
}
