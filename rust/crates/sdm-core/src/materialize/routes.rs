// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which path an aggregation follows when its table reaches the entity's
//! by more than one: the planner chooses (`sdm_plan::choose`), by rules
//! that read each link's share of rows holding a key. This module reads
//! those shares, once per request, for the links the plan names alone
//! (`sdm_plan::counts_needed`): by counts of rows asked together of a source, or
//! from the frames in memory. It then makes each windowed aggregation
//! follow the path chosen, and gives each choice's warning: at once, or,
//! for a path through a shared parent, once the labels are read and how
//! many of the entity's rows reach no parent is known ([`SharedWarning`]).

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
/// be given once the labels are read. Then the warnings of the columns
/// the query reads of other tables ([`sdm_plan::reference_warnings`]).
pub(super) async fn choose(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    asked: &mut Asked,
    plan: &mut Plan,
) -> Result<Vec<SharedWarning>, CoreError> {
    let shared = chosen(asker, frames, graph, asked, plan).await?;
    for warning in sdm_plan::reference_warnings(plan) {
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

async fn chosen(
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
/// column: from the frames, or by counts of the source's rows, all asked
/// in one step.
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
    // Each table's rows and each link's rows holding a value, counted
    // together in one step: `COUNT(*)` and `COUNT(column)`, never the
    // distinct values a key count reads, which no share needs.
    let mut tables: Vec<&str> = Vec::new();
    for link in links {
        if !tables.contains(&link.child.as_str()) {
            tables.push(&link.child);
        }
    }
    let source = |name: &str| {
        graph
            .table(name)
            .map(|table| table.source.clone())
            .ok_or_else(|| internal("a table of a route is not in the graph"))
    };
    let mut requests = Vec::with_capacity(tables.len() + links.len());
    for table in &tables {
        requests.push(DataRequest::CountRows {
            table: source(table)?,
            filters: vec![],
        });
    }
    for link in links {
        requests.push(DataRequest::CountRows {
            table: source(&link.child)?,
            filters: vec![sdm_contract::data::Filter::NotNull {
                column: link.column()?.to_owned(),
            }],
        });
    }
    let counts = crate::describe::ask_all_vec(asker, requests)
        .await?
        .iter()
        .map(row_count)
        .collect::<Result<Vec<u64>, CoreError>>()?;
    let (rows, present) = counts.split_at(tables.len());
    links
        .iter()
        .zip(present)
        .map(|(link, &present)| {
            let at = tables
                .iter()
                .position(|t| *t == link.child)
                .ok_or_else(|| internal("a link's table was not counted"))?;
            Ok(share(rows[at], present))
        })
        .collect()
}
