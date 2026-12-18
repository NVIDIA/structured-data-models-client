// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A target window's clock as the counted table's time for one run
//! (`window-clock.md`).
//!
//! Where a window counts the rows of a table with no time of its own by the
//! time of a table they reach going up (order items by their order's date),
//! the run gives that table the clock as its time, written as a time column
//! read through links is written (`order_id.order_date`). From there it is
//! read as any such time: computed in SQL by a source that can, in memory
//! from scans by any other, and for frames given to the table's rows here.
//! The schema the caller holds is never changed.

use std::collections::BTreeMap;

use sdm_contract::ops::{ProfileName, ProfileSpec, SourceDescription};
use sdm_contract::{CoreError, HostFacts};
use sdm_engine::time::Zones;

use super::Times;
use super::frames::FrameGraph;
use crate::profiles::Profile;
use crate::run::{Asker, internal};
use sdm_contract::question::Question;

/// `description` with each counted table of `query`'s target windows given
/// its clock as its time; none where no window needs it, or the query is
/// refused (the run's own validation then says why).
pub(crate) fn timed(
    description: &SourceDescription,
    query: &Question,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Option<SourceDescription>, CoreError> {
    let schema = sdm_schema::graph::from_description(description)?;
    let profile = Profile::resolve(&ProfileSpec {
        name: ProfileName::Relational,
        model: None,
        capabilities: Default::default(),
    });
    let validation = crate::pql::resolve(query, &schema, &profile, facts, zones)?;
    let Some(plan) = validation.plan else {
        return Ok(None);
    };
    let mut out = description.clone();
    let mut changed = false;
    for clock in &plan.clocks {
        let Some(written) = &clock.written else {
            continue;
        };
        let table = out
            .tables
            .iter_mut()
            .find(|t| t.name == clock.counted)
            .ok_or_else(|| internal("a counted table is not in the schema"))?;
        if table.time_column.as_deref() != Some(written.as_str()) {
            table.time_column = Some(written.clone());
            changed = true;
        }
    }
    Ok(changed.then_some(out))
}

impl FrameGraph {
    /// This graph with the tables `described` times that this one does not
    /// given that time from their rows, for one request, and the run's
    /// description of it ([`timed`]).
    pub(super) fn timed(
        &self,
        asker: &Asker,
        times: &Times,
        described: &SourceDescription,
    ) -> Result<(FrameGraph, SourceDescription), CoreError> {
        super::derived::validate_frame_paths(asker, described, self)?;
        let (description, derived) = sdm_schema::derive::operational(described);
        let native = sdm_engine::graph::NativeGraph::new(&description)?;
        let graph = native.topology.clone();
        let mut replaced = BTreeMap::new();
        for one in &derived {
            let table = graph
                .table(&one.table)
                .ok_or_else(|| internal("a timed table is not in the frame graph"))?;
            let rows = self.admitted(&one.table)?;
            let raw = super::derived::with_raw_time(one, &rows, &|name| self.admitted(name))?;
            let read = times.read(asker, table, raw)?;
            if !one.steps.is_empty() {
                let path = sdm_contract::names::derived_time_written(&one.column)
                    .ok_or_else(|| internal("a linked clock has no original path"))?;
                super::derived::warn_missing(
                    asker,
                    &one.table,
                    &path,
                    super::named(&read, &one.column)?.null_count() as u64,
                    read.num_rows() as u64,
                );
            }
            replaced.insert(one.table.clone(), read);
        }
        let graph_of = self.with_tables_described(&graph, replaced, description.clone())?;
        Ok((graph_of, description))
    }
}
