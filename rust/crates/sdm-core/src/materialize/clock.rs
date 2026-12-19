// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The date a window's `ON` reads through links, as its table's time for
//! one run.
//!
//! Where a window counts the rows of a table with no time of its own by the
//! date of the one row each reaches going up (order items by their order's
//! date), the run gives that table the date as its time, written as a time column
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

/// `description` with each table `query`'s windows date through links
/// given that date as its time; none where no window needs it, or the
/// query is refused (the run's own validation then says why).
pub(crate) fn timed(
    description: &SourceDescription,
    frames: Option<&FrameGraph>,
    query: &Question,
    facts: &HostFacts,
    zones: &dyn Zones,
) -> Result<Option<SourceDescription>, CoreError> {
    // Resolved as the run resolves the query, each key and link of several
    // columns folded; a frame graph's description is folded already, by
    // the graph's folds.
    let folded = sdm_schema::fold::operational(description);
    let mut schema = sdm_schema::graph::from_description(&folded.description)?;
    schema.folds = frames.map_or(folded.folds, |f| f.folds().to_vec());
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
            let route = (!one.steps.is_empty())
                .then(|| super::derived::written_route(&one.table, &one.steps, &one.read));
            let read = times.reading(route.clone()).read(asker, table, raw)?;
            if let Some(route) = &route {
                // A date too far to hold is said apart ([`Times::warn_far`]),
                // read again where its row was left out of the graph.
                self.read_far_linked(
                    asker,
                    &times.reading(Some(route.clone())),
                    table,
                    one,
                    &rows,
                )?;
                let missing = super::named(&read, &one.column)?.null_count() as u64;
                super::derived::warn_missing(
                    asker,
                    &one.table,
                    route,
                    missing.saturating_sub(times.far_count(&one.table, route)),
                    read.num_rows() as u64,
                );
            }
            replaced.insert(one.table.clone(), read);
        }
        let graph_of = self.with_tables_described(&graph, replaced, description.clone())?;
        Ok((graph_of, description))
    }
}
