// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How many rows of a path's first table reach a row of its last along it:
//! its reach, which decides among paths the schema alone leaves tied
//! (`path-choice.md`, OWNER DECISION D1).
//!
//! A path is walked back from its last table: the values of each table's
//! join column held by its rows that reach the end, then the rows of the
//! table before whose own join column holds one of them, down to the first
//! table, whose rows holding one are counted. Each table's join columns are
//! read once for every path that passes it, by one `scan` of a source or
//! from the frames, so the count is the same on every source and asks a
//! source for nothing it does not answer. A table of a column's values is
//! its values: a step through it passes them on as they are.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::data::DataRequest;
use sdm_contract::names;
use sdm_contract::plan::JoinPath;
use sdm_engine::keys::Key;

use super::*;
use crate::FrameGraph;

/// The join columns of a path's tables: for each step, the column of the
/// table it leaves and the column of the table it reaches.
fn joins(path: &JoinPath) -> Result<Vec<(String, String)>, CoreError> {
    path.steps
        .iter()
        .map(|step| {
            let child = step.link.column()?.to_owned();
            let parent = step
                .link
                .single()
                .map(|(_, parent)| parent.to_owned())
                .ok_or_else(|| internal("a link of several columns reached the reach count"))?;
            Ok(if step.up {
                (child, parent)
            } else {
                (parent, child)
            })
        })
        .collect()
}

/// The tables `path` passes, first to last.
fn tables(path: &JoinPath) -> Vec<String> {
    let mut at = vec![path.start.clone()];
    for step in &path.steps {
        at.push(if step.up {
            step.link.parent.clone()
        } else {
            step.link.child.clone()
        });
    }
    at
}

/// The reach of each of `paths`, in order: how many rows of its first
/// table reach a row of its last along it.
pub(super) async fn reach(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    paths: &[JoinPath],
) -> Result<Vec<u64>, CoreError> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    // Each real table's columns any path joins on, read once.
    let mut wanted: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for path in paths {
        let at = tables(path);
        for ((from, to), (left, right)) in at.iter().zip(&at[1..]).zip(joins(path)?) {
            for (table, column) in [(from, left), (to, right)] {
                if names::is_value_table(table) {
                    continue;
                }
                let columns = wanted.entry(table.clone()).or_default();
                if !columns.contains(&column) {
                    columns.push(column);
                }
            }
        }
    }
    let read = read_columns(asker, frames, graph, &wanted).await?;
    paths.iter().map(|path| count(path, &read)).collect()
}

/// Every value of each table's column `wanted` names, row by row.
type Read = BTreeMap<(String, String), Vec<Option<Key>>>;

async fn read_columns(
    asker: &Asker,
    frames: Option<&FrameGraph>,
    graph: &Graph,
    wanted: &BTreeMap<String, Vec<String>>,
) -> Result<Read, CoreError> {
    let table = |name: &str| {
        graph
            .table(name)
            .ok_or_else(|| internal("a table of a route is not in the graph"))
    };
    let batches: Vec<RecordBatch> = match frames {
        Some(frames) => wanted
            .keys()
            .map(|name| frames.admitted(name))
            .collect::<Result<_, _>>()?,
        None => {
            let mut requests = Vec::with_capacity(wanted.len());
            for (name, columns) in wanted {
                requests.push(DataRequest::Scan {
                    table: table(name)?.source.clone(),
                    columns: columns.clone(),
                    filters: Vec::new(),
                    limit: None,
                });
            }
            crate::describe::ask_all_vec(asker, requests)
                .await?
                .iter()
                .map(one_batch)
                .collect::<Result<_, _>>()?
        }
    };
    let mut read = Read::new();
    for ((name, columns), batch) in wanted.iter().zip(&batches) {
        for column in columns {
            let values =
                crate::subgraph::key_values(table(name)?, column, aliased(batch, column)?)?;
            read.insert((name.clone(), column.clone()), values);
        }
    }
    Ok(read)
}

/// The reach of `path` over the columns `read`.
fn count(path: &JoinPath, read: &Read) -> Result<u64, CoreError> {
    let at = tables(path);
    let joins = joins(path)?;
    let column = |table: &str, column: &str| {
        read.get(&(table.to_owned(), column.to_owned()))
            .ok_or_else(|| internal("a join column of a route was not read"))
    };
    // The values of the last table's join column its rows hold; none
    // where it is a table of values, every one of whose values is a row.
    let last = at.len() - 1;
    let mut alive: Option<BTreeSet<Key>> = if names::is_value_table(&at[last]) {
        None
    } else {
        Some(
            column(&at[last], &joins[last - 1].1)?
                .iter()
                .flatten()
                .cloned()
                .collect(),
        )
    };
    let holds = |alive: &Option<BTreeSet<Key>>, value: &Option<Key>| match (alive, value) {
        (_, None) => false,
        (None, Some(_)) => true,
        (Some(alive), Some(value)) => alive.contains(value),
    };
    // Back from the last but one table to the second.
    for i in (1..last).rev() {
        if names::is_value_table(&at[i]) {
            continue;
        }
        let tested = column(&at[i], &joins[i].0)?;
        let passed = column(&at[i], &joins[i - 1].1)?;
        alive = Some(
            tested
                .iter()
                .zip(passed)
                .filter(|(value, _)| holds(&alive, value))
                .filter_map(|(_, passed)| passed.clone())
                .collect(),
        );
    }
    if names::is_value_table(&at[0]) {
        return Ok(0);
    }
    let first = column(&at[0], &joins[0].0)?;
    Ok(first.iter().filter(|value| holds(&alive, value)).count() as u64)
}
