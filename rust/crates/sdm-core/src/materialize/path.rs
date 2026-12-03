// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A route read in one statement, where the run's source answers the
//! core's join path reads (`ProviderCapabilities::join_paths`, the
//! built-in SQL sources'): the same hops the step-by-step walk takes
//! ([`Fetch::hops`]), sent at once, so no key travels back to the client
//! between them.
//!
//! - [`rows`]: the aggregated table's rows, each once per group, folded by
//!   the client as the walk's rows are ([`labels::fold`]), in the order the
//!   source reads them. Every aggregation can take them; a float's sum and
//!   mean always do, as the order of its terms can change its last bits.
//! - [`total`]: an exact aggregation's answer per example, summed by the
//!   source: a count, and a sum, least or greatest value of integers
//!   ([`exact`]), each of which no order changes.
//!
//! A source that does not declare them, frames, and a route through a table
//! the run holds read a step at a time, as before.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::DataType;
use sdm_contract::CoreError;
use sdm_contract::data::{
    BATCH_COLUMN, DataRequest, PATH_COUNT, PATH_GROUP, PATH_HIGH, PATH_LOW, PATH_VALUE,
    PathAggregation, PathHop, PathRead, PathTotal,
};
use sdm_engine::labels;
use sdm_engine::sample::{self, SEED_END, SEED_START};
use sdm_engine::time::offset::Offset;

use super::{
    Fetch, Fetched, Times, Windowed, ask, internal, key_set, named, one_batch, shifted,
    shifted_start, take_batch, times_ns, with_linked,
};
use crate::run::Asker;

/// What tells an exact aggregation's answer apart from another's on one
/// route: no filter, so the aggregation, its column and its window.
pub(super) type TotalKey = (labels::Aggregation, Option<String>, Option<Offset>, Offset);

/// Whether `fetch`'s route is read in one statement: the run's source
/// declares join path reads, the run reads no frames, and no table of the
/// route is one the run holds (answered in memory, a step at a time) or
/// one whose key of several columns the run folds.
pub(super) fn in_one(asker: &Asker, times: &Times, fetch: &Fetch<'_>) -> Result<bool, CoreError> {
    if times.frames.is_some() || !asker.capabilities()?.join_paths {
        return Ok(false);
    }
    let hops = fetch.hops()?;
    let mut tables = hops
        .iter()
        .filter_map(|hop| hop.read.as_ref())
        .map(|read| &read.table.source)
        .chain([&fetch.table.source]);
    Ok(!tables.clone().any(|table| asker.holds(table)) && !asker.folds_any(&mut tables))
}

/// The key of `windowed`'s answer where the source sums it exactly
/// ([`total`]): a count, a sum, or a least or greatest value, with no
/// filter, of a table's rows (`*`) or of a column of integers. A source
/// holding no type per column (SQLite's affinities) counts rows only, as
/// a value of another type may sit in such a column. Any other is read as
/// rows ([`rows`]): a float's, whose sum the order of its terms changes;
/// an integer's mean, a float64 sum; a decimal.
pub(super) fn exact(
    asker: &Asker,
    fetch: &Fetch<'_>,
    windowed: &Windowed,
) -> Result<Option<TotalKey>, CoreError> {
    let Some(aggregation) = windowed.aggregation else {
        return Ok(None);
    };
    if windowed.filter.is_some() {
        return Ok(None);
    }
    let summed = match aggregation {
        labels::Aggregation::Count | labels::Aggregation::Sum => true,
        labels::Aggregation::Min | labels::Aggregation::Max => false,
        labels::Aggregation::Avg => return Ok(None),
    };
    let taken = match &windowed.column {
        None => summed,
        Some(column) => {
            !asker.capabilities()?.column_affinities
                && fetch.table.column(column).is_some_and(|c| {
                    matches!(
                        c.received.to_arrow(),
                        DataType::Int8
                            | DataType::Int16
                            | DataType::Int32
                            | DataType::Int64
                            | DataType::UInt8
                            | DataType::UInt16
                            | DataType::UInt32
                    )
                })
        }
    };
    Ok(taken.then(|| key(windowed)).flatten())
}

/// `windowed`'s [`TotalKey`], none for a link target's.
pub(super) fn key(windowed: &Windowed) -> Option<TotalKey> {
    Some((
        windowed.aggregation?,
        windowed.column.clone(),
        windowed.start,
        windowed.end,
    ))
}

/// The join path `fetch`'s route reads from each example's entity, `keys`
/// (one per example), over its window after `starts` (where the window
/// has a start) and not after `ends`: its hops that read a table, the
/// seeds typed by the first column their keys meet.
fn path_read(
    asker: &Asker,
    fetch: &Fetch<'_>,
    keys: ArrayRef,
    starts: Option<Vec<i64>>,
    ends: Vec<i64>,
) -> Result<PathRead, CoreError> {
    let hops = fetch.hops()?;
    let read: Vec<_> = hops
        .iter()
        .filter_map(|hop| hop.read.as_ref().map(|read| (hop, read)))
        .collect();
    let climb = read.iter().filter(|(hop, _)| hop.climbing).count();
    let key = fetch.joined(0, true)?;
    let (first, column) = match read.first() {
        Some((_, read)) => (read.table, read.from.as_str()),
        None => (fetch.table, key.as_str()),
    };
    let bounded = starts.is_some();
    let mut times = vec![(SEED_END, ends)];
    times.extend(starts.map(|starts| (SEED_START, starts)));
    let seeds = sample::typed(key_set(asker, sample::seeds(keys, times)?)?, first, column);
    Ok(PathRead {
        seeds,
        hops: read
            .iter()
            .map(|(hop, read)| PathHop {
                table: read.table.source.clone(),
                key: read.from.clone(),
                column: hop.to.clone(),
            })
            .collect(),
        climb: u32::try_from(climb).map_err(|_| internal("a route climbs past 32 bits"))?,
        table: fetch.table.source.clone(),
        key,
        window: sample::window(fetch.table, bounded)?,
    })
}

/// `fetch`'s rows for the examples whose entities are `keys`, read in one
/// statement ([`DataRequest::PathRows`]): what the step-by-step read gives
/// ([`super::fetch_rows`]), each group's rows in the order the source reads
/// them.
pub(super) async fn rows(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    keys: ArrayRef,
    starts: Option<Vec<i64>>,
    ends: Vec<i64>,
) -> Result<Fetched, CoreError> {
    let examples = keys.len();
    let table = fetch.table;
    let time_column = table
        .time_column
        .clone()
        .ok_or_else(|| internal("the aggregated table has no time column"))?;
    let request = DataRequest::PathRows {
        path: path_read(asker, fetch, keys, starts.clone(), ends.clone())?,
        columns: table.ordered(&fetch.columns),
    };
    let request = times.windowed(asker, table, request).await?;
    let answer = times.read(asker, table, one_batch(&ask(asker, request).await?)?)?;
    let batch = integers(named(&answer, BATCH_COLUMN)?)?;
    let group = integers(named(&answer, PATH_GROUP)?)?;
    let at = times_ns(named(&answer, &time_column)?, &time_column)?;
    // Each group by the order it is first met; each example's group, none
    // where its entity's climb breaks; each aggregated row with a time and
    // its group.
    let mut numbered: BTreeMap<i64, usize> = BTreeMap::new();
    let mut number = |group: i64| {
        let next = numbered.len();
        *numbered.entry(group).or_insert(next)
    };
    let mut group_of_example: Vec<Option<usize>> = vec![None; examples];
    let mut timed: Vec<usize> = Vec::new();
    let mut group_of_row: Vec<usize> = Vec::new();
    for row in 0..answer.num_rows() {
        match (batch[row], group[row]) {
            (Some(example), group) => {
                let example = usize::try_from(example)
                    .ok()
                    .filter(|&e| e < examples)
                    .ok_or_else(|| internal("a join path answered an example it was not asked"))?;
                group_of_example[example] = group.map(&mut number);
            }
            (None, Some(group)) => {
                if at[row].is_some() {
                    timed.push(row);
                    group_of_row.push(number(group));
                }
            }
            (None, None) => return Err(internal("a join path's row has no group")),
        }
    }
    let unreached: Vec<usize> = (0..examples)
        .filter(|&e| group_of_example[e].is_none())
        .collect();
    let groups = numbered.len();
    let own: Vec<Vec<usize>> = (0..groups).map(|g| vec![g]).collect();
    let held = |rows: &[usize], of: &[usize]| {
        labels::Groups::new(
            &rows
                .iter()
                .map(|&r| at[r].unwrap_or(i64::MIN))
                .collect::<Vec<_>>(),
            of,
            &own,
            &group_of_example,
            groups,
        )
    };
    let bounds = labels::Bounds {
        starts: starts.as_deref(),
        ends: &ends,
    };
    // The rows some example's window holds, each once per group, in the
    // order read.
    let used = held(&timed, &group_of_row)?.used(bounds)?;
    let (mut kept, mut kept_groups) = (Vec::new(), Vec::new());
    for (at, &row) in timed.iter().enumerate() {
        if used[at] {
            kept.push(row);
            kept_groups.push(group_of_row[at]);
        }
    }
    let groups = held(&kept, &kept_groups)?;
    let rows = take_batch(&answer, &kept)?;
    drop(answer);
    Ok(Fetched {
        rows: with_linked(asker, times, fetch, rows).await?,
        groups,
        unreached,
        totals: Vec::new(),
    })
}

/// `windowed`'s answer for each example, its entity in `keys` and its
/// anchor in `anchors`, summed by the source in one statement
/// ([`DataRequest::PathTotals`]), as [`labels::fold`] gives it from the
/// rows; and the examples whose entity's climb breaks, which have none.
pub(super) async fn total(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
    windowed: &Windowed,
    keys: ArrayRef,
    anchors: &[i64],
) -> Result<(labels::Aggregated, Vec<usize>), CoreError> {
    let examples = keys.len();
    let aggregation = windowed
        .aggregation
        .ok_or_else(|| internal("a link target reached a path's totals"))?;
    let ends = shifted(anchors, windowed.end, "anchor_time")?;
    let starts = shifted_start(anchors, windowed.start, "anchor_time")?;
    let request = DataRequest::PathTotals {
        path: path_read(asker, fetch, keys, starts, ends)?,
        total: PathTotal {
            aggregation: match aggregation {
                labels::Aggregation::Count => PathAggregation::Count,
                labels::Aggregation::Sum => PathAggregation::Sum,
                labels::Aggregation::Min => PathAggregation::Min,
                labels::Aggregation::Max => PathAggregation::Max,
                labels::Aggregation::Avg => {
                    return Err(internal("a mean reached a path's totals"));
                }
            },
            column: windowed.column.clone(),
        },
    };
    let request = times.windowed(asker, fetch.table, request).await?;
    let answer = one_batch(&ask(asker, request).await?)?;
    let [batch, group, count, high, low, value] = [
        BATCH_COLUMN,
        PATH_GROUP,
        PATH_COUNT,
        PATH_HIGH,
        PATH_LOW,
        PATH_VALUE,
    ]
    .map(|name| named(&answer, name).and_then(integers));
    let (batch, group, count, high, low, value) = (batch?, group?, count?, high?, low?, value?);
    let mut out = labels::Aggregated {
        values: vec![0_f32; examples],
        present: vec![false; examples],
    };
    let mut reached = vec![false; examples];
    for row in 0..answer.num_rows() {
        let example = batch[row]
            .and_then(|b| usize::try_from(b).ok())
            .filter(|&e| e < examples)
            .ok_or_else(|| internal("a join path answered an example it was not asked"))?;
        if group[row].is_none() {
            continue;
        }
        reached[example] = true;
        // A window with a null bound holds no row.
        let rows = count[row].unwrap_or(0);
        (out.values[example], out.present[example]) = match aggregation {
            labels::Aggregation::Count => (rows as f32, true),
            labels::Aggregation::Sum => {
                // The exact sum, wrapped to 64 bits as the client's own
                // integer sum wraps.
                let exact = i128::from(high[row].unwrap_or(0)) * (1_i128 << 32)
                    + i128::from(low[row].unwrap_or(0));
                (exact as i64 as f32, true)
            }
            labels::Aggregation::Min | labels::Aggregation::Max => match value[row] {
                Some(value) if rows > 0 => (value as f32, true),
                _ => (0.0, false),
            },
            labels::Aggregation::Avg => return Err(internal("a mean reached a path's totals")),
        };
    }
    let unreached = (0..examples).filter(|&e| !reached[e]).collect();
    Ok((out, unreached))
}

/// The rows read for none of a route's aggregations, its examples' answers
/// all summed by the source: no row, and the examples whose entity's climb
/// breaks.
pub(super) fn summed_only(examples: usize, unreached: Vec<usize>) -> Result<Fetched, CoreError> {
    Ok(Fetched {
        rows: RecordBatch::new_empty(Arc::new(arrow_schema::Schema::empty())),
        groups: labels::Groups::new(&[], &[], &[], &vec![None; examples], 0)?,
        unreached,
        totals: Vec::new(),
    })
}

/// A column of integers of a join path's answer, as 64-bit integers: a
/// column of nulls none, one of another integer or decimal type cast.
fn integers(array: &ArrayRef) -> Result<Vec<Option<i64>>, CoreError> {
    let cast = match array.data_type() {
        DataType::Int64 => Arc::clone(array),
        _ => arrow_cast::cast(array, &DataType::Int64)
            .map_err(|_| internal("a join path's answer holds a column of no integers"))?,
    };
    Ok(cast.as_primitive::<Int64Type>().iter().collect())
}
