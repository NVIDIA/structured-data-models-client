// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An exact aggregation along a route, summed by the source in one
//! statement where the run's source answers the core's join path totals
//! (`ProviderCapabilities::join_paths`, the built-in SQL sources'): the
//! same hops the step-by-step walk takes ([`Fetch::hops`]), sent at once,
//! so no key travels back to the client between them, and one number per
//! example comes back ([`total`]): a count, and a sum, least or greatest
//! value of integers ([`exact`]), each of which no order of the rows
//! changes.
//!
//! Every other aggregation (a float's sum or mean, whose last bits the
//! order of its terms can change; an integer's mean; a decimal; a distinct
//! count; `FIRST` and `LAST`) is read a
//! step at a time and folded by the client, as are a source that does not
//! declare the totals, frames, and a route through a table the run holds.

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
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
    Fetch, Times, Windowed, ask, internal, key_set, named, one_batch, shifted, shifted_start,
};
use crate::run::Asker;

/// What tells an exact aggregation's answer apart from another's on one
/// route: no filter, so the aggregation, its column and its window.
pub(super) type TotalKey = (labels::Aggregation, Option<String>, Option<Offset>, Offset);

/// Whether `fetch`'s route is read in one statement: the run's source
/// declares join path reads, the run reads no frames, and no table of the
/// route is one the run holds (answered in memory, a step at a time), one
/// whose time the run derives (a column no source holds), or one whose rows
/// the run leaves out in part (a repeated key's later rows, or rows with no
/// date, a step at a time); nor where it joins on a column the run folds
/// from several, or aggregates a table folding one. A table of the route
/// whose schema did not count its rows with no date is counted first, once
/// a run ([`Asker::count_undated`]); but the aggregated table windowed by
/// its own time, which no such row enters.
pub(super) async fn in_one(
    asker: &Asker,
    times: &Times,
    fetch: &Fetch<'_>,
) -> Result<bool, CoreError> {
    if times.frames.is_some()
        || super::text_clock(&fetch.table)
        || !asker.capabilities()?.join_paths
    {
        return Ok(false);
    }
    let hops = fetch.hops()?;
    let tables = hops
        .iter()
        .map(|hop| &hop.read.table.source)
        .chain([&fetch.table.source]);
    let joins_folded = hops.iter().any(|hop| {
        let table = &hop.read.table.source;
        asker.folds_column(table, &hop.read.from) || asker.folds_column(table, &hop.to)
    });
    if tables
        .clone()
        .any(|table| asker.holds(table) || asker.derives(table))
        || joins_folded
        || asker.folds_any(std::iter::once(&fetch.table.source))
    {
        return Ok(false);
    }
    let later = fetch.table.time_column != fetch.tables[0].time_column;
    for table in hops
        .iter()
        .map(|hop| &hop.read.table.source)
        .chain(later.then_some(&fetch.table.source))
    {
        // Rows with no date no declared filter could count may be left out:
        // read a step at a time.
        if asker.count_undated(table).await?.is_none() {
            return Ok(false);
        }
    }
    Ok(!tables.clone().any(|table| asker.drops_rows(table)))
}

/// The key of `windowed`'s answer where the source sums it exactly
/// ([`total`]): a count, a sum, or a least or greatest value, with no
/// filter, of a table's rows (`*`) or of a column of integers. A source
/// holding no type per column (SQLite's affinities) counts rows only, as
/// a value of another type may sit in such a column. Any other is read as
/// rows a step at a time: a float's, whose sum the order of its terms changes;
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
        // A mean is a float64 quotient; a distinct count is no sum of
        // counts along the route, so both are folded by the client.
        labels::Aggregation::Avg | labels::Aggregation::CountDistinct => return Ok(None),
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
    let read: Vec<_> = hops.iter().map(|hop| (hop, &hop.read)).collect();
    let climb = read.iter().filter(|(hop, _)| hop.climbing).count();
    let key = fetch.joined(0, true)?;
    let (first, column) = match read.first() {
        Some((_, read)) => (read.table, read.from.as_str()),
        None => (&*fetch.table, key.as_str()),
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
        window: sample::window(&fetch.table, bounded)?,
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
                labels::Aggregation::Avg | labels::Aggregation::CountDistinct => {
                    return Err(internal("a mean or distinct count reached a path's totals"));
                }
            },
            column: windowed.column.clone(),
        },
    };
    let request = times.windowed(asker, &fetch.table, request).await?;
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
                // Reconstruct the exact sum without narrowing it back to
                // the source column's 64 bits, then round once to float32.
                let exact = i128::from(high[row].unwrap_or(0)) * (1_i128 << 32)
                    + i128::from(low[row].unwrap_or(0));
                (exact as f32, true)
            }
            labels::Aggregation::Min | labels::Aggregation::Max => match value[row] {
                Some(value) if rows > 0 => (value as f32, true),
                _ => (0.0, false),
            },
            labels::Aggregation::Avg | labels::Aggregation::CountDistinct => {
                return Err(internal("a mean or distinct count reached a path's totals"));
            }
        };
    }
    let unreached = (0..examples).filter(|&e| !reached[e]).collect();
    Ok((out, unreached))
}

/// A column of integers of a join path's answer, as 64-bit integers: a
/// column of nulls none, one of another integer or decimal type cast.
fn integers(array: &ArrayRef) -> Result<Vec<Option<i64>>, CoreError> {
    let invalid = || {
        let reason = "a join-path total is not an exact signed 64-bit integer";
        CoreError::new(sdm_contract::Sentence::ProviderTotalInteger, reason)
            .with_field("check", sdm_contract::Detail::text("expected"))
            .with_field("reason", sdm_contract::Detail::text(reason))
    };
    let options = arrow_cast::CastOptions {
        // A failed default cast becomes NULL, which a SUM treats as an
        // empty component and reconstructs as zero.
        safe: false,
        ..Default::default()
    };
    let cast = match array.data_type() {
        DataType::Int64 => Arc::clone(array),
        _ => arrow_cast::cast_with_options(array, &DataType::Int64, &options)
            .map_err(|_| invalid())?,
    };
    if array.data_type().is_floating() {
        let floats = arrow_cast::cast_with_options(array, &DataType::Float64, &options)
            .map_err(|_| invalid())?;
        if floats
            .as_primitive::<Float64Type>()
            .iter()
            .flatten()
            .any(|value| value.fract() != 0.0)
        {
            return Err(invalid());
        }
    } else if array.data_type().is_decimal() {
        // Checked Arrow numeric casts still truncate fractional values.
        // Whole scaled decimals are valid; require an exact round trip.
        let restored = arrow_cast::cast_with_options(&cast, array.data_type(), &options)
            .map_err(|_| invalid())?;
        if restored.to_data() != array.to_data() {
            return Err(invalid());
        }
    }
    Ok(cast.as_primitive::<Int64Type>().iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Decimal128Array, Float64Array, NullArray, UInt64Array};

    #[test]
    fn wider_path_sum_parts_cannot_turn_overflow_into_zero() {
        let decimal: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(i128::from(i64::MAX) + 1)])
                .with_precision_and_scale(38, 0)
                .unwrap(),
        );
        let unsigned: ArrayRef = Arc::new(UInt64Array::from(vec![i64::MAX as u64 + 1]));
        for input in [decimal, unsigned] {
            // NULL means an empty sum and is reconstructed as zero. A
            // present out-of-range component must refuse the whole answer.
            assert!(
                integers(&input).is_err(),
                "overflow became an empty sum part"
            );
        }
    }

    #[test]
    fn wide_representable_parts_and_genuine_empty_totals_remain_exact() {
        let decimal: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(i128::from(i64::MAX)), Some(0), None])
                .with_precision_and_scale(38, 0)
                .unwrap(),
        );
        assert_eq!(
            integers(&decimal).unwrap(),
            vec![Some(i64::MAX), Some(0), None]
        );
        let nulls: ArrayRef = Arc::new(NullArray::new(2));
        assert_eq!(integers(&nulls).unwrap(), vec![None, None]);
        let scaled: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(10), Some(0), None])
                .with_precision_and_scale(38, 1)
                .unwrap(),
        );
        assert_eq!(integers(&scaled).unwrap(), vec![Some(1), Some(0), None]);
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.0), Some(-0.0), None]));
        assert_eq!(integers(&floats).unwrap(), vec![Some(1), Some(0), None]);
    }

    #[test]
    fn fractional_path_sum_parts_cannot_be_truncated() {
        let decimal: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(15)])
                .with_precision_and_scale(38, 1)
                .unwrap(),
        );
        let float: ArrayRef = Arc::new(Float64Array::from(vec![1.5]));
        for input in [decimal, float] {
            assert!(
                integers(&input).is_err(),
                "a fractional component became an integer"
            );
        }
    }
}
