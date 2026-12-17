// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A relationship's column read whole, for the checks of links of several
//! columns; and the rows each link a route follows leaves unlinked.

use std::collections::BTreeSet;

use arrow_array::{Array, StringArray};
use sdm_contract::data::{DataRequest, Filter, FilterKind};
use sdm_contract::graph::GraphLink;
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, DescribedTable, SourceDescription};
use sdm_contract::{ColumnType, CoreError, CoreWarning, Detail, Scalar, Sentence};

use super::frames::FrameGraph;
use super::{count, named, one_batch, row_count};
use crate::run::{Asker, Budget, internal};

fn limit(which: &str, most: u64) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "relationship validation exceeds its read limit",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text("relationship_validation_limit"))
    .with_field("limit", Detail::text(which))
    .with_field("most", Detail::Scalar(Scalar::UInt64(most)))
}

pub(super) async fn keys(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&FrameGraph>,
    columns: &[ColumnRef],
    held_bytes: u64,
) -> Result<StringArray, CoreError> {
    let column = columns
        .first()
        .ok_or_else(|| internal("relationship key is empty"))?;
    if columns.iter().any(|part| part.table != column.table) {
        return Err(internal("relationship key spans tables"));
    }
    let table = schema
        .tables
        .iter()
        .find(|t| t.name == column.table)
        .ok_or_else(|| internal("a constrained relationship names an absent table"))?;
    let values = if let Some(frames) = frames {
        let values = columns
            .iter()
            .map(|column| frames.column(&column.table, &column.column))
            .collect::<Result<Vec<_>, _>>()?;
        let max_bytes = asker.memory().map_or(u64::MAX, |memory| memory.available);
        let bytes = values
            .iter()
            .map(|value| value.get_array_memory_size() as u64)
            .sum::<u64>()
            .saturating_mul(4)
            .saturating_add((values[0].len() as u64).saturating_mul(64))
            .saturating_add(held_bytes);
        if bytes > max_bytes {
            return Err(limit("max_bytes", max_bytes));
        }
        values
    } else {
        let fallback = asker.capabilities()?.fallback;
        let max_rows = fallback.map_or(u64::MAX, |limits| limits.max_rows);
        let max_bytes = fallback
            .map_or(u64::MAX, |limits| limits.max_bytes)
            .min(asker.memory().map_or(u64::MAX, |memory| memory.available));
        let budget = Budget {
            rows: max_rows,
            bytes: max_bytes.saturating_sub(held_bytes),
            copies: 4,
            per_row: 64,
            past_rows: limit("max_rows", max_rows),
            past_bytes: limit("max_bytes", max_bytes),
        };
        let reply = asker
            .fetch_within(
                DataRequest::Scan {
                    table: table.source.clone(),
                    columns: columns.iter().map(|column| column.column.clone()).collect(),
                    filters: Vec::new(),
                    limit: max_rows.checked_add(1),
                },
                budget,
            )?
            .await;
        let rows = one_batch(&crate::describe::data(reply, "scan")?)?;
        columns
            .iter()
            .map(|column| named(&rows, &column.column).cloned())
            .collect::<Result<Vec<_>, _>>()?
    };
    let names: Vec<_> = columns.iter().map(|column| column.column.clone()).collect();
    let exact: Vec<_> = names
        .iter()
        .map(|name| {
            table
                .columns
                .iter()
                .find(|c| &c.name == name)
                .is_some_and(|c| c.exact_number.is_some())
        })
        .collect();
    sdm_engine::fold::encode_arrays(&values, &names, &exact)
}

/// Warns, for each of `links` a route follows, of the rows of its child
/// whose link is empty (null or NaN) or names no row of its parent: they
/// link to nothing and count for no entity. A source that checks a link's
/// rows itself counts them; any other's columns are read whole ([`keys`]).
/// A link of several columns is [`super::composite::warn_unlinked`]'s.
pub(super) async fn warn_unlinked(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&FrameGraph>,
    links: &[&GraphLink],
) -> Result<(), CoreError> {
    let counts = frames.is_none() && asker.capabilities()?.filters.contains(&FilterKind::HasRows);
    let mut held_bytes = 0_u64;
    for link in links {
        let Some((fkey, to)) = link.single() else {
            continue;
        };
        if names::decode(fkey).is_some() || names::decode(to).is_some() {
            continue;
        }
        let table = |name: &str| schema.tables.iter().find(|t| t.name == name);
        // A table of values the run adds holds no rows of a source.
        let (Some(child), Some(parent)) = (table(&link.child), table(&link.parent)) else {
            continue;
        };
        // A source counts NaN as a value: a float link is read whole, where
        // NaN is empty as a null is ([`sdm_engine::fold`]).
        let float = child
            .columns
            .iter()
            .find(|c| c.name == fkey)
            .is_some_and(|c| matches!(c.received, ColumnType::Float32 | ColumnType::Float64));
        let (missing, unmatched) = if counts && !float {
            counted(asker, child, parent, fkey, to).await?
        } else {
            let column = |table: &str, column: &str| ColumnRef {
                table: table.to_owned(),
                column: column.to_owned(),
            };
            let target = [column(&link.parent, to)];
            let targets: BTreeSet<String> = keys(asker, schema, frames, &target, held_bytes)
                .await?
                .iter()
                .flatten()
                .map(str::to_owned)
                .collect();
            held_bytes = held_bytes
                .saturating_add(targets.iter().map(|key| key.len() as u64 + 64).sum::<u64>());
            let source = [column(&link.child, fkey)];
            let values = keys(asker, schema, frames, &source, held_bytes).await?;
            let unmatched = values
                .iter()
                .flatten()
                .filter(|value| !targets.contains(*value))
                .count();
            (values.null_count(), unmatched)
        };
        if missing + unmatched == 0 {
            continue;
        }
        asker.warn(
            CoreWarning::new(
                Sentence::RelationshipUnlinkedAllowed,
                "empty or unmatched link values remain unlinked",
            )
            .with_field("source", Detail::text(format!("{}.{fkey}", link.child)))
            .with_field("target", Detail::text(format!("{}.{to}", link.parent)))
            .with_field("missing", count(missing))
            .with_field("unmatched", count(unmatched)),
        );
    }
    Ok(())
}

/// How many of `child`'s rows leave their link `fkey` empty, and how many
/// name no row of `parent` by its column `to`, as the source counts them.
async fn counted(
    asker: &Asker,
    child: &DescribedTable,
    parent: &DescribedTable,
    fkey: &str,
    to: &str,
) -> Result<(usize, usize), CoreError> {
    let rows = |filters: Vec<Filter>| DataRequest::CountRows {
        table: child.source.clone(),
        filters,
    };
    let answers = crate::describe::ask_all_vec(
        asker,
        vec![
            rows(vec![Filter::IsNull {
                column: fkey.to_owned(),
            }]),
            rows(vec![Filter::NotNull {
                column: fkey.to_owned(),
            }]),
            rows(vec![Filter::HasRows {
                column: fkey.to_owned(),
                table: parent.source.clone(),
                key: to.to_owned(),
                filters: Vec::new(),
                at_least: 1,
            }]),
        ],
    )
    .await?;
    let [missing, present, matched] = answers.as_slice() else {
        return Err(internal("a link's row counts do not match the requests"));
    };
    let as_count = |answer| -> Result<usize, CoreError> {
        usize::try_from(row_count(answer)?).map_err(|_| internal("a row count exceeds memory"))
    };
    Ok((
        as_count(missing)?,
        as_count(present)?.saturating_sub(as_count(matched)?),
    ))
}
