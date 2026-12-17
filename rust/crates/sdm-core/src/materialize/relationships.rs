// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A relationship's column read whole, for the checks of links of several
//! columns.

use arrow_array::{Array, StringArray};
use sdm_contract::data::DataRequest;
use sdm_contract::ops::{ColumnRef, SourceDescription};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};

use super::frames::FrameGraph;
use super::{named, one_batch};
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
