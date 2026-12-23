// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Date identities must remain unique and present when a request reads them.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, TimestampNanosecondArray};
use arrow_schema::DataType;
use sdm_contract::data::{DataRequest, TableKey};
use sdm_contract::ops::{DescribedTable, SourceDescription};
use sdm_contract::{CoreError, Detail, Sentence};

use super::frames::FrameGraph;
use crate::ArrowData;
use crate::run::{Asker, internal};

/// Named zones can repeat a local hour. Only an explicit offset identifies an instant.
pub(super) fn offset_instants(values: &ArrayRef, field: &str) -> Result<ArrayRef, CoreError> {
    let text = arrow_cast::cast(values, &DataType::LargeUtf8)
        .map_err(|_| internal("timestamp keys could not be read as text"))?;
    let times = text
        .as_string::<i64>()
        .iter()
        .map(|value| {
            let instant = value?.parse::<jiff::Timestamp>().ok()?;
            i64::try_from(instant.as_nanosecond()).ok()
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            super::invalid(
                Sentence::EntityUncast,
                "a zoned timestamp key needs an offset",
                field,
            )
            .with_field(
                "hint",
                Detail::text("Supply an ISO timestamp with a UTC offset or Z."),
            )
        })?;
    Ok(Arc::new(
        TimestampNanosecondArray::from(times).with_timezone_utc(),
    ))
}

fn column(table: &DescribedTable) -> Option<&str> {
    let [key] = table.primary_key.as_slice() else {
        return None;
    };
    (table.time_column.as_deref() == Some(key.as_str())
        || table
            .columns
            .iter()
            .any(|c| c.name == *key && sdm_schema::fold::folds_alone(c.dtype)))
    .then_some(key.as_str())
}

pub(super) fn validate_frame(table: &DescribedTable, data: &ArrowData) -> Result<(), CoreError> {
    let Some(key) = column(table) else {
        return Ok(());
    };
    let counts = sdm_schema::keys::count_frame(&data.schema, &data.batches, &[key.to_owned()])?;
    sdm_schema::keys::hold_date_key(
        &table.name,
        key,
        counts.rows,
        counts.distinct,
        counts.missing,
    )
}

pub(super) async fn validate(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&FrameGraph>,
) -> Result<(), CoreError> {
    // Frame preparation validates the original rows before sanitization.
    if frames.is_some() {
        return Ok(());
    }
    let tables: Vec<_> = schema
        .tables
        .iter()
        .filter_map(|t| column(t).map(|key| (t, key)))
        .collect();
    if tables.is_empty() {
        return Ok(());
    }
    let keys = tables
        .iter()
        .map(|(table, key)| TableKey {
            table: table.source.clone(),
            columns: vec![(*key).to_owned()],
            label: None,
            unique: false,
        })
        .collect();
    let reply = crate::describe::ask(asker, DataRequest::KeyCounts { keys }).await?;
    let mut counts = sdm_schema::catalog::key_counts(&reply.batches)?;
    counts.sort_by_key(|c| c.position);
    if counts.len() != tables.len() {
        return Err(internal(
            "date key counts do not match the requested tables",
        ));
    }
    for (position, ((table, key), count)) in tables.iter().zip(counts).enumerate() {
        if usize::try_from(count.position).ok() != Some(position)
            || count.rows < 0
            || count.distinct < 0
            || count.missing < 0
            || count.missing > count.rows
            || count.distinct > count.rows - count.missing
        {
            return Err(internal(
                "date key counts exceed their population or name another table",
            ));
        }
        sdm_schema::keys::hold_date_key(
            &table.name,
            key,
            count.rows as u64,
            count.distinct as u64,
            count.missing as u64,
        )?;
    }
    Ok(())
}
