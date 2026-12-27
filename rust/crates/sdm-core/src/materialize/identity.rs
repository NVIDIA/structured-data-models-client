// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{frames::FrameGraph, internal};
use arrow_array::ArrayRef;
use arrow_schema::{DataType, TimeUnit};
use sdm_contract::{ColumnType, CoreError};
use sdm_engine::graph::Table;
use sdm_wire::{json, payload::TemporalKey};

pub(super) fn retain(
    bytes: Vec<u8>,
    entity: &Table,
    frames: Option<&FrameGraph>,
    parts: &[String],
) -> Result<Vec<u8>, CoreError> {
    let Some(key) = &entity.primary_key else {
        return Ok(bytes);
    };
    let dtype = if parts.is_empty() {
        if let Some(column) =
            crate::folding::folded_from(key, entity.columns.iter().map(|c| c.name.as_str()))
        {
            original_type(entity, frames, &column)?
        } else if matches!(
            frames.and_then(|f| f.identity_type(&entity.name, key)),
            Some(DataType::Decimal128(_, 1..))
        ) || entity
            .column(key)
            .is_some_and(|c| matches!(c.received, ColumnType::Decimal128 { scale: 1.., .. }))
        {
            // The model receives exact decimal IDs as strings. Keep the
            // type locally so fit can distinguish 0.20 from the text "0.20".
            original_type(entity, frames, key)?
        } else {
            return Ok(bytes);
        }
    } else {
        composite_type(entity, frames, parts)?
    };
    if !matches!(
        dtype,
        ColumnType::Date32
            | ColumnType::Timestamp { .. }
            | ColumnType::Struct { .. }
            | ColumnType::Decimal128 { scale: 1.., .. }
    ) {
        return Ok(bytes);
    }
    let key = TemporalKey {
        table: entity.name.clone(),
        column: key.clone(),
        dtype,
    };
    let mut payload =
        json::read_options(&bytes).map_err(|_| internal("identity payload is invalid"))?;
    let encoded = serde_json::to_vec(&key).map_err(|_| internal("identity cannot be encoded"))?;
    payload.set(
        "client_entity_key",
        json::read_options(&encoded).map_err(|_| internal("identity cannot be read"))?,
    );
    Ok(payload.to_bytes())
}

fn original_type(
    entity: &Table,
    frames: Option<&FrameGraph>,
    column: &str,
) -> Result<ColumnType, CoreError> {
    Ok(
        match frames.and_then(|frames| frames.identity_type(&entity.name, column)) {
            Some(DataType::Date64) => ColumnType::Date32,
            Some(DataType::Timestamp(TimeUnit::Second | TimeUnit::Millisecond, zone)) => {
                ColumnType::Timestamp {
                    unit: sdm_contract::types::Unit::Us,
                    zone: zone.as_deref().map(str::to_owned),
                }
            }
            Some(dtype) => ColumnType::from_arrow(column, dtype)?,
            None => entity
                .column(column)
                .ok_or_else(|| internal("folded identity column absent"))?
                .received
                .clone(),
        },
    )
}

/// The type of the IDs of `entity`'s key of `parts`: each part as the
/// source holds it. A part read from a source's text as a time is the time
/// it is folded as (`crate::folding::timed_keys`).
pub(super) fn composite_type(
    entity: &Table,
    frames: Option<&FrameGraph>,
    parts: &[String],
) -> Result<ColumnType, CoreError> {
    let fields = parts
        .iter()
        .map(|p| {
            let read_as_time =
                frames.is_none() && entity.column(p).is_some_and(crate::folding::read_as_time);
            let part = if read_as_time {
                ColumnType::Timestamp {
                    unit: sdm_contract::types::Unit::Ns,
                    zone: None,
                }
            } else {
                original_type(entity, frames, p)?
            };
            Ok(sdm_contract::data::field(p, part, false))
        })
        .collect::<Result<_, CoreError>>()?;
    Ok(ColumnType::Struct { fields })
}

/// Restore a folded date or timestamp before exposing the selected IDs.
pub(super) fn visible(
    keys: &ArrayRef,
    entity: &Table,
    frames: Option<&FrameGraph>,
    key: &str,
) -> Result<ArrayRef, CoreError> {
    match crate::folding::folded_from(key, entity.columns.iter().map(|c| c.name.as_str())) {
        Some(column) => {
            let held = original_type(entity, frames, &column)?.to_arrow();
            crate::folding::unfolded_column(keys, &held)
        }
        None => Ok(keys.clone()),
    }
}
