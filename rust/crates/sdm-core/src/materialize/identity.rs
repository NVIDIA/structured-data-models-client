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
        let Some(column) =
            crate::folding::folded_from(key, entity.columns.iter().map(|c| c.name.as_str()))
        else {
            return Ok(bytes);
        };
        original_type(entity, frames, &column)?
    } else {
        composite_type(entity, frames, parts)?
    };
    if !matches!(
        dtype,
        ColumnType::Date32 | ColumnType::Timestamp { .. } | ColumnType::Struct { .. }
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

pub(super) fn composite_type(
    entity: &Table,
    frames: Option<&FrameGraph>,
    parts: &[String],
) -> Result<ColumnType, CoreError> {
    let fields = parts
        .iter()
        .map(|p| {
            Ok(sdm_contract::data::field(
                p,
                original_type(entity, frames, p)?,
                false,
            ))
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
            let held = match frames {
                Some(graph) => graph.column_type(&entity.name, &column)?,
                None => original_type(entity, None, &column)?.to_arrow(),
            };
            crate::folding::unfolded_column(keys, &held)
        }
        None => Ok(keys.clone()),
    }
}
