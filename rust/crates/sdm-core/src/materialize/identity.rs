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
    let dtype = if !parts.is_empty() {
        composite_type(entity, frames, parts)?
    } else if let Some(column) =
        crate::folding::folded_from(key, entity.columns.iter().map(|c| c.name.as_str()))
    {
        let dtype = original_type(entity, frames, &column)?;
        if !matches!(dtype, ColumnType::Date32 | ColumnType::Timestamp { .. }) {
            return Ok(bytes);
        }
        dtype
    } else {
        // Use the same admitted storage type that scoring casts IDs to.
        // For example a Decimal256 frame can be stored as Decimal128.
        let column = entity.column(key);
        let storage = match frames {
            Some(f) if f.identity_type(&entity.name, key).is_some() => {
                f.column_type(&entity.name, key)?
            }
            _ => match column {
                Some(c) => c.received.to_arrow(),
                None => return Ok(bytes),
            },
        };
        // Decimal equality also applies to whole numbers. Scoring a
        // decimal column with "5.00" selects 5 even on an integer wire.
        match storage {
            // Unbounded numeric columns have no fixed Arrow precision.
            // Only the provider's explicit declaration gives text numeric equality.
            DataType::Utf8 if column.is_some_and(|c| c.exact_number.is_some()) => ColumnType::Utf8,
            DataType::Decimal128(precision, scale) if scale >= 0 => {
                ColumnType::Decimal128 { precision, scale }
            }
            _ => return Ok(bytes),
        }
    };
    let key = TemporalKey {
        table: entity.name.clone(),
        column: key.clone(),
        exact_number: matches!(dtype, ColumnType::Utf8),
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
            let mut field = sdm_contract::data::field(p, part, false);
            // Keep the provider's numeric declaration on the individual
            // component. Neighboring text IDs can have significant zeros.
            if field.column_type == ColumnType::Utf8
                && entity.column(p).is_some_and(|c| c.exact_number.is_some())
            {
                field.metadata.insert(
                    crate::exact_number::MARKER.into(),
                    crate::exact_number::MARKED.into(),
                );
            }
            Ok(field)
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
