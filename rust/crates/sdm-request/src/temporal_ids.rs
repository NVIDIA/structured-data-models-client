// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Restore date identities without changing the key the model receives.

use crate::predict::Entity;
use arrow_array::{
    Array, ArrayRef, Date32Array, TimestampMicrosecondArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, TimeUnit};
use sdm_contract::{ColumnType, CoreError, Scalar, Sentence, types::Unit};
use sdm_wire::{json::Value, payload::TemporalKey};
use std::sync::Arc;

fn invalid() -> CoreError {
    CoreError::new(
        Sentence::InvalidMessage,
        "the request's temporal entity key is invalid",
    )
}

pub(crate) fn key(value: &Value) -> Result<TemporalKey, CoreError> {
    let key: TemporalKey = serde_json::from_slice(&value.to_bytes()).map_err(|_| invalid())?;
    key.dtype.check().map_err(|_| invalid())?;
    match &key.dtype {
        ColumnType::Date32 | ColumnType::Timestamp { .. } => Ok(key),
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_identity_roundtrips_exactly_and_refuses_loss() {
        let cases = [
            ("t-86400000000000", ColumnType::Date32, Scalar::Date32(-1)),
            (
                "t-1000",
                ColumnType::Timestamp {
                    unit: Unit::Us,
                    zone: None,
                },
                Scalar::Timestamp {
                    unit: Unit::Us,
                    zone: None,
                    value: -1,
                },
            ),
            (
                "t1717027200000157123",
                ColumnType::Timestamp {
                    unit: Unit::Ns,
                    zone: Some("America/New_York".into()),
                },
                Scalar::Timestamp {
                    unit: Unit::Ns,
                    zone: Some("America/New_York".into()),
                    value: 1717027200000157123,
                },
            ),
        ];
        for (token, dtype, want) in cases {
            let id = restore(&Entity::Text(token.into()), &dtype).unwrap();
            assert_eq!(id, Entity::Temporal(want.clone()));
            let array = column(&[&Entity::None, &id]).unwrap();
            assert!(array.is_null(0));
            assert_eq!(read(array.as_ref(), 1), Some(want));
        }
        for token in [
            "t1",
            "s1000",
            "t999999999999999999999999999999999999999",
            "t0\u{1f}t0",
        ] {
            assert!(restore(&Entity::Text(token.into()), &ColumnType::Date32).is_err());
        }
        assert!(
            column(&[
                &Entity::Temporal(Scalar::Date32(1)),
                &Entity::Text("t1".into())
            ])
            .is_none()
        );
    }
}

pub(crate) fn restore(id: &Entity, dtype: &ColumnType) -> Result<Entity, CoreError> {
    if matches!(id, Entity::None) {
        return Ok(Entity::None);
    }
    let Entity::Text(text) = id else {
        return Err(invalid());
    };
    let nanos: i128 = text
        .strip_prefix('t')
        .ok_or_else(invalid)?
        .parse()
        .map_err(|_| invalid())?;
    let divisor = match dtype {
        ColumnType::Date32 => 86_400_000_000_000,
        ColumnType::Timestamp { unit: Unit::Us, .. } => 1_000,
        ColumnType::Timestamp { unit: Unit::Ns, .. } => 1,
        _ => return Err(invalid()),
    };
    if nanos % divisor != 0 {
        return Err(invalid());
    }
    let value = nanos / divisor;
    Ok(Entity::Temporal(match dtype {
        ColumnType::Date32 => Scalar::Date32(value.try_into().map_err(|_| invalid())?),
        ColumnType::Timestamp { unit, zone } => Scalar::Timestamp {
            unit: *unit,
            zone: zone.clone(),
            value: value.try_into().map_err(|_| invalid())?,
        },
        _ => return Err(invalid()),
    }))
}

/// Read a typed result ID, including when a result is merged or projected as items.
pub fn read(array: &dyn Array, row: usize) -> Option<Scalar> {
    if array.is_null(row) {
        return None;
    }
    Some(match array.data_type() {
        DataType::Date32 => {
            Scalar::Date32(array.as_any().downcast_ref::<Date32Array>()?.value(row))
        }
        DataType::Timestamp(TimeUnit::Microsecond, zone) => Scalar::Timestamp {
            unit: Unit::Us,
            zone: zone.as_deref().map(str::to_owned),
            value: array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()?
                .value(row),
        },
        DataType::Timestamp(TimeUnit::Nanosecond, zone) => Scalar::Timestamp {
            unit: Unit::Ns,
            zone: zone.as_deref().map(str::to_owned),
            value: array
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()?
                .value(row),
        },
        _ => return None,
    })
}

pub(crate) fn column(ids: &[&Entity]) -> Option<ArrayRef> {
    let first = ids.iter().find_map(|id| match id {
        Entity::Temporal(v) => Some(v),
        _ => None,
    })?;
    let same = |id: &&Entity| match (first, id) {
        (_, Entity::None) => true,
        (Scalar::Date32(_), Entity::Temporal(Scalar::Date32(_))) => true,
        (
            Scalar::Timestamp { unit, zone, .. },
            Entity::Temporal(Scalar::Timestamp {
                unit: u, zone: z, ..
            }),
        ) => unit == u && zone == z,
        _ => false,
    };
    if !ids.iter().all(same) {
        return None;
    }
    Some(match first {
        Scalar::Date32(_) => Arc::new(Date32Array::from_iter(ids.iter().map(|id| match id {
            Entity::Temporal(Scalar::Date32(value)) => Some(*value),
            _ => None,
        }))),
        Scalar::Timestamp { unit, zone, .. } => {
            let values = ids.iter().map(|id| match id {
                Entity::Temporal(Scalar::Timestamp { value, .. }) => Some(*value),
                _ => None,
            });
            match unit {
                Unit::Us => Arc::new(
                    TimestampMicrosecondArray::from_iter(values).with_timezone_opt(zone.clone()),
                ),
                Unit::Ns => Arc::new(
                    TimestampNanosecondArray::from_iter(values).with_timezone_opt(zone.clone()),
                ),
            }
        }
        _ => return None,
    })
}
