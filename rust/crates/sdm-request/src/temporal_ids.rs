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
    if key.exact_number {
        return matches!(key.dtype, ColumnType::Utf8)
            .then_some(key)
            .ok_or_else(invalid);
    }
    match &key.dtype {
        ColumnType::Date32
        | ColumnType::Timestamp { .. }
        | ColumnType::Decimal128 { scale: 0.., .. } => Ok(key),
        ColumnType::Struct { fields }
            if fields.len() >= 2
                && fields.iter().all(|f| {
                    !f.nullable
                        && matches!(
                            f.column_type,
                            ColumnType::Bool
                                | ColumnType::Int8
                                | ColumnType::Int16
                                | ColumnType::Int32
                                | ColumnType::Int64
                                | ColumnType::Uint8
                                | ColumnType::Uint16
                                | ColumnType::Uint32
                                | ColumnType::Uint64
                                | ColumnType::Float32
                                | ColumnType::Float64
                                | ColumnType::Decimal128 { .. }
                                | ColumnType::Decimal256 { .. }
                                | ColumnType::Utf8
                                | ColumnType::LargeUtf8
                                | ColumnType::Date32
                                | ColumnType::Timestamp { .. }
                        )
                })
                && fields
                    .iter()
                    .map(|f| &f.name)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == fields.len()
                && sdm_contract::names::folded_key(
                    &fields.iter().map(|f| f.name.clone()).collect::<Vec<_>>(),
                ) == key.column =>
        {
            Ok(key)
        }
        _ => Err(invalid()),
    }
}

pub(crate) fn restore(id: &Entity, dtype: &ColumnType) -> Result<Entity, CoreError> {
    if matches!(id, Entity::None) {
        return Ok(Entity::None);
    }
    // A whole decimal can already be an integer when the batch fits.
    if matches!(dtype, ColumnType::Decimal128 { .. }) {
        return match id {
            Entity::Text(_) | Entity::Integer(_) => Ok(id.clone()),
            _ => Err(invalid()),
        };
    }
    let Entity::Text(text) = id else {
        return Err(invalid());
    };
    if matches!(dtype, ColumnType::Utf8) {
        return Ok(id.clone());
    }
    if matches!(dtype, ColumnType::Struct { .. }) {
        return Ok(Entity::Tuple(text.clone(), dtype.clone()));
    }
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

/// A result or label's compound ID column, in primary-key order.
pub fn tuple_column(keys: &ArrayRef, dtype: &ColumnType) -> Result<ArrayRef, CoreError> {
    use arrow_array::{StringArray, StructArray};
    let keys = keys
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(invalid)?;
    let DataType::Struct(fields) = dtype.to_arrow() else {
        return Err(invalid());
    };
    let types = fields
        .iter()
        .map(|f| f.data_type().clone())
        .collect::<Vec<_>>();
    let columns = sdm_engine::fold::decode_typed(keys, &types).map_err(|_| invalid())?;
    Ok(Arc::new(
        StructArray::try_new(fields, columns, keys.nulls().cloned()).map_err(|_| invalid())?,
    ))
}

pub(crate) fn tuples(ids: &[&Entity]) -> Result<Option<ArrayRef>, CoreError> {
    let Some(dtype) = ids.iter().find_map(|v| match v {
        Entity::Tuple(_, dtype) => Some(dtype),
        _ => None,
    }) else {
        return Ok(None);
    };
    if !ids
        .iter()
        .all(|v| matches!(v, Entity::None) || matches!(v, Entity::Tuple(_,other) if other == dtype))
    {
        return Ok(None);
    }
    let keys: ArrayRef = Arc::new(arrow_array::StringArray::from_iter(ids.iter().map(
        |v| match v {
            Entity::Tuple(key, _) => Some(key.as_str()),
            _ => None,
        },
    )));
    tuple_column(&keys, dtype).map(Some)
}

pub fn read_tuple(array: &arrow_array::StructArray, row: usize) -> Result<Entity, CoreError> {
    if array.is_null(row) {
        return Ok(Entity::None);
    }
    let fields = array.fields();
    let names = fields.iter().map(|f| f.name().clone()).collect::<Vec<_>>();
    let arrays = array
        .columns()
        .iter()
        .map(|a| a.slice(row, 1))
        .collect::<Vec<_>>();
    let key = sdm_engine::fold::encode_arrays(&arrays, &names, &[])?;
    if key.is_null(0) {
        return Err(invalid());
    }
    let dtype = ColumnType::from_arrow("id", array.data_type())?;
    Ok(Entity::Tuple(key.value(0).into(), dtype))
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
