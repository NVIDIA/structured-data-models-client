// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict identity checks for an explicitly named complete composite entity.
use super::*;

fn invalid_tuple(message: &str) -> CoreError {
    CoreError::new(Sentence::SchemaRefinement, message).with_field("reason", Detail::text(message))
}

pub(super) fn indices(
    input: &ArrayRef,
    entity: &Table,
    frames: Option<&frames::FrameGraph>,
    parts: &[String],
) -> Result<ArrayRef, CoreError> {
    let refused = || {
        invalid_tuple("Scoring IDs must be complete typed tuples in declared primary-key order.")
    };
    let rows = input
        .as_any()
        .downcast_ref::<arrow_array::StructArray>()
        .ok_or_else(refused)?;
    if rows.num_columns() != parts.len() || rows.null_count() != 0 {
        return Err(refused());
    }
    let ColumnType::Struct { fields } = identity::composite_type(entity, frames, parts)? else {
        return Err(refused());
    };
    let mut arrays = Vec::with_capacity(parts.len());
    let mut exacts = Vec::with_capacity(parts.len());
    for ((values, part), field) in rows.columns().iter().zip(parts).zip(fields) {
        let exact = entity
            .column(part)
            .is_some_and(|c| c.exact_number.is_some());
        let dtype = field.column_type.to_arrow();
        let typed = arrow_cast::cast(values, &dtype).map_err(|_| refused())?;
        let encode = |array: &ArrayRef| {
            sdm_engine::fold::encode_arrays(
                std::slice::from_ref(array),
                std::slice::from_ref(part),
                &[exact],
            )
            .map_err(|_| refused())
        };
        let encoded = encode(&typed)?;
        if encoded.null_count() > 0 || encoded != encode(values)? {
            return Err(refused());
        }
        arrays.push(typed);
        exacts.push(exact);
    }
    Ok(Arc::new(sdm_engine::fold::encode_arrays(
        &arrays, parts, &exacts,
    )?))
}

pub(super) async fn validate(
    asker: &Asker,
    entity: &Table,
    frames: Option<&frames::FrameGraph>,
    parts: &[String],
) -> Result<(), CoreError> {
    let (rows, distinct, missing) = if let Some(frames) = frames {
        let key = entity
            .primary_key
            .as_ref()
            .ok_or_else(|| internal("tuple entity lacks key"))?;
        let values = frames.column(&entity.name, key)?;
        let values = values
            .as_string_opt::<i32>()
            .ok_or_else(|| internal("folded keys are not text"))?;
        let available = asker.memory().map_or(u64::MAX, |memory| memory.available);
        if (values.len() as u64).saturating_mul(64) > available {
            return Err(invalid_tuple(
                "Validating the complete primary key exceeds the available memory.",
            ));
        }
        let distinct = values.iter().flatten().collect::<BTreeSet<_>>().len();
        (
            values.len() as i64,
            distinct as i64,
            values.null_count() as i64,
        )
    } else {
        let reply = crate::describe::ask(
            asker,
            DataRequest::KeyCounts {
                keys: vec![sdm_contract::data::TableKey {
                    table: entity.source.clone(),
                    columns: parts.to_vec(),
                    label: None,
                    unique: false,
                }],
            },
        )
        .await?;
        let counts = sdm_schema::catalog::key_counts(&reply.batches)?;
        let [c] = counts.as_slice() else {
            return Err(internal("expected one tuple key count"));
        };
        if c.position != 0 {
            return Err(internal("invalid tuple key count position"));
        }
        (c.rows, c.distinct, c.missing)
    };
    if missing < 0 || distinct < 0 || missing > rows || distinct > rows - missing {
        return Err(internal("invalid tuple key population"));
    }
    let repeats = rows - missing - distinct;
    if repeats > 0 {
        return Err(invalid_tuple(&format!(
            "The primary key {}.({}) has {repeats} duplicate complete keys.",
            entity.name,
            parts.join(", ")
        )));
    }
    if missing > 0 {
        asker.warn(
            CoreWarning::new(
                Sentence::KeyNoValueColumns,
                "rows with incomplete composite primary keys are excluded",
            )
            .with_field("table", Detail::text(&entity.name))
            .with_field(
                "columns",
                Detail::List(parts.iter().cloned().map(Scalar::Utf8).collect()),
            )
            .with_field("missing", Detail::Scalar(Scalar::UInt64(missing as u64))),
        );
    }
    Ok(())
}
