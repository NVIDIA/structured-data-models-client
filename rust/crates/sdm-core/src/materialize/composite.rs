// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composite primary keys, foreign keys and scoring IDs.
use super::*;

fn incomplete(parts: &[String]) -> Filter {
    Filter::AnyOf {
        filters: parts
            .iter()
            .cloned()
            .map(|column| Filter::IsNull { column })
            .collect(),
    }
}

/// Check only primary keys. A missing foreign key leaves a row unlinked.
/// Sources that cannot count missing parts are checked on the reads we make.
async fn require_keys(asker: &Asker, schema: &SourceDescription) -> Result<(), CoreError> {
    for table in schema.tables.iter().filter(|t| t.primary_key.len() > 1) {
        let key = &table.primary_key;
        let parts = table.columns.iter().filter(|c| key.contains(&c.name));
        let floats = parts
            .clone()
            .any(|c| matches!(c.received, ColumnType::Float32 | ColumnType::Float64));
        if !floats && parts.clone().all(|c| !c.nullable) {
            continue;
        }
        let missing = incomplete(key);
        let counted =
            !floats && asker.counts_nulls()? && missing.taken_by(&asker.capabilities()?.filters);
        if counted {
            let request = DataRequest::CountRows {
                table: table.source.clone(),
                filters: vec![missing],
            };
            let rows = row_count(&crate::describe::ask(asker, request).await?)?;
            if rows == 0 {
                continue;
            }
            warn_missing(asker, &table.name, key, rows);
        }
        asker.require_key(&table.source, &table.name, key, counted);
    }
    Ok(())
}

/// An unfiltered min/max is safe if no discarded key has a date.
pub(super) async fn needs_filtered_bounds(
    asker: &Asker,
    table: &Table,
    column: &str,
) -> Result<bool, CoreError> {
    let Some(key) = asker.required_key(&table.source) else {
        return Ok(false);
    };
    let missing = incomplete(&key.parts);
    if asker.derives(&table.source)
        || !asker.counts_nulls()?
        || !missing.taken_by(&asker.capabilities()?.filters)
        || key.parts.iter().any(|part| {
            table
                .column(part)
                .is_some_and(|c| matches!(c.received, ColumnType::Float32 | ColumnType::Float64))
        })
    {
        return Ok(true);
    }
    let request = DataRequest::CountRows {
        table: table.source.clone(),
        filters: vec![
            missing,
            Filter::NotNull {
                column: column.to_owned(),
            },
        ],
    };
    Ok(row_count(&ask(&asker.whole(), request).await?)? > 0)
}

fn invalid_tuple(message: &str) -> CoreError {
    CoreError::new(Sentence::SchemaRefinement, message).with_field("reason", Detail::text(message))
}

/// Exclude incomplete primary keys, then report incomplete and unmatched
/// child tuples using the same exact encoding
/// as graph joins. These rows remain unlinked; no component is matched alone.
/// Parent sets are local to this request and reused by all links to that key.
/// A link whose columns would pass a read limit is said uncounted, and the
/// run goes on.
pub(super) async fn prepare(
    asker: &Asker,
    schema: &SourceDescription,
    frames: Option<&frames::FrameGraph>,
    reader: &sdm_engine::time::text::Reader,
) -> Result<(), CoreError> {
    if frames.is_none() {
        require_keys(asker, schema).await?;
    }
    // Rows with no date are counted here, as frames count them.
    let asker = &asker.with_undated().with_incomplete_keys();
    let mut parents: BTreeMap<Vec<(String, String)>, BTreeSet<String>> = BTreeMap::new();
    let mut checked = BTreeSet::new();
    let mut held_bytes = 0_u64;
    for link in sdm_schema::fold::composite_links(schema.inference.as_ref()) {
        if !sdm_schema::fold::is_composite(link) {
            continue;
        }
        let (source, target) = sdm_schema::fold::ends(link);
        let columns = |parts: &[ColumnRef]| {
            parts
                .iter()
                .map(|c| (c.table.clone(), c.column.clone()))
                .collect::<Vec<_>>()
        };
        let target_key = columns(target);
        if !checked.insert((columns(source), target_key.clone())) {
            continue;
        }
        let name = |parts: &[ColumnRef]| {
            format!(
                "{}.({})",
                parts[0].table,
                parts
                    .iter()
                    .map(|c| c.column.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let counted = async {
            if !parents.contains_key(&target_key) {
                let values = super::relationships::keys(
                    asker, schema, frames, target, held_bytes, reader, false,
                )
                .await?;
                let targets: BTreeSet<String> =
                    values.iter().flatten().map(str::to_owned).collect();
                held_bytes = held_bytes.saturating_add(targets.iter().fold(0_u64, |total, key| {
                    total.saturating_add(key.len() as u64 + 64)
                }));
                parents.insert(target_key.clone(), targets);
            }
            let targets = &parents[&target_key];
            let values = super::relationships::keys(
                asker, schema, frames, source, held_bytes, reader, false,
            )
            .await?;
            let unmatched = values
                .iter()
                .flatten()
                .filter(|value| !targets.contains(*value))
                .count();
            Ok::<_, CoreError>((values.null_count(), unmatched))
        }
        .await;
        let (missing, unmatched) = match counted {
            Ok(counts) => counts,
            Err(error) => {
                asker.warn(
                    super::relationships::uncounted(&error, &name(source), &name(target))
                        .ok_or(error)?,
                );
                continue;
            }
        };
        if let Some(warning) =
            super::relationships::unlinked(&name(source), &name(target), missing, unmatched)
        {
            asker.warn(warning);
        }
    }
    Ok(())
}

/// The group `value` asks for, as the query writes it:
/// `customers.(city, segment)`, or `(customers.gender,
/// promotions.promotion_id)` across tables.
pub(super) fn group_written(value: &sdm_contract::pql::ValueEntity) -> String {
    if value.parts.is_empty() {
        format!(
            "{}.{}",
            value.entity.table,
            names::columns_text(&value.entity.columns)
        )
    } else {
        let parts: Vec<(String, String)> = value
            .parts
            .iter()
            .map(|c| (c.table.clone(), c.column.clone()))
            .collect();
        names::group_shown(&parts)
    }
}

/// The IDs of `input`, tuples of `parts`, each folded as the key is; a
/// tuple missing a part, of another number of parts or of a part of
/// another type refused: for a key of several columns, as its declared
/// order says, and for `group`, a group the query writes, as its columns
/// say.
pub(super) fn indices(
    input: &ArrayRef,
    entity: &Table,
    frames: Option<&frames::FrameGraph>,
    parts: &[String],
    group: Option<&str>,
) -> Result<ArrayRef, CoreError> {
    let refused = || match group {
        Some(group) => invalid_tuple(&format!(
            "Each ID of {group} must hold one value for each of its columns, in the order the \
             query writes them, each of that column's type."
        )),
        None => invalid_tuple(
            "Scoring IDs must be complete typed tuples in declared primary-key order.",
        ),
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
        keys::check_integer_ids(values, &dtype, part)?;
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

/// A tuple's folded ID is already exact. Represent an additional model feature
/// containing its unsigned component as digits if the wire cannot hold it.
pub(super) fn wire_parts(
    tables: &mut [payload::SampledTable],
    folds: &[sdm_contract::graph::FoldedKey],
) -> Result<(), CoreError> {
    for table in tables {
        for (name, column) in &mut table.columns {
            let payload::SampledColumn::Arrow(values) = column else {
                continue;
            };
            if values.data_type() != &DataType::UInt64
                || !folds.iter().any(|fold| {
                    fold.table == table.name && fold.parts.len() > 1 && fold.parts.contains(name)
                })
            {
                continue;
            }
            // Only ID features can use digits. Retyping a category can
            // reorder its codes, and scalar scoring keys must stay stable.
            if values
                .as_primitive::<arrow_array::types::UInt64Type>()
                .iter()
                .flatten()
                .any(|v| i64::try_from(v).is_err())
                && table
                    .stypes
                    .iter()
                    .any(|(feature, stype)| feature == name && *stype == Stype::Id)
            {
                *values = arrow_cast::cast(values, &DataType::Utf8).map_err(|_| {
                    internal("an unsigned tuple component cannot be written as digits")
                })?;
            }
        }
    }
    Ok(())
}

/// Warns of the rows of `entity` whose key of several columns, `parts`,
/// misses a part. A repeated key is read as a key of one column's is.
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
        if asker
            .required_key(&entity.source)
            .is_none_or(|key| key.reported)
        {
            return Ok(());
        }
        let reply = crate::describe::ask(
            &asker.whole(),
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
    // A repeated key is read as a key of one column's is on each route.
    if missing > 0 && (frames.is_some() || asker.report_key(&entity.source)) {
        warn_missing(asker, &entity.name, parts, missing as u64);
    }
    Ok(())
}

fn warn_missing(asker: &Asker, table: &str, parts: &[String], missing: u64) {
    asker.warn(
        CoreWarning::new(
            Sentence::KeyNoValueColumns,
            "rows with incomplete composite primary keys are excluded",
        )
        .with_field("table", Detail::text(table))
        .with_field(
            "columns",
            Detail::List(parts.iter().cloned().map(Scalar::Utf8).collect()),
        )
        .with_field("missing", Detail::Scalar(Scalar::UInt64(missing))),
    );
}
