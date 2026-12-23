// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrow-native schema composition using the same table and relationship rules.
use std::collections::{BTreeMap, BTreeSet};

use crate::run::{Asker, Attachment, Attachments, internal};
use sdm_contract::{CoreError, frames::DescribeFrameTables, ops::OperationResult};

/// Match already chosen string storage (wide integers/decimals included).
pub(crate) fn graph_columns(
    data: crate::ArrowData,
    table: &sdm_engine::graph::Table,
) -> Result<crate::ArrowData, CoreError> {
    use std::sync::Arc;
    let fields: Vec<_> = data
        .schema
        .fields()
        .iter()
        .map(|field| {
            let dtype = if table
                .column(field.name())
                .is_some_and(|c| c.dtype == sdm_contract::ops::Dtype::String)
            {
                arrow_schema::DataType::Utf8
            } else {
                match field.data_type() {
                    arrow_schema::DataType::Decimal128(_, scale)
                    | arrow_schema::DataType::Decimal256(_, scale)
                        if *scale < 0 =>
                    {
                        arrow_schema::DataType::Int64
                    }
                    arrow_schema::DataType::Decimal256(precision, scale) => {
                        arrow_schema::DataType::Decimal128((*precision).min(38), *scale)
                    }
                    other => other.clone(),
                }
            };
            arrow_schema::Field::new(field.name(), dtype, field.is_nullable())
        })
        .collect();
    let schema = Arc::new(arrow_schema::Schema::new(fields));
    let batches = data
        .batches
        .iter()
        .map(|batch| {
            let columns = batch
                .columns()
                .iter()
                .zip(schema.fields())
                .map(|(column, field)| {
                    arrow_cast::cast_with_options(column, field.data_type(), &arrow_cast::CastOptions { safe: false, ..Default::default() })
                        .map_err(|_| CoreError::new(sdm_contract::Sentence::ArrowTabularInput, "frame decimal or integer cannot be represented exactly in its declared storage").with_field("reason", sdm_contract::Detail::text("in-memory Relational decimals must fit 38 digits and integral decimal keys must fit signed 64-bit storage")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            arrow_array::RecordBatch::try_new_with_options(
                schema.clone(),
                columns,
                &arrow_array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
            )
            .map_err(|_| internal("frame declared storage has invalid layout"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(crate::ArrowData::new(schema, batches))
}

pub(crate) fn describe(
    asker: &Asker,
    input: DescribeFrameTables,
    mut attached: Attachments,
) -> Result<OperationResult, CoreError> {
    let names: Vec<String> = crate::attached::take_json(&mut attached, input.names)?;
    if names.is_empty()
        || names.len() != input.tables.len()
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        return Err(internal(
            "frame schema needs distinct names aligned with tables",
        ));
    }
    let mut tables = Vec::new();
    let mut choices = Vec::new();
    let mut frames = Vec::new();
    for (name, id) in names.into_iter().zip(input.tables) {
        let Some(Attachment::Arrow(data)) = attached.remove(&id) else {
            return Err(internal("frame schema table is absent"));
        };
        let data = crate::tabular_arrow::normalize(data)?;
        let (held, time, warnings) =
            sdm_schema::direct::infer_with_time(&name, &data.schema, &data.batches)?;
        // Assembly below owns relationship-dependent notices. Per-table inference
        // has already checked the native columns and primary key.
        for warning in warnings {
            asker.warn(warning);
        }
        let read = sdm_schema::held::read_frame(held, false)?;
        tables.extend(read.description.tables);
        choices.push(time);
        frames.push((name, data));
    }
    let description = sdm_contract::ops::SourceDescription {
        inference: None,
        tables,
        links: vec![],
    };
    let built = sdm_schema::assemble::assemble_frames(
        description,
        choices,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )?;
    for warning in built.warnings {
        asker.warn(warning);
    }
    let observed = observed(&built.description, &frames)?;
    for warning in sdm_schema::frame_advice::advice(&built.description, &observed, false) {
        asker.warn(warning);
    }
    crate::direct::value(
        asker,
        &sdm_schema::held::held(&built.description, &BTreeSet::new(), &BTreeMap::new()),
    )
}

/// Each frame's columns that another table also holds, counted as keys of
/// one column, for the advice the schema's assembly gives. Dates held as
/// text are not read here: that advice is worded for the host whose date
/// parser reads them.
fn observed(
    description: &sdm_contract::ops::SourceDescription,
    frames: &[(String, crate::ArrowData)],
) -> Result<BTreeMap<String, sdm_contract::frames::FrameObservations>, CoreError> {
    let mut holders: BTreeMap<&str, usize> = BTreeMap::new();
    for table in &description.tables {
        for column in &table.columns {
            *holders.entry(column.name.as_str()).or_default() += 1;
        }
    }
    let mut observed = BTreeMap::new();
    for (name, data) in frames {
        let rows: usize = data.batches.iter().map(|b| b.num_rows()).sum();
        let Some(table) = description.tables.iter().find(|t| &t.name == name) else {
            continue;
        };
        if rows == 0 {
            continue;
        }
        let mut shared = BTreeMap::new();
        for column in &table.columns {
            if holders.get(column.name.as_str()).copied().unwrap_or(0) < 2
                || data.schema.index_of(&column.name).is_err()
            {
                continue;
            }
            let count = sdm_schema::keys::count_frame(
                &data.schema,
                &data.batches,
                std::slice::from_ref(&column.name),
            )?;
            shared.insert(column.name.clone(), count);
        }
        observed.insert(
            name.clone(),
            sdm_contract::frames::FrameObservations {
                shared,
                dates_as_text: Vec::new(),
                empty: table
                    .columns
                    .iter()
                    .filter_map(|column| {
                        let index = data.schema.index_of(&column.name).ok()?;
                        data.batches
                            .iter()
                            .all(|batch| {
                                let values = batch.column(index);
                                values.logical_null_count() == values.len()
                            })
                            .then(|| column.name.clone())
                    })
                    .collect(),
            },
        );
    }
    Ok(observed)
}
