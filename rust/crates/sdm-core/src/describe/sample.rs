// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evidence shared by all columns of one table during schema inference.

use std::collections::{BTreeMap, BTreeSet};

use arrow_array::RecordBatch;
use sdm_contract::data::{Determinism, OptionalRequest};
use sdm_schema::infer::PREVIEW_ROWS;

use super::*;

const SEED: u64 = 42;

#[derive(Default)]
pub(super) struct Evidence {
    pub ranges: Option<ArrowData>,
    pub counted_key: bool,
    missing: BTreeSet<String>,
    confirmed: BTreeMap<String, bool>,
}

impl Evidence {
    /// Read all requested counts together with the existing timestamp ranges.
    pub async fn request(
        &mut self,
        asker: &Asker,
        table: &Relation,
        clocks: &[String],
        preview: &ArrowData,
    ) -> Result<Vec<String>, CoreError> {
        let mut asked = clocks.to_vec();
        let optional = &asker.capabilities()?.optional;
        for column in &self.missing {
            if self.confirmed.contains_key(column) || clocks.contains(column) {
                continue;
            }
            // PostgreSQL has no MIN/MAX aggregate for booleans.
            let boolean = preview
                .schema
                .field_with_name(column)
                .is_ok_and(|f| f.data_type() == &arrow_schema::DataType::Boolean);
            if optional.contains(&OptionalRequest::ColumnRanges)
                && !(boolean && optional.contains(&OptionalRequest::CountRows))
            {
                asked.push(column.clone());
            } else if optional.contains(&OptionalRequest::CountRows) {
                let count = DataRequest::CountRows {
                    table: table.clone(),
                    filters: vec![sdm_contract::data::Filter::NotNull {
                        column: column.clone(),
                    }],
                };
                if let Ok(read) = attempt(asker, count).await? {
                    self.confirmed
                        .insert(column.clone(), crate::materialize::row_count(&read)? == 0);
                }
            }
        }
        Ok(asked)
    }

    pub fn record(&mut self, whole: &infer::WholeTable) {
        for (name, range) in &whole.columns {
            self.confirmed.insert(name.clone(), range.held == 0);
        }
    }

    pub fn report(&self, asker: &Asker, inferred: &InferredTable, time_advice: bool) {
        let table = &inferred.name;
        for column in &self.missing {
            // The existing time-column warning already explains empty clocks.
            if time_advice
                && inferred.time.rejected().any(|(name, why)| {
                    name == column && matches!(why, infer::PassedOver::Constant { value: None, .. })
                })
            {
                continue;
            }
            match self.confirmed.get(column) {
                Some(true) => asker.warn(infer::empty_column(table, column)),
                Some(false) => {}
                None => asker.warn(infer::observation(format!(
                    "No values were seen for {table}.{column}. Its type could not be confirmed. Supply a type or check the source."
                ))),
            }
        }
    }
}

fn missing(data: &ArrowData) -> BTreeSet<String> {
    data.schema
        .fields()
        .iter()
        .enumerate()
        .filter(|&(at, _)| {
            data.batches.iter().all(|batch| {
                let column = batch.column(at);
                column.logical_null_count() == column.len()
            })
        })
        .map(|(_, field)| field.name().clone())
        .collect()
}

/// Drivers may infer storage independently for each read. Keep a known
/// type when one read has only nulls or misses the fractional values.
fn retain_types(mut sample: ArrowData, preview: &ArrowData) -> Result<ArrowData, CoreError> {
    use arrow_schema::{DataType, Schema};

    let mut fields = sample.schema.fields().to_vec();
    let mut changed = Vec::new();
    let mut previous = preview.schema.fields().iter().enumerate();
    for (at, field) in fields.iter_mut().enumerate() {
        let (original, known) = previous
            .find(|(_, f)| f.name() == field.name())
            .ok_or_else(|| internal("a sample column was not previewed"))?;
        let sampled = field.data_type();
        let prior = known.data_type();
        if (sampled == &DataType::Null && prior != &DataType::Null)
            || (sampled.is_integer() && prior.is_floating())
            || (sampled == &DataType::Float32 && prior == &DataType::Float64)
        {
            *field = Arc::new(known.as_ref().clone().with_nullable(true));
            changed.push(at);
        } else if sampled.is_floating() && prior.is_integer() {
            for batch in &preview.batches {
                crate::discover::cast_number(field.name(), batch.column(original), sampled)?;
            }
        }
    }
    if changed.is_empty() {
        return Ok(sample);
    }
    sample.schema = Arc::new(Schema::new_with_metadata(
        fields,
        sample.schema.metadata().clone(),
    ));
    for batch in &mut sample.batches {
        let mut arrays = batch.columns().to_vec();
        for &at in &changed {
            let field = sample.schema.field(at);
            arrays[at] = if arrays[at].data_type() == &DataType::Null {
                arrow_array::new_null_array(field.data_type(), batch.num_rows())
            } else {
                crate::discover::cast_number(field.name(), &arrays[at], field.data_type())?
            };
        }
        *batch = RecordBatch::try_new(Arc::clone(&sample.schema), arrays)
            .map_err(|_| internal("the sample does not match the known column types"))?;
    }
    Ok(sample)
}

pub(super) async fn collect(
    asker: &Asker,
    table: &NamedTable,
    discovered: &mut crate::discover::Discovered,
    stated: Option<&Option<Vec<String>>>,
    check_keys: bool,
    reader: &Reader,
) -> Result<(infer::Previewed, Evidence), CoreError> {
    let preview = &discovered.preview;
    let infer = |data: &ArrowData, prior| {
        infer::preview_keyed(
            &table.name,
            &table.source,
            &discovered.declared,
            &discovered.constraints,
            &data.schema,
            &data.batches,
            reader,
            if asker.reads_nan_as_missing() {
                infer::Floats::NanMissing
            } else {
                infer::Floats::NanValue
            },
            stated.is_some(),
            prior,
        )
    };
    let first = infer(preview, None)?;
    let retained = &first.table().columns;
    let mut evidence = Evidence {
        missing: missing(preview),
        confirmed: std::mem::take(&mut discovered.empty),
        ..Evidence::default()
    };
    evidence
        .missing
        .retain(|name| retained.iter().any(|column| &column.name == name));
    let rows = preview
        .batches
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    let caps = asker.capabilities()?;
    if (rows as u64) < PREVIEW_ROWS
        && (caps.stable_inference
            || !caps.optional.contains(&OptionalRequest::Preview)
            || evidence.missing.is_empty())
    {
        evidence
            .confirmed
            .extend(evidence.missing.iter().map(|name| (name.clone(), true)));
        return Ok((first, evidence));
    }
    let key = match stated {
        Some(Some(key)) => key.as_slice(),
        Some(None) => &[],
        None => first.table().primary_key.as_slice(),
    };
    let native = caps.optional.contains(&OptionalRequest::SampleEntities)
        && (caps.stable_inference
            || (caps.sampling == Determinism::SeededStable && !key.is_empty()));
    let reuse_numbers = !native && !key.is_empty();
    let mut columns: Vec<_> = discovered.declared.iter().map(|c| c.name.clone()).collect();
    // A count suffices for an already typed measure, key or clock.
    let clocks = first.whole_table_columns();
    let unknown = !caps.optional.contains(&OptionalRequest::ColumnRanges)
        && !caps.optional.contains(&OptionalRequest::CountRows)
        && evidence
            .missing
            .iter()
            .any(|name| !evidence.confirmed.contains_key(name) && !clocks.contains(name));
    if !key.iter().all(|k| columns.contains(k))
        || (!first.needs_sample(key, &evidence.confirmed, reuse_numbers) && !unknown)
    {
        return Ok((first, evidence));
    }
    if retained.is_empty() {
        return Ok((first, evidence));
    }
    let identity = if key.is_empty() {
        retained.iter().map(|c| c.name.clone()).collect()
    } else {
        key.to_vec()
    };
    if !native && caps.fallback.is_none() {
        asker.warn(infer::observation(format!(
            "{} has no stable sampling method. The {rows} preview rows can miss rare values.",
            table.name
        )));
        return Ok((first, evidence));
    }
    // A fallback reads every row. Avoid transferring known numeric columns
    // unless they form the row identity or still need an emptiness check.
    if reuse_numbers {
        columns.retain(|c| key.contains(c) || !first.known_number(c));
    }
    let seed = SEED.min(caps.max_seed);
    let request = DataRequest::SampleEntities {
        inference: !native || caps.stable_inference,
        table: table.source.clone(),
        key: identity,
        n: PREVIEW_ROWS,
        seed: Scalar::Int64(seed as i64),
        columns: columns.clone(),
        filters: vec![],
        key_dtype: if asker.samples_by_key_dtype() && key.len() == 1 {
            retained.iter().find(|c| c.name == key[0]).map(|c| c.dtype)
        } else {
            None
        },
        rows: if native && caps.sample_rows && !caps.stable_inference {
            Some(crate::materialize::row_count(
                &ask(
                    asker,
                    DataRequest::CountRows {
                        table: table.source.clone(),
                        filters: vec![],
                    },
                )
                .await?,
            )?)
        } else {
            None
        },
    };
    let mut numbers = BTreeSet::new();
    let sample = if native {
        ask(asker, request).await?
    } else {
        let needed = if caps.optional.contains(&OptionalRequest::ColumnRanges) {
            &[][..]
        } else {
            &clocks
        };
        evidence.counted_key = check_keys
            && !key.is_empty()
            && !caps.optional.contains(&OptionalRequest::KeyCounts)
            && !first.table().enforces(key);
        let profile = match crate::fallback::profile::profile(
            asker,
            &request,
            evidence.counted_key,
            needed,
        )
        .await
        {
            Ok(profile) => profile,
            Err(error)
                if error.sentence == sdm_contract::Sentence::FallbackLimit
                    && !evidence.counted_key
                    && needed.is_empty() =>
            {
                asker.warn(infer::observation(format!(
                    "{} reached a source limit during sampling. The {rows} preview rows can miss rare values.",
                    table.name
                )));
                return Ok((first, evidence));
            }
            Err(error) => return Err(error),
        };
        evidence.confirmed.extend(
            evidence
                .missing
                .iter()
                .map(|name| (name.clone(), profile.empty.contains(name))),
        );
        evidence.ranges = profile.ranges;
        numbers = profile.numbers;
        profile.sample
    };
    let size = sample
        .batches
        .iter()
        .map(RecordBatch::num_rows)
        .sum::<usize>();
    if size as u64 > PREVIEW_ROWS
        || !sample
            .schema
            .fields()
            .iter()
            .map(|f| f.name())
            .eq(columns.iter())
    {
        return Err(schema_mismatch(
            "expected",
            None,
            "a schema sample has invalid columns or exceeds its row limit",
        ));
    }
    if size == 0 {
        asker.warn(infer::observation(format!("The sample for {} returned no rows with seed {seed}. Check the source before relying on the preview.", table.name)));
        return Ok((first, evidence));
    }
    let sample = crate::exact_number::settle(sample, &discovered.constraints)?;
    let sample = retain_types(sample, preview)?;
    let mut tiers = Vec::new();
    for field in sample
        .schema
        .fields()
        .iter()
        .filter(|f| crate::big_integer::is_marked(f))
    {
        let before = preview
            .schema
            .field_with_name(field.name())
            .map_err(|_| internal("a sampled integer was not previewed"))?;
        if before.data_type() != field.data_type() {
            let wider = crate::big_integer::wider(before.data_type(), field.data_type())
                .ok_or_else(|| {
                    schema_mismatch(
                        "expected",
                        Some(field.name()),
                        "a sampled integer changed type",
                    )
                })?;
            tiers.push((field.name().clone(), wider));
        }
    }
    let sample = if tiers.is_empty() {
        sample
    } else {
        crate::big_integer::widen_data(&sample, &tiers)?
    };
    let absent = missing(&sample);
    evidence.missing.retain(|name| absent.contains(name));
    asker.warn(infer::observation(format!(
        "{} used a shared sample of {size} rows with seed {seed} for type inference. Sampling can miss rare values.", table.name
    )));
    let projected = columns.len() < discovered.declared.len();
    let mut sampled = infer(&sample, projected.then_some(&first))?;
    sampled.apply_numeric_counts(&numbers);
    if sampled.whole_table_columns() != clocks {
        evidence.ranges = None;
    }
    if sample.schema != preview.schema {
        let mut types = crate::discover::retained_source_types(&sample, &discovered.declared);
        if projected {
            types.extend(
                discovered
                    .source_types
                    .drain(..)
                    .filter(|(name, _)| !columns.contains(name)),
            );
        }
        discovered.source_types = types;
    }
    discovered.preview = sample;
    Ok((sampled, evidence))
}
