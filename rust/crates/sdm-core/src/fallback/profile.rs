// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One bounded scan for schema evidence, independent of prediction sampling.

use std::hash::{DefaultHasher, Hasher};

use arrow_select::interleave::interleave_record_batch;
use sdm_schema::infer::{Floats, NumericCount};

use super::*;

pub(crate) struct Profile {
    pub sample: ArrowData,
    pub empty: BTreeSet<String>,
    pub numbers: BTreeSet<String>,
    pub ranges: Option<ArrowData>,
}

pub(crate) async fn profile(
    asker: &Asker,
    request: &DataRequest,
    count_key: bool,
    clocks: &[String],
) -> Result<Profile, CoreError> {
    let DataRequest::SampleEntities {
        table,
        columns,
        key,
        n,
        seed,
        ..
    } = request
    else {
        return Err(internal("expected an inference sample"));
    };
    let mut held = Held {
        asker,
        request,
        limits: asker.fallback_limits()?,
        bytes: 0,
    };
    let mut sample = Sample::default();
    let mut counted = KeyCount::default();
    let mut ranges = Vec::new();
    let mut numbers = BTreeSet::new();
    let mut counts = BTreeMap::<usize, NumericCount>::new();
    let floats = if asker.reads_nan_as_missing() {
        Floats::NanMissing
    } else {
        Floats::NanValue
    };
    let mut total = 0;
    let mut empty: BTreeSet<_> = columns.iter().cloned().collect();
    let seed = seed_integer(seed).ok_or_else(|| internal("expected an integer seed"))?;
    held.reduce(table, columns.clone(), vec![], None, |held, scanned| {
        if !scanned
            .batch
            .schema_ref()
            .fields()
            .iter()
            .map(|field| field.name())
            .eq(columns)
        {
            return Err(schema_mismatch(
                "expected",
                None,
                "a schema scan returned different columns",
            ));
        }
        let ids = if count_key {
            counted.extend(held, &scanned, key)?
        } else {
            equal_rows(held.request, "key", &scanned.columns(key)?)?
        };
        total += scanned.batch.num_rows();
        extend_ranges(held, &scanned, clocks, &mut ranges)?;
        for (at, (name, array)) in columns.iter().zip(scanned.batch.columns()).enumerate() {
            if array.logical_null_count() == array.len() {
                continue;
            }
            empty.remove(name);
            if array.data_type().is_numeric()
                && !key.contains(name)
                && !numbers.contains(name)
                && counts
                    .entry(at)
                    .or_default()
                    .observe(&scanned.batch, at, floats, |bytes| held.reserve(bytes))?
            {
                numbers.insert(name.clone());
                counts.remove(&at);
                held.bytes -= NumericCount::FULL_BYTES;
            }
        }
        sample.extend(held, &scanned.batch, &ids, seed, usize_of(*n))
    })
    .await
    .map_err(|error| match error {
        Failed::Provider(error) => {
            CoreError::provider(&error).with_field("request", Detail::text("scan"))
        }
        Failed::Core(error) => error,
    })?;
    if count_key {
        asker.remember_counted(table.clone(), key.clone(), counted.summary());
    }
    let batch = sample
        .rows
        .ok_or_else(|| internal("an inference scan returned no schema"))?;
    let ranges = (!clocks.is_empty())
        .then(|| range_answer(total, ranges).finish())
        .transpose()?;
    Ok(Profile {
        sample: ArrowData::new(batch.schema(), vec![batch]),
        empty,
        numbers,
        ranges,
    })
}

#[derive(Default)]
struct Sample {
    rows: Option<RecordBatch>,
    ranks: Vec<u64>,
}

impl Sample {
    /// Keep the lowest seeded ranks seen so far. Copy only selected rows,
    /// so no retained slice pins a previous source page.
    fn extend(
        &mut self,
        held: &mut Held<'_>,
        page: &RecordBatch,
        ids: &Rows,
        seed: i128,
        limit: usize,
    ) -> Result<(), CoreError> {
        let previous = self
            .rows
            .get_or_insert_with(|| RecordBatch::new_empty(page.schema()));
        let old = held.bytes;
        let capacity = self.ranks.len() + page.num_rows();
        held.reserve(
            (capacity * size_of::<(u64, usize, usize)>() + limit * size_of::<(usize, usize)>())
                as u64,
        )?;
        let mut ranked = Vec::with_capacity(capacity);
        let cutoff = self
            .ranks
            .last()
            .copied()
            .filter(|_| self.ranks.len() == limit);
        for i in 0..page.num_rows() {
            let mut hash = DefaultHasher::new();
            hash.write_i128(seed);
            hash.write(ids.row(i).as_ref());
            let rank = hash.finish();
            if cutoff.is_none_or(|last| rank < last) {
                ranked.push((rank, 1, i));
            }
        }
        if ranked.is_empty() {
            held.bytes = old;
            return Ok(());
        }
        ranked.extend(self.ranks.iter().enumerate().map(|(i, &rank)| (rank, 0, i)));
        if ranked.len() > limit {
            ranked.select_nth_unstable(limit);
            ranked.truncate(limit);
        }
        ranked.sort_unstable();
        let indices = ranked
            .iter()
            .map(|&(_, batch, row)| (batch, row))
            .collect::<Vec<_>>();
        // Bound the copy before allocating it. It can contain at most
        // the previous selection plus one page.
        let copy_limit = crate::memory::batch_bytes(previous)?
            .saturating_add(crate::memory::batch_bytes(page)?)
            .saturating_add((ranked.len() * size_of::<u64>()) as u64);
        held.reserve(copy_limit)?;
        let next = interleave_record_batch(&[previous, page], &indices)
            .map_err(|_| internal("inference sample rows could not be combined"))?;
        let before = crate::memory::batch_bytes(previous)? + (self.ranks.len() * 8) as u64;
        let after = crate::memory::batch_bytes(&next)? + (ranked.len() * 8) as u64;
        held.bytes = old.saturating_sub(before);
        held.reserve(after)?;
        self.ranks = ranked.into_iter().map(|(rank, _, _)| rank).collect();
        self.rows = Some(next);
        Ok(())
    }
}
