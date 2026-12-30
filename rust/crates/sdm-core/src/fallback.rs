// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-memory fallback.
//!
//! A provider may declare limits for it (`ProviderCapabilities::fallback`):
//! an optional request it does not declare is then answered here, from the
//! rows `scan`s read, instead of refused (`DataAccess::route`). The answer
//! has the shape the request's pushdown gives, so the body that asked reads
//! it as it reads the provider's: the requested columns with the fields the
//! scan's admission gave them, the contract's fixed columns
//! (`DataRequest::expected`) for `key_counts`, and nanosecond timestamps
//! (`nanosecond_time_bounds`) for `time_bounds`.
//!
//! Limits fail loudly by name, never by reading on or cutting short: each
//! scan asks for one row past `max_rows`, so no scan moves more than the
//! limit allows, each page of a scan is held to the row limit and to what
//! is left of the byte limit as it arrives, so none is asked for past them,
//! and a scan of more rows than the limit (each table a request reads is
//! held to it on its own), or more bytes of Arrow data held (the seeds,
//! every scan and the answer) than `max_bytes`, end the run with `UNSUPPORTED_REQUEST` naming the request,
//! the rule `fallback_limit`, the `limit` and its `most`. A value the fallback does
//! not read (a time in a column that is neither a timestamp, a
//! date nor text the source declares a reading of, a key joined to seeds of another type, a column the row format
//! does not order) ends the run the same way, rule `fallback`, naming the
//! `field`, never silently answered otherwise. A provider's failure of a scan is the
//! request's answer, as the provider's own failure of the request would be.
//!
//! Ordering, grouping and distinct counts use Arrow's row format
//! (`arrow-row`), whose byte order is a defined total order of the values,
//! each term's direction and null placement its own; a key, a join and an
//! order term first write the floats SQL holds equal alike (`-0.0` and
//! `0.0`, every NaN), so they group, count and tie as SQL's do: a `neighbors` limit
//! per seed keeps the first rows in the request's order, the scan's order
//! breaking ties. A sample is the core's own draw over a defined ordering
//! of the same data (plan section 3, "Data access"): the scanned rows in
//! the row format's order, shuffled by the registered stream under the
//! request's seed (RS-1, `numpy.random.default_rng(seed)`), the first `n`
//! kept, so it is the same rows on every provider holding the same data.
//! Arrow timestamps count UTC instants. A zone affects display only.
//! Zone-less times are UTC and dates start at midnight.

pub(crate) mod profile;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{
    Array, ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch,
    TimestampNanosecondArray, UInt32Array,
};
use arrow_buffer::NullBuffer;
use arrow_row::{RowConverter, Rows, SortField};
use arrow_schema::{DataType, Field, Schema, SchemaRef, SortOptions, TimeUnit};
use arrow_select::concat::concat_batches;
use arrow_select::take::take;
use sdm_contract::catalog::CatalogAnswer;
use sdm_contract::data::{
    BATCH_COLUMN, Bound, DataRequest, DescribePart, ExpectedSchema, FallbackLimits, Filter,
    FilterKind, MATCHES_COLUMN, NeighborLimit, OptionalRequest, ProviderError, Relation,
    SEED_BATCH, SeedBound, TieBreak, Window, refused, seed_integer, seed_key_columns,
};
use sdm_contract::types::Unit;
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use sdm_engine::random::{Entropy, default_rng};

use crate::run::{ArrowData, Ask, Asker, Budget, FetchResult, Reply, internal, schema_mismatch};

/// The fallback already visits every timestamp. Carry the excluded count
/// with its bounds so materialization need not scan the column a second time.
pub(crate) const FAR_ROWS: &str = "__kumo_far_rows__";

/// The answer to `request`, an optional request the run's provider does not
/// declare, within `limits`: the rows the fallback computed, or the
/// provider's failure of a scan it asked. A core refusal is returned to
/// the requesting operation so bounded discovery can fall back to preview.
pub(crate) async fn answer(
    asker: Asker,
    request: DataRequest,
    limits: FallbackLimits,
    seeds: Option<ArrowData>,
) -> Reply {
    let mut held = Held {
        asker: &asker,
        request: &request,
        limits,
        profile_order: None,
        bytes: 0,
    };
    match answered(&mut held, seeds).await {
        Ok(data) => Reply::Fetch(FetchResult::Data(data)),
        Err(Failed::Provider(error)) => Reply::Fetch(FetchResult::Error(error)),
        Err(Failed::Core(error)) => Reply::Fetch(FetchResult::Refused(error)),
    }
}

/// Why the fallback gave no answer: a scan the provider failed, or the
/// fallback's own refusal.
enum Failed {
    Provider(ProviderError),
    Core(CoreError),
}

impl From<CoreError> for Failed {
    fn from(error: CoreError) -> Self {
        Failed::Core(error)
    }
}

/// What the fallback has read and holds for one request, against its
/// limits.
struct Held<'a> {
    asker: &'a Asker,
    request: &'a DataRequest,
    limits: FallbackLimits,
    profile_order: Option<&'a [String]>,
    bytes: u64,
}

/// A scan's rows, as one batch, with the schema the provider handed them
/// over in (`ArrowData::received`).
#[derive(Clone)]
struct Scanned {
    batch: RecordBatch,
    received: SchemaRef,
}

impl Held<'_> {
    /// Consume a scan one admitted page at a time, retaining only the
    /// reducer's state. Rows are cumulative; bytes bound the live page,
    /// seeds and reducer state together, never the sum of discarded pages.
    async fn reduce(
        &mut self,
        table: &Relation,
        columns: Vec<String>,
        filters: Vec<Filter>,
        most: Option<u64>,
        consume: impl FnMut(&mut Self, Scanned) -> Result<(), CoreError>,
    ) -> Result<(), Failed> {
        let declared = &self.asker.capabilities()?.filters;
        let derived = self.asker.derives(table);
        let sent = filters
            .iter()
            .filter(|filter| {
                applied_by(filter, declared)
                    || (derived && matches!(filter, Filter::TimeRange { .. }))
            })
            .cloned()
            .collect();
        let mut columns = columns;
        // Source filters may return a superset. Recheck every locally
        // readable condition, whether or not it was sent to the source.
        for filter in &filters {
            columns.extend(filter.columns().into_iter().map(str::to_owned));
        }
        let limit = match (self.limits.max_rows.checked_add(1), most) {
            (Some(past), Some(most)) => Some(past.min(most)),
            (past, most) => past.or(most),
        };
        let rows = 0u64;
        let budget = |held: &Self, rows: u64| Budget {
            rows: held.limits.max_rows.saturating_sub(rows),
            bytes: held.limits.max_bytes.saturating_sub(held.bytes),
            copies: 1,
            per_row: 0,
            past_rows: over(held.request, "max_rows", held.limits.max_rows),
            past_bytes: over(held.request, "max_bytes", held.limits.max_bytes),
        };
        let scan = self.asker.fetch_within(
            DataRequest::Scan {
                table: table.clone(),
                columns: unique(&columns),
                filters: sent,
                limit,
            },
            budget(self, rows),
        )?;
        self.reduce_ask(scan, filters, consume).await
    }

    async fn reduce_ask(
        &mut self,
        mut scan: Ask,
        filters: Vec<Filter>,
        mut consume: impl FnMut(&mut Self, Scanned) -> Result<(), CoreError>,
    ) -> Result<(), Failed> {
        let mut rows = 0u64;
        let budget = |held: &Self, rows: u64| Budget {
            rows: held.limits.max_rows.saturating_sub(rows),
            bytes: held.limits.max_bytes.saturating_sub(held.bytes),
            copies: 1,
            per_row: 0,
            past_rows: over(held.request, "max_rows", held.limits.max_rows),
            past_bytes: over(held.request, "max_bytes", held.limits.max_bytes),
        };
        while let Some(reply) = scan.next_page(budget(self, rows)).await {
            let data = match reply {
                Reply::Fetch(FetchResult::Data(data)) => data,
                Reply::Fetch(FetchResult::Error(error)) => return Err(Failed::Provider(error)),
                Reply::Fetch(FetchResult::Refused(error)) => return Err(Failed::Core(error)),
                _ => {
                    return Err(
                        internal("a scan the fallback asked is not answered with data").into(),
                    );
                }
            };
            let mut page_bytes = 0u64;
            for batch in &data.batches {
                rows = rows.saturating_add(batch.num_rows() as u64);
                page_bytes = page_bytes.saturating_add(crate::memory::batch_bytes(batch)?);
            }
            self.reserve(page_bytes)?;
            let batches = if data.batches.is_empty() {
                vec![RecordBatch::new_empty(data.schema)]
            } else {
                data.batches
            };
            for batch in batches {
                self.check_text_order(&batch)?;
                let received = if data.received.fields().len() == batch.num_columns() {
                    Arc::clone(&data.received)
                } else {
                    batch.schema()
                };
                let mut scanned = Scanned { batch, received };
                if !filters.is_empty() {
                    // Filtering retains the raw arrays while allocating a
                    // filtered copy, mask stack and numeric comparison cast.
                    fn depth(filter: &Filter) -> u64 {
                        match filter {
                            Filter::AllOf { filters } | Filter::AnyOf { filters } => {
                                1 + filters.iter().map(depth).max().unwrap_or(0)
                            }
                            _ => 1,
                        }
                    }
                    let scratch = crate::memory::batch_bytes(&scanned.batch)?.saturating_add(
                        (scanned.batch.num_rows() as u64)
                            .saturating_mul(10 + filters.iter().map(depth).max().unwrap_or(0)),
                    );
                    self.reserve(scratch)?;
                    let mask = crate::value_filter::may_hold(&scanned.batch, &filters)?;
                    scanned.batch =
                        arrow_select::filter::filter_record_batch(&scanned.batch, &mask.into())
                            .map_err(|_| internal("the fallback's own filters do not apply"))?;
                    self.bytes = self.bytes.saturating_sub(scratch);
                }
                let scratch = if matches!(
                    self.request,
                    DataRequest::CountRows { .. } | DataRequest::Preview { .. }
                ) {
                    0
                } else {
                    let names: Vec<&str> = match self.request {
                        DataRequest::Neighbors {
                            key, order, window, ..
                        } => {
                            key.iter()
                                .map(String::as_str)
                                .chain(order.iter().flat_map(|order| {
                                    order.0.iter().map(|term| term.column.as_str())
                                }))
                                .chain(window.iter().map(|window| window.column.as_str()))
                                .collect()
                        }
                        DataRequest::SampleEntities {
                            inference: true,
                            key,
                            ..
                        }
                        | DataRequest::Lookup { key, .. } => {
                            key.iter().map(String::as_str).collect()
                        }
                        _ => scanned
                            .batch
                            .schema_ref()
                            .fields()
                            .iter()
                            .map(|field| field.name().as_str())
                            .collect(),
                    };
                    let indices: Vec<_> = scanned
                        .batch
                        .schema_ref()
                        .fields()
                        .iter()
                        .enumerate()
                        .filter_map(|(at, field)| {
                            names.contains(&field.name().as_str()).then_some(at)
                        })
                        .collect();
                    row_work(
                        &scanned
                            .batch
                            .project(&indices)
                            .map_err(|_| internal("comparison columns cannot be projected"))?,
                    )?
                };
                self.reserve(scratch)?;
                consume(self, scanned)?;
                self.bytes = self.bytes.saturating_sub(scratch);
            }
            self.bytes = self.bytes.saturating_sub(page_bytes);
        }
        Ok(())
    }

    /// Collect only a preview's bounded result.
    async fn scan(
        &mut self,
        table: &Relation,
        columns: Vec<String>,
        filters: Vec<Filter>,
        most: Option<u64>,
    ) -> Result<Scanned, Failed> {
        let mut batches = Vec::new();
        let mut received = None;
        self.reduce(table, columns, filters, most, |held, scanned| {
            held.hold(&scanned.batch)?;
            received = Some(scanned.received);
            batches.push(scanned.batch);
            Ok(())
        })
        .await?;
        let schema = batches
            .first()
            .ok_or_else(|| internal("a scan returned no schema"))?
            .schema();
        let batch = concat_batches(&schema, &batches)
            .map_err(|_| internal("a scan's pages do not make one batch"))?;
        Ok(Scanned {
            batch,
            received: received.unwrap_or(schema),
        })
    }

    fn reserve(&mut self, bytes: u64) -> Result<(), CoreError> {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > self.limits.max_bytes {
            return Err(over(self.request, "max_bytes", self.limits.max_bytes));
        }
        Ok(())
    }

    // Only columns compared by the core need compatible collation. Feature
    // text merely projected by lookup/neighbor reads does not.
    fn check_text_order(&self, batch: &RecordBatch) -> Result<(), CoreError> {
        // A relation the run holds in memory compares its text by its
        // bytes, as the core made it; so does a table whose time the run
        // derives, every comparison of its time the core's.
        if self
            .request
            .relations()
            .iter()
            .all(|(_, relation)| self.asker.holds(relation) || self.asker.derives(relation))
        {
            return Ok(());
        }
        let capabilities = self.asker.capabilities()?;
        if matches!(
            capabilities.fallback_text_order,
            Some(sdm_contract::data::FallbackTextOrder::BinaryUtf8)
        ) {
            return Ok(());
        }
        // The fallback compares text by its bytes. Only a source that
        // compares text itself, in a request it answers, can compare it
        // otherwise; one answering none leaves every comparison of the run
        // to the core, so there is no other order to agree with.
        if !capabilities.optional.iter().copied().any(compares_text) {
            return Ok(());
        }
        let compared: Vec<&str> = match self.request {
            DataRequest::SampleEntities {
                inference: true,
                key,
                ..
            } => self
                .profile_order
                .unwrap_or(key)
                .iter()
                .map(String::as_str)
                .collect(),
            DataRequest::ColumnRanges { columns, .. }
            | DataRequest::SampleEntities { columns, .. } => {
                columns.iter().map(String::as_str).collect()
            }
            DataRequest::RepeatedKey { key, .. } | DataRequest::Lookup { key, .. } => {
                key.iter().map(String::as_str).collect()
            }
            DataRequest::KeyCounts { keys } => keys
                .iter()
                .flat_map(|key| key.columns.iter().map(String::as_str))
                .collect(),
            DataRequest::Neighbors { key, order, .. } => key
                .iter()
                .map(String::as_str)
                .chain(
                    order
                        .iter()
                        .flat_map(|terms| terms.0.iter().map(|term| term.column.as_str())),
                )
                .collect(),
            _ => Vec::new(),
        };
        fn holds_text(dtype: &DataType) -> bool {
            match dtype {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
                DataType::Dictionary(_, value) => holds_text(value),
                DataType::List(field)
                | DataType::LargeList(field)
                | DataType::FixedSizeList(field, _)
                | DataType::Map(field, _) => holds_text(field.data_type()),
                DataType::Struct(fields) => {
                    fields.iter().any(|field| holds_text(field.data_type()))
                }
                _ => false,
            }
        }
        for field in batch.schema().fields() {
            if compared.contains(&field.name().as_str()) && holds_text(field.data_type()) {
                return Err(not_kept(
                    Sentence::FallbackTextOrder,
                    self.request,
                    "fallback_text_order",
                    "fallback text comparisons require declared binary UTF-8 equality and ordering",
                ));
            }
        }
        Ok(())
    }

    /// Bounds can consume instants as they arrive. Windows and ordering
    /// retain them for indexed comparisons within the current batch.
    fn times_ns(&self, field: &str, array: &ArrayRef) -> Result<Vec<Option<i128>>, CoreError> {
        let mut times = Vec::with_capacity(array.len());
        self.visit_times(field, array, |time| times.push(time))?;
        Ok(times)
    }

    fn visit_times(
        &self,
        field: &str,
        array: &ArrayRef,
        mut visit: impl FnMut(Option<i128>),
    ) -> Result<(), CoreError> {
        let unsupported = || {
            not_kept(
                Sentence::FallbackTimeType,
                self.request,
                field,
                "the in-memory fallback reads a time only from a timestamp or a date",
            )
        };
        let mut coarse = |value: Option<i64>, micros| -> Result<(), CoreError> {
            let us = value
                .map(|v| {
                    v.checked_mul(micros).ok_or_else(|| {
                        not_kept(
                            Sentence::FallbackTimePast,
                            self.request,
                            field,
                            "a time is past what microseconds hold",
                        )
                    })
                })
                .transpose()?;
            visit(us.map(|us| i128::from(us) * 1_000));
            Ok(())
        };
        match array.data_type() {
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                for value in array.as_primitive::<TimestampNanosecondType>() {
                    visit(value.map(i128::from));
                }
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                for value in array.as_primitive::<TimestampMicrosecondType>() {
                    visit(value.map(|us| i128::from(us) * 1_000));
                }
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                for value in array.as_primitive::<TimestampMillisecondType>() {
                    coarse(value, 1_000)?;
                }
            }
            DataType::Timestamp(TimeUnit::Second, _) => {
                for value in array.as_primitive::<TimestampSecondType>() {
                    coarse(value, 1_000_000)?;
                }
            }
            DataType::Date32 => {
                for value in array.as_primitive::<arrow_array::types::Date32Type>() {
                    coarse(value.map(i64::from), 86_400_000_000)?;
                }
            }
            DataType::Date64 => {
                for value in array.as_primitive::<arrow_array::types::Date64Type>() {
                    coarse(value, 1_000)?;
                }
            }
            DataType::Utf8 | DataType::LargeUtf8 => {
                let reading = self
                    .asker
                    .capabilities()?
                    .text_times
                    .ok_or_else(unsupported)?;
                let reader = self
                    .asker
                    .data()
                    .and_then(|data| data.text_reader())
                    .ok_or_else(unsupported)?;
                let text: Vec<_> = if array.data_type() == &DataType::Utf8 {
                    array.as_string::<i32>().iter().collect()
                } else {
                    array.as_string::<i64>().iter().collect()
                };
                let utc = reading == sdm_contract::data::TextTimes::ClientRules;
                for value in reader
                    .column(&text, utc)
                    .map_err(crate::materialize::text_unread)?
                {
                    visit(value.map(|time| time.nanos()));
                }
            }
            _ => return Err(unsupported()),
        }
        Ok(())
    }

    /// Holds `batch`'s Arrow data against the byte limit.
    fn hold(&mut self, batch: &RecordBatch) -> Result<(), CoreError> {
        self.bytes = self
            .bytes
            .saturating_add(crate::memory::batch_bytes(batch)?);
        if self.bytes > self.limits.max_bytes {
            return Err(over(self.request, "max_bytes", self.limits.max_bytes));
        }
        Ok(())
    }

    /// `answer`, held against the byte limit, as the request's answer.
    fn finish(&mut self, answer: Out) -> Result<ArrowData, Failed> {
        let data = answer.finish()?;
        for batch in &data.batches {
            self.hold(batch)?;
        }
        Ok(data)
    }
}

/// The fallback's answer to `held`'s request.
async fn answered(held: &mut Held<'_>, seeds: Option<ArrowData>) -> Result<ArrowData, Failed> {
    let request = held.request;
    match request {
        DataRequest::Preview {
            table,
            columns,
            limit,
        } => {
            named(request, "columns", columns)?;
            let scanned = held
                .scan(table, unique(columns), vec![], Some(*limit))
                .await?;
            let rows = scanned.batch.num_rows().min(usize_of(*limit));
            let kept: Vec<u32> = (0..rows).map(position).collect();
            let mut out = Out::default();
            out.project(&scanned, columns, &kept)?;
            held.finish(out)
        }
        DataRequest::ColumnRanges { table, columns } => {
            named(request, "columns", columns)?;
            let mut ranges: Vec<Range> = Vec::new();
            let mut total = 0usize;
            let key = held.asker.take_schema_key(table);
            let mut counted = KeyCount::default();
            let mut asked = columns.clone();
            if let Some(key) = &key {
                asked.extend(key.iter().cloned());
            }
            held.reduce(table, unique(&asked), vec![], None, |held, scanned| {
                if let Some(key) = &key {
                    counted.extend(held, &scanned, key)?;
                }
                total += scanned.batch.num_rows();
                extend_ranges(held, &scanned, columns, &mut ranges)?;
                Ok(())
            })
            .await?;
            if let Some(key) = key {
                held.bytes = held.bytes.saturating_sub(counted.key_bytes);
                held.asker
                    .remember_counted(table.clone(), key, counted.summary());
            }
            let out = range_answer(total, ranges);
            held.finish(out)
        }
        DataRequest::RepeatedKey { table, key } => {
            named(request, "key", key)?;
            if let Some(data) = held.asker.take_repeated(table, key) {
                return Ok(data);
            }
            let mut counted = KeyCount::default();
            held.reduce(table, unique(key), vec![], None, |held, scanned| {
                counted.extend(held, &scanned, key).map(drop)
            })
            .await?;
            counted
                .example
                .ok_or_else(|| internal("a key scan returned no schema").into())
        }
        DataRequest::KeyCounts { keys } => {
            let (mut positions, mut counts) = (vec![], [vec![], vec![], vec![]]);
            let mut tables = BTreeMap::<Relation, Vec<usize>>::new();
            let mut counted: Vec<KeyCount> = (0..keys.len()).map(|_| KeyCount::default()).collect();
            for (at, key) in keys.iter().enumerate() {
                if let Some(summary) = held.asker.take_counted(&key.table, &key.columns) {
                    counted[at] = KeyCount {
                        total: summary.total,
                        distinct: summary.distinct,
                        missing: summary.missing,
                        example: summary.example,
                        ..KeyCount::default()
                    };
                } else {
                    tables.entry(key.table.clone()).or_default().push(at);
                }
            }
            for (table, indices) in tables {
                let columns = indices
                    .iter()
                    .flat_map(|&at| keys[at].columns.iter().cloned())
                    .collect();
                held.reduce(&table, columns, vec![], None, |held, scanned| {
                    for &at in &indices {
                        counted[at].extend(held, &scanned, &keys[at].columns)?;
                    }
                    Ok(())
                })
                .await?;
                // Distinct sets are needed only through this table's final
                // page. Keep the single duplicate example for schema checks.
                for &at in &indices {
                    held.bytes = held.bytes.saturating_sub(counted[at].key_bytes);
                    counted[at].seen.clear();
                }
            }
            for (at, (key, counted)) in keys.iter().zip(counted).enumerate() {
                positions
                    .push(i32::try_from(key.label_at(at)).map_err(|_| internal("too many keys"))?);
                for (count, value) in
                    counts
                        .iter_mut()
                        .zip([counted.total, counted.distinct, counted.missing])
                {
                    count.push(i64_of(value)?);
                }
                if let Some(example) = counted.example
                    && example.batches.iter().any(|batch| batch.num_rows() != 0)
                {
                    held.asker
                        .remember_repeated(key.table.clone(), key.columns.clone(), example);
                }
            }
            let [n, d, z] = counts;
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int32Array::from(positions)),
                Arc::new(Int64Array::from(n)),
                Arc::new(Int64Array::from(d)),
                Arc::new(Int64Array::from(z)),
            ];
            let ExpectedSchema::Schema { fields, .. } = request.expected() else {
                return Err(internal("the key counts expect no fixed columns").into());
            };
            held.finish(Out::fixed(&fields, columns))
        }
        DataRequest::TimeBounds { columns } => {
            let mut far = vec![0_u64; columns.len()];
            let mut lows = vec![None; columns.len()];
            let mut highs = vec![None; columns.len()];
            let mut tables = BTreeMap::<Relation, Vec<usize>>::new();
            for (at, column) in columns.iter().enumerate() {
                tables.entry(column.table.clone()).or_default().push(at);
            }
            for (table, indices) in tables {
                let names = indices
                    .iter()
                    .map(|&at| columns[at].column.clone())
                    .collect();
                held.reduce(&table, names, vec![], None, |held, scanned| {
                    for &at in &indices {
                        let index = scanned.index(&columns[at].column)?;
                        held.visit_times("columns", scanned.batch.column(index), |time| {
                            let Some(time) = time else { return };
                            let Ok(ns) = i64::try_from(time) else {
                                far[at] += 1;
                                return;
                            };
                            lows[at] = Some(lows[at].map_or(ns, |low: i64| low.min(ns)));
                            highs[at] = Some(highs[at].map_or(ns, |high: i64| high.max(ns)));
                        })?;
                    }
                    Ok(())
                })
                .await?;
            }
            let positions = (0..columns.len())
                .map(|at| i32::try_from(at).map_err(|_| internal("too many columns")))
                .collect::<Result<Vec<_>, _>>()?;
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(Int32Array::from(positions)),
                Arc::new(TimestampNanosecondArray::from(lows)),
                Arc::new(TimestampNanosecondArray::from(highs)),
            ];
            let mut fields = sdm_contract::data::nanosecond_time_bounds();
            if far.iter().any(|&n| n > 0) {
                fields.push(sdm_contract::data::field(
                    FAR_ROWS,
                    sdm_contract::ColumnType::Uint64,
                    false,
                ));
                columns.push(Arc::new(arrow_array::UInt64Array::from(far)));
            }
            held.finish(Out::fixed(&fields, columns))
        }
        DataRequest::SampleEntities {
            table,
            key,
            n,
            seed,
            columns,
            filters,
            ..
        } => {
            named(request, "columns", columns)?;
            if key.is_empty() || key.iter().any(|k| !columns.contains(k)) {
                return Err(refused(
                    request,
                    "key",
                    "a sample's key is not among the columns it projects",
                )
                .into());
            }
            let seed = seed_integer(seed)
                .and_then(|seed| u128::try_from(seed).ok())
                .ok_or_else(|| {
                    refused(request, "seed", "a sample's seed is a non-negative integer")
                })?;
            stream_sample(held, table, columns, filters, *n, seed).await
        }
        DataRequest::Neighbors {
            table,
            key,
            columns,
            window,
            per_seed,
            order,
            ..
        } => {
            let derived = held.asker.derived(table);
            let capabilities = held.asker.capabilities()?;
            let native_negative = matches!(per_seed, Some(NeighborLimit::Negative { .. }))
                && derived.is_some()
                && capabilities.optional.contains(&OptionalRequest::Neighbors)
                && held
                    .asker
                    .data()
                    .is_some_and(|data| data.negative_neighbors_unbounded());
            let limit = match per_seed {
                Some(sdm_contract::data::NeighborLimit::Unsigned(limit)) => Some(*limit),
                // Still sort by the parsed clock after the source validates
                // its bound; the raw text's order need not be chronological.
                Some(NeighborLimit::Negative { .. }) if native_negative => Some(u64::MAX),
                // This non-SQL provider uses a row-position bound: no
                // nonnegative position meets a negative bound. SQL
                // providers keep their own native LIMIT semantics.
                Some(sdm_contract::data::NeighborLimit::Negative { .. }) => Some(0),
                None => None,
                Some(sdm_contract::data::NeighborLimit::Expression { .. }) => {
                    return Err(not_kept(
                        Sentence::FallbackExpression,
                        request,
                        "per_seed",
                        "the in-memory fallback does not execute caller-authored provider expressions",
                    )
                    .into());
                }
            };
            named(request, "columns", columns)?;
            let seeds = seeds_of(held, seeds)?;
            let mut asked = key.clone();
            asked.extend(columns.iter().cloned());
            asked.extend(window.iter().map(|w| w.column.clone()));
            if let Some(TieBreak(terms)) = order {
                asked.extend(terms.iter().map(|t| t.column.clone()));
            }
            let mut filters: Vec<Filter> = key_in(held, key, &seeds)?.into_iter().collect();
            if let Some(window) = window
                && let Some(range) = time_range(held, table, window, &seeds)?
            {
                filters.push(range);
            }
            // A table whose time the run derives, of a source answering
            // `neighbors`: its rows for the seeds' keys asked as such, the
            // time read on them, and the windows and limits applied here;
            // else the rows a scan for the keys returns. A built-in SQL
            // source applies no key filter in a scan, so a scan would read
            // every entity's rows where the seeds are a few of them.
            let native = match derived {
                Some(time) if capabilities.optional.contains(&OptionalRequest::Neighbors) => {
                    let bound = native_negative
                        .then(|| per_seed.as_ref().zip(order.as_ref()))
                        .flatten();
                    Some(neighbors_of(
                        held,
                        time,
                        table,
                        key,
                        unique(&asked),
                        &seeds,
                        bound,
                    )?)
                }
                _ => None,
            };
            stream_neighbors(held, unique(&asked), filters, &seeds, limit, native).await
        }
        DataRequest::Lookup {
            table,
            key,
            columns,
            ..
        } => {
            named(request, "columns", columns)?;
            let seeds = seeds_of(held, seeds)?;
            let mut asked = key.clone();
            asked.extend(columns.iter().cloned());
            let filters = key_in(held, key, &seeds)?.into_iter().collect();
            let batches = batch_rows(request, &seeds)?;
            // Batch -> first match in original seed/scan order and exact
            // multiplicity. No vector of all matching pairs is constructed.
            let mut matches: BTreeMap<Vec<u8>, (u32, u64, Scanned, i64)> = BTreeMap::new();
            let mut offset = 0u64;
            let mut empty = None;
            held.reduce(table, unique(&asked), filters, None, |held, scanned| {
                if empty.is_none() {
                    empty = Some(scanned.empty());
                }
                visit_joined(request, &scanned, key, &seeds, |seed, row| {
                    let batch = batches.row(seed as usize).as_ref().to_vec();
                    let ordinal = offset + u64::from(row);
                    match matches.get_mut(&batch) {
                        Some((first_seed, first_row, first, count)) => {
                            *count = count
                                .checked_add(1)
                                .ok_or_else(|| internal("a lookup's match count is too large"))?;
                            if (seed, ordinal) < (*first_seed, *first_row) {
                                held.bytes = held
                                    .bytes
                                    .saturating_sub(crate::memory::batch_bytes(&first.batch)?);
                                *first = scanned.one(row)?;
                                held.hold(&first.batch)?;
                                *first_seed = seed;
                                *first_row = ordinal;
                            }
                        }
                        None => {
                            let first = scanned.one(row)?;
                            held.reserve(batch.len() as u64 + 128)?;
                            held.hold(&first.batch)?;
                            matches.insert(batch, (seed, ordinal, first, 1));
                        }
                    }
                    Ok(())
                })?;
                offset += scanned.batch.num_rows() as u64;
                Ok(())
            })
            .await?;
            let mut found: Vec<_> = matches.into_values().collect();
            found.sort_by_key(|(seed, row, _, _)| (*seed, *row));
            let counts: Vec<i64> = found.iter().map(|(_, _, _, count)| *count).collect();
            let pairs: Vec<_> = found
                .iter()
                .enumerate()
                .map(|(at, (seed, _, _, _))| (*seed, position(at)))
                .collect();
            let scanned = combine(found.into_iter().map(|(_, _, row, _)| row).collect(), empty)?;
            let mut out = Out::default();
            out.batch(&seeds, &pairs)?;
            out.push(
                Field::new(MATCHES_COLUMN, DataType::Int64, false),
                Field::new(MATCHES_COLUMN, DataType::Int64, false),
                Arc::new(Int64Array::from(counts)),
            );
            let rows: Vec<u32> = pairs.iter().map(|&(_, row)| row).collect();
            out.project(&scanned, columns, &rows)?;
            held.finish(out)
        }
        DataRequest::CountRows { table, filters } => {
            // The columns the filters read, or, with none, the table's
            // first: a scan names some.
            let mut columns: Vec<String> = vec![];
            for filter in filters {
                columns.extend(filter.columns().into_iter().map(str::to_owned));
            }
            if columns.is_empty() {
                columns.push(first_column(held, table).await?);
            }
            let mut count = 0usize;
            held.reduce(
                table,
                unique(&columns),
                filters.clone(),
                None,
                |_, scanned| {
                    count += scanned.batch.num_rows();
                    Ok(())
                },
            )
            .await?;
            let mut out = Out::default();
            out.push_count("rows", count);
            held.finish(out)
        }
        DataRequest::Describe { .. } | DataRequest::Scan { .. } => {
            Err(internal("a request every provider answers reached the fallback").into())
        }
        DataRequest::PathTotals { .. } => {
            Err(internal("a join path read reached the fallback").into())
        }
    }
}

/// A row chosen by its canonical encoded order. Copies hold only one row,
/// never a slice retaining a source page.
struct Picked {
    key: Vec<u8>,
    row: Scanned,
}

impl Picked {
    fn bytes(&self) -> Result<u64, CoreError> {
        Ok((self.key.len() as u64)
            .saturating_add(crate::memory::batch_bytes(&self.row.batch)?)
            .saturating_add(64))
    }
}

/// A lexicographic pivot between two distinct encoded rows. Choosing the
/// midpoint at the first different byte bounds progress by key width,
/// including prefix keys and adjacent byte values.
fn midpoint(low: &[u8], high: &[u8]) -> Vec<u8> {
    let width = low.len().max(high.len());
    let mut sum = vec![0u8; width + 1];
    let mut carry = 0u16;
    for at in (0..width).rev() {
        let value = u16::from(low.get(at).copied().unwrap_or(0))
            + u16::from(high.get(at).copied().unwrap_or(0))
            + carry;
        sum[at + 1] = value as u8;
        carry = value >> 8;
    }
    sum[0] = carry as u8;
    let mut remainder = 0u16;
    for byte in &mut sum {
        let value = remainder * 256 + u16::from(*byte);
        *byte = (value / 2) as u8;
        remainder = value % 2;
    }
    let pivot = sum[1..].to_vec();
    if pivot.as_slice() <= low || pivot.as_slice() >= high {
        high.to_vec()
    } else {
        pivot
    }
}

// An ordered prefix narrows a rank without retaining its row. Equal
// prefixes still need the full Arrow ordering, including duplicate rows.
type Prefix = [u8; 16];

fn prefix(key: &[u8]) -> Prefix {
    let mut bytes = Prefix::default();
    let len = key.len().min(bytes.len());
    bytes[..len].copy_from_slice(&key[..len]);
    bytes
}

/// Keep only the first and last row in a partition. A singleton needs
/// just one copy. Several sampled ranks can share the same bounds.
#[derive(Default)]
struct Bucket {
    count: usize,
    low: Option<Arc<Picked>>,
    high: Option<Arc<Picked>>,
}

impl Bucket {
    fn include(
        &mut self,
        held: &mut Held<'_>,
        scanned: &Scanned,
        rows: &Rows,
        at: usize,
    ) -> Result<(), CoreError> {
        let row = rows.row(at);
        let key = row.as_ref();
        let slot = match &self.low {
            None => &mut self.low,
            Some(low) if key < low.key.as_slice() => {
                if self.high.is_none() {
                    self.high = self.low.take();
                }
                &mut self.low
            }
            Some(low) if key > self.high.as_ref().unwrap_or(low).key.as_slice() => &mut self.high,
            _ => return Ok(()),
        };
        if let Some(old) = slot.take() {
            held.bytes -= old.bytes()?;
        }
        let picked = Picked {
            key: key.to_vec(),
            row: scanned.one(position(at))?,
        };
        held.reserve(picked.bytes()?)?;
        *slot = Some(Arc::new(picked));
        Ok(())
    }

    // Copy at most two rows per page even for sorted input.
    fn include_page(
        &mut self,
        held: &mut Held<'_>,
        scanned: &Scanned,
        rows: &Rows,
    ) -> Result<(), CoreError> {
        let count = scanned.batch.num_rows();
        if count == 0 {
            return Ok(());
        }
        let mut low = 0;
        let mut high = 0;
        for at in 1..count {
            if rows.row(at) < rows.row(low) {
                low = at;
            }
            if rows.row(at) > rows.row(high) {
                high = at;
            }
        }
        self.include(held, scanned, rows, low)?;
        if high != low {
            self.include(held, scanned, rows, high)?;
        }
        self.count += count;
        Ok(())
    }

    fn bounds(&self) -> Option<(&Arc<Picked>, &Arc<Picked>)> {
        let low = self.low.as_ref()?;
        Some((low, self.high.as_ref().unwrap_or(low)))
    }
}

fn prefix_bytes(capacity: usize) -> u64 {
    (capacity as u64).saturating_mul(size_of::<Prefix>() as u64)
}

/// Keep the optional index small enough to coexist with the rank
/// permutation and the live page. Drop it if either needs the space.
fn index_page(
    held: &mut Held<'_>,
    prefixes: &mut Option<Vec<Prefix>>,
    rows: &Rows,
) -> Result<(), CoreError> {
    let Some(index) = prefixes else { return Ok(()) };
    let count = index.len() + rows.num_rows();
    if count > index.capacity() {
        let limit = usize_of(held.limits.max_bytes / 4) / size_of::<Prefix>();
        let next = count.next_power_of_two().min(limit);
        let current = prefix_bytes(index.capacity());
        if next < count || prefix_bytes(next) > held.limits.max_bytes - held.bytes {
            held.bytes -= current;
            *prefixes = None;
            return Ok(());
        }
        held.reserve(prefix_bytes(next) - current)?;
        index.reserve_exact(next - index.len());
    }
    index.extend(rows.iter().map(|row| prefix(row.as_ref())));
    Ok(())
}

struct Selection {
    rank: usize,
    low: Arc<Picked>,
    high: Arc<Picked>,
}

fn draw_ranks(
    held: &mut Held<'_>,
    base: u64,
    range: Bucket,
    mut prefixes: Option<Vec<Prefix>>,
    n: u64,
    seed: u128,
) -> Result<(Vec<Selection>, Option<Vec<Prefix>>), CoreError> {
    let total = range.count;
    let permutation_bytes = (total as u64).saturating_mul(size_of::<usize>() as u64);
    let selected = total.min(usize_of(n));
    let index_bytes = prefixes.as_ref().map_or(0, |p| prefix_bytes(p.capacity()));
    let indexed_work = permutation_bytes.saturating_add(prefix_bytes(selected));
    if range
        .bounds()
        .is_none_or(|(low, high)| prefix(&low.key) == prefix(&high.key))
        || indexed_work > held.limits.max_bytes - held.bytes
    {
        prefixes = None;
        held.bytes -= index_bytes;
    }
    held.reserve(permutation_bytes)?;
    let mut drawn: Vec<usize> = (0..total).collect();
    default_rng(&Entropy::from_u128(seed)).shuffle(&mut drawn);
    drawn.truncate(usize_of(n));
    drawn.shrink_to_fit();
    let indexed = prefixes.map(|mut index| {
        index.sort_unstable();
        let mut keys: Vec<Prefix> = drawn.iter().map(|&rank| index[rank]).collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    });
    let rank_bytes = (selected as u64).saturating_mul(size_of::<Selection>() as u64);
    held.bytes = base;
    held.reserve(rank_bytes)?;
    let drawn_bytes = (drawn.capacity() * size_of::<usize>()) as u64;
    held.reserve(drawn_bytes)?;
    if let Some(keys) = &indexed {
        held.reserve(prefix_bytes(keys.capacity()))?;
    }
    let mut selections = Vec::with_capacity(selected);
    if let Some((low, high)) = range.bounds() {
        held.reserve(low.bytes()?)?;
        if Arc::ptr_eq(low, high) {
            // No more passes. Combining equal rows expands them back to
            // their full multiplicity, even though they share one bound.
            held.reserve(
                crate::memory::batch_bytes(&low.row.batch)?.saturating_mul(selected as u64),
            )?;
        } else {
            held.reserve(high.bytes()?)?;
        }
        for rank in drawn {
            selections.push(Selection {
                rank,
                low: Arc::clone(low),
                high: Arc::clone(high),
            });
        }
    }
    held.bytes -= drawn_bytes;
    Ok((selections, indexed))
}

/// Preserve the registered sorted-row PCG permutation. Count the rows and
/// index short prefixes when space permits. A second scan can then locate
/// distinct prefixes exactly. Resolve ties and low-memory draws by pivots.
async fn stream_sample(
    held: &mut Held<'_>,
    table: &Relation,
    columns: &[String],
    filters: &[Filter],
    n: u64,
    seed: u128,
) -> Result<ArrowData, Failed> {
    let request = held.request;
    let projected = unique(columns);
    // Hosts consume attachments once; every sample pass gets fresh handles.
    let mut filter_keys = BTreeMap::new();
    for id in request.key_sets() {
        let data = held.asker.taken(id)?;
        for batch in &data.batches {
            held.hold(batch)?;
        }
        filter_keys.insert(id, data);
    }
    let sample_asker = held.asker.clone();
    let fresh_filters = || -> Result<Vec<Filter>, CoreError> {
        let mut scan = DataRequest::Scan {
            table: table.clone(),
            columns: projected.clone(),
            filters: filters.to_vec(),
            limit: None,
        };
        let mut renamed = BTreeMap::new();
        for (id, data) in &filter_keys {
            renamed.insert(
                *id,
                sample_asker.attach(crate::run::Attachment::Arrow(data.clone()))?,
            );
        }
        scan.rename_attachments(&renamed);
        let DataRequest::Scan { filters, .. } = scan else {
            unreachable!()
        };
        Ok(filters)
    };
    let base = held.bytes;
    let mut empty = None;
    let mut prefixes = Some(Vec::<Prefix>::new());
    let range = loop {
        let mut range = Bucket::default();
        let read = held
            .reduce(
                table,
                projected.clone(),
                fresh_filters()?,
                None,
                |held, scanned| {
                    if empty.is_none() {
                        empty = Some(scanned.empty());
                    }
                    let rows = ordered_rows(request, "columns", &scanned.columns(&projected)?)?;
                    range.include_page(held, &scanned, &rows)?;
                    index_page(held, &mut prefixes, &rows)
                },
            )
            .await;
        // A later, larger page can displace the optional index. Retry only
        // that local byte refusal, never a source failure or a row limit.
        if matches!(&read, Err(Failed::Core(e)) if e.sentence == Sentence::FallbackLimit
            && e.fields.get("limit") == Some(&Detail::text("max_bytes")))
            && prefixes.as_ref().is_some_and(|p| !p.is_empty())
        {
            prefixes = None;
            held.bytes = base;
            continue;
        }
        read?;
        break range;
    };
    let total = range.count;
    let (mut selections, mut indexed) = draw_ranks(held, base, range, prefixes, n, seed)?;
    let changed = || {
        refused(
            request,
            "table",
            "the source changed while locating sampled ranks",
        )
    };
    while selections.iter().any(|s| s.low.key != s.high.key) {
        let keys = indexed.take();
        let mut pivots = Vec::new();
        let size = if let Some(keys) = &keys {
            2 * keys.len() + 1
        } else {
            for s in &selections {
                if s.low.key != s.high.key {
                    let pivot = midpoint(&s.low.key, &s.high.key);
                    held.reserve((pivot.len() + size_of::<Vec<u8>>()) as u64)?;
                    pivots.push(pivot);
                }
            }
            pivots.sort_unstable();
            pivots.dedup();
            pivots.len() + 1
        };
        held.reserve((size * size_of::<Bucket>()) as u64)?;
        let mut buckets: Vec<Bucket> = (0..size).map(|_| Bucket::default()).collect();
        held.reduce(
            table,
            projected.clone(),
            fresh_filters()?,
            None,
            |held, scanned| {
                let rows = ordered_rows(request, "columns", &scanned.columns(&projected)?)?;
                for (at, row) in rows.iter().enumerate() {
                    let key = row.as_ref();
                    let bucket = if let Some(keys) = &keys {
                        // Odd buckets hold selected prefixes. Even buckets
                        // only count intervening rows to check each rank.
                        match keys.binary_search(&prefix(key)) {
                            Ok(i) => 2 * i + 1,
                            Err(i) => {
                                buckets[2 * i].count += 1;
                                continue;
                            }
                        }
                    } else {
                        pivots.partition_point(|pivot| pivot.as_slice() <= key)
                    };
                    buckets[bucket].count += 1;
                    buckets[bucket].include(held, &scanned, &rows, at)?;
                }
                Ok(())
            },
        )
        .await?;
        let mut count = 0;
        for bucket in &mut buckets {
            count += bucket.count;
            bucket.count = count;
        }
        if count != total {
            return Err(changed().into());
        }
        for s in &mut selections {
            if s.low.key == s.high.key {
                continue;
            }
            let bucket = &buckets[buckets.partition_point(|b| b.count <= s.rank)];
            let (low, high) = bucket.bounds().ok_or_else(changed)?;
            // Earlier pivots can be absent from this pass. Intersect
            // its bounds with the interval already proved for this rank.
            if low.key > s.high.key
                || high.key < s.low.key
                || (keys.is_none() && low.key <= s.low.key && high.key >= s.high.key)
            {
                return Err(changed().into());
            }
            if low.key > s.low.key {
                s.low = Arc::clone(low);
            }
            if s.low.key == high.key {
                s.high = Arc::clone(&s.low);
            } else if high.key < s.high.key {
                s.high = Arc::clone(high);
            }
        }
        held.bytes = base + std::mem::size_of_val(selections.as_slice()) as u64;
        for s in &selections {
            held.reserve(s.low.bytes()?)?;
            if !Arc::ptr_eq(&s.low, &s.high) {
                held.reserve(s.high.bytes()?)?;
            }
        }
    }
    let scanned = combine(
        selections
            .into_iter()
            .map(|selection| selection.low.row.clone())
            .collect(),
        empty,
    )?;
    let mut out = Out::default();
    out.project(
        &scanned,
        columns,
        &(0..scanned.batch.num_rows())
            .map(position)
            .collect::<Vec<_>>(),
    )?;
    held.finish(out)
}

/// A bounded neighbor result. Per-batch top-k state is independent of
/// how many source rows or matching seed/row pairs were discarded.
async fn stream_neighbors(
    held: &mut Held<'_>,
    asked: Vec<String>,
    filters: Vec<Filter>,
    seeds: &RecordBatch,
    limit: Option<u64>,
    native: Option<NativeNeighbors>,
) -> Result<ArrowData, Failed> {
    let request = held.request;
    let DataRequest::Neighbors {
        table,
        key,
        columns,
        window,
        order,
        ..
    } = request
    else {
        return Err(internal("a neighbor reducer received another request").into());
    };
    let window = window.as_ref();
    let order = order.as_ref();
    let batches = batch_rows(request, seeds)?;
    let limited = limit.zip(order);
    type Rank = (Vec<u8>, u32, u64);
    // Many anchors may keep the same source row. Store its data once,
    // but charge every match since the final answer repeats it.
    struct SharedRow {
        matches: usize,
        row: Scanned,
        bytes: u64,
    }
    let mut rows: BTreeMap<u64, SharedRow> = BTreeMap::new();
    let mut groups: BTreeMap<Vec<u8>, BTreeMap<Rank, u64>> = BTreeMap::new();
    // Without a rank limit every match survives. Pack those rows once per
    // page, retaining one copy even when several seeds need the same row.
    let mut selected = Vec::new();
    let mut pairs = Vec::new();
    let mut retained = 0usize;
    let mut empty = None;
    let mut offset = 0u64;
    let (read, by_key) = native.map(|native| (native.read, native.by_key)).unzip();
    let consume = |held: &mut Held<'_>, scanned: Scanned| {
        if empty.is_none() {
            empty = Some(scanned.empty());
        }
        let times = window
            .map(|window| {
                held.times_ns(
                    "window",
                    scanned.batch.column(scanned.index(&window.column)?),
                )
            })
            .transpose()?;
        let mut bounds = Vec::new();
        if let Some(window) = window {
            for (bound, lower) in [(&window.lower, true), (&window.upper, false)] {
                if let Some(bound) = bound {
                    let values = seed_column(seeds, &bound.seed_column)?;
                    if values.data_type() != &DataType::Timestamp(TimeUnit::Nanosecond, None) {
                        return Err(internal(
                            "a window bound's seed column is not a timestamp[ns]",
                        ));
                    }
                    bounds.push((values, lower, bound.inclusive));
                }
            }
        }
        let ordering = if let Some((_, TieBreak(terms))) = limited {
            let mut arrays = Vec::new();
            let mut fields = Vec::new();
            for term in terms {
                let column = scanned.batch.column(scanned.index(&term.column)?);
                let values = if term.as_timestamp {
                    Arc::new(Decimal128Array::from(held.times_ns("order", column)?)) as ArrayRef
                } else {
                    compared(column)
                };
                fields.push(SortField::new_with_options(
                    values.data_type().clone(),
                    SortOptions {
                        descending: term.descending,
                        nulls_first: !term.nulls_last,
                    },
                ));
                arrays.push(values);
            }
            let converter = RowConverter::new(fields).map_err(|_| unordered(request, "order"))?;
            Some(convert(request, "order", &converter, &arrays)?)
        } else {
            None
        };
        let page_start = pairs.len();
        let fixed = fixed_row_bytes(&scanned.batch);
        let mut visit = |seed: u32, row: u32| {
            if let Some(times) = &times {
                let Some(time) = times[row as usize] else {
                    return Ok(());
                };
                for (values, lower, inclusive) in &bounds {
                    let values = values.as_primitive::<TimestampNanosecondType>();
                    if values.is_null(seed as usize) {
                        return Ok(());
                    }
                    let bound = i128::from(values.value(seed as usize));
                    let within = match (*lower, *inclusive) {
                        (true, true) => time >= bound,
                        (true, false) => time > bound,
                        (false, true) => time <= bound,
                        (false, false) => time < bound,
                    };
                    if !within {
                        return Ok(());
                    }
                }
            }
            if limited.is_some_and(|(limit, _)| limit == 0) {
                return Ok(());
            }
            let batch_row = batches.row(seed as usize);
            let batch = batch_row.as_ref();
            let Some((limit, _)) = limited else {
                // Charge every match before recording it, including repeats.
                let bytes = match fixed {
                    Some(bytes) => bytes,
                    None => crate::memory::batch_bytes(&scanned.batch.slice(row as usize, 1))?,
                };
                held.reserve(bytes.saturating_add(batch.len() as u64 + 128))?;
                pairs.push((seed, row));
                return Ok(());
            };
            let rank = (
                ordering
                    .as_ref()
                    .map_or_else(Vec::new, |rows| rows.row(row as usize).as_ref().to_vec()),
                seed,
                offset + u64::from(row),
            );
            let group = groups.entry(batch.to_vec()).or_default();
            if group.len() as u64 >= limit {
                if group
                    .last_key_value()
                    .is_some_and(|(last, _)| last <= &rank)
                {
                    return Ok(());
                }
                if let Some(((_, _, ordinal), bytes)) = group.pop_last() {
                    held.bytes = held.bytes.saturating_sub(bytes);
                    let old = rows
                        .get_mut(&ordinal)
                        .ok_or_else(|| internal("a retained neighbor is missing"))?;
                    old.matches -= 1;
                    if old.matches == 0 {
                        rows.remove(&ordinal);
                    }
                }
            }
            let kept = match rows.entry(rank.2) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let row = scanned.one(row)?;
                    let bytes = crate::memory::batch_bytes(&row.batch)?;
                    entry.insert(SharedRow {
                        matches: 0,
                        row,
                        bytes,
                    })
                }
            };
            kept.matches += 1;
            let bytes = kept
                .bytes
                .saturating_add(rank.0.len() as u64)
                .saturating_add(batch.len() as u64)
                .saturating_add(128);
            held.reserve(bytes)?;
            group.insert(rank, bytes);
            Ok(())
        };
        if let Some(by_key) = &by_key {
            let keys = crate::materialize::batches(&scanned.batch, by_key.len())?;
            for (row, key) in keys.into_iter().enumerate() {
                for &seed in &by_key[key] {
                    visit(seed, position(row))?;
                }
            }
        } else {
            visit_joined(request, &scanned, key, seeds, visit)?;
        }
        let page = &mut pairs[page_start..];
        if !page.is_empty() {
            let mut indices: Vec<_> = page.iter().map(|&(_, row)| row).collect();
            indices.sort_unstable();
            indices.dedup();
            for (_, row) in page {
                let at = indices.partition_point(|v| *v < *row);
                *row = position(retained + at);
            }
            retained += indices.len();
            selected.push(scanned.take(indices)?);
        }
        offset += scanned.batch.num_rows() as u64;
        Ok(())
    };
    match read {
        Some(ask) => held.reduce_ask(ask, Vec::new(), consume).await?,
        None => held.reduce(table, asked, filters, None, consume).await?,
    }
    if limited.is_none() {
        pairs.sort_unstable();
    } else {
        let mut positions = BTreeMap::new();
        for (ordinal, kept) in rows {
            positions.insert(ordinal, position(selected.len()));
            selected.push(kept.row);
        }
        pairs.extend(
            groups
                .into_values()
                .flat_map(BTreeMap::into_keys)
                .map(|(_, seed, ordinal)| (seed, positions[&ordinal])),
        );
    }
    let scanned = combine(selected, empty)?;
    let mut out = Out::default();
    out.batch(seeds, &pairs)?;
    out.project(
        &scanned,
        columns,
        &pairs.iter().map(|&(_, row)| row).collect::<Vec<_>>(),
    )?;
    held.finish(out)
}

/// The first column of `table`, as the provider's catalog lists it.
async fn first_column(held: &Held<'_>, table: &Relation) -> Result<String, Failed> {
    let request = DataRequest::Describe {
        tables: vec![table.clone()],
        part: DescribePart::Columns,
    };
    let data = match held.asker.fetch(request.clone())?.await {
        Reply::Fetch(FetchResult::Data(data)) => data,
        Reply::Fetch(FetchResult::Error(error)) => return Err(Failed::Provider(error)),
        _ => {
            return Err(internal("a describe the fallback asked is not answered with data").into());
        }
    };
    match held.asker.read(&request, &data)? {
        CatalogAnswer::Columns(columns) => columns
            .into_iter()
            .next()
            .map(|column| column.name)
            .ok_or_else(|| {
                not_kept(
                    Sentence::FallbackNoColumn,
                    held.request,
                    "table",
                    "the table has no column to count rows by",
                )
                .into()
            }),
        _ => Err(internal("a describe of columns answered another part").into()),
    }
}

/// Whether a provider declaring the value filters `declared` applies
/// `filter` in a scan: a not-null filter always; a key filter where it
/// declares `in`, and a time range where it declares `compare`, the
/// conditions they are; a value filter where it declares its kind. A
/// source of its own written to apply only what it declares, such as a
/// not-null filter alone, so still reads every scan it is sent.
fn applied_by(filter: &Filter, declared: &BTreeSet<FilterKind>) -> bool {
    match filter {
        Filter::KeyIn { .. } => declared.contains(&FilterKind::In),
        Filter::TimeRange { .. } => declared.contains(&FilterKind::Compare),
        other => other.taken_by(declared),
    }
}

/// The scan's filter to the rows whose `key` one of `seeds` holds, so a
/// scan for a few keys returns their rows, not the whole table; none
/// where the provider does not apply it ([`applied_by`]), which then
/// scans the whole table. [`visit_joined`] still pairs each row with its seeds.
/// A key set past the provider's keys per request is asked in parts.
fn key_in(
    held: &Held<'_>,
    key: &[String],
    seeds: &RecordBatch,
) -> Result<Option<Filter>, CoreError> {
    if !held.asker.capabilities()?.filters.contains(&FilterKind::In) {
        return Ok(None);
    }
    let names = seed_key_columns(key.len());
    let mut fields = Vec::with_capacity(key.len());
    let mut arrays = Vec::with_capacity(key.len());
    for (column, name) in key.iter().zip(&names) {
        let array = seed_column(seeds, name)?;
        fields.push(Field::new(column, array.data_type().clone(), true));
        arrays.push(array);
    }
    let keys = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
        .map_err(|_| internal("the seeds' keys do not make one batch"))?;
    Ok(Some(Filter::KeyIn {
        columns: key.to_vec(),
        keys: crate::materialize::key_set(held.asker, keys)?,
    }))
}

/// A day, in nanoseconds: how far a scan's time range is widened past the
/// seeds' bounds, so a date column, or a timestamp the source holds in a
/// zone, compares on the safe side ([`within`] keeps each seed's rows
/// exactly).
const DAY_NS: i64 = 86_400_000_000_000;

/// The scan's filter to the rows whose window column is within the
/// widest of `seeds`' windows, widened by a day each way; always for a
/// table whose time the run derives, else none where the
/// provider does not apply it ([`applied_by`]), where both bounds are
/// open, or where the column may hold its times as text, which a time
/// range does not compare: where the source declares a reading of text
/// times and the column's declared type names no time or date.
fn time_range(
    held: &Held<'_>,
    table: &Relation,
    window: &Window,
    seeds: &RecordBatch,
) -> Result<Option<Filter>, CoreError> {
    // A time the run derives is a timestamp the run compares itself
    // (`materialize::derived`).
    let derived = held.asker.derives(table);
    if !derived
        && !held
            .asker
            .capabilities()?
            .filters
            .contains(&FilterKind::Compare)
    {
        return Ok(None);
    }
    let timed = window.source_type.as_deref().is_some_and(|declared| {
        let declared = declared.to_ascii_lowercase();
        declared.contains("timestamp") || declared.contains("date")
    });
    if !derived && held.asker.capabilities()?.text_times.is_some() && !timed {
        return Ok(None);
    }
    let widest = |bound: &Option<SeedBound>, lower: bool| -> Result<Option<i64>, CoreError> {
        let Some(bound) = bound else { return Ok(None) };
        let column = seed_column(seeds, &bound.seed_column)?;
        let DataType::Timestamp(TimeUnit::Nanosecond, None) = column.data_type() else {
            return Err(internal(
                "a window bound's seed column is not a timestamp[ns]",
            ));
        };
        let values = column.as_primitive::<TimestampNanosecondType>();
        Ok(if lower {
            values
                .iter()
                .flatten()
                .min()
                .map(|at| at.saturating_sub(DAY_NS))
        } else {
            values
                .iter()
                .flatten()
                .max()
                .map(|at| at.saturating_add(DAY_NS))
        })
    };
    let bound = |at: i64| Bound {
        value: Scalar::Timestamp {
            unit: Unit::Ns,
            zone: None,
            value: at,
        },
        inclusive: true,
    };
    let lower = widest(&window.lower, true)?;
    let upper = widest(&window.upper, false)?;
    if lower.is_none() && upper.is_none() {
        return Ok(None);
    }
    Ok(Some(Filter::TimeRange {
        column: window.column.clone(),
        lower: lower.map(bound),
        upper: upper.map(bound),
    }))
}

struct NativeNeighbors {
    read: Ask,
    /// Original seed positions for each batch in the unwindowed read.
    by_key: Vec<Vec<u32>>,
}

/// The source sees no bounds on this read. Ask once per exact key, then
/// apply every original seed's window and limit independently in the reducer.
fn distinct_seeds(
    request: &DataRequest,
    seeds: &RecordBatch,
    width: usize,
) -> Result<(RecordBatch, Vec<Vec<u32>>), CoreError> {
    let names = seed_key_columns(width);
    let columns = names
        .iter()
        .map(|name| seed_column(seeds, name))
        .collect::<Result<Vec<_>, _>>()?;
    let keys = ordered_rows(request, "seeds", &columns)?;
    let mut first = Vec::new();
    let mut by_key: Vec<Vec<u32>> = Vec::new();
    let mut indices = BTreeMap::new();
    for row in 0..seeds.num_rows() {
        let index = *indices.entry(keys.row(row)).or_insert_with(|| {
            first.push(position(row));
            by_key.push(Vec::new());
            by_key.len() - 1
        });
        by_key[index].push(position(row));
    }
    // The source reads unbounded history. Bounds belong to the original
    // seeds, and different cutoffs can share one key.
    let first = UInt32Array::from(first);
    let mut fields = Vec::with_capacity(width + 1);
    let mut distinct = Vec::with_capacity(width + 1);
    for (name, column) in names.iter().zip(columns) {
        let field = seeds
            .schema_ref()
            .field_with_name(name)
            .map_err(|_| internal("neighbor seeds have no key"))?;
        fields.push(field.clone());
        distinct.push(
            take(column.as_ref(), &first, None)
                .map_err(|_| internal("distinct neighbor keys cannot be taken"))?,
        );
    }
    fields.push(Field::new(SEED_BATCH, DataType::Int64, false));
    distinct.push(Arc::new(Int64Array::from_iter_values(
        0..first.len() as i64,
    )));
    let distinct = RecordBatch::try_new(Arc::new(Schema::new(fields)), distinct)
        .map_err(|_| internal("distinct neighbor batches do not align"))?;
    Ok((distinct, by_key))
}

fn neighbors_of(
    held: &mut Held<'_>,
    time: Arc<crate::materialize::derived::DerivedTime>,
    table: &Relation,
    key: &[String],
    asked: Vec<String>,
    seeds: &RecordBatch,
    native_bound: Option<(&NeighborLimit, &TieBreak)>,
) -> Result<NativeNeighbors, Failed> {
    let (seeds, by_key) = distinct_seeds(held.request, seeds, key.len())?;
    let mut columns: Vec<String> = asked
        .into_iter()
        .filter(|c| c != time.column() && !key.contains(c))
        .collect();
    columns.push(time.raw().to_owned());
    let columns = unique(&columns);
    // Preserve native validation (including integral real spellings and
    // rejection of nonintegral or overflowing limits). These bounds keep
    // every row when accepted, so parsing and window filtering stay here.
    let (per_seed, order) = match native_bound {
        Some((limit, order)) => {
            let mut order = order.clone();
            for term in &mut order.0 {
                if term.column == time.column() {
                    term.column = time.raw().to_owned();
                }
            }
            (Some(limit.clone()), Some(order))
        }
        None => (None, None),
    };
    let budget = Budget {
        rows: held.limits.max_rows,
        bytes: held.limits.max_bytes.saturating_sub(held.bytes),
        copies: 2,
        per_row: 64,
        past_rows: over(held.request, "max_rows", held.limits.max_rows),
        past_bytes: over(held.request, "max_bytes", held.limits.max_bytes),
    };
    let request = DataRequest::Neighbors {
        table: table.clone(),
        key: key.to_vec(),
        columns,
        seeds: crate::materialize::key_set(held.asker, seeds.clone())?,
        window: None,
        per_seed,
        order,
    };
    let inner = held.asker.fetch_within(request.clone(), budget.clone())?;
    let asker = held.asker.clone();
    let key = key.to_vec();
    let context = Arc::new(Mutex::new(None));
    let read = held.asker.map_pages(
        inner,
        budget,
        time.page_mode(&asker)?,
        move |data, page_budget| {
            let limits = asker.fallback_limits();
            let allowance = limits.as_ref().map_or(0, |limits| {
                limits.max_bytes.saturating_sub(page_budget.bytes)
            });
            let asker = asker.with_retained_memory(allowance);
            let time = Arc::clone(&time);
            let seeds = seeds.clone();
            let key = key.clone();
            let mut request = request.clone();
            let context = Arc::clone(&context);
            Box::pin(async move {
                let mapped: Result<Reply, CoreError> = async {
                    let batch = concat_batches(&data.schema, &data.batches)
                        .map_err(|_| internal("a neighbors read's page does not make one batch"))?;
                    let batches = crate::materialize::batches(&batch, seeds.num_rows())?;
                    // The answer names each row's seed by its batch; the keys, which the
                    // answer leaves out, are the seed's.
                    let indices = UInt32Array::from_iter_values(batches.into_iter().map(position));
                    let raw_bytes = crate::memory::batch_bytes(&batch)?;
                    let retained = raw_bytes
                        .saturating_mul(2)
                        .saturating_add((batch.num_rows() as u64).saturating_mul(64));
                    let rows = time
                        .derive_page(
                            &asker.with_retained_memory(retained),
                            &batch,
                            || {
                                // A text context replays this logical answer,
                                // whose original seed attachment was consumed.
                                if let DataRequest::Neighbors { seeds: replay, .. } = &mut request {
                                    *replay = crate::materialize::key_set(&asker, seeds.clone())?;
                                }
                                Ok(request)
                            },
                            &context,
                        )
                        .await?;
                    let mut fields: Vec<Field> = rows
                        .schema()
                        .fields()
                        .iter()
                        .map(|f| f.as_ref().clone())
                        .collect();
                    let mut arrays = rows.columns().to_vec();
                    for (column, name) in key.iter().zip(seed_key_columns(key.len())) {
                        let values = take(seed_column(&seeds, &name)?.as_ref(), &indices, None)
                            .map_err(|_| internal("a seed's key could not be taken"))?;
                        fields.push(Field::new(column, values.data_type().clone(), true));
                        arrays.push(values);
                    }
                    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
                        .map_err(|_| {
                            internal("a neighbors read's keys do not align with its rows")
                        })?;
                    Ok(Reply::Fetch(FetchResult::Data(ArrowData::new(
                        batch.schema(),
                        vec![batch],
                    ))))
                }
                .await;
                (
                    mapped.unwrap_or_else(|error| Reply::Fetch(FetchResult::Refused(error))),
                    false,
                )
            })
        },
    );
    Ok(NativeNeighbors { read, by_key })
}

/// A request's seeds, as one batch, held against the byte limit.
fn seeds_of(held: &mut Held<'_>, seeds: Option<ArrowData>) -> Result<RecordBatch, CoreError> {
    let seeds =
        seeds.ok_or_else(|| internal("a request with seeds reached the fallback without them"))?;
    let batch = concat_batches(&seeds.schema, &seeds.batches)
        .map_err(|_| internal("the seeds do not make one batch"))?;
    held.hold(&batch)?;
    held.reserve(row_work(&batch)?)?;
    Ok(batch)
}

/// Without validity buffers or variable-width columns, every one-row
/// slice costs exactly the sum of its physical widths.
fn fixed_row_bytes(batch: &RecordBatch) -> Option<u64> {
    batch.columns().iter().try_fold(0u64, |bytes, column| {
        if column.nulls().is_some() {
            return None;
        }
        Some(bytes.saturating_add(column.data_type().primitive_width()? as u64))
    })
}

/// Conservative live workspace for row encoding, safe numeric key widening,
/// time vectors and a page's join index. Measuring each logical row includes
/// repeated dictionary values rather than only the shared dictionary buffer.
fn row_work(batch: &RecordBatch) -> Result<u64, CoreError> {
    let expanded = match fixed_row_bytes(batch) {
        Some(bytes) => bytes.saturating_mul(batch.num_rows() as u64),
        None => (0..batch.num_rows()).try_fold(0u64, |bytes, at| {
            Ok::<_, CoreError>(
                bytes.saturating_add(crate::memory::batch_bytes(&batch.slice(at, 1))?),
            )
        })?,
    };
    Ok(expanded.saturating_mul(2).saturating_add(
        (batch.num_rows() as u64).saturating_mul(16 * batch.num_columns() as u64 + 24),
    ))
}

/// Each seed's row and each row of `scanned` holding its key, every part
/// of it present and equal, seed by seed, the scan's order within each:
/// the join of `neighbors` and `lookup`. A key is joined only to seed
/// columns of its own type, compared by value as the row format holds it.
///
/// Visit matches without allocating the Cartesian product of repeated seeds
/// and repeated source keys. Only the current page's key index is retained.
fn visit_joined(
    request: &DataRequest,
    scanned: &Scanned,
    key: &[String],
    seeds: &RecordBatch,
    mut visit: impl FnMut(u32, u32) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    let table = scanned.columns(key)?;
    let seed = seed_key_columns(key.len())
        .iter()
        .map(|name| seed_column(seeds, name))
        .collect::<Result<Vec<_>, _>>()?;
    let mut table = table;
    let mut seed = seed;
    for (t, s) in table.iter_mut().zip(seed.iter_mut()) {
        if t.data_type() == s.data_type() {
            continue;
        }
        // Integers of two widths, compared as the exact integers they are.
        if let (Some(widened_t), Some(widened_s)) = (integers(t), integers(s)) {
            *t = widened_t;
            *s = widened_s;
            continue;
        }
        // Numbers of two kinds (a float key to an integer one), compared as
        // the one key codec writes them, so `3.0` meets `3` and a NaN meets
        // nothing (`composite-key-fixes.md`, B23).
        if numeric(t.data_type()) && numeric(s.data_type()) {
            *t = Arc::new(sdm_engine::fold::key_values(t)?);
            *s = Arc::new(sdm_engine::fold::key_values(s)?);
            continue;
        }
        // Times of two kinds (a date key to the timestamps a table of dates
        // is read as, or two units), compared as the instants they are, a
        // date at its midnight, as the one key codec writes them.
        if time(t.data_type()) && time(s.data_type()) {
            *t = Arc::new(sdm_engine::fold::key_values(t)?);
            *s = Arc::new(sdm_engine::fold::key_values(s)?);
            continue;
        }
        {
            return Err(not_kept(
                Sentence::FallbackSeedTypes,
                request,
                "seeds",
                "the in-memory fallback joins a key only to seeds of its own type, numbers to numbers or times to times",
            ));
        }
    }
    let table: Vec<ArrayRef> = table.iter().map(compared).collect();
    let seed: Vec<ArrayRef> = seed.iter().map(compared).collect();
    let converter = converter(request, "key", &table)?;
    let table_rows = convert(request, "key", &converter, &table)?;
    let seed_rows = convert(request, "key", &converter, &seed)?;
    let table_present = all_valid(&table);
    let seed_present = all_valid(&seed);
    let mut holding: BTreeMap<_, Vec<u32>> = BTreeMap::new();
    for row in (0..scanned.batch.num_rows()).filter(|&row| holds(&table_present, row)) {
        holding
            .entry(table_rows.row(row))
            .or_default()
            .push(position(row));
    }
    for at in (0..seeds.num_rows()).filter(|&at| holds(&seed_present, at)) {
        if let Some(rows) = holding.get(&seed_rows.row(at)) {
            for &row in rows {
                visit(position(at), row)?;
            }
        }
    }
    Ok(())
}

/// Whether `data_type` holds times: dates or timestamps.
fn time(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _)
    )
}

/// Whether `data_type` holds numbers: integers, floats or decimals.
fn numeric(data_type: &DataType) -> bool {
    data_type.is_integer()
        || data_type.is_floating()
        || matches!(data_type, DataType::Decimal128(..))
}

/// An integer column (of any width, signed or not, or a decimal of scale
/// 0) as the `decimal128(38, 0)` of its exact values; `None` for any other.
fn integers(array: &ArrayRef) -> Option<ArrayRef> {
    use arrow_array::types::{
        Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    };
    macro_rules! exact {
        ($t:ty) => {
            array
                .as_primitive::<$t>()
                .iter()
                .map(|v| v.map(i128::from))
                .collect::<Decimal128Array>()
        };
    }
    let values = match array.data_type() {
        DataType::Int8 => exact!(Int8Type),
        DataType::Int16 => exact!(Int16Type),
        DataType::Int32 => exact!(Int32Type),
        DataType::Int64 => exact!(Int64Type),
        DataType::UInt8 => exact!(UInt8Type),
        DataType::UInt16 => exact!(UInt16Type),
        DataType::UInt32 => exact!(UInt32Type),
        DataType::UInt64 => exact!(UInt64Type),
        DataType::Decimal128(_, 0) => array
            .as_primitive::<arrow_array::types::Decimal128Type>()
            .iter()
            .collect::<Decimal128Array>(),
        _ => return None,
    };
    Some(Arc::new(values.with_precision_and_scale(38, 0).ok()?))
}

/// The row format of each seed's batch position, to group by.
fn batch_rows(request: &DataRequest, seeds: &RecordBatch) -> Result<Rows, CoreError> {
    let batch = [seed_column(seeds, SEED_BATCH)?];
    let converter = converter(request, "seeds", &batch)?;
    convert(request, "seeds", &converter, &batch)
}

/// The seed column `name`; the request's check already holds its presence.
fn seed_column(seeds: &RecordBatch, name: &str) -> Result<ArrayRef, CoreError> {
    seeds
        .column_by_name(name)
        .cloned()
        .ok_or_else(|| internal("the seeds lack a column the request names"))
}

/// Exact cross-page key state. Encoded keys, rather than source rows, are
/// retained and charged to the declared byte limit, including tree entries.
#[derive(Default)]
struct KeyCount {
    total: usize,
    distinct: usize,
    missing: usize,
    seen: BTreeSet<Vec<u8>>,
    key_bytes: u64,
    example: Option<ArrowData>,
}

pub(crate) struct KeySummary {
    total: usize,
    distinct: usize,
    missing: usize,
    pub(crate) example: Option<ArrowData>,
}

impl KeyCount {
    fn summary(self) -> KeySummary {
        KeySummary {
            total: self.total,
            distinct: self.distinct,
            missing: self.missing,
            example: self.example,
        }
    }

    fn extend(
        &mut self,
        held: &mut Held<'_>,
        scanned: &Scanned,
        key: &[String],
    ) -> Result<Rows, CoreError> {
        let arrays = scanned.columns(key)?;
        let present = all_valid(&arrays);
        let rows = equal_rows(held.request, "key", &arrays)?;
        self.total += scanned.batch.num_rows();
        for at in 0..scanned.batch.num_rows() {
            if !holds(&present, at) {
                self.missing += 1;
                continue;
            }
            let encoded = rows.row(at);
            if !self.seen.contains(encoded.as_ref()) {
                // Vec header and B-tree node slots/pointers, in addition
                // to the owned encoded bytes. Conservative for partial nodes.
                let bytes = encoded.as_ref().len() as u64 + 64;
                held.reserve(bytes)?;
                self.key_bytes += bytes;
                self.seen.insert(encoded.as_ref().to_vec());
                self.distinct += 1;
            } else if self
                .example
                .as_ref()
                .is_none_or(|data| data.batches[0].num_rows() == 0)
            {
                let mut out = Out::default();
                out.project(scanned, key, &[position(at)])?;
                let data = out.finish()?;
                for batch in &data.batches {
                    held.hold(batch)?;
                }
                self.example = Some(data);
            }
        }
        if self.example.is_none() {
            let mut out = Out::default();
            out.project(scanned, key, &[])?;
            self.example = Some(out.finish()?);
        }
        Ok(rows)
    }
}

fn extend_ranges(
    held: &mut Held<'_>,
    scanned: &Scanned,
    columns: &[String],
    ranges: &mut Vec<Range>,
) -> Result<(), CoreError> {
    if ranges.is_empty() {
        for name in columns {
            let at = scanned.index(name)?;
            ranges.push(Range::new(
                scanned.batch.schema_ref().field(at).clone(),
                scanned.received.field(at).clone(),
            ));
        }
    }
    for (name, range) in columns.iter().zip(ranges) {
        let before = range.bytes()?;
        range.extend(held.request, scanned.batch.column(scanned.index(name)?))?;
        held.bytes = held.bytes.saturating_sub(before);
        held.reserve(range.bytes()?)?;
    }

    Ok(())
}

fn range_answer(total: usize, ranges: Vec<Range>) -> Out {
    let mut out = Out::default();
    out.push_count("count", total);
    for range in ranges {
        for (label, value) in [("min", range.low), ("max", range.high)] {
            let value = value
                .map(|(_, value)| value)
                .unwrap_or_else(|| arrow_array::new_null_array(range.field.data_type(), 1));
            out.push(
                range.field.clone().with_name(label).with_nullable(true),
                range.received.clone().with_name(label).with_nullable(true),
                value,
            );
        }
        out.push_count("count", range.count);
    }

    out
}

/// One column's exact extrema and presence count, independent of paging.
struct Range {
    field: Field,
    received: Field,
    low: Option<(Vec<u8>, ArrayRef)>,
    high: Option<(Vec<u8>, ArrayRef)>,
    count: usize,
}

impl Range {
    fn new(field: Field, received: Field) -> Self {
        Self {
            field,
            received,
            low: None,
            high: None,
            count: 0,
        }
    }

    fn bytes(&self) -> Result<u64, CoreError> {
        let mut bytes = 0u64;
        for (key, value) in self.low.iter().chain(&self.high) {
            let batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![self.field.clone().with_nullable(true)])),
                vec![Arc::clone(value)],
            )
            .map_err(|_| internal("a range's value cannot be held"))?;
            bytes = bytes
                .saturating_add(key.len() as u64)
                .saturating_add(crate::memory::batch_bytes(&batch)?);
        }
        Ok(bytes)
    }

    fn extend(&mut self, request: &DataRequest, column: &ArrayRef) -> Result<(), CoreError> {
        let present = all_valid(std::slice::from_ref(column));
        let rows = ordered_rows(request, "columns", std::slice::from_ref(column))?;
        for at in (0..column.len()).filter(|&at| holds(&present, at)) {
            self.count += 1;
            let key = rows.row(at);
            for (value, minimum) in [(&mut self.low, true), (&mut self.high, false)] {
                let replace = value.as_ref().is_none_or(|(old, _)| {
                    if minimum {
                        key.as_ref() < old.as_slice()
                    } else {
                        key.as_ref() > old.as_slice()
                    }
                });
                if replace {
                    let picked = take(column, &UInt32Array::from(vec![position(at)]), None)
                        .map_err(|_| internal("a column's extreme value cannot be taken"))?;
                    *value = Some((key.as_ref().to_vec(), picked));
                }
            }
        }
        Ok(())
    }
}

/// The answer the fallback builds: its fields as admitted and as received,
/// and its columns.
#[derive(Default)]
struct Out {
    fields: Vec<Field>,
    received: Vec<Field>,
    columns: Vec<ArrayRef>,
}

impl Out {
    fn push(&mut self, field: Field, received: Field, column: ArrayRef) {
        self.fields.push(field);
        self.received.push(received);
        self.columns.push(column);
    }

    /// A count the pushdown gives as a non-null 64-bit integer.
    fn push_count(&mut self, name: &str, count: usize) {
        let field = Field::new(name, DataType::Int64, false);
        let count = i64::try_from(count).unwrap_or(i64::MAX);
        self.push(
            field.clone(),
            field,
            Arc::new(Int64Array::from(vec![count])),
        );
    }

    /// `columns` of `scanned`, each by its name, at `rows`, in order, with
    /// the fields the scan's admission gave them.
    fn project(
        &mut self,
        scanned: &Scanned,
        columns: &[String],
        rows: &[u32],
    ) -> Result<(), CoreError> {
        let at = UInt32Array::from(rows.to_vec());
        for name in columns {
            let index = scanned.index(name)?;
            let column = take(scanned.batch.column(index), &at, None)
                .map_err(|_| internal("a scanned column's rows cannot be taken"))?;
            self.push(
                scanned.batch.schema_ref().field(index).clone(),
                scanned.received.field(index).clone(),
                column,
            );
        }
        Ok(())
    }

    /// Each pair's seed batch position, under the reference's name.
    fn batch(&mut self, seeds: &RecordBatch, pairs: &[(u32, u32)]) -> Result<(), CoreError> {
        let batch = seed_column(seeds, SEED_BATCH)?;
        let at = UInt32Array::from(pairs.iter().map(|&(seed, _)| seed).collect::<Vec<_>>());
        let column = take(&batch, &at, None)
            .map_err(|_| internal("a seed's batch position cannot be taken"))?;
        let field = Field::new(BATCH_COLUMN, batch.data_type().clone(), false);
        self.push(field.clone(), field, column);
        Ok(())
    }

    /// An answer of the fixed columns `fields`, holding `columns`.
    fn fixed(fields: &[sdm_contract::types::Field], columns: Vec<ArrayRef>) -> Out {
        let fields: Vec<Field> = fields.iter().map(|f| f.to_arrow()).collect();
        Out {
            received: fields.clone(),
            fields,
            columns,
        }
    }

    fn finish(self) -> Result<ArrowData, CoreError> {
        let schema = Arc::new(Schema::new(self.fields));
        let batch = RecordBatch::try_new(Arc::clone(&schema), self.columns)
            .map_err(|_| internal("the fallback's answer does not make a batch"))?;
        Ok(ArrowData {
            schema,
            batches: vec![batch],
            received: Arc::new(Schema::new(self.received)),
        })
    }
}

impl Scanned {
    fn empty(&self) -> Self {
        Self {
            batch: RecordBatch::new_empty(self.batch.schema()),
            received: Arc::clone(&self.received),
        }
    }

    fn one(&self, row: u32) -> Result<Self, CoreError> {
        self.take(vec![row])
    }

    fn take(&self, rows: Vec<u32>) -> Result<Self, CoreError> {
        let batch = arrow_select::take::take_record_batch(&self.batch, &UInt32Array::from(rows))
            .map_err(|_| internal("a retained source row cannot be taken"))?;
        Ok(Self {
            batch,
            received: Arc::clone(&self.received),
        })
    }

    /// The position of the scanned column `name`; a scan answered without
    /// a column it asked for is the provider's mismatch.
    fn index(&self, name: &str) -> Result<usize, CoreError> {
        self.batch.schema_ref().index_of(name).map_err(|_| {
            schema_mismatch(
                "expected",
                None,
                "a scan's answer lacks a column it asked for",
            )
        })
    }

    fn columns(&self, names: &[String]) -> Result<Vec<ArrayRef>, CoreError> {
        names
            .iter()
            .map(|name| Ok(Arc::clone(self.batch.column(self.index(name)?))))
            .collect()
    }
}

/// Join only retained result rows, never discarded source pages.
fn combine(rows: Vec<Scanned>, empty: Option<Scanned>) -> Result<Scanned, CoreError> {
    let schema = rows
        .first()
        .or(empty.as_ref())
        .ok_or_else(|| internal("a scan returned no schema"))?;
    let received = Arc::clone(&schema.received);
    let schema = schema.batch.schema();
    let batches: Vec<_> = rows.into_iter().map(|row| row.batch).collect();
    let batch = concat_batches(&schema, &batches)
        .map_err(|_| internal("retained source rows cannot be joined"))?;
    Ok(Scanned { batch, received })
}

/// Row limits cover the whole scan. Byte limits account for memory already held.
pub(crate) fn over(request: &DataRequest, limit: &str, most: u64) -> CoreError {
    let scope = if limit == "max_bytes" {
        "remaining"
    } else {
        "total"
    };
    CoreError::new(
        Sentence::FallbackLimit,
        "the request exceeds the budget for in-memory fallback",
    )
    .with_field("request", Detail::text(request.name()))
    .with_field("budget_scope", Detail::text(scope))
    .with_field("limit", Detail::text(limit))
    .with_field("most", Detail::Scalar(Scalar::UInt64(most)))
}

/// The refusal of what the fallback does not read, naming the request's
/// `field`.
fn not_kept(sentence: Sentence, request: &DataRequest, field: &str, message: &str) -> CoreError {
    CoreError::new(sentence, message)
        .with_field("request", Detail::text(request.name()))
        .with_field("field", Detail::text(field))
}

/// Whether a source answering `request` itself compares text in it, for
/// equality or order: every optional request but a preview, a count of
/// rows and the bounds of a time.
fn compares_text(request: sdm_contract::data::OptionalRequest) -> bool {
    use sdm_contract::data::OptionalRequest as R;
    match request {
        R::Preview | R::CountRows | R::TimeBounds => false,
        R::KeyCounts
        | R::ColumnRanges
        | R::RepeatedKey
        | R::SampleEntities
        | R::Neighbors
        | R::Lookup => true,
    }
}

/// The refusal of a column the fallback does not order, naming the
/// request's `field`.
fn unordered(request: &DataRequest, field: &str) -> CoreError {
    not_kept(
        Sentence::FallbackUnordered,
        request,
        field,
        "the in-memory fallback does not order a column of this type",
    )
}

/// Refuses a request naming no column where it must name some, as each
/// dialect refuses it.
fn named(request: &DataRequest, field: &str, names: &[String]) -> Result<(), CoreError> {
    if names.is_empty() {
        return Err(refused(request, field, "the request names no columns"));
    }
    Ok(())
}

/// `names` without repeats, in order: what one scan asks for.
fn unique(names: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names
        .iter()
        .filter(|name| seen.insert(name.as_str()))
        .cloned()
        .collect()
}

fn converter(
    request: &DataRequest,
    field: &str,
    arrays: &[ArrayRef],
) -> Result<RowConverter, CoreError> {
    RowConverter::new(
        arrays
            .iter()
            .map(|a| SortField::new(a.data_type().clone()))
            .collect(),
    )
    .map_err(|_| unordered(request, field))
}

fn convert(
    request: &DataRequest,
    field: &str,
    converter: &RowConverter,
    arrays: &[ArrayRef],
) -> Result<Rows, CoreError> {
    converter
        .convert_columns(arrays)
        .map_err(|_| unordered(request, field))
}

/// `arrays`' rows in the row format, each value as SQL compares it
/// ([`compared`]): to group, count distinct and find repeats by.
fn equal_rows(request: &DataRequest, field: &str, arrays: &[ArrayRef]) -> Result<Rows, CoreError> {
    let equal: Vec<ArrayRef> = arrays.iter().map(compared).collect();
    ordered_rows(request, field, &equal)
}

/// `array` with the values SQL holds equal written alike: a float's `-0.0`
/// as `0.0`, and every NaN as one NaN, as DuckDB and Postgres compare them
/// (SQLite stores a NaN as null). Arrow's row format orders by the bits,
/// telling them apart. Any other array is as it is.
pub(crate) fn compared(array: &ArrayRef) -> ArrayRef {
    use arrow_array::types::{Float32Type, Float64Type};
    macro_rules! alike {
        ($t:ty, $f:ty) => {
            Arc::new(array.as_primitive::<$t>().unary::<_, $t>(|v: $f| {
                if v == 0.0 {
                    0.0
                } else if v.is_nan() {
                    <$f>::NAN
                } else {
                    v
                }
            })) as ArrayRef
        };
    }
    match array.data_type() {
        DataType::Float32 => alike!(Float32Type, f32),
        DataType::Float64 => alike!(Float64Type, f64),
        _ => Arc::clone(array),
    }
}

/// `arrays`' rows in the row format, ascending, nulls first.
fn ordered_rows(
    request: &DataRequest,
    field: &str,
    arrays: &[ArrayRef],
) -> Result<Rows, CoreError> {
    convert(request, field, &converter(request, field, arrays)?, arrays)
}

/// The logical nulls of each of `arrays`, for [`holds`].
fn all_valid(arrays: &[ArrayRef]) -> Vec<Option<NullBuffer>> {
    arrays.iter().map(|array| array.logical_nulls()).collect()
}

/// Whether `row` holds a value in every array `present` was read from.
fn holds(present: &[Option<NullBuffer>], row: usize) -> bool {
    present
        .iter()
        .all(|nulls| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(row)))
}

/// A row's position as the `u32` Arrow's `take` reads; a batch holds fewer
/// rows than that counts.
fn position(row: usize) -> u32 {
    u32::try_from(row).unwrap_or(u32::MAX)
}

fn usize_of(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

fn i64_of(value: usize) -> Result<i64, CoreError> {
    i64::try_from(value).map_err(|_| internal("a count past a 64-bit integer"))
}
