// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The run's derived times (`sdm_schema::derive`): each table whose time
//! is read through links, from whole numbers written `YYYYMMDD`, or from
//! its key (a frame graph's tables are given the time as the graph is
//! prepared). No source holds the table's hidden time column, so the run
//! computes it on the rows a source returns: a `scan` or `lookup` naming
//! it is asked without it, with every filter that does not name it (a
//! key's above all), and the time is read on the rows returned and its
//! own filters applied to them in memory; any other request naming the
//! table is answered by the in-memory fallback from such scans. A source
//! of any kind, one of the caller's own that answers only `scan` included,
//! is asked only for columns it holds, and with no filter on the time.
//! Whole numbers bounded by a time are bounded as numbers too, where the
//! source compares: `YYYYMMDD` orders as the dates it names, and a number
//! naming no date, inside those bounds or not, is no time, dropped here.
//! A source reading the core's derived times (the built-in SQL kit's)
//! computes each it can write exactly itself ([`operational`]), and its
//! table is read as any other.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array};
use arrow_schema::{Field, Schema, TimeUnit};
use sdm_contract::data::{
    Bound, CompareOp, DataRequest, DerivedTimeColumn, DerivedTimeStep, Filter, FilterKind,
    MATCHES_COLUMN, OptionalRequest, Relation, TableKey, TimeReading,
};
use sdm_contract::ops::SourceDescription;
use sdm_contract::types::{ColumnType, Unit};
use sdm_contract::{CoreError, CoreWarning, Detail, Scalar, Sentence};
use sdm_engine::graph::{Graph, Table};
use sdm_engine::time::Instant;
use sdm_schema::derive::{Derived, Step};

use super::{Times, named, one_batch};
use crate::run::{ArrowData, Ask, Asker, Budget, FetchResult, PageMode, Reply, internal};

/// The refusal of a time read through links whose parent key `parent.key`
/// holds `repeats` repeated values, the path named as a query writes it
/// ([`written_route`]).
fn unique_parent(path: &Derived, parent: &str, key: &str, repeats: u64) -> Result<(), CoreError> {
    if repeats == 0 {
        return Ok(());
    }
    let route = written_route(&path.table, &path.steps, &path.read);
    let reason = format!(
        "Linked time '{route}' requires unique parent key '{parent}.{key}': {repeats} repeated values"
    );
    Err(CoreError::new(Sentence::SchemaRefinement, &reason)
        .with_field("reason", Detail::text(&reason)))
}

/// A clock inferred after graph preparation still checks the original
/// parent columns, before duplicate-key sanitization masked any rows.
pub(super) fn validate_frame_paths(
    asker: &Asker,
    description: &SourceDescription,
    frames: &super::frames::FrameGraph,
) -> Result<(), CoreError> {
    let mut seen = BTreeSet::new();
    for path in description
        .tables
        .iter()
        .filter_map(|table| sdm_schema::derive::derived(description, table))
    {
        for step in &path.steps {
            if !seen.insert((step.parent.clone(), step.parent_column.clone())) {
                continue;
            }
            let keys = frames.column(&step.parent, &step.parent_column)?;
            // Match the raw-frame relationship validator's bound for the
            // encoded keys and distinct-key tree before either is allocated.
            let max_bytes = asker.memory().map_or(u64::MAX, |memory| memory.available);
            let bytes = (keys.get_array_memory_size() as u64)
                .saturating_mul(4)
                .saturating_add((keys.len() as u64).saturating_mul(64));
            if bytes > max_bytes {
                return Err(CoreError::new(
                    Sentence::NotYetMaterialize,
                    "linked time validation exceeds its read limit",
                )
                .with_field("operation", Detail::text("materialize"))
                .with_field("rule", Detail::text("linked_time_validation_limit"))
                .with_field("limit", Detail::text("max_bytes"))
                .with_field("most", Detail::Scalar(Scalar::UInt64(max_bytes))));
            }
            let schema = Arc::new(Schema::new(vec![Field::new(
                &step.parent_column,
                keys.data_type().clone(),
                true,
            )]));
            let rows = RecordBatch::try_new(schema.clone(), vec![keys])
                .map_err(|_| internal("a linked time parent's raw key does not align"))?;
            let counts = sdm_schema::keys::count_frame(
                &schema,
                &[rows],
                std::slice::from_ref(&step.parent_column),
            )?;
            unique_parent(
                &path,
                &step.parent,
                &step.parent_column,
                counts.rows - counts.missing - counts.distinct,
            )?;
        }
    }
    Ok(())
}

/// Fresh counts are required even when ordinary schema key checks were disabled.
pub(super) async fn validate_paths(
    asker: &Asker,
    description: &SourceDescription,
) -> Result<(), CoreError> {
    let paths: Vec<_> = description
        .tables
        .iter()
        .filter_map(|table| sdm_schema::derive::derived(description, table))
        .collect();
    let mut parents = BTreeMap::new();
    for path in &paths {
        for step in &path.steps {
            parents
                .entry((step.parent.as_str(), step.parent_column.as_str()))
                .or_insert(path);
        }
    }
    if parents.is_empty() {
        return Ok(());
    }
    let keys = parents
        .keys()
        .map(|(name, key)| {
            let table = description
                .tables
                .iter()
                .find(|t| t.name == *name)
                .ok_or_else(|| internal("a linked time parent is absent"))?;
            Ok(TableKey {
                table: table.source.clone(),
                columns: vec![(*key).to_owned()],
                label: None,
                unique: false,
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let reply = crate::describe::ask(asker, DataRequest::KeyCounts { keys }).await?;
    let mut counts = sdm_schema::catalog::key_counts(&reply.batches)?;
    counts.sort_by_key(|c| c.position);
    if counts.len() != parents.len() {
        return Err(internal(
            "linked time key counts do not match the requested parents",
        ));
    }
    for (position, (((parent, key), path), count)) in parents.into_iter().zip(counts).enumerate() {
        if usize::try_from(count.position).ok() != Some(position)
            || count.rows < 0
            || count.distinct < 0
            || count.missing < 0
            || count.missing > count.rows
            || count.distinct > count.rows - count.missing
        {
            return Err(internal(
                "linked time key counts exceed their population or name another parent",
            ));
        }
        unique_parent(
            path,
            parent,
            key,
            (count.rows - count.missing - count.distinct) as u64,
        )?;
    }
    Ok(())
}

/// `rows`, the rows of `derived`'s table, with its hidden time column
/// appended as the column it is read from holds it: the table's own, or
/// the column of the row its links lead up to, null where a link is null
/// or names no row. `parent` gives a table's rows.
pub(crate) fn with_raw_time(
    derived: &Derived,
    rows: &RecordBatch,
    parent: &dyn Fn(&str) -> Result<RecordBatch, CoreError>,
) -> Result<RecordBatch, CoreError> {
    let mut values: ArrayRef = match derived.steps.first() {
        None => Arc::clone(named(rows, &derived.read)?),
        Some(step) => Arc::clone(named(rows, &step.link)?),
    };
    for (at, step) in derived.steps.iter().enumerate() {
        let next = derived
            .steps
            .get(at + 1)
            .map_or(derived.read.as_str(), |s| s.link.as_str());
        let read = parent(&step.parent)?;
        let keys = named(&read, &step.parent_column)?;
        let found = named(&read, next)?;
        // The link's values as the parent's key type, to compare by value.
        let asked = arrow_cast::cast(&values, keys.data_type())
            .map_err(|_| internal("a time path's link does not read as its parent's key"))?;
        let converter =
            arrow_row::RowConverter::new(vec![arrow_row::SortField::new(keys.data_type().clone())])
                .map_err(|_| internal("keys could not be compared"))?;
        let parent_rows = converter
            .convert_columns(std::slice::from_ref(keys))
            .map_err(|_| internal("keys could not be compared"))?;
        let asked_rows = converter
            .convert_columns(std::slice::from_ref(&asked))
            .map_err(|_| internal("keys could not be compared"))?;
        let mut row_of: BTreeMap<arrow_row::Row<'_>, u32> = BTreeMap::new();
        let mut repeats = 0;
        for row in 0..keys.len() {
            if keys.is_valid(row)
                && row_of
                    .insert(parent_rows.row(row), u32::try_from(row).unwrap_or(u32::MAX))
                    .is_some()
            {
                repeats += 1;
            }
        }
        unique_parent(derived, &step.parent, &step.parent_column, repeats)?;
        let indices = UInt32Array::from(
            (0..asked.len())
                .map(|row| {
                    asked
                        .is_valid(row)
                        .then(|| row_of.get(&asked_rows.row(row)).copied())
                        .flatten()
                })
                .collect::<Vec<_>>(),
        );
        values = arrow_select::take::take(found.as_ref(), &indices, None)
            .map_err(|_| internal("a time read through a link could not be taken"))?;
    }
    let mut fields: Vec<Field> = rows
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields.push(Field::new(
        &derived.column,
        values.data_type().clone(),
        true,
    ));
    let mut columns = rows.columns().to_vec();
    columns.push(values);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|_| internal("a derived time does not align with its rows"))
}

/// A table whose time the run derives, as the run reads it: the
/// derivation, the table as the run's graph holds it, the run's reading of
/// times, and the columns of each table up its path, read once.
pub(crate) struct DerivedTime {
    derived: Derived,
    table: Table,
    times: Times,
    /// Each table up the path, and the columns its step reads: its key and
    /// the next link, or the time.
    up: Vec<(Table, Vec<String>)>,
    /// Only demanded parent values, including missing keys.
    parents: Mutex<ParentCache>,
    /// The table's own column the time is read from: its first link, or
    /// the column itself.
    raw: String,
    /// Whether `raw` holds whole numbers read as `YYYYMMDD`.
    whole_numbers: bool,
}

type ParentGroup = (String, String, String);
type ParentValues = BTreeMap<Vec<u8>, Option<ArrayRef>>;
#[derive(Default)]
struct ParentCache {
    groups: BTreeMap<ParentGroup, ParentValues>,
    spare: BTreeMap<ParentGroup, ParentValues>,
    spare_bytes: u64,
}

impl ParentCache {
    fn clear_spare(&mut self) -> bool {
        self.spare.clear();
        std::mem::take(&mut self.spare_bytes) != 0
    }

    // Reuse already requested keys across small pages without reading ahead.
    fn select(
        &mut self,
        group: &ParentGroup,
        needed: &BTreeMap<Vec<u8>, usize>,
        allowance: u64,
    ) -> Result<ParentValues, CoreError> {
        if self.spare_bytes > allowance {
            self.clear_spare();
        }
        let current = self.groups.entry(group.clone()).or_default();
        let spare = self.spare.entry(group.clone()).or_default();
        for key in needed.keys() {
            if let Some(value) = spare.remove(key) {
                self.spare_bytes -= parent_value_bytes(key, value.as_ref())?;
                current.insert(key.clone(), value);
            }
        }
        for (key, value) in current.extract_if(.., |key, _| !needed.contains_key(key)) {
            let size = parent_value_bytes(&key, value.as_ref())?;
            if size <= allowance.saturating_sub(self.spare_bytes) {
                self.spare_bytes += size;
                spare.insert(key, value);
            }
        }
        Ok(current.clone())
    }

    fn bytes(&self) -> Result<u64, CoreError> {
        self.groups
            .values()
            .flat_map(|values| values.iter())
            .try_fold(self.spare_bytes, |bytes, (key, value)| {
                Ok(bytes.saturating_add(parent_value_bytes(key, value.as_ref())?))
            })
    }
}

fn parent_value_bytes(key: &[u8], value: Option<&ArrayRef>) -> Result<u64, CoreError> {
    let value = match value {
        None => 0,
        Some(value) => parent_array_bytes(value)?,
    };
    Ok((key.len() as u64).saturating_add(value).saturating_add(64))
}

fn parent_array_bytes(value: &ArrayRef) -> Result<u64, CoreError> {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "value",
            value.data_type().clone(),
            true,
        )])),
        vec![Arc::clone(value)],
    )
    .map_err(|_| internal("a cached parent value cannot be measured"))?;
    crate::memory::batch_bytes(&batch)
}

impl DerivedTime {
    /// The hidden time column.
    pub(crate) fn column(&self) -> &str {
        &self.derived.column
    }

    /// The table's own column the time is read from.
    pub(crate) fn raw(&self) -> &str {
        &self.raw
    }

    pub(crate) fn page_mode(&self, asker: &Asker) -> Result<PageMode, CoreError> {
        // A narrow child ID can lead to an arbitrarily wide key or date.
        // Keep source page boundaries when the lookup width is unknown.
        let width =
            |table: &Table, name: &str| table.column(name)?.received.to_arrow().primitive_width();
        if self.up.is_empty() || width(&self.table, &self.raw).is_none() {
            return Ok(PageMode::Single);
        }
        let mut widest = 0;
        for (table, columns) in &self.up {
            let mut bytes = 0;
            for name in columns {
                let Some(size) = width(table, name) else {
                    return Ok(PageMode::Single);
                };
                bytes += size as u64 + 1;
            }
            widest = widest.max(bytes);
        }
        // A fallback lookup may scan every parent row, even with a key filter.
        let caps = asker.capabilities()?;
        let parent_scan_bytes = if caps.optional.contains(&OptionalRequest::Lookup) {
            0
        } else {
            let rows = caps.fallback.as_ref().map_or(u64::MAX, |f| f.max_rows);
            // Match the two copies and per-row workspace in the lookup budget.
            rows.saturating_mul(2 * widest + 64)
        };
        Ok(PageMode::Lookup { parent_scan_bytes })
    }

    /// Only a presence check on the clock can use its raw value. Other
    /// source-supported filters can run before the draw as usual.
    pub(crate) fn native_sample(
        &self,
        asker: &Asker,
        filters: &[Filter],
    ) -> Result<bool, CoreError> {
        let can = asker.capabilities()?;
        // Providers that compare stored text already sample parsed rows.
        Ok(!asker.compares_stored_times()
            && self.derived.steps.is_empty()
            && self.text_source()
            && can.optional.contains(&OptionalRequest::SampleEntities)
            && filters.iter().all(|f| {
                matches!(f, Filter::NotNull { .. })
                    || (f.taken_by(&can.filters)
                        && f.columns()
                            .iter()
                            .all(|&name| name != self.column() && name != self.raw()))
            }))
    }

    fn text_source(&self) -> bool {
        if self
            .table
            .column(self.column())
            .is_some_and(|c| c.timestamp_format.is_some())
        {
            return false;
        }
        let holder = self
            .derived
            .steps
            .last()
            .and_then(|step| {
                self.up
                    .iter()
                    .find(|(table, _)| table.name == step.parent)
                    .map(|(table, _)| table)
            })
            .unwrap_or(&self.table);
        holder.column(&self.derived.read).is_some_and(|column| {
            matches!(column.received, ColumnType::Utf8 | ColumnType::LargeUtf8)
        })
    }

    /// `rows`, read from the table, with the hidden time column appended,
    /// read as a time.
    pub(crate) async fn derive(
        &self,
        asker: &Asker,
        rows: &RecordBatch,
    ) -> Result<RecordBatch, CoreError> {
        let values = self.raw_values(asker, rows).await?;
        self.read_values(asker, rows, values, None)
    }

    /// A page uses the date order established from this logical fetch only.
    /// Replaying that fetch preserves its source filters and native bounds.
    pub(crate) async fn derive_page(
        &self,
        asker: &Asker,
        rows: &RecordBatch,
        request: impl FnOnce() -> Result<DataRequest, CoreError>,
        context: &Mutex<Option<sdm_engine::time::text::Order>>,
    ) -> Result<RecordBatch, CoreError> {
        let values = self.raw_values(asker, rows).await?;
        let order = if matches!(values.data_type(), arrow_schema::DataType::Utf8)
            && self.text_source()
            && values.null_count() != values.len()
        {
            if self.times.text.is_none() {
                return Err(super::not_yet("text_times"));
            }
            let known = *lock(context);
            Some(match known {
                Some(order) => order,
                None => {
                    let order = self
                        .text_reading(
                            &asker.with_retained_memory(parent_array_bytes(&values)?),
                            request()?,
                        )
                        .await?;
                    *lock(context) = Some(order);
                    order
                }
            })
        } else {
            None
        };
        self.read_values(asker, rows, values, order)
    }

    fn read_values(
        &self,
        asker: &Asker,
        rows: &RecordBatch,
        values: ArrayRef,
        order: Option<sdm_engine::time::text::Order>,
    ) -> Result<RecordBatch, CoreError> {
        let mut fields: Vec<Field> = rows
            .schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect();
        fields.push(Field::new(
            &self.derived.column,
            values.data_type().clone(),
            true,
        ));
        let mut columns = rows.columns().to_vec();
        columns.push(values);
        let raw = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .map_err(|_| internal("a derived time does not align with its rows"))?;
        let at = raw.num_columns() - 1;
        let one = raw
            .project(&[at])
            .map_err(|_| internal("a derived time does not project"))?;
        let read = self.times.read_ordered(asker, &self.table, one, order)?;
        let mut fields: Vec<Field> = raw
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields[at] = read.schema().field(0).clone();
        let mut columns = raw.columns().to_vec();
        columns[at] = Arc::clone(read.column(0));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .map_err(|_| internal("a derived time does not align with its rows"))
    }

    async fn raw_values(&self, asker: &Asker, rows: &RecordBatch) -> Result<ArrayRef, CoreError> {
        let mut values = Arc::clone(named(rows, &self.raw)?);
        for (at, step) in self.derived.steps.iter().enumerate() {
            let next = self
                .derived
                .steps
                .get(at + 1)
                .map_or(self.derived.read.as_str(), |step| step.link.as_str());
            let parent = self
                .up
                .iter()
                .find(|(table, _)| table.name == step.parent)
                .map(|(table, _)| table)
                .ok_or_else(|| internal("a time path's table was not planned"))?;
            // Optional cached values must never make a page fail its byte limit.
            let lookup = || self.parent_values(asker, parent, &step.parent_column, next, &values);
            values = match lookup().await {
                Err(error)
                    if error.sentence == Sentence::FallbackLimit
                        && error.fields.get("limit") == Some(&Detail::text("max_bytes"))
                        && lock(&self.parents).clear_spare() =>
                {
                    lookup().await?
                }
                result => result?,
            };
        }
        Ok(values)
    }

    /// Text dates can need a later page to decide whether a leading field is
    /// a day or a month. One bounded pass establishes the requested column's reading
    /// before any page is filtered or reduced; only constant-size evidence is
    /// retained. The ordinary page pass still validates every value it reads.
    async fn text_reading(
        &self,
        asker: &Asker,
        request: DataRequest,
    ) -> Result<sdm_engine::time::text::Order, CoreError> {
        let limits = asker.fallback_limits()?;
        let budget = |rows| Budget {
            rows: limits.max_rows.saturating_sub(rows),
            bytes: limits.max_bytes,
            copies: 2,
            per_row: 64,
            past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
            past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
        };
        let raw = asker.fetch_within(request.clone(), budget(0))?;
        let mut scan = self.page_mode(asker)?.pages(raw);
        let mut rows = 0u64;
        let mut context = sdm_engine::time::text::ColumnContext::default();
        loop {
            let mut allowance = budget(rows);
            let Some(reply) = scan.read(&mut allowance).await else {
                break;
            };
            let buffered = limits.max_bytes - allowance.bytes;
            let data = crate::describe::data(reply, request.name())?;
            let batches = if data.batches.len() > 1 && !self.derived.steps.is_empty() {
                vec![one_batch(&data)?]
            } else {
                data.batches
            };
            for batch in batches {
                rows = rows.saturating_add(batch.num_rows() as u64);
                let retained = crate::memory::batch_bytes(&batch)?.saturating_mul(2);
                let values = self
                    .raw_values(
                        &asker.with_retained_memory(retained.saturating_add(buffered)),
                        &batch,
                    )
                    .await?;
                let text = values
                    .as_string_opt::<i32>()
                    .ok_or_else(|| internal("a text clock changed type during its reading"))?;
                context.push(self.times.reader, &text.iter().collect::<Vec<_>>());
            }
        }
        let order = context.finish(self.times.text_utc).map_err(|why| {
            if !self.times.text_utc && self.times.linked_path.is_none() {
                return super::text_unread(why);
            }
            use sdm_engine::time::text::Unread;
            let sentence = match why {
                Unread::Order => Sentence::FrameTimeOrder,
                Unread::Outside if context.listed() == 0 => Sentence::FrameTimeEmpty,
                _ => Sentence::FrameTimeUnread,
            };
            let error = CoreError::new(sentence, "the frame time column cannot be read")
                .with_field(
                    "column",
                    Detail::text(
                        self.times
                            .linked_path
                            .as_deref()
                            .unwrap_or(&self.derived.column),
                    ),
                )
                .with_field("rows", super::count(context.rows()));
            match sentence {
                // Offsets mixed are refused in these words too, with no
                // value outside the list to show.
                Sentence::FrameTimeUnread => error.with_field(
                    "example",
                    Detail::text(context.outside().unwrap_or_default()),
                ),
                _ => error,
            }
        })?;
        Ok(order)
    }

    /// Resolve only this page's distinct parent keys. A source lookup is
    /// preferred; unsupported lookups use the shared bounded scan reducer.
    /// Global uniqueness is still checked by `validate_paths` before reading.
    async fn parent_values(
        &self,
        asker: &Asker,
        parent: &Table,
        key: &str,
        next: &str,
        values: &ArrayRef,
    ) -> Result<ArrayRef, CoreError> {
        use arrow_array::cast::AsArray;
        use arrow_array::types::Int64Type;
        let key_type = parent
            .column(key)
            .ok_or_else(|| internal("a linked time parent has no key column"))?
            .received
            .to_arrow();
        let asked = arrow_cast::cast(values, &key_type)
            .map_err(|_| internal("a time path's link does not read as its parent's key"))?;
        let converter = arrow_row::RowConverter::new(vec![arrow_row::SortField::new(key_type)])
            .map_err(|_| internal("keys could not be compared"))?;
        let encoded = converter
            .convert_columns(std::slice::from_ref(&asked))
            .map_err(|_| internal("keys could not be compared"))?;
        let mut needed = BTreeMap::<Vec<u8>, usize>::new();
        for row in 0..asked.len() {
            if asked.is_valid(row) {
                needed
                    .entry(encoded.row(row).as_ref().to_vec())
                    .or_insert(row);
            }
        }
        let group = (parent.name.clone(), key.to_owned(), next.to_owned());
        let max_bytes = asker.fallback_limits()?.max_bytes;
        let (mut found, cache_bytes) = {
            let mut cache = lock(&self.parents);
            let found = cache.select(&group, &needed, PageMode::lookup_allowance(max_bytes))?;
            (found, cache.bytes()?)
        };
        let over = || {
            crate::fallback::over(
                &DataRequest::Scan {
                    table: parent.source.clone(),
                    columns: unique(vec![key.to_owned(), next.to_owned()]),
                    filters: vec![],
                    limit: None,
                },
                "max_bytes",
                max_bytes,
            )
        };
        // A later page can arrive with less allowance than the page that
        // populated this cache. Cache hits share that current allowance too.
        let workspace_bytes = parent_array_bytes(&asked)?
            .saturating_add((asked.len() as u64).saturating_mul(32))
            .saturating_add((0..asked.len()).fold(0u64, |bytes, row| {
                bytes.saturating_add(encoded.row(row).as_ref().len() as u64)
            }))
            .saturating_add(needed.keys().fold(0u64, |bytes, key| {
                bytes.saturating_add(key.len() as u64 + 64)
            }));
        if cache_bytes.saturating_add(workspace_bytes) > max_bytes {
            return Err(over());
        }
        let missing: Vec<_> = needed
            .iter()
            .filter(|(key, _)| !found.contains_key(*key))
            .map(|(key, &row)| (key.clone(), row))
            .collect();
        if !missing.is_empty() {
            let indices = UInt32Array::from(
                missing
                    .iter()
                    .map(|(_, row)| {
                        u32::try_from(*row)
                            .map_err(|_| internal("a parent key page exceeds the row index range"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
            let seeds = arrow_select::take::take(asked.as_ref(), &indices, None)
                .map_err(|_| internal("a linked time's parent keys could not be selected"))?;
            let request = DataRequest::Lookup {
                table: parent.source.clone(),
                key: vec![key.to_owned()],
                columns: unique(vec![key.to_owned(), next.to_owned()]),
                seeds: sdm_engine::sample::typed(
                    super::key_set(asker, sdm_engine::sample::seeds(seeds, vec![])?)?,
                    parent,
                    key,
                ),
            };
            let key_bytes: u64 = missing.iter().map(|(key, _)| key.len() as u64 + 64).sum();
            let scoped = asker.with_retained_memory(
                cache_bytes
                    .saturating_add(workspace_bytes)
                    .saturating_add(key_bytes),
            );
            let limits = scoped.fallback_limits()?;
            let budget = Budget {
                rows: limits.max_rows,
                bytes: limits.max_bytes,
                copies: 2,
                per_row: 64,
                past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
                past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
            };
            let reply = scoped.fetch_within(request.clone(), budget)?.await;
            let data = crate::describe::data(reply, "lookup")?;
            let rows = one_batch(&data)?;
            let positions = super::batches(&rows, missing.len())?;
            let counts = named(&rows, MATCHES_COLUMN)?.as_primitive::<Int64Type>();
            let selected = named(&rows, next)?;
            for (key, _) in &missing {
                found.insert(key.clone(), None);
            }
            let mut returned = BTreeSet::new();
            for (row, &position) in positions.iter().enumerate() {
                if !returned.insert(position) || counts.is_null(row) || counts.value(row) != 1 {
                    unique_parent(&self.derived, &parent.name, key, 1)?;
                }
                let value = arrow_select::take::take(
                    selected.as_ref(),
                    &UInt32Array::from(vec![row as u32]),
                    None,
                )
                .map_err(|_| internal("a linked time parent value could not be selected"))?;
                found.insert(missing[position].0.clone(), Some(value));
            }
            let mut cache = lock(&self.parents);
            cache.groups.insert(group, found.clone());
        }
        let value_type = found
            .values()
            .flatten()
            .next()
            .map(|value| value.data_type().clone())
            .or_else(|| parent.column(next).map(|column| column.received.to_arrow()))
            .ok_or_else(|| internal("a linked time parent has no value column"))?;
        let missing = arrow_array::new_null_array(&value_type, 1);
        let value_for = |row| {
            asked
                .is_valid(row)
                .then(|| found.get(encoded.row(row).as_ref()))
                .flatten()
                .and_then(Option::as_ref)
                .unwrap_or(&missing)
        };
        // Reserve the aligned result before concatenating, including repeated
        // references to one cached variable-width parent value.
        let aligned_bytes = (0..asked.len()).try_fold(0u64, |bytes, row| {
            Ok::<_, CoreError>(bytes.saturating_add(parent_array_bytes(value_for(row))?))
        })?;
        let found_keys = found.keys().fold(0u64, |bytes, key| {
            bytes.saturating_add(key.len() as u64 + 64)
        });
        if lock(&self.parents)
            .bytes()?
            .saturating_add(workspace_bytes)
            .saturating_add(found_keys)
            .saturating_add(aligned_bytes)
            > max_bytes
        {
            return Err(over());
        }
        let selected: Vec<&dyn Array> = (0..asked.len())
            .map(|row| value_for(row).as_ref())
            .collect();
        if selected.is_empty() {
            return Ok(arrow_array::new_empty_array(&value_type));
        }
        arrow_select::concat::concat(&selected)
            .map_err(|_| internal("linked parent values could not be aligned"))
    }

    /// The filters on the table's own columns the source may also apply
    /// for `kept`, the filters naming the time: a time's bounds as
    /// `YYYYMMDD` bounds of its whole numbers, where the source compares,
    /// each widened to the whole day; a time held as the column holding a
    /// value. Each holds wherever its filter does, so the rows the source
    /// returns hold every row `kept` keeps.
    fn sent_for(&self, asker: &Asker, kept: &[Filter]) -> Result<Vec<Filter>, CoreError> {
        let compares = asker.capabilities()?.filters.contains(&FilterKind::Compare);
        let mut sent = Vec::new();
        for filter in kept {
            match filter {
                Filter::NotNull { column } if *column == self.derived.column => {
                    sent.push(Filter::NotNull {
                        column: self.raw.clone(),
                    });
                }
                Filter::TimeRange {
                    column,
                    lower,
                    upper,
                } if *column == self.derived.column && self.whole_numbers && compares => {
                    for (bound, op) in [(lower, CompareOp::Ge), (upper, CompareOp::Le)] {
                        if let Some(day) = bound.as_ref().and_then(day_number) {
                            sent.push(Filter::Compare {
                                column: self.raw.clone(),
                                op,
                                value: Scalar::Int64(day),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(sent)
    }
}

/// The `YYYYMMDD` number of the day `bound` falls on, where it is a time
/// of no zone on a day such a number names.
fn day_number(bound: &Bound) -> Option<i64> {
    let at = match &bound.value {
        Scalar::Timestamp {
            unit,
            zone: None,
            value,
        } => Instant::from_count(
            *value,
            match unit {
                Unit::Ns => TimeUnit::Nanosecond,
                Unit::Us => TimeUnit::Microsecond,
            },
        ),
        Scalar::Date32(days) => Instant::from_days(*days),
        _ => return None,
    };
    let day = at.civil(0);
    (1..=9_999)
        .contains(&day.year)
        .then(|| day.year * 10_000 + i64::from(day.month) * 100 + i64::from(day.day))
}

/// The run's schema, each table whose time is derived given its hidden
/// time column ([`sdm_schema::derive::operational`]), and the derivations
/// the run computes itself ([`register`]). A source reading the core's
/// derived times (the built-in SQL kit's) reads each it can write exactly
/// as one more column of the table's relation
/// ([`sdm_contract::data::Relation::derived_time`]), so every read of the table, its labels'
/// totals and windows included, is the source's, as a time column of the
/// table's own would be: a timestamp of no zone or a date, read as it is,
/// or whole numbers read as `YYYYMMDD` dates; through links of the
/// key's kind. Any other is computed on the rows read, as on every other
/// source.
pub(crate) fn operational(
    asker: &Asker,
    description: &SourceDescription,
) -> Result<(SourceDescription, Vec<Derived>), CoreError> {
    let (mut run, mut derived) = sdm_schema::derive::operational(description);
    // Stored text does not order as the instants it names. Keep its original
    // column (especially when it is a key), and derive a separate clock with
    // the common reader before any bounds, window or ordering can discard it.
    for table in &mut run.tables {
        let Some(time) = table.time_column.clone() else {
            continue;
        };
        let Some(column) = table.columns.iter().find(|column| column.name == time) else {
            continue;
        };
        if !matches!(column.received, ColumnType::Utf8 | ColumnType::LargeUtf8) {
            continue;
        }
        let mut clock = column.clone();
        clock.name = sdm_contract::names::derived_time(&time);
        clock.received = ColumnType::Timestamp {
            unit: Unit::Ns,
            zone: None,
        };
        clock.dtype = sdm_contract::ops::Dtype::Time;
        clock.declared_type = None;
        clock.catalog = None;
        clock.unique = false;
        table.time_column = Some(clock.name.clone());
        derived.push(Derived {
            table: table.name.clone(),
            column: clock.name.clone(),
            steps: Vec::new(),
            read: time,
        });
        table.columns.push(clock);
    }
    if !asker.capabilities()?.derived_times {
        return Ok((run, derived));
    }
    let mut computed = Vec::new();
    for one in derived {
        match in_source(&run, &one).filter(|(time, _)| {
            time.steps
                .iter()
                .all(|step| asker.required_key(&step.table).is_none())
        }) {
            Some((time, received)) => {
                let table = run
                    .tables
                    .iter_mut()
                    .find(|t| t.name == one.table)
                    .ok_or_else(|| internal("a derived time's table is not the schema's"))?;
                if let Some(column) = table.columns.iter_mut().find(|c| c.name == one.column) {
                    column.received = received;
                }
                table.source.derived_time = Some(Box::new(time));
            }
            None => computed.push(one),
        }
    }
    Ok((run, computed))
}

/// `derived` as the source reads it, and the type its column has there,
/// where it can be written exactly: each link the kind of the key it names,
/// and the value read a timestamp of no zone or a date, or whole numbers.
fn in_source(
    description: &SourceDescription,
    derived: &Derived,
) -> Option<(DerivedTimeColumn, ColumnType)> {
    let column = |table: &str, name: &str| {
        description
            .tables
            .iter()
            .find(|t| t.name == table)
            .and_then(|t| t.columns.iter().find(|c| c.name == name))
    };
    let mut at = derived.table.as_str();
    let mut steps = Vec::with_capacity(derived.steps.len());
    for step in &derived.steps {
        // A link through a folded key joins on a column the source does not
        // hold; such a time is computed by the client instead (`date-keys.md`).
        if [&step.link, &step.parent_column]
            .iter()
            .any(|c| c.starts_with(sdm_contract::names::FOLDED_PREFIX))
        {
            return None;
        }
        let link = column(at, &step.link)?;
        let key = column(&step.parent, &step.parent_column)?;
        if !(link.received == key.received || whole(&link.received) && whole(&key.received)) {
            return None;
        }
        let parent = description.tables.iter().find(|t| t.name == step.parent)?;
        // A table whose own time is derived is read through as it stands.
        let mut table = parent.source.clone();
        table.derived_time = None;
        steps.push(DerivedTimeStep {
            link: step.link.clone(),
            table,
            key: step.parent_column.clone(),
        });
        at = &step.parent;
    }
    let read = column(at, &derived.read)?;
    if read.timestamp_format.is_some() {
        return None;
    }
    let (reading, received) = match &read.received {
        ColumnType::Timestamp { zone: None, .. } | ColumnType::Date32 => {
            (TimeReading::Time, read.received.clone())
        }
        received if whole(received) => (TimeReading::Yyyymmdd, ColumnType::Date32),
        _ => return None,
    };
    Some((
        DerivedTimeColumn {
            column: derived.column.clone(),
            steps,
            read: derived.read.clone(),
            reading,
        },
        received,
    ))
}

/// Whether a column of `received` holds whole numbers: an integer, or a
/// decimal of no fraction.
fn whole(received: &ColumnType) -> bool {
    matches!(
        received,
        ColumnType::Int8
            | ColumnType::Int16
            | ColumnType::Int32
            | ColumnType::Int64
            | ColumnType::Uint8
            | ColumnType::Uint16
            | ColumnType::Uint32
            | ColumnType::Uint64
            | ColumnType::Decimal128 { scale: 0, .. }
            | ColumnType::Decimal256 { scale: 0, .. }
    )
}

/// The check of a column of whole numbers a source reads as dates written
/// `YYYYMMDD` itself: the first number that names no date, by the core's
/// reading of one ([`sdm_engine::time::yyyymmdd`]). A time the core derives
/// is not checked here: the core refuses such a number on each row it reads.
struct NumberCheck<'a> {
    asker: &'a Asker,
    /// The numbers' table, read with its date.
    numbers: &'a Relation,
    /// The column of numbers, and the date the source reads from it.
    read: &'a str,
    column: &'a str,
}

/// What a read the source filters itself answers the check.
enum Filtered {
    /// No row holds a number and no date.
    NoRow,
    /// This number names no date.
    NoDate(String),
    /// The row returned holds a date: the source returned a row its filters
    /// do not hold for, so the read says nothing of the others.
    Unsure,
}

impl NumberCheck<'_> {
    /// The first number that names no date, as shown; none where none does
    /// among the rows read. A source that declares the null test is asked
    /// for one row; any other is scanned within its fallback limits.
    async fn first_no_date(&self) -> Result<Option<String>, CoreError> {
        let capabilities = self.asker.capabilities()?;
        if !capabilities.derived_times || self.asker.derives(self.numbers) {
            return Ok(None);
        }
        if capabilities.filters.contains(&FilterKind::IsNull) {
            match self.filtered().await? {
                Filtered::NoRow => return Ok(None),
                Filtered::NoDate(example) => return Ok(Some(example)),
                Filtered::Unsure => {}
            }
        }
        if capabilities.fallback.is_none() {
            return Ok(None);
        }
        self.scanned().await
    }

    /// One row holding a number and no date, asked of the source with its
    /// null test and a limit of one.
    async fn filtered(&self) -> Result<Filtered, CoreError> {
        let read = one_batch(
            &crate::describe::ask(
                self.asker,
                DataRequest::Scan {
                    table: self.numbers.clone(),
                    columns: vec![self.read.to_owned()],
                    filters: vec![
                        Filter::NotNull {
                            column: self.read.to_owned(),
                        },
                        Filter::IsNull {
                            column: self.column.to_owned(),
                        },
                    ],
                    limit: Some(1),
                },
            )
            .await?,
        )?;
        if read.num_rows() == 0 {
            return Ok(Filtered::NoRow);
        }
        let Some(numbers) = read.column_by_name(self.read) else {
            return Ok(Filtered::Unsure);
        };
        Ok(no_date(numbers)?.map_or(Filtered::Unsure, Filtered::NoDate))
    }

    /// The first number naming no date among the rows one scan of the
    /// column reads, a page at a time, within the provider's fallback
    /// limits: the scan stops at that number, or at the limits.
    async fn scanned(&self) -> Result<Option<String>, CoreError> {
        let limits = self.asker.fallback_limits()?;
        let mut table = self.numbers.clone();
        table.derived_time = None;
        let request = DataRequest::Scan {
            table,
            columns: vec![self.read.to_owned()],
            filters: vec![Filter::NotNull {
                column: self.read.to_owned(),
            }],
            limit: Some(limits.max_rows),
        };
        let budget = |rows: u64| Budget {
            rows: limits.max_rows.saturating_sub(rows),
            bytes: limits.max_bytes,
            copies: 1,
            per_row: 0,
            past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
            past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
        };
        let mut scan = self.asker.fetch_within(request.clone(), budget(0))?;
        let mut rows = 0u64;
        while let Some(reply) = scan.next_page(budget(rows)).await {
            let data = match crate::describe::data(reply, "scan") {
                Ok(data) => data,
                // Rows past the limits are not read.
                Err(error) if error.sentence == Sentence::FallbackLimit => return Ok(None),
                Err(error) => return Err(error),
            };
            for batch in data.batches {
                rows = rows.saturating_add(batch.num_rows() as u64);
                if let Some(numbers) = batch.column_by_name(self.read)
                    && let Some(example) = no_date(numbers)?
                {
                    return Ok(Some(example));
                }
            }
        }
        Ok(None)
    }
}

/// The first of `numbers` that names no date, as shown, each read as
/// [`Times::read`] reads a whole number: one past what an int64 holds
/// names none.
fn no_date(numbers: &ArrayRef) -> Result<Option<String>, CoreError> {
    let wide = arrow_cast::cast(numbers, &arrow_schema::DataType::Int64)
        .map_err(|_| internal("whole numbers could not be read as int64"))?;
    let wide = wide
        .as_primitive_opt::<arrow_array::types::Int64Type>()
        .ok_or_else(|| internal("whole numbers did not read as int64"))?;
    let Some(row) = (0..numbers.len()).find(|&row| {
        numbers.is_valid(row)
            && (wide.is_null(row) || sdm_engine::time::yyyymmdd(wide.value(row)).is_none())
    }) else {
        return Ok(None);
    };
    arrow_cast::display::array_value_to_string(numbers, row)
        .map(Some)
        .map_err(|_| internal("a whole number could not be shown"))
}

/// Refuses, as a read computing the time does ([`Times::read`]), where
/// whole numbers a source reads as a time of `graph`'s ([`operational`])
/// name no date, naming the column and the first such number; then warns
/// of the rows a time read through links is missing for, counted, less
/// those whose date is too far to hold, which `times` says apart
/// ([`Times::warn_far`]).
pub(crate) async fn warn_unread(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    source: bool,
) -> Result<(), CoreError> {
    for table in &graph.tables {
        let Some(time) = table.source.derived_time.as_deref() else {
            continue;
        };
        if time.reading != TimeReading::Yyyymmdd {
            continue;
        }
        let mut numbers = time
            .steps
            .last()
            .map_or_else(|| table.source.clone(), |step| step.table.clone());
        numbers.derived_time = Some(Box::new(DerivedTimeColumn {
            column: time.column.clone(),
            steps: Vec::new(),
            read: time.read.clone(),
            reading: TimeReading::Yyyymmdd,
        }));
        let check = NumberCheck {
            asker,
            numbers: &numbers,
            read: &time.read,
            column: &time.column,
        };
        let Some(example) = check.first_no_date().await? else {
            continue;
        };
        let column = if time.steps.is_empty() {
            format!("{}.{}", table.name, time.read)
        } else {
            let path = sdm_contract::names::derived_time_written(&time.column)
                .ok_or_else(|| internal("a linked time's column names no path"))?;
            let (steps, read) = steps_up(graph, &table.name, &path)
                .ok_or_else(|| internal("a linked time's path is not the graph's"))?;
            written_route(&table.name, &steps, &read)
        };
        return Err(CoreError::new(
            Sentence::TimeNumberNoDate,
            "a whole number read as a date names no date",
        )
        .with_field("column", Detail::text(column))
        .with_field("format", Detail::text("YYYYMMDD"))
        .with_field("example", Detail::text(example)));
    }
    if !source {
        return Ok(());
    }
    // The warning counts missing dates on the source, including discarded keys.
    let asker = &asker.with_incomplete_keys();
    for table in &graph.tables {
        let Some(column) = table.time_column.as_ref() else {
            continue;
        };
        let Some(path) =
            sdm_contract::names::derived_time_written(column).filter(|p| p.contains('.'))
        else {
            continue;
        };
        // A group's membership rows copy the date of the rows they count.
        // That date is read, and its missing values counted, on those
        // rows' own table.
        if sdm_contract::names::is_core_table(&table.name) {
            continue;
        }
        let (steps, read) = steps_up(graph, &table.name, &path)
            .ok_or_else(|| internal("a linked time's path is not the graph's"))?;
        let route = written_route(&table.name, &steps, &read);
        // A time the run derives reads a date too far to hold as none, and
        // records each such row it reads: one count reads each row once.
        let far_before = times.far_read(&table.name, &route);
        // Count the fact relation, never its date dimension: many facts
        // may refer to one missing date, including through several hops.
        let unread = super::row_count(
            &crate::describe::ask(
                asker,
                DataRequest::CountRows {
                    table: table.source.clone(),
                    filters: vec![Filter::IsNull {
                        column: column.clone(),
                    }],
                },
            )
            .await?,
        )?;
        let far = times.far_read(&table.name, &route) - far_before;
        if unread > far {
            let rows = super::row_count(
                &crate::describe::ask(
                    asker,
                    DataRequest::CountRows {
                        table: table.source.clone(),
                        filters: vec![Filter::NotNull {
                            column: column.clone(),
                        }],
                    },
                )
                .await?,
            )?;
            let rows = rows
                .checked_add(unread)
                .ok_or_else(|| internal("linked time row counts exceed their population"))?;
            warn_missing(asker, &table.name, &route, unread - far, rows);
        }
    }
    Ok(())
}

/// Each table of `graph` whose time is read through links, and that path
/// as a query writes it ([`written_route`]).
pub(super) fn routes(graph: &Graph) -> BTreeMap<String, String> {
    graph
        .tables
        .iter()
        .filter_map(|table| {
            let column = table.time_column.as_ref()?;
            let path =
                sdm_contract::names::derived_time_written(column).filter(|p| p.contains('.'))?;
            let (steps, read) = steps_up(graph, &table.name, &path)?;
            Some((
                table.name.clone(),
                written_route(&table.name, &steps, &read),
            ))
        })
        .collect()
}

/// The steps up `graph`'s links that `path` (`oid.placed`) names from
/// `table`, and the column read at their end.
fn steps_up(graph: &Graph, table: &str, path: &str) -> Option<(Vec<Step>, String)> {
    let mut at = table;
    let mut rest = path;
    let mut steps = Vec::new();
    while graph.table(at)?.column(rest).is_none() {
        let (edge, after) = graph.edges.iter().find_map(|edge| {
            let [link] = edge.child_columns.as_slice() else {
                return None;
            };
            let after = rest.strip_prefix(link.as_str())?.strip_prefix('.')?;
            (edge.child == at && edge.parent_columns.len() == 1).then_some((edge, after))
        })?;
        steps.push(Step {
            link: edge.child_columns[0].clone(),
            parent: edge.parent.clone(),
            parent_column: edge.parent_columns[0].clone(),
        });
        at = &edge.parent;
        rest = after;
    }
    Some((steps, rest.to_owned()))
}

/// A time `table` reads through links, as a query writes its path:
/// `items.oid -> orders.oid -> orders.placed`.
pub(super) fn written_route(table: &str, steps: &[Step], read: &str) -> String {
    let mut at = table;
    let mut parts = Vec::with_capacity(2 * steps.len() + 1);
    for step in steps {
        parts.push(format!("{at}.{}", step.link));
        parts.push(format!("{}.{}", step.parent, step.parent_column));
        at = &step.parent;
    }
    parts.push(format!("{at}.{read}"));
    parts.join(" -> ")
}

/// Warns that `unread` of `rows` rows of `table` have no time through
/// `route` ([`written_route`]).
pub(super) fn warn_missing(asker: &Asker, table: &str, route: &str, unread: u64, rows: u64) {
    if unread == 0 {
        return;
    }
    // The sentence writes `{table}.{column}`: the route after the table.
    let after = route
        .strip_prefix(table)
        .and_then(|rest| rest.strip_prefix('.'))
        .unwrap_or(route);
    asker.warn(
        CoreWarning::new(
            Sentence::LinkedTimeValuesMissing,
            "linked times missing from source facts",
        )
        .with_field("table", Detail::text(table))
        .with_field("column", Detail::text(after))
        .with_field("unread", Detail::Scalar(Scalar::UInt64(unread)))
        .with_field("rows", Detail::Scalar(Scalar::UInt64(rows))),
    );
}

/// Each table of `derived` read as the run reads it from here on
/// ([`DerivedTime`]): nothing is read until a request names its time, and
/// then only the rows and columns that request asks, and the columns of
/// the tables up its path.
pub(crate) fn register(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    derived: &[Derived],
) -> Result<(), CoreError> {
    for one in derived {
        let table = table(graph, &one.table)?;
        let mut wanted: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for (at, step) in one.steps.iter().enumerate() {
            let next = one
                .steps
                .get(at + 1)
                .map_or(one.read.as_str(), |s| s.link.as_str());
            let columns = wanted.entry(step.parent.as_str()).or_default();
            columns.insert(step.parent_column.clone());
            columns.insert(next.to_owned());
        }
        let up = wanted
            .into_iter()
            .map(|(name, columns)| {
                Ok((
                    self::table(graph, name)?.clone(),
                    columns.into_iter().collect(),
                ))
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let raw = one
            .steps
            .first()
            .map_or_else(|| one.read.clone(), |s| s.link.clone());
        let whole_numbers = one.steps.is_empty()
            && table.column(&one.read).is_some_and(|c| {
                c.timestamp_format.is_none() && sdm_schema::derive::whole_numbers(c.dtype)
            });
        asker.derive_time(
            table.source.clone(),
            Arc::new(DerivedTime {
                derived: one.clone(),
                table: table.clone(),
                times: times.reading(
                    (!one.steps.is_empty())
                        .then(|| written_route(&one.table, &one.steps, &one.read)),
                ),
                up,
                parents: Mutex::new(ParentCache::default()),
                raw,
                whole_numbers,
            }),
        );
    }
    Ok(())
}

/// Transform each raw page before requesting the next one. The source's
/// raw-row safety bound stays cumulative; a scan's output limit counts only
/// rows remaining after the derived clock's filters.
pub(crate) fn scan(
    asker: Asker,
    time: Arc<DerivedTime>,
    request: DataRequest,
    remaining: Option<Budget>,
) -> Result<Ask, CoreError> {
    let limits = asker.fallback_limits()?;
    let mut budget = Budget {
        rows: limits.max_rows,
        bytes: limits.max_bytes,
        copies: 2,
        per_row: 64,
        past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    if let Some(remaining) = remaining {
        if remaining.rows <= budget.rows {
            budget.rows = remaining.rows;
            budget.past_rows = remaining.past_rows;
        }
        if remaining.bytes <= budget.bytes {
            budget.bytes = remaining.bytes;
            budget.past_bytes = remaining.past_bytes;
        }
        budget.copies = budget.copies.max(remaining.copies);
        budget.per_row = budget.per_row.max(remaining.per_row);
    }
    let DataRequest::Scan {
        table,
        columns,
        filters,
        limit,
    } = request
    else {
        return Err(internal("a derived time's scan is not a scan"));
    };
    let hidden = time.column();
    let (kept, mut sent): (Vec<Filter>, Vec<Filter>) = filters
        .into_iter()
        .partition(|filter| filter.columns().contains(&hidden));
    sent.extend(time.sent_for(&asker, &kept)?);
    let mut asked: Vec<String> = columns
        .iter()
        .filter(|column| *column != hidden)
        .cloned()
        .collect();
    asked.push(time.raw.clone());
    for filter in &kept {
        asked.extend(
            filter
                .columns()
                .into_iter()
                .filter(|column| *column != hidden)
                .map(str::to_owned),
        );
    }
    let requested_limit = if kept.is_empty() { limit } else { None };
    let source_limit = match (requested_limit, budget.rows.checked_add(1)) {
        (Some(asked), Some(bounded)) => Some(asked.min(bounded)),
        (asked, bounded) => asked.or(bounded),
    };
    let mut raw_request = DataRequest::Scan {
        table,
        columns: unique(asked),
        filters: sent,
        limit: source_limit,
    };
    let replay_request = raw_request.clone();
    let mut replay_keys = BTreeMap::new();
    if time.text_source() {
        let mut renamed = BTreeMap::new();
        for id in raw_request.key_sets() {
            let data = asker.taken(id)?;
            for batch in &data.batches {
                budget.bytes = budget
                    .bytes
                    .saturating_sub(crate::memory::batch_bytes(batch)?);
            }
            renamed.insert(
                id,
                asker.attach(crate::run::Attachment::Arrow(data.clone()))?,
            );
            replay_keys.insert(id, data);
        }
        raw_request.rename_attachments(&renamed);
    }
    let replay = Arc::new(TextScan {
        request: replay_request,
        keys: replay_keys,
        order: Mutex::new(None),
    });
    let raw = asker.fetch_within(raw_request, budget.clone())?;
    let accepted = Arc::new(Mutex::new(0u64));
    let page_asker = asker.clone();
    // A selective scan can stop as soon as its requested rows are found.
    let mode = if limit.is_some_and(|n| n <= budget.rows) {
        PageMode::Single
    } else {
        time.page_mode(&asker)?
    };
    Ok(
        asker.map_pages(raw, budget, mode, move |data, page_budget| {
            let asker =
                page_asker.with_retained_memory(limits.max_bytes.saturating_sub(page_budget.bytes));
            let time = Arc::clone(&time);
            let kept = kept.clone();
            let columns = columns.clone();
            let accepted = Arc::clone(&accepted);
            let replay = Arc::clone(&replay);
            Box::pin(async move {
                match scan_page(
                    &asker,
                    &time,
                    data,
                    &kept,
                    &columns,
                    (limit, &accepted),
                    &replay,
                )
                .await
                {
                    Ok((data, done)) => (Reply::Fetch(FetchResult::Data(data)), done),
                    Err(error) => (Reply::Fetch(FetchResult::Refused(error)), true),
                }
            })
        }),
    )
}

struct TextScan {
    request: DataRequest,
    keys: BTreeMap<sdm_contract::data::AttachmentId, ArrowData>,
    order: Mutex<Option<sdm_engine::time::text::Order>>,
}

async fn scan_page(
    asker: &Asker,
    time: &DerivedTime,
    data: ArrowData,
    kept: &[Filter],
    columns: &[String],
    selection: (Option<u64>, &Mutex<u64>),
    replay: &TextScan,
) -> Result<(ArrowData, bool), CoreError> {
    let (limit, accepted) = selection;
    let batch = one_batch(&data)?;
    let retained = crate::memory::batch_bytes(&batch)?.saturating_mul(2);
    let mut rows = time
        .derive_page(
            &asker.with_retained_memory(retained),
            &batch,
            || {
                let mut request = replay.request.clone();
                let mut renamed = BTreeMap::new();
                for (id, data) in &replay.keys {
                    renamed.insert(
                        *id,
                        asker.attach(crate::run::Attachment::Arrow(data.clone()))?,
                    );
                }
                request.rename_attachments(&renamed);
                Ok(request)
            },
            &replay.order,
        )
        .await?;
    if !kept.is_empty() {
        let mask = crate::value_filter::may_hold(&rows, kept)?;
        rows = arrow_select::filter::filter_record_batch(&rows, &mask.into())
            .map_err(|_| internal("a derived time's filters do not apply"))?;
    }
    let done = {
        let mut accepted = lock(accepted);
        if let Some(limit) = limit {
            let remaining = usize::try_from(limit.saturating_sub(*accepted)).unwrap_or(usize::MAX);
            rows = rows.slice(0, rows.num_rows().min(remaining));
        }
        *accepted = accepted.saturating_add(rows.num_rows() as u64);
        limit.is_some_and(|limit| *accepted >= limit)
    };
    let indices: Vec<usize> = columns
        .iter()
        .map(|name| {
            rows.schema()
                .index_of(name)
                .map_err(|_| internal("a derived time's scan lacks a column it asked for"))
        })
        .collect::<Result<_, _>>()?;
    let rows = rows
        .project(&indices)
        .map_err(|_| internal("a derived time's columns do not project"))?;
    Ok((ArrowData::new(rows.schema(), vec![rows]), done))
}

/// Project a computed clock onto a source lookup or a seeded entity sample.
pub(crate) async fn project(asker: Asker, time: Arc<DerivedTime>, request: DataRequest) -> Reply {
    refused(projected(&asker, &time, request).await)
}

fn refused(answer: Result<Reply, CoreError>) -> Reply {
    answer.unwrap_or_else(|error| Reply::Fetch(FetchResult::Refused(error)))
}

async fn projected(
    asker: &Asker,
    time: &DerivedTime,
    request: DataRequest,
) -> Result<Reply, CoreError> {
    let hidden = time.column();
    let mut raw = request.clone();
    let mut require_date = false;
    let asked = match &mut raw {
        DataRequest::Lookup { columns, .. } => columns,
        DataRequest::SampleEntities {
            columns, filters, ..
        } => {
            for filter in filters {
                if let Filter::NotNull { column } = filter
                    && column == hidden
                {
                    *column = time.raw.clone();
                    require_date = true;
                }
            }
            columns
        }
        _ => return Err(internal("expected a lookup or an entity sample")),
    };
    let columns = std::mem::take(asked);
    asked.extend(columns.iter().filter(|c| *c != hidden).cloned());
    if !asked.contains(&time.raw) {
        asked.push(time.raw.clone());
    }
    let width = asked.len();
    let reply = asker.fetch(raw)?.await;
    let Reply::Fetch(FetchResult::Data(data)) = reply else {
        return Ok(reply);
    };
    // A sample can miss the rows that decide day/month order, or draw
    // blanks that pass NOT NULL. Sample the parsed population in either case.
    let rows = match time.derive(asker, &one_batch(&data)?).await {
        Err(e)
            if matches!(request, DataRequest::SampleEntities { .. })
                && (e.sentence == Sentence::FrameTimeOrder
                    || e.fields.get("rule") == Some(&Detail::text("text_time_order"))) =>
        {
            return Ok(asker.fallback(&request)?.await);
        }
        result => result?,
    };
    if require_date && named(&rows, hidden)?.null_count() > 0 {
        return Ok(asker.fallback(&request)?.await);
    }
    // The seed's batch position and its count lead, as the source gave
    // them; then the columns asked, in order.
    let leading = rows
        .num_columns()
        .checked_sub(width + 1)
        .ok_or_else(|| internal("a projected answer lacks its columns"))?;
    let schema = rows.schema();
    let mut indices: Vec<usize> = (0..leading).collect();
    for name in &columns {
        indices.push(
            schema
                .index_of(name)
                .map_err(|_| internal("a derived time's projection lacks a requested column"))?,
        );
    }
    let rows = rows
        .project(&indices)
        .map_err(|_| internal("a derived time's columns do not project"))?;
    Ok(Reply::Fetch(FetchResult::Data(ArrowData::new(
        rows.schema(),
        vec![rows],
    ))))
}

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn unique(names: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(name.clone()))
        .collect()
}

fn table<'g>(graph: &'g Graph, name: &str) -> Result<&'g Table, CoreError> {
    graph
        .table(name)
        .ok_or_else(|| internal("a derived time's table is not the graph's"))
}

#[cfg(test)]
mod tests {
    use sdm_contract::Scalar;
    use sdm_contract::data::Bound;
    use sdm_contract::types::Unit;

    use super::day_number;

    fn at(value: i64, unit: Unit) -> Bound {
        Bound {
            value: Scalar::Timestamp {
                unit,
                zone: None,
                value,
            },
            inclusive: true,
        }
    }

    #[test]
    fn a_bound_is_the_number_of_the_day_it_falls_on() {
        // 2024-03-01T00:00Z and a second before it.
        let midnight = 1_709_251_200;
        assert_eq!(
            day_number(&at(midnight * 1_000_000_000, Unit::Ns)),
            Some(20_240_301)
        );
        assert_eq!(
            day_number(&at((midnight - 1) * 1_000_000, Unit::Us)),
            Some(20_240_229)
        );
        assert_eq!(
            day_number(&Bound {
                value: Scalar::Date32(19_783),
                inclusive: false
            }),
            Some(20_240_301)
        );
    }

    #[test]
    fn a_bound_no_day_number_names_or_of_a_zone_bounds_nothing() {
        // Before the year 1.
        assert_eq!(day_number(&at(i64::MIN, Unit::Us)), None);
        let zoned = Bound {
            value: Scalar::Timestamp {
                unit: Unit::Us,
                zone: Some("UTC".into()),
                value: 0,
            },
            inclusive: true,
        };
        assert_eq!(day_number(&zoned), None);
        assert_eq!(
            day_number(&Bound {
                value: Scalar::Int64(1),
                inclusive: true
            }),
            None
        );
    }
}

#[cfg(test)]
mod parent_cache_tests {
    use super::*;
    use crate::{CompositionRoot, Run};
    use arrow_array::Int64Array;
    use sdm_contract::Step;
    use sdm_contract::data::ProviderChoice;
    use sdm_contract::ops::{
        DescribedColumn, Dtype, OperationResult, QueryValidation, SamplerMemo, Stype,
    };
    use sdm_engine::time::text::Reader;

    #[test]
    fn an_ambiguous_text_page_uses_later_column_evidence() {
        use arrow_array::{StringArray, TimestampNanosecondArray};
        for max_rows in [2, 100] {
            let caps = serde_json::from_value(serde_json::json!({
                "optional": [], "sampling": "seeded_stable", "max_seed": u64::MAX,
                "text_times": "value_by_value",
                "fallback": {"max_rows": max_rows, "max_bytes": 4096}
            }))
            .unwrap();
            let access = CompositionRoot::default()
                .data_access(&ProviderChoice::new(caps))
                .unwrap();
            let mut run = Run::with_data(access, |asker| async move {
                let column = |name: &str| DescribedColumn {
                    name: name.into(),
                    received: ColumnType::Utf8,
                    dtype: Dtype::Time,
                    stype: Stype::Timestamp,
                    timestamp_format: None,
                    stype_before_key: None,
                    nullable: false,
                    unique: false,
                    declared_type: None,
                    catalog: None,
                    exact_number: None,
                };
                let table = Table {
                    name: "events".into(),
                    source: "events".into(),
                    columns: vec![column("day"), column("clock")],
                    primary_key: None,
                    time_column: Some("clock".into()),
                    later_time_columns: Vec::new(),
                    unique_columns: Vec::new(),
                    end_time_column: None,
                };
                let rows = RecordBatch::try_from_iter([(
                    "day",
                    Arc::new(StringArray::from(vec![
                        "01/02/2024",
                        "12/31/2024",
                        "not a date",
                    ])) as ArrayRef,
                )])
                .unwrap();
                asker.hold(table.source.clone(), rows.clone());
                let time = DerivedTime {
                    derived: Derived {
                        table: "events".into(),
                        column: "clock".into(),
                        steps: vec![],
                        read: "day".into(),
                    },
                    table,
                    times: Times::new(
                        Reader::new(2024),
                        Some(sdm_contract::data::TextTimes::ValueByValue),
                        &SamplerMemo::default(),
                    ),
                    up: vec![],
                    parents: Mutex::default(),
                    raw: "day".into(),
                    whole_numbers: false,
                };
                let context = Mutex::new(None);
                let first = time
                    .derive_page(
                        &asker,
                        &rows.slice(0, 1),
                        || {
                            Ok(DataRequest::Scan {
                                table: "events".into(),
                                columns: vec!["day".into()],
                                filters: vec![],
                                limit: Some(2),
                            })
                        },
                        &context,
                    )
                    .await?;
                let read = first
                    .column_by_name("clock")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<TimestampNanosecondArray>()
                    .unwrap();
                assert_eq!(read.value(0), 1_704_153_600_000_000_000);
                assert_eq!(
                    *lock(&context),
                    Some(sdm_engine::time::text::Order::MonthFirst)
                );
                Ok(OperationResult::ValidateQuery(QueryValidation {
                    accepted: true,
                    diagnostics: vec![],
                    query: None,
                }))
            });
            assert!(matches!(run.next().unwrap(), Step::Done { .. }));
        }
    }

    #[test]
    fn cached_parent_values_share_the_current_callers_allowance() {
        let caps = serde_json::from_value(serde_json::json!({
            "optional": [], "sampling": "seeded_stable", "max_seed": u64::MAX,
            "fallback": {"max_rows": 100, "max_bytes": 4096}
        }))
        .unwrap();
        let access = CompositionRoot::default()
            .data_access(&ProviderChoice::new(caps))
            .unwrap();
        let mut run = Run::with_data(access, |asker| async move {
            let parent = Table {
                name: "parents".into(),
                source: "parents".into(),
                columns: ["id", "day"]
                    .into_iter()
                    .map(|name| DescribedColumn {
                        name: name.into(),
                        received: ColumnType::Int64,
                        dtype: Dtype::Int64,
                        stype: Stype::Numerical,
                        timestamp_format: None,
                        stype_before_key: None,
                        nullable: false,
                        unique: false,
                        declared_type: None,
                        catalog: None,
                        exact_number: None,
                    })
                    .collect(),
                primary_key: Some("id".into()),
                time_column: None,
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),
                end_time_column: None,
            };
            asker.hold(
                parent.source.clone(),
                RecordBatch::try_from_iter([
                    ("id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
                    (
                        "day",
                        Arc::new(Int64Array::from(vec![20240101])) as ArrayRef,
                    ),
                ])
                .unwrap(),
            );
            let time = DerivedTime {
                derived: Derived {
                    table: "facts".into(),
                    column: "clock".into(),
                    steps: vec![sdm_schema::derive::Step {
                        link: "parent".into(),
                        parent: parent.name.clone(),
                        parent_column: "id".into(),
                    }],
                    read: "day".into(),
                },
                table: parent.clone(),
                times: Times::new(Reader::new(2024), None, &SamplerMemo::default()),
                up: vec![],
                parents: Mutex::default(),
                raw: "parent".into(),
                whole_numbers: false,
            };
            let asked: ArrayRef = Arc::new(Int64Array::from(vec![1; 32]));
            let values = time
                .parent_values(&asker, &parent, "id", "day", &asked)
                .await?;
            assert_eq!(values.len(), 32);
            // The first allowance cannot retain the cache; the second can
            // retain its keys/workspace but cannot also align all 32 values.
            for allowance in [64, 1900] {
                let result = time
                    .parent_values(
                        &asker.with_retained_memory(4096 - allowance),
                        &parent,
                        "id",
                        "day",
                        &asked,
                    )
                    .await;
                let error = result.expect_err("cached alignment must use the remaining allowance");
                assert_eq!(error.sentence, Sentence::FallbackLimit);
                assert_eq!(error.fields.get("limit"), Some(&Detail::text("max_bytes")));
            }
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        assert!(matches!(run.next().unwrap(), Step::Done { .. }));
    }
}
