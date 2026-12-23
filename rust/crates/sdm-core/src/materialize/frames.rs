// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory graph ownership and reads. The shared materialization policy
//! composes these local operations without a provider or host callbacks.
use super::*;
use sdm_engine::frames::{FrameHop, FrameNeighbor, Snapshot, TemporalWindow};
use sdm_engine::random::Mt19937;
use sdm_request::payload::{SampledColumn, SampledLink, SampledTable};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

struct Owner {
    description: SourceDescription,
    snapshot: Snapshot,
    graph: Graph,
    types: sdm_schema::assemble::HostTypes,
    // Physical input types survive normalization, including DATE and zoned time.
    received_types: BTreeMap<(String, String), DataType>,
    // Normalized timestamps cannot retain each text value's calendar/offset
    // meaning. Keep shared input buffers for operations that need that meaning.
    original_time_text: BTreeMap<(String, String), ArrayRef>,
    /// Each table's rows left out for a time too far to hold, as given
    /// ([`FrameGraph::read_far_linked`]).
    far_rows: BTreeMap<String, RecordBatch>,
    folds: Vec<sdm_contract::graph::FoldedKey>,
    /// The continuing neighbor stream, shared with the graphs a request
    /// adds tables of values to ([`FrameGraph::with_tables`]).
    neighbors: Arc<Mutex<Mt19937>>,
    busy: AtomicBool,
}

/// One materializer's immutable graph and continuing neighbor stream.
/// Clones share ownership, never a global registry or a schema-wide cache.
#[derive(Clone)]
pub struct FrameGraph(Arc<Owner>);

/// Entity rows and their aligned temporal cutoffs for one graph walk.
pub(super) struct SeedRows<'a> {
    pub entity: &'a Table,
    pub keys: &'a ArrayRef,
    pub anchors: &'a [i64],
}
impl fmt::Debug for FrameGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameGraph")
            .field("tables", &self.0.description.tables.len())
            .finish_non_exhaustive()
    }
}
pub(super) struct Lease(FrameGraph);
impl Drop for Lease {
    fn drop(&mut self) {
        self.0.0.busy.store(false, Ordering::Release);
    }
}

/// Each seed's window, after its `starts` where given and not after its
/// `ends`, by whole seconds: the start's own second held, so the read
/// holds every row the exact bounds hold.
fn by_seconds(starts: Option<&[i64]>, ends: &[i64]) -> Vec<TemporalWindow> {
    let seconds = |at: i64| i128::from(at.div_euclid(1_000_000_000));
    ends.iter()
        .enumerate()
        .map(|(seed, &hi)| TemporalWindow {
            lower: starts.map(|starts| seconds(starts[seed]) - 1),
            upper: seconds(hi),
        })
        .collect()
}

impl FrameGraph {
    #[cfg(test)]
    pub(super) fn for_test(
        graph: &Graph,
        input: BTreeMap<String, RecordBatch>,
    ) -> Result<Self, CoreError> {
        Ok(Self(Arc::new(Owner {
            description: SourceDescription {
                inference: None,
                tables: vec![],
                links: vec![],
            },
            snapshot: Snapshot::new(graph, input)?,
            graph: graph.clone(),
            types: Default::default(),
            received_types: BTreeMap::new(),
            original_time_text: BTreeMap::new(),
            far_rows: BTreeMap::new(),
            folds: vec![],
            neighbors: Arc::new(Mutex::new(Mt19937::seeded(123))),
            busy: AtomicBool::new(false),
        })))
    }

    pub(super) fn lease(&self) -> Result<Lease, CoreError> {
        if self
            .0
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Err(CoreError::protocol(
                Sentence::RunBusy,
                "frame materializer is already in use",
            ));
        }
        Ok(Lease(self.clone()))
    }
    /// Every admitted row of `table`, every column.
    pub(super) fn admitted(&self, table: &str) -> Result<RecordBatch, CoreError> {
        self.0.snapshot.admitted(table)
    }

    pub(super) fn admitted_indices(&self, table: &str) -> Result<&[usize], CoreError> {
        self.0.snapshot.admitted_indices(table)
    }

    pub(super) fn column(&self, table: &str, column: &str) -> Result<ArrayRef, CoreError> {
        self.0.snapshot.column(table, column)
    }

    pub(super) fn original_time_text(&self, table: &str, column: &str) -> Option<ArrayRef> {
        self.0
            .original_time_text
            .get(&(table.to_owned(), column.to_owned()))
            .cloned()
    }

    /// This graph as `graph` holds it, for one request: the tables
    /// `replaced` names read from their rows there, every other from its
    /// rows here, sharing this graph's neighbor stream. How a request adds
    /// its tables of a column's values (`per-value-entities.md`).
    pub(super) fn with_tables(
        &self,
        graph: &Graph,
        replaced: BTreeMap<String, RecordBatch>,
    ) -> Result<FrameGraph, CoreError> {
        self.with_tables_described(graph, replaced, self.0.description.clone())
    }

    /// [`FrameGraph::with_tables`], the graph described by `description`.
    pub(super) fn with_tables_described(
        &self,
        graph: &Graph,
        mut replaced: BTreeMap<String, RecordBatch>,
        description: SourceDescription,
    ) -> Result<FrameGraph, CoreError> {
        let original_time_text = self
            .0
            .original_time_text
            .iter()
            .filter(|((table, _), _)| !replaced.contains_key(table))
            .map(|(column, values)| (column.clone(), Arc::clone(values)))
            .collect();
        let far_rows = self
            .0
            .far_rows
            .iter()
            .filter(|(table, _)| !replaced.contains_key(*table))
            .map(|(table, rows)| (table.clone(), rows.clone()))
            .collect();
        let mut input = BTreeMap::new();
        let mut primary_keys = BTreeMap::new();
        for table in &graph.tables {
            let rows = match replaced.remove(&table.name) {
                Some(rows) => rows,
                None => self.0.snapshot.admitted(&table.name)?,
            };
            input.insert(table.name.clone(), rows);
            primary_keys.insert(
                table.name.clone(),
                table.primary_key.iter().cloned().collect::<Vec<_>>(),
            );
        }
        let native = sdm_engine::graph::NativeGraph {
            topology: graph.clone(),
            primary_keys,
        };
        let snapshot = Snapshot::new_frame(&native, input, None, BTreeMap::new())?;
        Ok(FrameGraph(Arc::new(Owner {
            description,
            snapshot,
            graph: graph.clone(),
            types: self.0.types.clone(),
            received_types: self.0.received_types.clone(),
            original_time_text,
            far_rows,
            folds: self.0.folds.clone(),
            neighbors: Arc::clone(&self.0.neighbors),
            busy: AtomicBool::new(false),
        })))
    }
    /// Reads, as `times` reads `table`'s time, the time `one` gives each of
    /// `rows` through links that lead to a row left out for a date too far
    /// to hold: each such row counted as far, as a source's is
    /// ([`Times::warn_far`]), not as missing.
    pub(super) fn read_far_linked(
        &self,
        asker: &Asker,
        times: &Times,
        table: &Table,
        one: &sdm_schema::derive::Derived,
        rows: &RecordBatch,
    ) -> Result<(), CoreError> {
        let Some(last) = one.steps.last() else {
            return Ok(());
        };
        let Some(far) = self.0.far_rows.get(&last.parent) else {
            return Ok(());
        };
        let raw = super::derived::with_raw_time(one, rows, &|name| {
            if name == last.parent {
                Ok(far.clone())
            } else {
                self.admitted(name)
            }
        })?;
        times.read(asker, table, raw).map(|_| ())
    }

    pub(super) fn column_type(&self, table: &str, column: &str) -> Result<DataType, CoreError> {
        self.0.snapshot.column_type(table, column)
    }
    pub(super) fn identity_type(&self, table: &str, column: &str) -> Option<&DataType> {
        self.received_type(table, column)
    }
    pub(super) fn received_type(&self, table: &str, column: &str) -> Option<&DataType> {
        self.0
            .received_types
            .get(&(table.to_owned(), column.to_owned()))
    }
    pub(super) fn description(&self) -> SourceDescription {
        self.0.description.clone()
    }
    pub(super) fn folds(&self) -> &[sdm_contract::graph::FoldedKey] {
        &self.0.folds
    }
    pub(super) fn graph(&self) -> Graph {
        self.0.graph.clone()
    }
    pub(super) fn two_whole_values(&self, table: &str, column: &str) -> Result<bool, CoreError> {
        self.0.snapshot.two_whole_values(table, column)
    }
    pub(super) fn time_bounds(&self, table: &str) -> Result<(Option<i64>, Option<i64>), CoreError> {
        self.0.snapshot.time_bounds(table)
    }
    pub(super) fn entities(
        &self,
        table: &Table,
        columns: &[String],
        limit: usize,
        seed: &Seed,
    ) -> Result<RecordBatch, CoreError> {
        self.0.snapshot.entities(
            &table.name,
            columns,
            limit,
            seed.to_u128()
                .ok_or_else(|| internal("frame entity seed is too large"))?,
        )
    }
    pub(super) fn lookup(
        &self,
        table: &Table,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<RecordBatch, CoreError> {
        self.0.snapshot.lookup(&table.name, keys, columns)
    }
    pub(super) fn lookup_requested(
        &self,
        table: &Table,
        keys: &ArrayRef,
        columns: &[String],
        absent: impl FnMut(usize, bool) -> Result<(), CoreError>,
    ) -> Result<Option<RecordBatch>, CoreError> {
        self.0
            .snapshot
            .lookup_requested(&table.name, keys, columns, absent)
    }
    /// On a failed lag fetch the original scoring array still identifies
    /// callers' keys. Recheck only those in this immutable table's index.
    pub(super) fn lag_error(
        &self,
        error: CoreError,
        table: &str,
        key: &str,
        typed: &ArrayRef,
        original: &ArrayRef,
    ) -> CoreError {
        if !matches!(
            error.sentence,
            Sentence::NotInTable | Sentence::FrameTaskReferences
        ) || error.fields.get("table") != Some(&Detail::text(table))
        {
            return error;
        }
        let mut missing = sdm_engine::keys::MissingEntities::default();
        if let Err(error) = self.0.snapshot.requested_rows(table, typed, |at, time| {
            missing.record(original, at, time);
            Ok(())
        }) {
            return error;
        }
        missing
            .error(table, Some(key), "indices", || self.dropped_summary())
            .unwrap_or(error)
    }

    pub(super) fn dropped_summary(&self) -> Option<String> {
        self.0.snapshot.dropped_summary()
    }
    pub(super) fn fetch(
        &self,
        fetch: &Fetch<'_>,
        keys: &ArrayRef,
        starts: Option<&[i64]>,
        ends: &[i64],
    ) -> Result<Read, CoreError> {
        // This coarse scan must include the lower bound's second; labels
        // apply the exact exclusive nanosecond bound afterward.
        let windows = by_seconds(starts, ends);
        let columns = fetch.table.ordered(&fetch.columns);
        let time = fetch
            .table
            .time_column
            .as_deref()
            .ok_or_else(|| internal("temporal frame has no time column"))?;
        // The route leaves the aggregated table up its link, or down a
        // link pointing at it, where the table is read by the column that
        // link points at.
        let first = &fetch.path.steps[0];
        let selected = if first.up {
            self.0
                .snapshot
                .temporal_rows(&first.link, time, keys, &windows, &columns)?
        } else {
            self.0.snapshot.temporal_keyed_rows(
                &fetch.table.name,
                &super::link_column(first)?,
                time,
                keys,
                &windows,
                &columns,
            )?
        };
        Ok(Read {
            times: times_ns(named(&selected.rows, time)?, time)?,
            rows: selected.rows,
            seed: selected.batch,
        })
    }
    /// One unwindowed step along a chain of links: the rows of `edge.child`
    /// each of `keys` reaches, `columns` of them, each with its key's
    /// position.
    /// The rows of `table` whose `column`, its key or a column a link points
    /// at, holds each of `keys`, `columns` of them, each with its key's
    /// position; a key naming no row reaches nothing.
    pub(super) fn keyed(
        &self,
        table: &Table,
        column: &str,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<(RecordBatch, Vec<usize>), CoreError> {
        let selected = self
            .0
            .snapshot
            .keyed_rows(&table.name, column, keys, columns)?;
        Ok((selected.rows, selected.batch))
    }
    /// The rows of `edge.child` whose link holds each of `keys` and whose
    /// `date` is after its `starts`, where given, and not after its `ends`,
    /// `columns` of them, each with its key's position. Read by whole
    /// seconds, as [`FrameGraph::fetch`] reads: a row just past a bound
    /// may come too.
    pub(super) fn linked_within(
        &self,
        edge: &GraphLink,
        date: &str,
        keys: &ArrayRef,
        starts: Option<&[i64]>,
        ends: &[i64],
        columns: &[String],
    ) -> Result<(RecordBatch, Vec<usize>), CoreError> {
        let windows = by_seconds(starts, ends);
        let selected = self
            .0
            .snapshot
            .temporal_rows(edge, date, keys, &windows, columns)?;
        Ok((selected.rows, selected.batch))
    }
    pub(super) fn linked(
        &self,
        edge: &GraphLink,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<(RecordBatch, Vec<usize>), CoreError> {
        let selected = self.0.snapshot.linked_rows(edge, keys, columns)?;
        Ok((selected.rows, selected.batch))
    }
    pub(super) fn walk(
        &self,
        graph: &Graph,
        seeds: SeedRows<'_>,
        hops: &options::Hops,
        excluded: &[(String, String)],
        seed: Option<u128>,
    ) -> Result<crate::subgraph::Walked, CoreError> {
        let SeedRows {
            entity,
            keys,
            anchors,
        } = seeds;
        let rows = self.0.snapshot.entity_rows(&entity.name, keys)?;
        let mut counts = Vec::new();
        // Hops past as many as the snapshot holds rows reach nothing more,
        // so a count of hops past it is walked as that many.
        let most = self.0.snapshot.rows().saturating_add(1);
        for hop in (0..most).map_while(|at| hops.get(at)) {
            match hop {
                options::Hop::Keep(n) => {
                    counts.push(i64::try_from(*n).map_err(|_| not_yet("frame_neighbor_count"))?)
                }
                options::Hop::Stop => break,
                options::Hop::Negative(_) => counts.push(-1),
                options::Hop::Expression(_) => return Err(not_yet("frame_neighbor_expression")),
            }
        }
        let mut rng = self
            .0
            .neighbors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(seed) = seed {
            *rng = Mt19937::seeded(
                u32::try_from(seed).map_err(|_| internal("frame neighbor seed exceeds u32"))?,
            );
        }
        let rules: Vec<_> = graph
            .edges
            .iter()
            .flat_map(|edge| {
                [false, true].map(|reversed| FrameHop {
                    edge: edge.clone(),
                    reversed,
                    steps: counts.iter().copied().map(FrameNeighbor::Count).collect(),
                })
            })
            .collect();
        let walked = self.0.snapshot.walk_configured(
            &self.0.graph,
            &entity.name,
            &rows,
            anchors,
            &rules,
            &mut rng,
        )?;
        drop(rng);
        let mut tables = Vec::new();
        for table in walked.tables {
            let meaning = graph
                .table(&table.name)
                .ok_or_else(|| internal("sampled frame lost its schema"))?;
            let mut names = crate::subgraph::sample_columns(graph, meaning, excluded);
            // The snapshot already read operational clocks. This projection
            // builds model features, so excluded clocks must not reappear.
            names.retain(|name| {
                !excluded
                    .iter()
                    .any(|(table, column)| table == &meaning.name && column == name)
            });
            if let Some(key) = &meaning.primary_key
                && !names.contains(key)
            {
                names.push(key.clone());
            }
            let mut columns = Vec::new();
            for name in &names {
                let array = named(&table.rows, name)?.clone();
                let text = meaning.column(name).is_some_and(|c| c.stype == Stype::Text);
                columns.push((
                    name.clone(),
                    if text {
                        SampledColumn::Words(words(&array)?)
                    } else {
                        SampledColumn::Arrow(array)
                    },
                ));
            }
            tables.push(SampledTable {
                name: table.name,
                primary_key: meaning.primary_key.clone(),
                batch: table.batch,
                stypes: graph
                    .features(meaning)
                    .into_iter()
                    .filter(|(name, _)| names.contains(name))
                    .collect(),
                columns,
            });
        }
        let links = walked
            .links
            .into_iter()
            .map(|link| {
                let fkey = link.edge.column()?.to_owned();
                let unique = crate::subgraph::pointed_unique(
                    graph,
                    &link.edge.child,
                    &fkey,
                    &link.edge.parent,
                );
                Ok(SampledLink {
                    fkey,
                    src: link.edge.child,
                    dst: link.edge.parent,
                    pairs: link.pairs,
                    unique,
                })
            })
            .collect::<Result<_, CoreError>>()?;
        Ok(crate::subgraph::Walked { tables, links })
    }
}

/// `data`, the rows of frame `table`, with each hidden column `folds`
/// gives the table appended, folded from its parts.
fn with_folds(
    data: ArrowData,
    table: &str,
    folds: &[sdm_contract::graph::FoldedKey],
) -> Result<ArrowData, CoreError> {
    let mine: Vec<&sdm_contract::graph::FoldedKey> =
        folds.iter().filter(|f| f.table == table).collect();
    if mine.is_empty() {
        return Ok(data);
    }
    let rows = one_batch(&data)?;
    let mut fields = rows.schema().fields().to_vec();
    let mut columns = rows.columns().to_vec();
    for fold in mine {
        if fields.iter().any(|f| f.name() == &fold.column) {
            continue;
        }
        let values = sdm_engine::fold::encode(&rows, &fold.parts, &[])?;
        fields.push(Arc::new(arrow_schema::Field::new(
            &fold.column,
            arrow_schema::DataType::Utf8,
            true,
        )));
        columns.push(Arc::new(values));
    }
    let schema = Arc::new(arrow_schema::Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns)
        .map_err(|_| internal("a folded key does not align with its frame"))?;
    Ok(ArrowData::new(schema, vec![batch]))
}

pub(crate) fn prepare(
    asker: &Asker,
    input: sdm_contract::frames::PrepareFrameGraph,
    mut attachments: crate::run::Attachments,
    facts: &HostFacts,
) -> Result<OperationResult, CoreError> {
    let held = crate::attached::take_json(&mut attachments, input.schema)?;
    let names: Vec<String> = crate::attached::take_json(&mut attachments, input.names)?;
    if names.len() != input.tables.len() {
        return Err(internal("frame table names and attachments differ"));
    }
    let read = sdm_schema::held::read(held, &BTreeMap::new(), true)?;
    // Each key of several columns, and each foreign key of several, folded
    // into one hidden column of its table, by the codec every route folds
    // with (`composite-keys.md`): the graph keys and links by it alone.
    let folded = sdm_schema::fold::operational(&read.description);
    // Each table whose time is derived given its hidden time column, from
    // the frames' rows below (`sdm_schema::derive`).
    let (description, derived) = sdm_schema::derive::operational(&folded.description);
    let native = sdm_engine::graph::NativeGraph::new(&description)?;
    let graph = native.topology.clone();
    let times = Times::for_frames(crate::describe::text_reader(facts)?);
    let mut tables = BTreeMap::new();
    let mut received_types = BTreeMap::new();
    let mut original_time_text = BTreeMap::new();
    let mut far_rows = BTreeMap::new();
    for (name, id) in names.into_iter().zip(input.tables) {
        let Some(Attachment::Arrow(data)) = attachments.remove(&id) else {
            return Err(internal("frame table is not Arrow"));
        };
        let identity_schema = Arc::clone(&data.schema);
        let data = crate::arrow_logical::logical(data)?;
        let original = read
            .description
            .tables
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| internal("frame table is absent from schema"))?;
        super::date_keys::validate_frame(original, &data)?;
        for field in identity_schema.fields() {
            let mut dtype = field.data_type();
            while let DataType::Dictionary(_, value) = dtype {
                dtype = value.as_ref();
            }
            received_types.insert((name.clone(), field.name().clone()), dtype.clone());
        }
        let data = with_folds(data, &name, &folded.folds)?;
        let table = graph
            .table(&name)
            .ok_or_else(|| internal("frame table is absent from schema"))?;
        let data = crate::frame_schema::graph_columns(data, table)?;
        let rows = one_batch(&data)?;
        for (field, values) in rows.schema().fields().iter().zip(rows.columns()) {
            if matches!(values.data_type(), DataType::Utf8 | DataType::LargeUtf8)
                && table
                    .column(field.name())
                    .is_some_and(|c| c.stype == sdm_contract::ops::Stype::Timestamp)
            {
                original_time_text.insert((name.clone(), field.name().clone()), Arc::clone(values));
            }
        }
        let (rows, far) = times.read_frame(asker, table, rows)?;
        if let Some(far) = far {
            far_rows.insert(name.clone(), far);
        }
        if tables.insert(name, rows).is_some() {
            return Err(internal("duplicate frame table name"));
        }
    }
    for one in &derived {
        let table = graph
            .table(&one.table)
            .ok_or_else(|| internal("frame table is absent from schema"))?;
        let rows = tables
            .get(&one.table)
            .ok_or_else(|| internal("a derived time's frame is absent"))?;
        let raw = super::derived::with_raw_time(one, rows, &|name| {
            tables
                .get(name)
                .cloned()
                .ok_or_else(|| internal("a time path's frame is absent"))
        })?;
        let route = (!one.steps.is_empty())
            .then(|| super::derived::written_route(&one.table, &one.steps, &one.read));
        let read = times.reading(route.clone()).read(asker, table, raw)?;
        if let Some(route) = &route {
            // A date too far to hold is said apart ([`Times::warn_far`]).
            let missing = super::named(&read, &one.column)?.null_count() as u64;
            super::derived::warn_missing(
                asker,
                &one.table,
                route,
                missing.saturating_sub(times.far_count(&one.table, route)),
                read.num_rows() as u64,
            );
        }
        tables.insert(one.table.clone(), read);
    }
    times.warn_far(asker);
    let identities = BTreeMap::new();
    let snapshot = Snapshot::new_frame(&native, tables, None, identities)?;
    if let Some(summary) = snapshot.dropped_summary() {
        asker.warn(
            CoreWarning::new(Sentence::FrameRowsDropped, "frame graph rows dropped")
                .with_field("summary", Detail::text(summary)),
        );
    }
    let sanitization = snapshot
        .dropped
        .iter()
        .map(|row| sdm_contract::frames::TableSanitizationReport {
            table: row.table.clone(),
            input_rows: row.input as u64,
            output_rows: (row.input - row.null_keys - row.duplicate_keys - row.null_times) as u64,
            null_primary_key_rows: row.null_keys as u64,
            duplicate_primary_key_rows: row.duplicate_keys as u64,
            null_time_rows: row.null_times as u64,
        })
        .collect();
    let owner = FrameGraph(Arc::new(Owner {
        description,
        snapshot,
        graph,
        types: read.types,
        received_types,
        original_time_text,
        far_rows,
        folds: folded.folds,
        neighbors: Arc::new(Mutex::new(Mt19937::seeded(123))),
        busy: AtomicBool::new(false),
    }));
    let graph = asker.attach(Attachment::FrameGraph(owner))?;
    Ok(OperationResult::PreparedFrameGraph(
        sdm_contract::frames::PreparedFrameGraph {
            graph,
            sanitization,
        },
    ))
}

pub(crate) async fn materialize(
    asker: Asker,
    request: sdm_contract::frames::MaterializeFrames,
    mut attachments: crate::run::Attachments,
    facts: HostFacts,
    zones: Arc<dyn sdm_engine::time::Zones>,
) -> Result<OperationResult, CoreError> {
    let Some(Attachment::FrameGraph(owner)) = attachments.remove(&request.graph) else {
        return Err(internal("frame graph owner is absent"));
    };
    let _lease = owner.lease()?;
    let call: sdm_contract::frames::FrameCall =
        crate::attached::take_json(&mut attachments, request.input)?;
    let mut keys = |id| match attachments.remove(&id) {
        Some(Attachment::Arrow(data)) => Ok(data),
        _ => Err(internal("frame keys are absent")),
    };
    let indices = request.indices.map(&mut keys).transpose()?;
    let context_indices = request.context_indices.map(keys).transpose()?;
    let values = match request.values {
        Some(id) => {
            let Some(Attachment::Bytes(bytes)) = attachments.remove(&id) else {
                return Err(internal("frame options are absent"));
            };
            Some(
                sdm_wire::json::read_options(&bytes)
                    .map_err(|_| internal("frame options are invalid JSON"))?,
            )
        }
        None => None,
    };
    let inputs = Inputs {
        filters: None,
        candidate_prediction: call.candidate_prediction,
        description: owner.0.description.clone(),
        query: call.query,
        indices,
        context_indices,
        candidates: call.candidates,
        anchor_time: call.anchor_time,
        seed: call.seed,
        unseeded: call.unseeded,
        anchor_entity: call.anchor_entity,
        values,
        options: call.options,
        most_parts: call.most_parts,
        facts,
        zones,
        memo: None,
        source: "in_memory".into(),
        pending: None,
        types: owner.0.types.clone(),
        frames: Some(owner),
        #[cfg(feature = "test-ops")]
        labels_only: false,
    };
    run(asker, inputs).await
}

pub(crate) async fn labels(
    asker: Asker,
    request: sdm_contract::labels::LabelsFrames,
    mut attachments: crate::run::Attachments,
    facts: HostFacts,
    zones: Arc<dyn sdm_engine::time::Zones>,
) -> Result<OperationResult, CoreError> {
    let Some(Attachment::FrameGraph(owner)) = attachments.remove(&request.graph) else {
        return Err(internal("frame graph owner is absent"));
    };
    let _lease = owner.lease()?;
    let call: sdm_contract::labels::LabelsCall =
        crate::attached::take_json(&mut attachments, request.input)?;
    let inputs = super::label_query::Inputs {
        description: owner.0.description.clone(),
        query: call.query,
        pending: None,
        types: owner.0.types.clone(),
        facts,
        zones,
        anchor_time: call.anchor_time,
        accuracy_coverage: call.accuracy_coverage,
        anchor_entity: call.anchor_entity,
        seed: call.seed,
        unseeded: call.unseeded,
        source: "in_memory".into(),
        frames: Some(owner),
    };
    let rows = super::label_query::extract(
        &asker,
        inputs,
        super::label_query::Options {
            size: call.size,
            max_iterations: call.max_iterations,
        },
    )
    .await?;
    super::label_query::finish(&asker, rows)
}

fn words(array: &ArrayRef) -> Result<Vec<Vec<String>>, CoreError> {
    use arrow_array::cast::AsArray;
    match array.data_type() {
        arrow_schema::DataType::Utf8 => Ok(array
            .as_string::<i32>()
            .iter()
            .map(sdm_engine::words::normalize)
            .collect()),
        arrow_schema::DataType::LargeUtf8 => Ok(array
            .as_string::<i64>()
            .iter()
            .map(sdm_engine::words::normalize)
            .collect()),
        _ => Err(internal("a frame text feature is not UTF-8 text")),
    }
}
