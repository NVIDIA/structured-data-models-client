// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-walk cache of parent rows used only to decide historical availability.
//! Lookups use distinct keys and retain only keys, parent links and clocks.

use super::*;
use sdm_engine::availability::{ClockPath, clock_paths, combine};

#[derive(Clone, Copy)]
pub(crate) struct Read<'a> {
    pub asker: &'a Asker,
    pub graph: &'a Graph,
    pub times: &'a Times,
}

impl<'a> From<&Walk<'a>> for Read<'a> {
    fn from(walk: &Walk<'a>) -> Self {
        Self {
            asker: walk.asker,
            graph: walk.availability_graph,
            times: walk.times,
        }
    }
}

#[derive(Default)]
struct Parents {
    rows: Vec<RecordBatch>,
    keys: BTreeMap<Key, Option<(usize, usize)>>,
}

pub(crate) struct Availability {
    pub paths: BTreeMap<String, Vec<ClockPath>>,
    parents: BTreeMap<String, Parents>,
    bytes: u64,
}

impl Availability {
    pub fn new(graph: &Graph) -> Self {
        Self {
            paths: clock_paths(graph),
            parents: BTreeMap::new(),
            bytes: 0,
        }
    }

    pub fn inherited(&self, table: &Table) -> bool {
        table.time_column.is_none() && !self.paths[&table.name].is_empty()
    }

    /// Read clock-link keys operationally even when their answer feature or
    /// model edge was hidden. Payload projection still uses the model graph.
    pub fn columns(
        &self,
        graph: &Graph,
        table: &Table,
        excluded: &[(String, String)],
    ) -> Vec<String> {
        let mut columns: BTreeSet<String> =
            sample_columns(graph, table, excluded).into_iter().collect();
        for path in &self.paths[&table.name] {
            if let Some(edge) = path.first() {
                columns.extend(edge.child_columns.iter().cloned());
            }
        }
        table.ordered(&columns)
    }

    /// One availability instant per input row, independent of its example.
    /// No applicable clock remains unknown; callers retain those rows and warn.
    pub async fn times(
        &mut self,
        read: Read<'_>,
        table: &Table,
        rows: &RecordBatch,
    ) -> Result<Vec<Option<i64>>, CoreError> {
        let paths = self.paths[&table.name].clone();
        let mut out = vec![Some(i64::MIN); rows.num_rows()];
        for path in paths {
            let mut current = rows.clone();
            let mut origins: Vec<usize> = (0..rows.num_rows()).collect();
            for edge in &path {
                let (foreign, _) = edge
                    .single()
                    .ok_or_else(|| internal("an availability link is not folded"))?;
                let parent = table_named(read.graph, &edge.parent)?;
                let child = table_named(read.graph, &edge.child)?;
                let values = foreign_values(child, foreign, parent, named(&current, foreign)?)?;
                self.load(
                    read,
                    parent,
                    named(&current, foreign)?,
                    &values,
                    rows.get_array_memory_size() as u64 + current.get_array_memory_size() as u64,
                )
                .await?;
                let cache = &self.parents[&parent.name];
                let mut next = Vec::new();
                let mut kept = Vec::new();
                for (at, value) in values.iter().enumerate() {
                    match value
                        .as_ref()
                        .and_then(|key| cache.keys.get(key))
                        .copied()
                        .flatten()
                    {
                        Some((batch, row)) => {
                            next.push((batch, row));
                            kept.push(origins[at]);
                        }
                        None => out[origins[at]] = None,
                    }
                }
                origins = kept;
                if next.is_empty() {
                    break;
                }
                current = arrow_select::interleave::interleave_record_batch(
                    &cache.rows.iter().collect::<Vec<_>>(),
                    &next,
                )
                .map_err(|_| internal("availability parent rows could not be selected"))?;
            }
            if origins.is_empty() {
                continue;
            }
            let clock_table = path.last().map_or(table, |edge| {
                read.graph.table(&edge.parent).expect("planned clock table")
            });
            let time = clock_table
                .time_column
                .as_deref()
                .ok_or_else(|| internal("an availability path has no clock"))?;
            let clock = named(&current, time)?;
            for (row, &origin) in origins.iter().enumerate() {
                out[origin] = combine(out[origin], instant(clock, row));
            }
        }
        Ok(out)
    }

    /// Widen the same ordered source request until enough eligible rows are
    /// known. Filtering precedes the original per-seed limit; a future row
    /// never consumes a neighbor slot or changes the original ordering.
    pub async fn neighbors(
        &mut self,
        walk: &Walk<'_>,
        table: &Table,
        mut request: DataRequest,
        mut answer: RecordBatch,
        examples: &[usize],
        seed_rows: &RecordBatch,
    ) -> Result<RecordBatch, CoreError> {
        use sdm_contract::data::NeighborLimit;
        if !self.inherited(table) {
            return Ok(answer);
        }
        let original = match &request {
            DataRequest::Neighbors {
                per_seed: Some(NeighborLimit::Unsigned(limit)),
                ..
            } => *limit,
            // Preserve the provider's existing refusal/empty behavior for
            // signed and expression bounds, but still cut unavailable rows.
            _ => u64::MAX,
        };
        let mut requested = original;
        loop {
            let positions = batches(&answer, examples.len())?;
            let available = self.times(Read::from(walk), table, &answer).await?;
            let mut read = vec![0u64; examples.len()];
            let mut kept = vec![0u64; examples.len()];
            let mut taken = Vec::new();
            for (row, &seed) in positions.iter().enumerate() {
                read[seed] += 1;
                let anchor = walk.anchors[examples[seed]];
                if anchor != sample::MISSING_ANCHOR
                    && available[row].is_some_and(|time| time <= anchor)
                    && kept[seed] < original
                {
                    kept[seed] += 1;
                    taken.push(row);
                }
            }
            if matches!(
                &request,
                DataRequest::Neighbors {
                    per_seed: Some(NeighborLimit::Expression { .. }),
                    ..
                }
            ) && taken.len() != answer.num_rows()
            {
                return Err(CoreError::new(
                    Sentence::HistoricalNeighborExpression,
                    "opaque neighbor bound cannot be reapplied after availability filtering",
                ));
            }
            if read
                .iter()
                .zip(&kept)
                .all(|(&read, &kept)| read < requested || kept >= original)
                || original == u64::MAX
            {
                return take(&answer, &taken);
            }
            requested = requested.saturating_mul(2).max(requested.saturating_add(1));
            if let DataRequest::Neighbors {
                per_seed, seeds, ..
            } = &mut request
            {
                *per_seed = Some(NeighborLimit::Unsigned(requested));
                // Binding or fallback consumes key attachments. Reuse the
                // seed values, never the consumed attachment identifier.
                seeds.attachment = walk.asker.attach(crate::run::Attachment::Arrow(
                    crate::run::ArrowData::new(seed_rows.schema(), vec![seed_rows.clone()]),
                ))?;
            }
            // Release the previous, wider candidate answer before fetching
            // the next prefix. The cache survives, not rejected feature rows.
            drop(answer);
            answer = walk.times.read(
                walk.asker,
                table,
                one_batch(&bounded(walk.asker, request.clone(), self.bytes).await?)?,
            )?;
        }
    }

    async fn load(
        &mut self,
        read: Read<'_>,
        table: &Table,
        seeds: &ArrayRef,
        keys: &[Option<Key>],
        transient: u64,
    ) -> Result<(), CoreError> {
        let cache = self.parents.entry(table.name.clone()).or_default();
        let mut distinct = BTreeSet::new();
        let missing: Vec<usize> = keys
            .iter()
            .enumerate()
            .filter_map(|(row, key)| {
                key.as_ref()
                    .filter(|key| !cache.keys.contains_key(*key) && distinct.insert((*key).clone()))
                    .map(|_| row)
            })
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let mut names: BTreeSet<String> = read
            .graph
            .foreign_keys(&table.name)
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .collect();
        if let Some(key) = &table.primary_key {
            names.insert(key.clone());
        }
        if let Some(time) = &table.time_column {
            names.insert(time.clone());
        }
        let columns = table.ordered(&names);
        let request = sample::by_pkey(
            table,
            columns.clone(),
            key_set(
                read.asker,
                sample::seeds(take_array(seeds, &missing)?, vec![])?,
            )?,
            true,
        )?;
        let key_memory: u64 = missing
            .iter()
            .map(|&row| key_bytes(keys[row].as_ref().expect("nonnull key")))
            .sum();
        let answer = read.times.read(
            read.asker,
            table,
            one_batch(
                &bounded(
                    read.asker,
                    request.clone(),
                    self.bytes
                        .saturating_add(key_memory)
                        .saturating_add(transient),
                )
                .await?,
            )?,
        )?;
        if let Some(matches) = answer.column_by_name(sdm_contract::data::MATCHES_COLUMN) {
            let matches = matches
                .as_primitive_opt::<arrow_array::types::Int64Type>()
                .ok_or_else(|| internal("availability lookup multiplicity is not an integer"))?;
            if let Some(count) = matches.iter().flatten().find(|&count| count > 1) {
                return Err(sdm_engine::availability::repeated(
                    table,
                    (count - 1) as u64,
                ));
            }
        }
        let positions = batches(&answer, missing.len())?;
        let limits = read.asker.fallback_limits()?;
        let held = project(&answer, &columns)?;
        self.bytes = self
            .bytes
            .saturating_add(held.get_array_memory_size() as u64)
            .saturating_add(key_memory);
        if self.bytes > limits.max_bytes {
            return Err(crate::fallback::over(
                &request,
                "max_bytes",
                limits.max_bytes,
            ));
        }
        for &row in &missing {
            cache
                .keys
                .insert(keys[row].clone().expect("nonnull key"), None);
        }
        let batch = cache.rows.len();
        for (row, position) in positions.into_iter().enumerate() {
            cache.keys.insert(
                keys[missing[position]].clone().expect("nonnull key"),
                Some((batch, row)),
            );
        }
        cache.rows.push(held);
        Ok(())
    }
}

fn key_bytes(key: &Key) -> u64 {
    // Include the cache node and its key's allocated payload in the same
    // declared memory budget as Arrow buffers, without a separate threshold.
    std::mem::size_of::<(Key, Option<(usize, usize)>)>() as u64
        + match key {
            Key::Text(value) => value.len() as u64,
            _ => 0,
        }
}

pub(super) fn foreign_values(
    child: &Table,
    foreign: &str,
    parent: &Table,
    values: &ArrayRef,
) -> Result<Vec<Option<Key>>, CoreError> {
    match parent.primary_key.as_deref() {
        Some(key) if exact_text(parent, key) => keys::read_numbers(values),
        Some(key)
            if parent
                .column(key)
                .is_some_and(|column| column.received == ColumnType::Utf8) =>
        {
            keys::read(values)
        }
        _ => key_values(child, foreign, values),
    }
}

/// Apply the existing source limits while pages arrive, including the parent
/// rows already retained and the concatenation the availability check needs.
async fn bounded(
    asker: &Asker,
    request: DataRequest,
    retained: u64,
) -> Result<crate::run::ArrowData, CoreError> {
    let asker = asker.with_retained_memory(retained);
    let limits = asker.fallback_limits()?;
    let name = request.name();
    let budget = crate::run::Budget {
        rows: u64::MAX,
        bytes: limits.max_bytes,
        copies: 2,
        per_row: std::mem::size_of::<(usize, Option<i64>)>() as u64,
        past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    crate::describe::data(asker.fetch_within(request, budget)?.await, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompositionRoot, Run};
    use arrow_array::{Int64Array, TimestampNanosecondArray};
    use sdm_contract::Step;
    use sdm_contract::data::ProviderChoice;
    use sdm_contract::graph::GraphLink;
    use sdm_contract::ops::{OperationResult, QueryValidation, SamplerMemo};
    use sdm_engine::time::text::Reader;

    fn ints(values: Vec<i64>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    #[test]
    fn source_parent_lookups_batch_and_cache_all_applicable_clocks() {
        let caps = serde_json::from_value(serde_json::json!({
            "optional": [], "sampling": "seeded_stable", "max_seed": u64::MAX,
            "fallback": {"max_rows": 100, "max_bytes": 1_000_000}
        }))
        .unwrap();
        let access = CompositionRoot::default()
            .data_access(&ProviderChoice::new(caps))
            .unwrap();
        let mut run = Run::with_data(access, |asker| async move {
            let graph = Graph {
                tables: ["items", "orders", "policies"]
                    .into_iter()
                    .map(|name| Table {
                        name: name.into(),
                        source: name.into(),
                        columns: vec![],
                        primary_key: Some("id".into()),
                        time_column: (name != "items").then(|| "at".into()),
                        end_time_column: None,
                    })
                    .collect(),
                edges: vec![
                    GraphLink::one("items", "order", "orders", "id"),
                    GraphLink::one("items", "policy", "policies", "id"),
                ],
            };
            let items = RecordBatch::try_from_iter([
                ("id", ints((0..5).collect())),
                ("group", ints(vec![0; 5])),
                ("order", ints(vec![0, 1, 2, 3, 99])),
                ("policy", ints(vec![0, 1, 2, 3, 3])),
            ])
            .unwrap();
            let clock = |values| {
                RecordBatch::try_from_iter([
                    ("id", ints((0..4).collect())),
                    (
                        "at",
                        Arc::new(TimestampNanosecondArray::from(values)) as ArrayRef,
                    ),
                ])
                .unwrap()
            };
            asker.hold(
                "orders".into(),
                clock(vec![Some(20), Some(5), None, Some(10)]),
            );
            asker.hold(
                "policies".into(),
                clock(vec![Some(5), Some(20), Some(5), Some(10)]),
            );
            let times = Times::new(Reader::new(2024), None, &SamplerMemo::default());
            let read = Read {
                asker: &asker,
                graph: &graph,
                times: &times,
            };
            let mut availability = Availability::new(&graph);
            let expected = vec![Some(20), Some(20), None, Some(10), None];
            assert_eq!(
                availability.times(read, &graph.tables[0], &items).await?,
                expected
            );
            let before = availability.bytes;
            assert_eq!(
                availability.times(read, &graph.tables[0], &items).await?,
                expected
            );
            assert_eq!(
                availability.bytes, before,
                "the second batch reuses each cached parent and missing key"
            );
            assert_eq!(availability.parents["orders"].rows.len(), 1);
            assert_eq!(availability.parents["policies"].rows.len(), 1);
            asker.hold("items".into(), items.clone());
            let seed_rows = sample::seeds(ints(vec![0, 0]), vec![])?;
            let request = sample::by_fkey(
                &graph.tables[0],
                "group",
                vec!["id".into(), "group".into(), "order".into(), "policy".into()],
                key_set(&asker, seed_rows.clone())?,
                1,
                NullOrder::Last,
            )?;
            let answer = one_batch(&ask(&asker, request.clone()).await?)?;
            let hops = sdm_request::options::neighbors(
                &sdm_request::options::values(None)?,
                sdm_request::options::RunMode::Fast,
            )?;
            let walk = Walk {
                link_entity: None,
                asker: &asker,
                graph: &graph,
                availability_graph: &graph,
                values: &BTreeSet::new(),
                times: &times,
                anchors: &[10, 5],
                nulls: NullOrder::Last,
                entity: &graph.tables[0],
                neighbors: &hops,
                excluded: &[],
                lookback: &[],
            };
            let answer = availability
                .neighbors(
                    &walk,
                    &graph.tables[0],
                    request,
                    answer,
                    &[0, 1],
                    &seed_rows,
                )
                .await?;
            assert_eq!(
                answer.num_rows(),
                1,
                "only one example has an available row"
            );
            assert_eq!(
                named(&answer, "id")?
                    .as_primitive::<arrow_array::types::Int64Type>()
                    .value(0),
                3
            );
            assert_eq!(batches(&answer, 2)?, [0]);
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        assert!(matches!(run.next().unwrap(), Step::Done { .. }));
    }
}
