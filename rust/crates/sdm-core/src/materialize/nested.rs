// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nested aggregations bind to each outer row and retain the example's
//! cutoff.

use super::*;

/// Whether `windowed`'s filter holds an aggregation of its own, read for
/// each of its rows.
pub(super) fn nests(windowed: &Windowed) -> bool {
    let mut windows = Vec::new();
    if let Some(filter) = &windowed.filter {
        filter.windowed(&mut windows);
    }
    !windows.is_empty()
}

/// Which rows of one read a nested filter keeps at each anchor it was
/// read at.
pub(super) struct Masks {
    /// One mask over the read's rows for each anchor.
    masks: Vec<Vec<bool>>,
    /// Each anchor's mask.
    at: BTreeMap<i64, usize>,
}

impl Masks {
    /// Each example's mask by its anchor in `anchors`; none where no
    /// window from that anchor holds a row.
    pub(super) fn of(&self, anchors: &[i64]) -> Vec<Option<usize>> {
        anchors
            .iter()
            .map(|anchor| self.at.get(anchor).copied())
            .collect()
    }

    /// The rows each example takes, `of` its masks ([`Masks::of`]).
    pub(super) fn kept<'a>(&'a self, of: &'a [Option<usize>]) -> labels::Kept<'a> {
        labels::Kept::PerExample {
            masks: &self.masks,
            of,
        }
    }
}

/// The run a nested filter's inner rows are read in: its graph, plan and
/// times, and the asker whose allowance the outer rows share.
#[derive(Clone, Copy)]
pub(super) struct Inner<'a> {
    pub(super) graph: &'a Graph,
    pub(super) plan: &'a Plan,
    pub(super) asker: &'a Asker,
    pub(super) times: &'a Times,
}

impl<'a> Inner<'a> {
    /// The run `labelling` reads in.
    pub(super) fn of(labelling: &Labelling<'a>) -> Self {
        Inner {
            graph: labelling.graph,
            plan: labelling.plan,
            asker: labelling.asker,
            times: labelling.times,
        }
    }

    /// The rows of `fetched` that `windowed`'s filter keeps at each anchor
    /// of `asked`, sets of one anchor per example; none where the filter
    /// holds no aggregation. Each anchor's mask covers the rows of every
    /// window from it, and every window it reads is measured from it.
    pub(super) async fn masks(
        &self,
        windowed: &Windowed,
        fetched: &Fetched,
        asked: &[&[i64]],
    ) -> Result<Option<Masks>, CoreError> {
        if !nests(windowed) {
            return Ok(None);
        }
        let filter = windowed
            .filter
            .as_deref()
            .ok_or_else(|| internal("nested filter absent"))?;
        let child = self.reserve(windowed, fetched, asked.len(), 0)?;
        let mut windows = Vec::with_capacity(asked.len());
        for anchors in asked {
            windows.push((
                shifted_start(anchors, windowed.start, "anchor_time")?,
                shifted(anchors, windowed.end, "anchor_time")?,
            ));
        }
        let mut by_anchor: BTreeMap<i64, Vec<(usize, usize)>> = BTreeMap::new();
        for (set, anchors) in asked.iter().enumerate() {
            for (example, &anchor) in anchors.iter().enumerate() {
                if fetched.groups.takes(example) {
                    by_anchor.entry(anchor).or_default().push((set, example));
                }
            }
        }
        let mut read = Masks {
            masks: Vec::new(),
            at: BTreeMap::new(),
        };
        let mut rows = Vec::new();
        for (anchor, examples) in by_anchor {
            let mut needed = BTreeSet::new();
            for (set, example) in examples {
                let (starts, ends) = &windows[set];
                let bounds = labels::Bounds {
                    starts: starts.as_deref(),
                    ends,
                };
                fetched.groups.rows_of(example, bounds, &mut rows);
                needed.extend(rows.iter().copied());
            }
            if needed.is_empty() {
                continue;
            }
            let needed: Vec<usize> = needed.into_iter().collect();
            let selected = take_batch(&fetched.rows, &needed)?;
            // The masks of the anchors before stay live through this
            // anchor's reads.
            let asker = match read.masks.len() {
                0 => child.clone(),
                held => self.reserve(windowed, fetched, asked.len(), held)?,
            };
            let truth = self
                .kept(&asker, &windowed.table, filter, &selected, anchor)
                .await?;
            let mut mask = vec![false; fetched.rows.num_rows()];
            for (&row, &met) in needed.iter().zip(&truth.values) {
                mask[row] = met;
            }
            read.at.insert(anchor, read.masks.len());
            read.masks.push(mask);
        }
        Ok(Some(read))
    }

    /// The masks of each aggregation of `shape` whose filter nests one, by
    /// its form, over the rows the lags read (`fetched`) at the anchors of
    /// each of `steps` steps from the moved anchors `shifted`: each lag's
    /// anchor is its cutoff ([`crate::lag::stepped`]).
    pub(super) async fn lagged(
        &self,
        shape: &Shape,
        fetched: &BTreeMap<ReadKey, Fetched>,
        steps: u64,
        end: Offset,
        shifted: &[i64],
    ) -> Result<BTreeMap<String, Masks>, CoreError> {
        let mut windows = Vec::new();
        shape.windowed(&mut windows);
        windows.retain(|windowed| nests(windowed));
        let mut masks = BTreeMap::new();
        if windows.is_empty() {
            return Ok(masks);
        }
        let at = (0..steps)
            .map(|step| crate::lag::stepped(step, end, shifted))
            .collect::<Result<Vec<_>, _>>()?;
        let at: Vec<&[i64]> = at.iter().map(Vec::as_slice).collect();
        for windowed in windows {
            let rows = fetched
                .get(&windowed.key())
                .ok_or_else(|| internal("an aggregation's table was not read"))?;
            if let Some(read) = self.masks(windowed, rows, &at).await? {
                masks.insert(format!("{windowed:?}"), read);
            }
        }
        Ok(masks)
    }

    /// Keep the outer rows and groups, a full selection copy, the `held`
    /// masks already read, and conservative space for the row indices,
    /// anchor groups and child examples, an example once for each of its
    /// `sets` anchors, out of every recursive read's allowance. Count Arrow
    /// capacities, not logical slice lengths, since a slice can retain its
    /// whole buffer.
    fn reserve(
        &self,
        windowed: &Windowed,
        fetched: &Fetched,
        sets: usize,
        held: usize,
    ) -> Result<Asker, CoreError> {
        let rows = fetched.rows.num_rows() as u64;
        let examples = (fetched.groups.examples() as u64).saturating_mul(sets as u64);
        let retained = (fetched.rows.get_array_memory_size() as u64)
            .saturating_mul(2)
            .saturating_add(fetched.groups.memory_size())
            .saturating_add(
                (fetched.unreached.capacity() as u64).saturating_mul(size_of::<usize>() as u64),
            )
            // The maps and sets have node overhead beyond their scalar values.
            // Sixteen machine words per row/example also cover vector capacity.
            .saturating_add(rows.saturating_mul(16 * size_of::<usize>() as u64))
            .saturating_add(examples.saturating_mul(16 * size_of::<usize>() as u64))
            .saturating_add((held as u64).saturating_mul(rows));
        room(self.asker, retained, &windowed.table, &windowed.path.goal)?;
        Ok(self.asker.with_retained_memory(retained))
    }

    /// Whether `condition` holds for each of `rows`, rows of `home`, at
    /// `anchor`: each aggregation in it read for those rows and measured
    /// from the anchor.
    async fn kept(
        &self,
        asker: &Asker,
        home: &str,
        condition: &Shape,
        rows: &RecordBatch,
        anchor: i64,
    ) -> Result<labels::Truth, CoreError> {
        let table = self
            .graph
            .table(home)
            .ok_or_else(|| internal("nested home absent"))?;
        let key = named(rows, &graph_key(table)?)?;
        let index: Vec<usize> = (0..rows.num_rows()).collect();
        let examples = sample::Examples {
            index: index.clone(),
            anchors: vec![anchor; index.len()],
        };
        let labelling = Labelling {
            graph: self.graph,
            plan: self.plan,
            asker,
            times: self.times,
            sampled: rows,
            entity_rows: &index,
            entity_key: key,
            examples: &examples,
        };
        let mut windows = Vec::new();
        condition.windowed(&mut windows);
        let fetches = fetches(self.graph, home, &windows, self.plan)?;
        let folded = Box::pin(labelling.read(&fetches, &windows)).await?;
        labels::truth(&labelling.build(condition, &folded, false)?)
    }
}

fn room(asker: &Asker, retained: u64, table: &str, entity: &str) -> Result<(), CoreError> {
    let host = asker.memory().map(|m| m.available);
    let fallback = asker
        .data()
        .and_then(|data| data.capabilities().fallback)
        .map(|_| asker.fallback_limits().map(|limits| limits.max_bytes))
        .transpose()?;
    let available = match (host, fallback) {
        (Some(host), Some(fallback)) => Some(host.min(fallback)),
        (host, fallback) => host.or(fallback),
    };
    if let Some(available) = available
        && retained > available
    {
        return Err(CoreError::new(
            Sentence::StepTooLarge,
            "nested counts retain more rows than the remaining memory allowance",
        )
        .with_field("table", Detail::text(table))
        .with_field("entity", Detail::text(entity))
        .with_field("column", Detail::text(format!("{table}.*")))
        .with_field("available", Detail::Scalar(Scalar::UInt64(available)))
        .with_field("retained", Detail::Scalar(Scalar::UInt64(retained)))
        .with_field(
            "read_from",
            Detail::text("the remaining nested-count allowance"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompositionRoot, FetchResult, Run};
    use arrow_array::{Int64Array, StringArray};
    use sdm_contract::facts::{MemoryFact, MemoryReading};
    use sdm_contract::pql::TimeUnit;
    use sdm_contract::{Step, ops::QueryValidation};
    use sdm_request::payload::{LagColumn, LagValues};

    fn frame_graph(outer: RecordBatch, inner: RecordBatch) -> frames::FrameGraph {
        use sdm_contract::ops::{DescribedColumn, DescribedTable};
        let tables = [("orders", outer), ("items", inner)];
        let description = SourceDescription {
            inference: None,
            tables: tables
                .iter()
                .map(|(name, rows)| DescribedTable {
                    name: (*name).into(),
                    source: (*name).into(),
                    columns: rows
                        .schema()
                        .fields()
                        .iter()
                        .map(|field| DescribedColumn {
                            name: field.name().clone(),
                            received: ColumnType::from_arrow(field.name(), field.data_type())
                                .unwrap(),
                            dtype: match field.name().as_str() {
                                "payload" => Dtype::String,
                                "at" => Dtype::Date,
                                _ => Dtype::Int,
                            },
                            stype: match field.name().as_str() {
                                "payload" => Stype::Text,
                                "at" => Stype::Timestamp,
                                _ => Stype::Id,
                            },
                            timestamp_format: None,
                            stype_before_key: None,
                            nullable: false,
                            unique: field.name() == "id",
                            declared_type: None,
                            catalog: None,
                            exact_number: None,
                        })
                        .collect(),
                    primary_key: vec!["id".into()],
                    time_column: (*name == "items").then(|| "at".into()),
                    later_time_columns: Vec::new(),
                    unique_columns: Vec::new(),
                    end_time_column: None,
                    time_column_inferred: None,
                    duplicate_keys: None,
                    null_time_rows: None,
                    calculated_columns: vec![],
                })
                .collect(),
            links: vec![vec![
                ColumnRef {
                    table: "items".into(),
                    column: "order_id".into(),
                },
                ColumnRef {
                    table: "orders".into(),
                    column: "id".into(),
                },
            ]],
        };
        let held = sdm_schema::held::held(&description, &BTreeSet::new(), &BTreeMap::new());
        let mut attached: crate::run::Attachments = [
            (
                AttachmentId(1),
                Attachment::Bytes(serde_json::to_vec(&held).unwrap()),
            ),
            (
                AttachmentId(2),
                Attachment::Bytes(serde_json::to_vec(&["orders", "items"]).unwrap()),
            ),
        ]
        .into();
        for (at, (_, rows)) in tables.into_iter().enumerate() {
            attached.insert(
                AttachmentId(at as u32 + 3),
                Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows])),
            );
        }
        let facts = HostFacts {
            now: Scalar::Timestamp {
                unit: Unit::Ns,
                zone: None,
                value: 0,
            },
            local_zone: None,
            zone_roots: vec![],
            date_literal_range: None,
            memory: None,
            platform: sdm_contract::facts::PlatformFacts {
                os: "linux".into(),
                strftime_pads_year: false,
            },
        };
        let mut run = Run::new(move |asker| async move {
            frames::prepare(
                &asker,
                sdm_contract::frames::PrepareFrameGraph {
                    schema: AttachmentId(1),
                    names: AttachmentId(2),
                    tables: vec![AttachmentId(3), AttachmentId(4)],
                },
                attached,
                &facts,
            )
        });
        let Step::Done {
            result: OperationResult::PreparedFrameGraph(prepared),
        } = run.next().unwrap()
        else {
            panic!("frame graph was not prepared")
        };
        let Some(Attachment::FrameGraph(frames)) = run.take_attachment(prepared.graph) else {
            panic!("frame graph absent")
        };
        frames
    }

    fn counted(table: &str, path: JoinPath, filter: Shape) -> Windowed {
        Windowed {
            path,
            ..thirty_days(labels::Aggregation::Count, table, None, Some(filter))
        }
    }

    fn nonnull() -> Shape {
        Shape::Condition {
            target: Box::new(Shape::Column("payload".into())),
            test: Test::Compare(labels::RelOp::Ne, None),
        }
    }

    /// One outer row stays live while its inner row is read. Each level
    /// alone fits 4 KiB; together their Arrow copies and groups do not.
    /// `aggregation` aggregates the outer rows whose filter holds the
    /// inner count; none reads the inner count alone.
    fn run(
        aggregation: Option<labels::Aggregation>,
        available: u64,
        fallback: bool,
        host_memory: bool,
        frames: bool,
    ) -> Result<(), CoreError> {
        let caps = serde_json::from_value(serde_json::json!({
            "optional": if fallback { vec![] } else { vec!["neighbors"] },
            "sampling": "seeded_stable", "max_seed": u64::MAX,
            "fallback": {"max_rows": 100, "max_bytes": available}
        }))
        .unwrap();
        let access = CompositionRoot::default()
            .data_access(&ProviderChoice::new(caps))
            .unwrap();
        let outer = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
            (
                "payload",
                Arc::new(StringArray::from(vec!["x".repeat(1280)])) as ArrayRef,
            ),
        ])
        .unwrap();
        let inner = RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![2])) as ArrayRef),
            ("order_id", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
            (
                "at",
                Arc::new(TimestampNanosecondArray::from(vec![1])) as ArrayRef,
            ),
            (
                "payload",
                Arc::new(StringArray::from(vec!["y".repeat(1800)])) as ArrayRef,
            ),
            (
                BATCH_COLUMN,
                Arc::new(Int64Array::from(vec![0])) as ArrayRef,
            ),
        ])
        .unwrap();
        let graph_frames =
            frames.then(|| frame_graph(outer.clone(), inner.project(&[0, 1, 2, 3]).unwrap()));
        let mut run = Run::with_data(access, move |asker| async move {
            let link = GraphLink::one("items", "order_id", "orders", "id");
            let path = JoinPath::new("items", "orders", vec![link.clone()], vec![true]);
            let graph = graph_frames.as_ref().map_or_else(
                || Graph {
                    tables: ["orders", "items"]
                        .into_iter()
                        .map(|name| Table {
                            name: name.into(),
                            source: name.into(),
                            columns: vec![],
                            primary_key: Some("id".into()),
                            time_column: (name == "items").then(|| "at".into()),
                            later_time_columns: Vec::new(),
                            unique_columns: Vec::new(),
                            end_time_column: None,
                        })
                        .collect(),
                    edges: vec![link],
                },
                frames::FrameGraph::graph,
            );
            let plan = Plan {
                paths: vec![path.clone()],
                tables: vec![],
                references: vec![],
                clocks: vec![],
            };
            let times = Times {
                frames: graph_frames,
                ..Times::new(
                    Reader::new(2024),
                    None,
                    &sdm_contract::ops::SamplerMemo::default(),
                )
            };
            let examples = sample::Examples {
                index: vec![0],
                anchors: vec![0],
            };
            let labelling = Labelling {
                graph: &graph,
                plan: &plan,
                asker: &asker,
                times: &times,
                sampled: &outer,
                entity_rows: &[0],
                entity_key: outer.column(0),
                examples: &examples,
            };
            let inner = counted("items", path.clone(), nonnull());
            if let Some(aggregation) = aggregation {
                let window = Windowed {
                    aggregation: Some(aggregation),
                    // A sum adds the outer row's id, 1, as a count counts it.
                    column: (aggregation != labels::Aggregation::Count).then(|| "id".into()),
                    ..counted(
                        "orders",
                        path,
                        Shape::Both {
                            op: labels::BoolOp::And,
                            left: Box::new(nonnull()),
                            right: Box::new(Shape::Condition {
                                target: Box::new(Shape::Aggregated(inner)),
                                test: Test::Compare(
                                    labels::RelOp::Gt,
                                    Some(labels::Constant::Int(0)),
                                ),
                            }),
                        },
                    )
                };
                let fetched = Fetched {
                    rows: outer.clone(),
                    groups: labels::Groups::new(&[1], &[0], &[vec![0]], &[Some(0)], 1)?,
                    unreached: vec![],
                };
                let folded = labelling.fold(&[&window], &fetched).await?;
                assert_eq!(folded.aggregated[&format!("{window:?}")].values, [1.0]);
            } else {
                let windows = [&inner];
                let fetches = fetches(&graph, "orders", &windows, &plan)?;
                let folded = labelling.read(&fetches, &windows).await?;
                assert_eq!(
                    folded[&inner.key()].aggregated[&format!("{inner:?}")].values,
                    [1.0]
                );
            }
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        })
        .held_to(host_memory.then_some(MemoryFact {
            available,
            read_from: MemoryReading::Cgroup,
        }));
        let mut reads = 0;
        loop {
            let next = match run.next() {
                Ok(next) => next,
                Err(error) => {
                    assert!(
                        reads > 0 || frames,
                        "the outer level must fit before the inner read: {error:?}"
                    );
                    return Err(error);
                }
            };
            match next {
                Step::Fetch { requests } => {
                    for step in requests {
                        reads += 1;
                        let rows = if let DataRequest::Scan { columns, .. } = &step.request {
                            let indices: Vec<_> = columns
                                .iter()
                                .map(|c| inner.schema().index_of(c).unwrap())
                                .collect();
                            inner.project(&indices).unwrap()
                        } else {
                            assert!(matches!(step.request, DataRequest::Neighbors { .. }));
                            inner.clone()
                        };
                        run.submit_fetch(
                            step.id,
                            FetchResult::Data(ArrowData::new(rows.schema(), vec![rows])),
                        )?;
                    }
                }
                Step::Done { .. } => return Ok(()),
                other => panic!("unexpected step: {other:?}"),
            }
        }
    }

    /// The outer count of the memory tests.
    const COUNT: Option<labels::Aggregation> = Some(labels::Aggregation::Count);

    #[test]
    fn nested_reads_share_the_memory_still_held_by_outer_rows() {
        for (fallback, host_memory) in [(false, true), (true, true), (true, false)] {
            run(None, 4096, fallback, host_memory, false).expect("the inner read alone fits");
            run(COUNT, 16384, fallback, host_memory, false)
                .expect("the complete nested count fits");
            let error = run(COUNT, 4096, fallback, host_memory, false).unwrap_err();
            assert!(
                matches!(
                    error.sentence,
                    Sentence::StepTooLarge | Sentence::FallbackLimit
                ),
                "{error:?}"
            );
        }
    }

    #[test]
    fn nested_frame_reads_share_the_memory_still_held_by_outer_rows() {
        let error = run(None, 1, false, true, true)
            .expect_err("even an ordinary frame read must fit its grouping indexes");
        assert_eq!(error.sentence, Sentence::StepTooLarge);
        run(None, 4096, false, true, true).expect("the inner frame read alone fits");
        run(COUNT, 16384, false, true, true).expect("the complete nested frame count fits");
        let error = run(COUNT, 4096, false, true, true)
            .expect_err("nested frame rows exceed the remaining allowance");
        assert_eq!(error.sentence, Sentence::StepTooLarge);
    }

    /// An outer sum's nested filter shares the memory its outer rows hold,
    /// as an outer count's does: the whole read fits 16 KiB and is refused
    /// at 4 KiB, from a source and from frames.
    ///
    /// Assumptions:
    /// - The rows and limits of [`run`]; the sum adds the outer row's id, 1.
    #[test]
    fn nested_sum_reads_share_the_memory_still_held_by_outer_rows() {
        let sum = Some(labels::Aggregation::Sum);
        for (fallback, host_memory) in [(false, true), (true, true), (true, false)] {
            run(sum, 16384, fallback, host_memory, false).expect("the complete nested sum fits");
            let error = run(sum, 4096, fallback, host_memory, false).unwrap_err();
            assert!(
                matches!(
                    error.sentence,
                    Sentence::StepTooLarge | Sentence::FallbackLimit
                ),
                "{error:?}"
            );
        }
        run(sum, 16384, false, true, true).expect("the complete nested frame sum fits");
        let error = run(sum, 4096, false, true, true)
            .expect_err("nested frame rows exceed the remaining allowance");
        assert_eq!(error.sentence, Sentence::StepTooLarge);
    }

    const DAY: i64 = 86_400_000_000_000;

    /// A shop held in memory, each time a day count:
    ///
    /// | order | user | total | status | day | items: id, sku, qty, day |
    /// |-------|------|-------|--------|-----|--------------------------|
    /// | 10    | 1    | 5     | paid   | 5   | 100 X 2 d3; 101 Y 5 d12  |
    /// | 11    | 1    | 7     | open   | 15  | 102 X 1 d35              |
    /// | 12    | 1    | 11    | paid   | 35  | 103 Y 4 d36              |
    /// | 13    | 1    | 2     | open   | 20  | none                     |
    /// | 20    | 2    | 3     | paid   | 8   | 200 X 1 d45              |
    /// | 30    | 3    | 1     | paid   | 5   | 300 X 1 d6               |
    /// | 31    | 3    | 2     | paid   | 15  | 301 X 1 d12              |
    /// | 32    | 3    | 4     | paid   | 25  | 302 X 1 d8               |
    /// | 33    | 3    | 8     | paid   | 28  | 303 X 1 d27              |
    /// | 40    | 4    | 16    | paid   | 18  | 400 X 1 d30              |
    /// | 41    | 4    | 32    | paid   | 9   | 401 X 1 d2               |
    /// | 42    | 4    | 64    | paid   | 30  | 402 X 1 d33              |
    ///
    /// Item flags: 100 `fraud` on day 4, 102 `fraud` on day 38, 103 `ok`
    /// on day 37; 300, 301, 302 and 303 `fraud` on days 7, 14, 9 and 29;
    /// 400 and 401 `fraud` on days 31 and 3.
    fn shop() -> (Graph, BTreeMap<String, RecordBatch>) {
        use arrow_array::Float64Array;
        let table = |name: &str, key: &str, time: Option<&str>| Table {
            name: name.into(),
            source: name.into(),
            columns: vec![],
            primary_key: Some(key.into()),
            time_column: time.map(Into::into),
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
        };
        let graph = Graph {
            tables: vec![
                table("users", "user_id", None),
                table("orders", "order_id", Some("at")),
                table("items", "item_id", Some("at")),
                table("flags", "flag_id", Some("at")),
            ],
            edges: ["orders", "items", "flags"]
                .into_iter()
                .map(|child| up(child).steps[0].link.clone())
                .collect(),
        };
        let ids = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
        let texts = |v: Vec<&str>| Arc::new(StringArray::from(v)) as ArrayRef;
        let days = |v: Vec<i64>| {
            Arc::new(TimestampNanosecondArray::from(
                v.into_iter().map(|d| d * DAY).collect::<Vec<_>>(),
            )) as ArrayRef
        };
        let batch = |columns: Vec<(&str, ArrayRef)>| RecordBatch::try_from_iter(columns).unwrap();
        let tables = BTreeMap::from([
            (
                "users".into(),
                batch(vec![("user_id", ids(vec![1, 2, 3, 4]))]),
            ),
            (
                "orders".into(),
                batch(vec![
                    (
                        "order_id",
                        ids(vec![10, 11, 12, 13, 20, 30, 31, 32, 33, 40, 41, 42]),
                    ),
                    ("user_id", ids(vec![1, 1, 1, 1, 2, 3, 3, 3, 3, 4, 4, 4])),
                    (
                        "total",
                        Arc::new(Float64Array::from(vec![
                            5.0, 7.0, 11.0, 2.0, 3.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
                        ])),
                    ),
                    (
                        "status",
                        texts(vec![
                            "paid", "open", "paid", "open", "paid", "paid", "paid", "paid", "paid",
                            "paid", "paid", "paid",
                        ]),
                    ),
                    ("at", days(vec![5, 15, 35, 20, 8, 5, 15, 25, 28, 18, 9, 30])),
                ]),
            ),
            (
                "items".into(),
                batch(vec![
                    (
                        "item_id",
                        ids(vec![
                            100, 101, 102, 103, 200, 300, 301, 302, 303, 400, 401, 402,
                        ]),
                    ),
                    (
                        "order_id",
                        ids(vec![10, 10, 11, 12, 20, 30, 31, 32, 33, 40, 41, 42]),
                    ),
                    (
                        "sku",
                        texts(vec![
                            "X", "Y", "X", "Y", "X", "X", "X", "X", "X", "X", "X", "X",
                        ]),
                    ),
                    ("qty", ids(vec![2, 5, 1, 4, 1, 1, 1, 1, 1, 1, 1, 1])),
                    ("at", days(vec![3, 12, 35, 36, 45, 6, 12, 8, 27, 30, 2, 33])),
                ]),
            ),
            (
                "flags".into(),
                batch(vec![
                    (
                        "flag_id",
                        ids(vec![1000, 1001, 1002, 3000, 3001, 3002, 3003, 4000, 4001]),
                    ),
                    (
                        "item_id",
                        ids(vec![100, 102, 103, 300, 301, 302, 303, 400, 401]),
                    ),
                    (
                        "kind",
                        texts(vec![
                            "fraud", "fraud", "ok", "fraud", "fraud", "fraud", "fraud", "fraud",
                            "fraud",
                        ]),
                    ),
                    ("at", days(vec![4, 38, 37, 7, 14, 9, 29, 31, 3])),
                ]),
            ),
        ]);
        (graph, tables)
    }

    /// The route from a table of the shop up to the one its rows belong to.
    fn up(table: &str) -> JoinPath {
        let (parent, column) = match table {
            "orders" => ("users", "user_id"),
            "items" => ("orders", "order_id"),
            _ => ("items", "item_id"),
        };
        let link = GraphLink::one(table, column, parent, column);
        JoinPath::new(table, parent, vec![link], vec![true])
    }

    /// `aggregation` of `table`'s `column`, `*` where none, of the rows
    /// `filter` keeps, over the 30 days after the anchor.
    fn thirty_days(
        aggregation: labels::Aggregation,
        table: &str,
        column: Option<&str>,
        filter: Option<Shape>,
    ) -> Windowed {
        Windowed {
            aggregation: Some(aggregation),
            pick: None,
            table: table.into(),
            path: up(table),
            column: column.map(Into::into),
            time: None,
            filter: filter.map(Box::new),
            start: Some(Offset::of(0, TimeUnit::Days)),
            end: Offset::of(30, TimeUnit::Days),
        }
    }

    /// `target op constant`.
    fn holds(target: Shape, op: labels::RelOp, constant: labels::Constant) -> Shape {
        Shape::Condition {
            target: Box::new(target),
            test: Test::Compare(op, Some(constant)),
        }
    }

    /// `column = 'text'`.
    fn is(column: &str, text: &str) -> Shape {
        holds(
            Shape::Column(column.into()),
            labels::RelOp::Eq,
            labels::Constant::Text(text.into()),
        )
    }

    /// `COUNT(items.* WHERE items.sku = 'X', 0, 30, days) > 0`.
    fn has_x() -> Shape {
        let items = thirty_days(
            labels::Aggregation::Count,
            "items",
            None,
            Some(is("sku", "X")),
        );
        holds(
            Shape::Aggregated(items),
            labels::RelOp::Gt,
            labels::Constant::Int(0),
        )
    }

    /// `SUM(orders.total WHERE filter, 0, 30, days)`.
    fn order_totals(filter: Shape) -> Shape {
        Shape::Aggregated(thirty_days(
            labels::Aggregation::Sum,
            "orders",
            Some("total"),
            Some(filter),
        ))
    }

    /// Users 1 and 2, each at days 0 and 10.
    const EXAMPLES: [(i64, i64); 4] = [(1, 0), (1, 10), (2, 0), (2, 10)];

    /// What `answer` makes of the shop's rows of `target`'s aggregations,
    /// read and folded for `examples`, each a user and an anchor day.
    fn in_shop<T: Send + 'static>(
        examples: &[(i64, i64)],
        target: &Shape,
        answer: impl FnOnce(&Labelling<'_>, &BTreeMap<ReadKey, Folded>) -> Result<T, CoreError>
        + Send
        + 'static,
    ) -> T {
        let examples = examples.to_vec();
        let target = target.clone();
        let slot = Arc::new(Mutex::new(None));
        let answered = Arc::clone(&slot);
        let mut run = Run::new(move |asker| async move {
            let (graph, tables) = shop();
            let mut times = Times::for_frames(Reader::new(2024));
            times.frames = Some(frames::FrameGraph::for_test(&graph, tables)?);
            let plan = Plan {
                paths: vec![],
                tables: vec![],
                references: vec![],
                clocks: vec![],
            };
            let users = RecordBatch::try_from_iter([(
                "user_id",
                Arc::new(Int64Array::from_iter_values(examples.iter().map(|e| e.0))) as ArrayRef,
            )])
            .unwrap();
            let index: Vec<usize> = (0..examples.len()).collect();
            let sample = sample::Examples {
                index: index.clone(),
                anchors: examples.iter().map(|e| e.1 * DAY).collect(),
            };
            let labelling = Labelling {
                graph: &graph,
                plan: &plan,
                asker: &asker,
                times: &times,
                sampled: &users,
                entity_rows: &index,
                entity_key: users.column(0),
                examples: &sample,
            };
            let mut windows = Vec::new();
            target.windowed(&mut windows);
            let fetches = fetches(&graph, "users", &windows, &plan)?;
            let folded = labelling.read(&fetches, &windows).await?;
            *answered.lock().unwrap() = Some(answer(&labelling, &folded)?);
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        match run.next() {
            Ok(Step::Done { .. }) => {}
            other => panic!("the shop's labels were not read: {other:?}"),
        }
        slot.lock().unwrap().take().expect("an answer")
    }

    /// `target`'s labels as the whole target, for [`EXAMPLES`].
    fn labelled(target: Shape) -> labels::Labelled {
        let whole = target.clone();
        in_shop(&EXAMPLES, &target, move |labelling, folded| {
            labels::label(&labelling.build(&whole, folded, true)?)
        })
    }

    /// `COUNT(orders.* WHERE COUNT(items.* WHERE items.sku = 'X', 0, 30,
    /// days) > 0, 0, 30, days)`: each example counts the orders of its
    /// window that hold an X item in the 30 days after its own anchor.
    ///
    /// Assumptions:
    /// - The shop of [`shop`]; every window `(anchor, anchor + 30 days]`.
    /// - User 1 at day 0: orders 10 (X on day 3, kept), 11 (X on day 35,
    ///   past day 30) and 13 (no item): 1.
    /// - User 1 at day 10: order 11 (X on day 35, kept), 13, and 12 (Y
    ///   only): 1. Order 11 is in both of user 1's windows and kept only
    ///   from day 10.
    /// - User 2: order 20's X is on day 45; no order after day 10: 0, 0.
    #[test]
    fn an_outer_count_keeps_each_row_by_its_example_s_anchor() {
        let orders = thirty_days(labels::Aggregation::Count, "orders", None, Some(has_x()));
        let labelled = labelled(Shape::Aggregated(orders));
        assert_eq!(
            labelled.labels,
            labels::Labels::Float(vec![1.0, 1.0, 0.0, 0.0])
        );
    }

    /// The outer sum of the orders the outer count keeps
    /// ([`an_outer_count_keeps_each_row_by_its_example_s_anchor`]).
    ///
    /// Assumptions:
    /// - Order 10 totals 5 (user 1 at day 0), order 11 totals 7 (user 1 at
    ///   day 10); user 2 keeps none: 5, 7, 0, 0.
    #[test]
    fn an_outer_sum_keeps_each_row_by_its_example_s_anchor() {
        let labelled = labelled(order_totals(has_x()));
        assert_eq!(labelled.mask, [true; 4]);
        assert_eq!(
            labelled.labels,
            labels::Labels::Float(vec![5.0, 7.0, 0.0, 0.0])
        );
    }

    /// `SUM(orders.total WHERE SUM(items.qty, 0, 30, days) > 3, 0, 30,
    /// days)`: a sum inside the filter, from the example's anchor.
    ///
    /// Assumptions:
    /// - User 1 at day 0: order 10's items hold 2 + 5 = 7 (kept); orders
    ///   11 and 13 hold no item in the window: 5.
    /// - User 1 at day 10: order 11 holds 1, order 13 none, order 12
    ///   holds 4 (kept): 11.
    /// - User 2: none kept: 0, 0.
    #[test]
    fn an_inner_sum_chooses_the_outer_rows() {
        let quantity = thirty_days(labels::Aggregation::Sum, "items", Some("qty"), None);
        let labelled = labelled(order_totals(holds(
            Shape::Aggregated(quantity),
            labels::RelOp::Gt,
            labels::Constant::Int(3),
        )));
        assert_eq!(
            labelled.labels,
            labels::Labels::Float(vec![5.0, 11.0, 0.0, 0.0])
        );
    }

    /// `SUM(orders.total WHERE COUNT(items.* WHERE COUNT(flags.* WHERE
    /// flags.kind = 'fraud', 0, 30, days) > 0, 0, 30, days) > 0, 0, 30,
    /// days)`: depth two, every window from the example's anchor.
    ///
    /// Assumptions:
    /// - User 1 at day 0: order 10's item 100 is flagged fraud on day 4
    ///   (kept); order 11's item is past day 30: 5.
    /// - User 1 at day 10: order 11's item 102 is flagged fraud on day 38
    ///   (kept); order 12's item 103 only `ok`: 7.
    /// - User 2: order 20's item is past both windows: 0, 0.
    #[test]
    fn a_filter_nested_two_deep_reads_every_level_from_the_anchor() {
        let fraud = thirty_days(
            labels::Aggregation::Count,
            "flags",
            None,
            Some(is("kind", "fraud")),
        );
        let flagged = thirty_days(
            labels::Aggregation::Count,
            "items",
            None,
            Some(holds(
                Shape::Aggregated(fraud),
                labels::RelOp::Gt,
                labels::Constant::Int(0),
            )),
        );
        let labelled = labelled(order_totals(holds(
            Shape::Aggregated(flagged),
            labels::RelOp::Gt,
            labels::Constant::Int(0),
        )));
        assert_eq!(
            labelled.labels,
            labels::Labels::Float(vec![5.0, 7.0, 0.0, 0.0])
        );
    }

    /// `LAST(orders.status WHERE COUNT(items.* WHERE items.sku = 'X', 0,
    /// 30, days) > 0, 0, 30, days)`: the latest order the filter keeps at
    /// the example's anchor, a later one it drops skipped.
    ///
    /// Assumptions:
    /// - User 1 at day 0: order 10 (paid) kept; the later order 11 (open)
    ///   dropped: paid.
    /// - User 1 at day 10: order 11 (open) kept; the later order 12 (paid)
    ///   dropped: open.
    /// - User 2: no order kept at either anchor: no label.
    #[test]
    fn a_picked_outer_value_is_the_last_row_kept_at_the_anchor() {
        let last = Windowed {
            aggregation: None,
            pick: Some(labels::Pick::Last),
            ..thirty_days(
                labels::Aggregation::Count,
                "orders",
                Some("status"),
                Some(has_x()),
            )
        };
        let labelled = labelled(Shape::Aggregated(last));
        assert_eq!(labelled.mask, [true, true, false, false]);
        assert_eq!(
            labelled.labels,
            labels::Labels::Text(vec!["paid".into(), "open".into()])
        );
    }

    /// `LIST_DISTINCT(orders.status WHERE COUNT(items.* WHERE items.sku =
    /// 'X', 0, 30, days) > 0, 0, 30, days)`: the values of the orders kept
    /// at each example's anchor.
    ///
    /// Assumptions:
    /// - The orders kept are the outer sum's: order 10 (paid) for user 1
    ///   at day 0, order 11 (open) at day 10, none for user 2.
    #[test]
    fn a_listed_outer_value_lists_the_rows_kept_at_the_anchor() {
        use sdm_engine::frame_labels::LinkValue::Text;
        let listed = Windowed {
            aggregation: None,
            ..thirty_days(
                labels::Aggregation::Count,
                "orders",
                Some("status"),
                Some(has_x()),
            )
        };
        let key = listed.key();
        let links = in_shop(&EXAMPLES, &Shape::Links(listed), move |_, folded| {
            Ok(folded[&key].links.clone())
        });
        assert_eq!(
            links,
            Some(vec![
                Some(vec![Text("paid".into())]),
                Some(vec![Text("open".into())]),
                None,
                None,
            ])
        );
    }

    /// An order with no item in the inner window takes the inner
    /// aggregation over no rows: a count of 0, which `= 0` keeps; an
    /// average with no value, which no comparison keeps.
    ///
    /// Assumptions:
    /// - `SUM(orders.total WHERE COUNT(items.*, 0, 30, days) = 0, ...)`:
    ///   user 1 at day 0 keeps orders 11 (its item past day 30) and 13 (no
    ///   item at all), 7 + 2; at day 10 order 13 alone, 2; user 2 at day 0
    ///   order 20 (its item past day 30), 3; at day 10 no order, 0.
    /// - `SUM(orders.total WHERE AVG(items.qty, 0, 30, days) > 0, ...)`:
    ///   user 1 at day 0 keeps order 10 (3.5), 5; at day 10 orders 11 (1)
    ///   and 12 (4), 18; user 2 none, 0, 0.
    #[test]
    fn an_outer_row_with_no_inner_rows_takes_their_empty_aggregation() {
        let counted = thirty_days(labels::Aggregation::Count, "items", None, None);
        let none = labelled(order_totals(holds(
            Shape::Aggregated(counted),
            labels::RelOp::Eq,
            labels::Constant::Int(0),
        )));
        assert_eq!(none.labels, labels::Labels::Float(vec![9.0, 2.0, 3.0, 0.0]));
        let mean = thirty_days(labels::Aggregation::Avg, "items", Some("qty"), None);
        let averaged = labelled(order_totals(holds(
            Shape::Aggregated(mean),
            labels::RelOp::Gt,
            labels::Constant::Int(0),
        )));
        assert_eq!(
            averaged.labels,
            labels::Labels::Float(vec![5.0, 18.0, 0.0, 0.0])
        );
    }

    /// The lag columns of `target`, 30-day windows `steps` back from each
    /// of `examples`, a user and an anchor day, read from the shop as a
    /// run reads its lags.
    fn lags(target: Shape, examples: &[(i64, i64)], steps: u64) -> Vec<LagColumn> {
        let examples = examples.to_vec();
        let slot = Arc::new(Mutex::new(None));
        let answered = Arc::clone(&slot);
        let mut run = Run::new(move |asker| async move {
            let (graph, tables) = shop();
            let mut times = Times::for_frames(Reader::new(2024));
            times.frames = Some(frames::FrameGraph::for_test(&graph, tables)?);
            let plan = Plan {
                paths: vec![],
                tables: vec![],
                references: vec![],
                clocks: vec![],
            };
            let keys: ArrayRef =
                Arc::new(Int64Array::from_iter_values(examples.iter().map(|e| e.0)));
            let anchors: Vec<i64> = examples.iter().map(|e| e.1 * DAY).collect();
            let end = Offset::of(30, TimeUnit::Days);
            let back = crate::lag::shifted(steps, end, &anchors)?;
            let mut windows = Vec::new();
            target.windowed(&mut windows);
            let mut fetched = BTreeMap::new();
            for fetch in fetches(&graph, "users", &windows, &plan)? {
                let start = fetch
                    .start
                    .ok_or_else(|| internal("a lagged window has no start"))?;
                let (starts, ends) = crate::lag::reach(steps, start, fetch.end, &back)?;
                let rows = fetch_rows(
                    &asker,
                    &times,
                    &fetch,
                    Arc::clone(&keys),
                    Some(starts),
                    ends,
                )
                .await?;
                fetched.insert(fetch.key(), rows);
            }
            let inner = Inner {
                graph: &graph,
                plan: &plan,
                asker: &asker,
                times: &times,
            };
            let masks = inner.lagged(&target, &fetched, steps, end, &back).await?;
            let lagged = back.len();
            let lag = crate::lag::Lag {
                steps,
                end,
                shifted: back,
                target: Box::new(move |anchors: &[i64]| {
                    let statics = BTreeMap::new();
                    temporal_target(
                        &target,
                        &fetched,
                        &masks,
                        &statics,
                        anchors,
                        lagged,
                        "lag_timesteps",
                    )
                }),
            };
            *answered.lock().unwrap() = Some(lag.columns(&(0..lagged).collect::<Vec<_>>())?);
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        match run.next() {
            Ok(Step::Done { .. }) => {}
            other => panic!("the shop's lags were not read: {other:?}"),
        }
        slot.lock().unwrap().take().expect("the lags")
    }

    /// `lag_timesteps = 2` over `SUM(orders.total WHERE COUNT(items.*
    /// WHERE items.sku = 'X', 0, 30, days) > 0, 0, 30, days)`, users 1 and
    /// 2 at day 40: each lag keeps the orders by its own anchor, its cutoff.
    ///
    /// Assumptions:
    /// - The anchors move back two 30-day windows, to day -20:
    ///   `__kumo_arl1__` is the window from day -20, `__kumo_arl0__` the
    ///   one from day 10.
    /// - From day -20: user 1's order 10 (day 5) has its X item on day 3,
    ///   5; user 2's order 20 (day 8) has its X item on day 45, 0.
    /// - From day 10: user 1 keeps order 11 (X on day 35) of orders 11, 13
    ///   and 12, 7; user 2 has no order, 0.
    /// - Measured from the examples' own anchor, day 40, user 1 would keep
    ///   nothing and user 2 order 20 instead.
    #[test]
    fn each_lag_reads_its_nested_filter_from_its_own_anchor() {
        let columns = lags(order_totals(has_x()), &[(1, 40), (2, 40)], 2);
        assert_eq!(columns[0].name, "__kumo_arl0__");
        assert_eq!(
            columns[0].values,
            LagValues::Float(vec![Some(7.0), Some(0.0)])
        );
        assert_eq!(columns[1].name, "__kumo_arl1__");
        assert_eq!(
            columns[1].values,
            LagValues::Float(vec![Some(5.0), Some(0.0)])
        );
    }

    struct NoZones;

    impl sdm_engine::time::Zones for NoZones {
        fn zone(&self, _: &str) -> Result<jiff::tz::TimeZone, sdm_engine::time::UnknownZone> {
            Err(sdm_engine::time::UnknownZone)
        }
    }

    /// The shop's schema, as a query is validated against it.
    fn shop_schema() -> sdm_contract::graph::SchemaGraph {
        use serde_json::{Value, json};
        let column = |name: &str, dtype: &str, stype: &str| -> Value {
            json!({"name": name, "dtype": dtype, "stype": stype})
        };
        let id = |name: &str| column(name, "int", "ID");
        let at = || column("at", "time", "timestamp");
        let table = |name: &str, key: &str, columns: Vec<Value>| -> Value {
            json!({"name": name, "source": {"source": [name]}, "primary_key": [key],
                "time_column": (name != "users").then_some("at"), "end_time_column": null,
                "columns": columns})
        };
        let link = |child: &str, column: &str, parent: &str| -> Value {
            json!([{"table": child, "column": column}, {"table": parent, "column": column}])
        };
        let held = json!({
            "tables": [
                table("users", "user_id", vec![id("user_id")]),
                table("orders", "order_id", vec![
                    id("order_id"), id("user_id"), column("total", "float", "numerical"),
                    column("status", "string", "categorical"), at(),
                ]),
                table("items", "item_id", vec![
                    id("item_id"), id("order_id"), column("sku", "string", "categorical"),
                    column("qty", "int", "numerical"), at(),
                ]),
                table("flags", "flag_id", vec![
                    id("flag_id"), id("item_id"), column("kind", "string", "categorical"), at(),
                ]),
            ],
            "links": [
                link("orders", "user_id", "users"),
                link("items", "order_id", "orders"),
                link("flags", "item_id", "items"),
            ],
        });
        sdm_schema::graph::from_held(&serde_json::from_value(held).unwrap()).unwrap()
    }

    /// `query` validated against the shop for a model trained on it, which
    /// refuses no nested aggregation.
    fn resolved(query: &str) -> crate::pql::Validation {
        let profile = crate::profiles::Profile::named(sdm_contract::ops::ProfileName::FineTuning);
        let facts = HostFacts {
            now: Scalar::Timestamp {
                unit: Unit::Us,
                zone: Some("UTC".into()),
                value: 0,
            },
            local_zone: None,
            zone_roots: vec![],
            date_literal_range: None,
            memory: None,
            platform: sdm_contract::facts::PlatformFacts {
                os: "linux".into(),
                strftime_pads_year: false,
            },
        };
        let schema = shop_schema();
        crate::pql::resolve(query, &schema, &profile, &facts, &NoZones)
            .unwrap()
            .for_engine(&schema)
    }

    /// Each step of the forecast `query`: its text, and its labels for
    /// user 3 at day 0.
    fn forecast(query: &str) -> Vec<(String, labels::Labels)> {
        let steps = resolved(query).steps.expect("a forecast");
        (1..=steps.count)
            .map(|step| {
                let text = steps.step(step);
                let validation = resolved(&text);
                let (Some(checked), Some(plan)) = (&validation.query, &validation.plan) else {
                    panic!("{text}: {:?}", validation.diagnostics)
                };
                let target = asked(checked, plan).unwrap().target;
                let whole = target.clone();
                let labelled = in_shop(&[(3, 0)], &target, move |labelling, folded| {
                    labels::label(&labelling.build(&whole, folded, true)?)
                });
                (text, labelled.labels)
            })
            .collect()
    }

    /// `SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', 0, 10,
    /// days) > 0, 0, 10, days) FORECAST 3 TIMEFRAMES`: each step moves the
    /// inner window with the outer one; the entity filter's window stays
    /// as written.
    ///
    /// Assumptions:
    /// - User 3 at day 0. Step 1, days 0 to 10: order 30 (day 5, X on day
    ///   6), 1. Step 2, days 10 to 20: order 31 (day 15, X on day 12), 2.
    ///   Step 3, days 20 to 30: order 32 (day 25) has its X on day 8,
    ///   outside; order 33 (day 28, X on day 27), 8.
    /// - With the inner window left at days 0 to 10, steps 2 and 3 would
    ///   give 0 and 4.
    #[test]
    fn a_forecast_moves_its_nested_windows_with_each_step() {
        let steps = forecast(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', 0, 10, days) \
             > 0, 0, 10, days) FORECAST 3 TIMEFRAMES FOR EACH users.user_id \
             WHERE COUNT(orders.*, -INF, 0, days) > 0",
        );
        let step = |window: &str| {
            format!(
                "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', {window}, \
                 days) > 0, {window}, days) FOR EACH users.user_id \
                 WHERE COUNT(orders.*, -INF, 0, days) > 0"
            )
        };
        assert_eq!(
            steps,
            [
                (step("0, 10"), labels::Labels::Float(vec![1.0])),
                (step("10, 20"), labels::Labels::Float(vec![2.0])),
                (step("20, 30"), labels::Labels::Float(vec![8.0])),
            ]
        );
    }

    /// Two deep, every nested window moves with each step.
    ///
    /// Assumptions:
    /// - User 3 at day 0, each item flagged `fraud` the day after it or
    ///   two: step 1 keeps order 30 (item on day 6, flag on day 7), 1;
    ///   step 2 order 31 (item on day 12, flag on day 14), 2; step 3 order
    ///   33 (item on day 27, flag on day 29), 8.
    /// - With only the middle window moved, step 2's flag on day 14 would
    ///   be outside days 0 to 10, and step 2 would give 0.
    #[test]
    fn a_forecast_moves_every_nested_window_two_deep() {
        let steps = forecast(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE COUNT(flags.* WHERE \
             flags.kind = 'fraud', 0, 10, days) > 0, 0, 10, days) > 0, 0, 10, days) \
             FORECAST 3 TIMEFRAMES FOR EACH users.user_id",
        );
        let step = |window: &str| {
            format!(
                "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE COUNT(flags.* WHERE \
                 flags.kind = 'fraud', {window}, days) > 0, {window}, days) > 0, {window}, \
                 days) FOR EACH users.user_id"
            )
        };
        assert_eq!(
            steps,
            [
                (step("0, 10"), labels::Labels::Float(vec![1.0])),
                (step("10, 20"), labels::Labels::Float(vec![2.0])),
                (step("20, 30"), labels::Labels::Float(vec![8.0])),
            ]
        );
    }

    /// A nested window open to the past stays open; only its end moves.
    ///
    /// Assumptions:
    /// - User 3 at day 0, the X items counted up to each step's end: step
    ///   1 order 30, 1; step 2 order 31 (X on day 12), 2; step 3 orders 32
    ///   (X on day 8) and 33 (X on day 27), 4 + 8.
    #[test]
    fn a_forecast_keeps_a_nested_open_start_open() {
        let steps = forecast(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', -INF, 10, \
             days) > 0, 0, 10, days) FORECAST 3 TIMEFRAMES FOR EACH users.user_id",
        );
        let step = |end: u32, window: &str| {
            format!(
                "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', -INF, \
                 {end}, days) > 0, {window}, days) FOR EACH users.user_id"
            )
        };
        assert_eq!(
            steps,
            [
                (step(10, "0, 10"), labels::Labels::Float(vec![1.0])),
                (step(20, "10, 20"), labels::Labels::Float(vec![2.0])),
                (step(30, "20, 30"), labels::Labels::Float(vec![12.0])),
            ]
        );
    }

    /// With no aggregation in its filter, a forecast writes the steps it
    /// wrote before: the filter as written, the window moved.
    ///
    /// Assumptions:
    /// - The steps of `SUM(orders.total WHERE orders.status = 'paid', 0,
    ///   10, days) FORECAST 3 TIMEFRAMES`.
    #[test]
    fn a_forecast_with_no_nested_filter_writes_its_steps_as_before() {
        let steps: Vec<String> = forecast(
            "PREDICT SUM(orders.total WHERE orders.status = 'paid', 0, 10, days) \
             FORECAST 3 TIMEFRAMES FOR EACH users.user_id",
        )
        .into_iter()
        .map(|(text, _)| text)
        .collect();
        assert_eq!(
            steps,
            ["0, 10", "10, 20", "20, 30"].map(|window| format!(
                "PREDICT SUM(orders.total WHERE orders.status = 'paid', {window}, days) \
                 FOR EACH users.user_id"
            ))
        );
    }

    /// The context a run draws for `query` over the shop at its default
    /// anchor, day 35, the latest order's: each example's user and anchor
    /// day, and its label. The dates are stepped as a run steps them: by
    /// the target's own window, from the latest date its reach allows.
    fn context(query: &str) -> BTreeMap<(i64, i64), f32> {
        let query = query.to_owned();
        let slot = Arc::new(Mutex::new(None));
        let answered = Arc::clone(&slot);
        let mut run = Run::new(move |asker| async move {
            let validation = resolved(&query);
            let (Some(checked), Some(plan)) = (validation.query, validation.plan) else {
                panic!("{query}: {:?}", validation.diagnostics)
            };
            let asked = asked(&checked, &plan)?;
            let (graph, tables) = shop();
            let mut times = Times::for_frames(Reader::new(2024));
            times.frames = Some(frames::FrameGraph::for_test(&graph, tables)?);
            let span = target_span(asked.range.as_ref())?.expect("a windowed target");
            let mut windows = Vec::new();
            asked.target.windowed(&mut windows);
            let target_fetches = fetches(&graph, "users", &windows, &plan)?;
            let bounded: Vec<&Table> = target_fetches
                .iter()
                .filter_map(|fetch| graph.table(&fetch.table.name))
                .collect();
            let mut memo = Memo {
                asker: &asker,
                memo: SamplerMemo::default(),
            };
            let (anchor, context_anchor, bounds) = anchors_checked(
                &asker,
                &mut memo,
                &times,
                &bounded,
                asked.reach,
                asked.assumed,
                None,
                &AskedAnchor::Absent,
                false,
            )
            .await?;
            let unknown = coverage::Coverage::default();
            let schedule = coverage::Schedule::new(
                &asker,
                &unknown,
                &asked,
                span,
                anchor,
                context_anchor,
                false,
                bounds.map_or(TIME_MAX, |b| b.min),
                None,
            )?;
            let mut rng = default_rng(&Entropy::from_hex("7").unwrap());
            let validity = sample::Validity {
                start: None,
                end: None,
            };
            let (examples, _, _) = schedule.examples(&mut rng, 4, validity, 100, || false)?;
            let users = RecordBatch::try_from_iter([(
                "user_id",
                Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef,
            )])
            .unwrap();
            let labelling = Labelling {
                graph: &graph,
                plan: &plan,
                asker: &asker,
                times: &times,
                sampled: &users,
                entity_rows: &examples.index,
                entity_key: users.column(0),
                examples: &examples,
            };
            let every = asked.every_windowed();
            let folded = labelling
                .read(&fetches(&graph, "users", &every, &plan)?, &every)
                .await?;
            let labelled = labels::label(&labelling.build(&asked.target, &folded, true)?)?;
            let labels::Labels::Float(values) = labelled.labels else {
                panic!("a sum is a number")
            };
            let mut values = values.into_iter();
            let drawn: BTreeMap<(i64, i64), f32> = examples
                .index
                .iter()
                .zip(&examples.anchors)
                .zip(&labelled.mask)
                .filter(|(_, labelled)| **labelled)
                .map(|((&user, &at), _)| ((user as i64 + 1, at / DAY), values.next().unwrap()))
                .collect();
            *answered.lock().unwrap() = Some(drawn);
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        match run.next() {
            Ok(Step::Done { .. }) => {}
            other => panic!("the shop's context was not drawn: {other:?}"),
        }
        slot.lock().unwrap().take().expect("a context")
    }

    /// `(user, day) -> label` for users 1 to 4 at each of `days`, the
    /// labels `labels` lists by day, then by user.
    fn by_day(days: &[i64], labels: &[[f32; 4]]) -> BTreeMap<(i64, i64), f32> {
        days.iter()
            .zip(labels)
            .flat_map(|(&day, labels)| {
                labels
                    .iter()
                    .enumerate()
                    .map(move |(user, &label)| ((user as i64 + 1, day), label))
            })
            .collect()
    }

    /// With an inner window equal to the outer one, the context is drawn
    /// as before: from day 25, ten days before the latest order (day 35),
    /// back by 10 days while not before the first order (day 5).
    ///
    /// Assumptions:
    /// - `SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', 0,
    ///   10, days) > 0, 0, 10, days)`.
    /// - Day 25: order 33 (X on day 27), 8; order 42 (X on day 33), 64.
    ///   Day 15: no order holds an X in its window. Day 5: order 31 (X on
    ///   day 12), 2; order 41's X is on day 2, outside.
    #[test]
    fn an_inner_window_equal_to_the_outer_draws_the_context_as_before() {
        let drawn = context(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', 0, 10, days) \
             > 0, 0, 10, days) FOR EACH users.user_id",
        );
        assert_eq!(
            drawn,
            by_day(
                &[25, 15, 5],
                &[
                    [0.0, 0.0, 8.0, 64.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 2.0, 0.0]
                ]
            )
        );
    }

    /// An inner window open to the past is answered: the context steps by
    /// the outer window, 10 days, from day 25.
    ///
    /// Assumptions:
    /// - The inner count reads every X item up to 10 days after the
    ///   example's anchor.
    /// - Day 25: orders 33 and 42, 8 and 64. Day 15: order 32 (X on day 8),
    ///   4. Day 5: order 31 (X on day 12), 2; order 41 (X on day 2), 32.
    #[test]
    fn an_inner_window_open_to_the_past_steps_by_the_outer_window() {
        let drawn = context(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', -INF, 10, \
             days) > 0, 0, 10, days) FOR EACH users.user_id",
        );
        assert_eq!(
            drawn,
            by_day(
                &[25, 15, 5],
                &[
                    [0.0, 0.0, 8.0, 64.0],
                    [0.0, 0.0, 4.0, 0.0],
                    [0.0, 0.0, 2.0, 32.0]
                ]
            )
        );
    }

    /// An inner window wider than the outer one steps the context by the
    /// outer window, 10 days; its latest date, day 15, is the latest whose
    /// inner window, to 20 days after it, ends inside the data (day 35).
    ///
    /// Assumptions:
    /// - The inner window runs from 5 days before the anchor to 20 after.
    /// - Day 15: order 40 (day 18, X on day 30), 16; order 32's X on day 8
    ///   is outside. Day 5: order 31 (X on day 12), 2; order 41 (X on day
    ///   2), 32.
    #[test]
    fn an_inner_window_wider_than_the_outer_steps_by_the_outer_window() {
        let drawn = context(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE items.sku = 'X', -5, 20, \
             days) > 0, 0, 10, days) FOR EACH users.user_id",
        );
        assert_eq!(
            drawn,
            by_day(&[15, 5], &[[0.0, 0.0, 0.0, 16.0], [0.0, 0.0, 2.0, 32.0]])
        );
    }

    /// Two deep, the context steps by the outer window from the latest
    /// date every nested window allows.
    ///
    /// Assumptions:
    /// - Items from 10 days before the anchor to 20 after, each with a
    ///   fraud flag up to 20 days after the anchor.
    /// - Day 15: order 32 (item on day 8, flag on day 9), 4; order 40 (item
    ///   on day 30, flag on day 31), 16. Day 5: order 31 (item on day 12,
    ///   flag on day 14), 2; order 41 (item on day 2, flag on day 3), 32.
    #[test]
    fn a_filter_nested_two_deep_steps_by_the_outer_window() {
        let drawn = context(
            "PREDICT SUM(orders.total WHERE COUNT(items.* WHERE COUNT(flags.* WHERE \
             flags.kind = 'fraud', -INF, 20, days) > 0, -10, 20, days) > 0, 0, 10, days) \
             FOR EACH users.user_id",
        );
        assert_eq!(
            drawn,
            by_day(&[15, 5], &[[0.0, 0.0, 4.0, 16.0], [0.0, 0.0, 2.0, 32.0]])
        );
    }

    /// The model input for the context the wider inner window draws holds
    /// no row dated after its example's anchor: each linked row, the inner
    /// table's items among them, is cut at the example's own anchor.
    ///
    /// Assumptions:
    /// - Users 1 to 4 at days 15 and 5, the dates of
    ///   [`an_inner_window_wider_than_the_outer_steps_by_the_outer_window`],
    ///   walked over the run mode's two hops: orders, then items.
    /// - User 3 at day 15 reaches orders 30 and 31 (days 5 and 15) and
    ///   their items 300 and 301 (days 6 and 12); user 4 reaches order 41
    ///   (day 9) and its item 401 (day 2). Their other orders, placed after
    ///   day 15, and those orders' items are not reached.
    #[test]
    fn the_model_input_holds_no_row_after_its_example_s_anchor() {
        use sdm_request::payload::SampledColumn;
        let slot = Arc::new(Mutex::new(None));
        let answered = Arc::clone(&slot);
        let mut run = Run::new(move |_| async move {
            let (graph, tables) = shop();
            let frames = frames::FrameGraph::for_test(&graph, tables)?;
            let users: Vec<i64> = [1, 2, 3, 4].repeat(2);
            let anchors: Vec<i64> = [15, 5].into_iter().flat_map(|day| [day * DAY; 4]).collect();
            let keys: ArrayRef = Arc::new(Int64Array::from(users));
            let hops = options::neighbors(&options::values(None)?, options::RunMode::Fast)?;
            let walked = frames.walk(
                &graph,
                frames::SeedRows {
                    entity: graph.table("users").expect("users"),
                    keys: &keys,
                    anchors: &anchors,
                },
                &hops,
                &[],
                Some(7),
            )?;
            let mut items: BTreeMap<usize, BTreeSet<i64>> = BTreeMap::new();
            for table in walked.tables {
                let column =
                    |name: &str| {
                        table.columns.iter().find(|(c, _)| c == name).map(
                            |(_, column)| match column {
                                SampledColumn::Arrow(array) => Arc::clone(array),
                                SampledColumn::Words(_) => panic!("{name} is no text"),
                            },
                        )
                    };
                if let Some(at) = column("at") {
                    let at = times_ns(&at, "at")?;
                    for (row, &example) in table.batch.iter().enumerate() {
                        let time = at[row].expect("a dated row");
                        assert!(
                            time <= anchors[example],
                            "{} row {row} on day {} after its anchor, day {}",
                            table.name,
                            time / DAY,
                            anchors[example] / DAY
                        );
                    }
                }
                if table.name == "items" {
                    let ids = column("item_id").expect("the items' key");
                    let ids = ids.as_primitive::<arrow_array::types::Int64Type>();
                    for (row, &example) in table.batch.iter().enumerate() {
                        items.entry(example).or_default().insert(ids.value(row));
                    }
                }
            }
            *answered.lock().unwrap() = Some(items);
            Ok(OperationResult::ValidateQuery(QueryValidation {
                accepted: true,
                diagnostics: vec![],
                query: None,
            }))
        });
        match run.next() {
            Ok(Step::Done { .. }) => {}
            other => panic!("the shop's model input was not walked: {other:?}"),
        }
        let items = slot.lock().unwrap().take().expect("the items walked");
        // Examples 2 and 3 are users 3 and 4 at day 15.
        assert_eq!(items.get(&2), Some(&BTreeSet::from([300, 301])));
        assert_eq!(items.get(&3), Some(&BTreeSet::from([401])));
    }
}
