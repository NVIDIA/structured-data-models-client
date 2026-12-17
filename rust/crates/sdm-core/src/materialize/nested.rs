// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nested counts bind to each outer row and retain the example's cutoff.

use super::*;

pub(super) fn has_counts(windowed: &Windowed) -> bool {
    let mut windows = Vec::new();
    if let Some(filter) = &windowed.filter {
        filter.windowed(&mut windows);
    }
    !windows.is_empty()
}

pub(super) async fn aggregate(
    labelling: &Labelling<'_>,
    windowed: &Windowed,
    fetched: &Fetched,
) -> Result<labels::Aggregated, CoreError> {
    if windowed.aggregation != Some(labels::Aggregation::Count) {
        return Err(internal("nested counts require an outer count"));
    }
    let filter = windowed
        .filter
        .as_deref()
        .ok_or_else(|| internal("nested filter absent"))?;
    let child = reserve(labelling, windowed, fetched)?;
    let anchors = &labelling.examples.anchors;
    let starts = shifted_start(anchors, windowed.start, "anchor_time")?;
    let ends = shifted(anchors, windowed.end, "anchor_time")?;
    let bounds = labels::Bounds {
        starts: starts.as_deref(),
        ends: &ends,
    };
    let mut out = labels::Aggregated {
        values: vec![0.0; anchors.len()],
        present: vec![true; anchors.len()],
    };
    let mut by_anchor: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (example, &anchor) in anchors.iter().enumerate() {
        if fetched.groups.takes(example) {
            by_anchor.entry(anchor).or_default().push(example);
        }
    }
    let present = windowed
        .column
        .as_ref()
        .map(|column| {
            condition_column(
                named(&fetched.rows, column)?,
                &(0..fetched.rows.num_rows()).collect::<Vec<_>>(),
            )
        })
        .transpose()?;
    let mut rows = Vec::new();
    for (anchor, examples) in by_anchor {
        let mut needed = BTreeSet::new();
        for &example in &examples {
            fetched.groups.rows_of(example, bounds, &mut rows);
            needed.extend(rows.iter().copied());
        }
        if needed.is_empty() {
            continue;
        }
        let needed: Vec<usize> = needed.into_iter().collect();
        let selected = take_batch(&fetched.rows, &needed)?;
        let truth = kept(
            labelling,
            &child,
            &windowed.table,
            filter,
            &selected,
            anchor,
        )
        .await?;
        let mut keep = vec![false; fetched.rows.num_rows()];
        for (&row, &met) in needed.iter().zip(&truth.values) {
            keep[row] = met && present.as_ref().is_none_or(|c| column_present(c, row));
        }
        for example in examples {
            fetched.groups.rows_of(example, bounds, &mut rows);
            out.values[example] = rows.iter().filter(|&&row| keep[row]).count() as f32;
        }
    }
    for &example in &fetched.unreached {
        out.present[example] = false;
    }
    Ok(out)
}

/// Keep the outer rows and groups, a full selection copy, and conservative
/// space for the row indices, anchor groups, truth masks and child examples
/// out of every recursive read's allowance. Count Arrow capacities, not
/// logical slice lengths, since a slice can retain its whole buffer.
fn reserve(
    outer: &Labelling<'_>,
    windowed: &Windowed,
    fetched: &Fetched,
) -> Result<Asker, CoreError> {
    // A counted column is additionally converted to owned values before
    // the child runs; COUNT(*) does not retain that conversion.
    let copies = if windowed.column.is_some() { 3 } else { 2 };
    let retained = (fetched.rows.get_array_memory_size() as u64)
        .saturating_mul(copies)
        .saturating_add(fetched.groups.memory_size())
        .saturating_add(
            (fetched.unreached.capacity() as u64).saturating_mul(size_of::<usize>() as u64),
        )
        // The maps and sets have node overhead beyond their scalar values.
        // Sixteen machine words per row/example also cover vector capacity.
        .saturating_add(
            (fetched.rows.num_rows() as u64).saturating_mul(16 * size_of::<usize>() as u64),
        )
        .saturating_add(
            (outer.examples.index.len() as u64).saturating_mul(16 * size_of::<usize>() as u64),
        );
    room(outer.asker, retained, &windowed.table, &windowed.path.goal)?;
    Ok(outer.asker.with_retained_memory(retained))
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

async fn kept(
    outer: &Labelling<'_>,
    asker: &Asker,
    home: &str,
    condition: &Shape,
    rows: &RecordBatch,
    anchor: i64,
) -> Result<labels::Truth, CoreError> {
    let table = outer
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
        graph: outer.graph,
        plan: outer.plan,
        asker,
        times: outer.times,
        sampled: rows,
        entity_rows: &index,
        entity_key: key,
        examples: &examples,
    };
    let mut windows = Vec::new();
    condition.windowed(&mut windows);
    let fetches = fetches(outer.graph, home, &windows, outer.plan)?;
    let folded = Box::pin(labelling.read(&fetches, &windows)).await?;
    labels::truth(&labelling.build(condition, &folded, false)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompositionRoot, FetchResult, Run};
    use arrow_array::{Int64Array, StringArray};
    use sdm_contract::facts::{MemoryFact, MemoryReading};
    use sdm_contract::pql::TimeUnit;
    use sdm_contract::{Step, ops::QueryValidation};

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
            aggregation: Some(labels::Aggregation::Count),
            pick: None,
            table: table.into(),
            path,
            column: None,
            time: None,
            filter: Some(Box::new(filter)),
            start: Some(Offset::of(0, TimeUnit::Days)),
            end: Offset::of(30, TimeUnit::Days),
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
    fn run(
        nested: bool,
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
                reader: Reader::new(2024),
                text: None,
                text_utc: false,
                linked_path: None,
                stored: Mutex::new(BTreeMap::new()),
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
            if nested {
                let window = counted(
                    "orders",
                    path,
                    Shape::Both {
                        op: labels::BoolOp::And,
                        left: Box::new(nonnull()),
                        right: Box::new(Shape::Condition {
                            target: Box::new(Shape::Aggregated(inner)),
                            test: Test::Compare(labels::RelOp::Gt, Some(labels::Constant::Int(0))),
                        }),
                    },
                );
                let fetched = Fetched {
                    rows: outer.clone(),
                    groups: labels::Groups::new(&[1], &[0], &[vec![0]], &[Some(0)], 1)?,
                    unreached: vec![],
                };
                let answer = aggregate(&labelling, &window, &fetched).await?;
                assert_eq!(answer.values, [1.0]);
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

    #[test]
    fn nested_reads_share_the_memory_still_held_by_outer_rows() {
        for (fallback, host_memory) in [(false, true), (true, true), (true, false)] {
            run(false, 4096, fallback, host_memory, false).expect("the inner read alone fits");
            run(true, 16384, fallback, host_memory, false).expect("the complete nested count fits");
            let error = run(true, 4096, fallback, host_memory, false).unwrap_err();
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
        let error = run(false, 1, false, true, true)
            .expect_err("even an ordinary frame read must fit its grouping indexes");
        assert_eq!(error.sentence, Sentence::StepTooLarge);
        run(false, 4096, false, true, true).expect("the inner frame read alone fits");
        run(true, 16384, false, true, true).expect("the complete nested frame count fits");
        let error = run(true, 4096, false, true, true)
            .expect_err("nested frame rows exceed the remaining allowance");
        assert_eq!(error.sentence, Sentence::StepTooLarge);
    }
}
