// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-first local label reads over the existing sanitized snapshot.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, TimestampNanosecondType};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, TimestampNanosecondArray};
use sdm_contract::graph::GraphLink;
use sdm_engine::frames::{Snapshot, TemporalWindow};
use sdm_engine::graph::{Graph, Table};
use sdm_engine::labels::{self, Aggregation, Bounds, Values};

fn integers(values: Vec<i64>) -> ArrayRef {
    Arc::new(Int64Array::from(values))
}

fn snapshot() -> (GraphLink, Snapshot) {
    let edge = GraphLink::one("orders", "user_id", "users", "id");
    let graph = Graph {
        tables: vec![
            Table {
                name: "users".into(),
                source: "input_users".into(),
                columns: vec![],
                primary_key: Some("id".into()),
                time_column: None,
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),

                end_time_column: None,
            },
            Table {
                name: "orders".into(),
                source: "input_orders".into(),
                columns: vec![],
                primary_key: Some("id".into()),
                time_column: Some("time".into()),
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),

                end_time_column: None,
            },
        ],
        edges: vec![edge.clone()],
    };
    let users = RecordBatch::try_from_iter([("id", integers(vec![1, 2, 3]))]).unwrap();
    let orders = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(11),
                Some(12),
                Some(13),
                Some(14),
                Some(15),
                Some(16),
                Some(11),
                None,
            ])) as ArrayRef,
        ),
        ("user_id", integers(vec![1, 1, 1, 1, 1, 1, 2, 1, 1])),
        (
            "time",
            Arc::new(TimestampNanosecondArray::from(vec![
                Some(1_900_000_000),
                Some(800_000_000),
                Some(1_100_000_000),
                Some(1_300_000_000),
                Some(2_000_000_000),
                None,
                Some(1_200_000_000),
                Some(1_500_000_000),
                Some(1_700_000_000),
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    (
        edge,
        Snapshot::new(
            &graph,
            BTreeMap::from([("users".into(), users), ("orders".into(), orders)]),
        )
        .unwrap(),
    )
}

#[test]
fn local_labels_keep_coarse_second_order_and_original_rows_without_resampling() {
    let (edge, snapshot) = snapshot();
    let selected = snapshot
        .temporal_rows(
            &edge,
            "time",
            &integers(vec![1, 2, 1, 3]),
            &[TemporalWindow {
                lower: Some(0),
                upper: 1,
            }; 4],
            &["id".into(), "time".into()],
        )
        .unwrap();
    // The C++ temporal hop sorts only floor seconds. Within second 1,
    // original source order remains 1.9, 1.1, 1.3, rather than exact time.
    assert_eq!(selected.source_rows, [0, 2, 3, 6, 0, 2, 3]);
    assert_eq!(selected.batch, [0, 0, 0, 1, 2, 2, 2]);
    assert_eq!(
        selected
            .rows
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .as_ref(),
        &[10, 12, 13, 16, 10, 12, 13]
    );
    assert_eq!(selected.rows.num_columns(), 2);
    // Broad seconds deliberately include candidates outside the actual
    // label window. Existing label predicates reapply exact nanoseconds.
    let times = selected
        .rows
        .column(1)
        .as_primitive::<TimestampNanosecondType>()
        .iter()
        .collect::<Vec<_>>();
    let labels = labels::aggregate(
        Aggregation::Count,
        4,
        &selected.batch,
        &Values::Ones(selected.rows.num_rows()),
        &times,
        Bounds {
            starts: Some(&[1_150_000_000; 4]),
            ends: &[1_800_000_000; 4],
        },
    )
    .unwrap();
    assert_eq!(labels.values, [1.0, 1.0, 1.0, 0.0]);
    assert_eq!(labels.present, [true; 4]);
}

#[test]
fn unbounded_and_empty_windows_do_not_revive_sanitized_rows() {
    let (edge, snapshot) = snapshot();
    let selected = snapshot
        .temporal_rows(
            &edge,
            "time",
            &integers(vec![1, 1]),
            &[
                TemporalWindow {
                    lower: None,
                    upper: 2,
                },
                TemporalWindow {
                    lower: Some(2),
                    upper: 1,
                },
            ],
            &["id".into()],
        )
        .unwrap();
    assert_eq!(selected.source_rows, [1, 0, 2, 3, 4]);
    assert_eq!(selected.batch, [0; 5]);
    assert_eq!(
        snapshot
            .dropped
            .iter()
            .map(|table| table.null_keys)
            .sum::<usize>(),
        1
    );
    assert_eq!(
        snapshot
            .dropped
            .iter()
            .map(|table| table.duplicate_keys)
            .sum::<usize>(),
        1
    );
    assert_eq!(
        snapshot
            .dropped
            .iter()
            .map(|table| table.null_times)
            .sum::<usize>(),
        1
    );
}

/// Through a link of a table to itself, each key reaches the rows whose
/// link names it, as a source's join does: node 1, its own parent, once
/// for key 1, with node 2; node 3 for key 2; never node 2's own row.
///
/// Assumptions:
/// - Nodes 1, 2 and 3 name parents 1, 1 and 2; every time is within the
///   window.
#[test]
fn a_temporal_self_edge_reaches_the_rows_naming_each_key() {
    let edge = GraphLink::one("nodes", "parent", "nodes", "id");
    let graph = Graph {
        tables: vec![Table {
            name: "nodes".into(),
            source: "input_nodes".into(),
            columns: vec![],
            primary_key: Some("id".into()),
            time_column: Some("time".into()),
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),

            end_time_column: None,
        }],
        edges: vec![edge.clone()],
    };
    let rows = RecordBatch::try_from_iter([
        ("id", integers(vec![1, 2, 3])),
        ("parent", integers(vec![1, 1, 2])),
        (
            "time",
            Arc::new(TimestampNanosecondArray::from(vec![
                0,
                1_000_000_000,
                2_000_000_000,
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let snapshot = Snapshot::new(&graph, BTreeMap::from([("nodes".into(), rows)])).unwrap();
    let selected = snapshot
        .temporal_rows(
            &edge,
            "time",
            &integers(vec![1, 2]),
            &[TemporalWindow {
                lower: None,
                upper: 2,
            }; 2],
            &["id".into()],
        )
        .unwrap();
    assert_eq!(selected.source_rows, [0, 1, 2]);
    assert_eq!(selected.batch, [0, 0, 1]);
}

#[test]
fn malformed_window_alignment_or_edge_is_rejected() {
    let (edge, snapshot) = snapshot();
    assert!(
        snapshot
            .temporal_rows(&edge, "time", &integers(vec![1]), &[], &[])
            .is_err()
    );
    let missing = GraphLink {
        child_columns: vec!["absent".into()],
        ..edge
    };
    assert!(
        snapshot
            .temporal_rows(
                &missing,
                "time",
                &integers(vec![1]),
                &[TemporalWindow {
                    lower: None,
                    upper: 1
                }],
                &[]
            )
            .is_err()
    );
}

#[test]
fn temporal_link_labels_use_the_same_rows_exact_window_and_first_seen_order() {
    let (edge, snapshot) = snapshot();
    let selected = snapshot
        .temporal_rows(
            &edge,
            "time",
            &integers(vec![1, 2, 3]),
            &[TemporalWindow {
                lower: Some(0),
                upper: 1,
            }; 3],
            &["id".into(), "time".into()],
        )
        .unwrap();
    let ids = selected
        .rows
        .column(0)
        .as_primitive::<Int64Type>()
        .iter()
        .collect();
    let times = selected
        .rows
        .column(1)
        .as_primitive::<TimestampNanosecondType>()
        .iter()
        .collect::<Vec<_>>();
    let labelled = sdm_engine::frame_labels::distinct(
        3,
        &selected.batch,
        &labels::Column::Int(ids),
        &times,
        Bounds {
            starts: Some(&[1_000_000_000; 3]),
            ends: &[1_800_000_000; 3],
        },
        None,
    )
    .unwrap();
    assert_eq!(labelled.mask, [true, true, false]);
    assert_eq!(
        labelled.labels,
        vec![
            vec![
                sdm_engine::frame_labels::LinkValue::Int(12),
                sdm_engine::frame_labels::LinkValue::Int(13)
            ],
            vec![sdm_engine::frame_labels::LinkValue::Int(16)],
        ]
    );
}

#[test]
fn sanitization_counts_include_clean_tables_without_changing_warning() {
    let (_, snapshot) = snapshot();
    let clean = snapshot
        .dropped
        .iter()
        .find(|row| row.table == "users")
        .unwrap();
    assert_eq!(clean.input, 3);
    assert_eq!(
        (clean.null_keys, clean.duplicate_keys, clean.null_times),
        (0, 0, 0)
    );
    assert_eq!(
        snapshot.dropped_summary().as_deref(),
        Some(
            "[orders: 3 of 9 rows dropped (1 with no primary key, 1 with a repeated primary key, 1 with no time)]"
        )
    );
}

#[test]
fn no_primary_key_tables_count_only_time_drops_and_clean_tables_do_not_warn() {
    let graph = Graph {
        tables: vec![Table {
            name: "events".into(),
            source: "events".into(),
            columns: vec![],
            primary_key: None,
            time_column: Some("time".into()),
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),

            end_time_column: None,
        }],
        edges: vec![],
    };
    for times in [vec![Some(1), None], vec![Some(1), Some(2)]] {
        let rows = RecordBatch::try_from_iter([(
            "time",
            Arc::new(TimestampNanosecondArray::from(times.clone())) as ArrayRef,
        )])
        .unwrap();
        let snapshot = Snapshot::new(&graph, BTreeMap::from([("events".into(), rows)])).unwrap();
        let counts = &snapshot.dropped[0];
        assert_eq!(
            (counts.input, counts.null_keys, counts.duplicate_keys),
            (2, 0, 0)
        );
        assert_eq!(counts.null_times, usize::from(times[1].is_none()));
        assert_eq!(snapshot.dropped_summary().is_none(), times[1].is_some());
    }
}

#[test]
fn only_the_requested_keys_excluded_for_time_are_attributed_to_sanitization() {
    use sdm_contract::{Detail, Scalar, Sentence};
    let (_, snapshot) = snapshot();
    let error = snapshot
        .entity_rows("orders", &integers(vec![11, 404, 15]))
        .unwrap_err();
    let ids = |keys: &[i64]| Detail::List(keys.iter().copied().map(Scalar::Int64).collect());
    assert_eq!(error.sentence, Sentence::FrameTaskReferences);
    assert_eq!(error.fields["keys"], ids(&[404, 15]));
    assert_eq!(error.fields["missing_time_keys"], ids(&[15]));
    // The loss in orders is not evidence for the absence of a user.
    let error = snapshot
        .entity_rows("users", &integers(vec![404]))
        .unwrap_err();
    assert_eq!(error.sentence, Sentence::NotInTable);
    assert_eq!(error.fields["keys"], ids(&[404]));
}
