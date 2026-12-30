// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-memory fallback, the implementer's own tests: a host
//! provider that declares no optional request and the fallback's limits,
//! each scan the fallback asks answered here from one in-memory table, and
//! the answers held to what each request's pushdown gives on that table,
//! worked out by hand. The conformance kit holds the fallback to the
//! pushdowns on every provider.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Int64Type, TimestampNanosecondType};
use arrow_array::{
    Array, ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::{
    AttachmentId, BATCH_COLUMN, DataRequest, Determinism, FallbackLimits, Filter, FilterKind,
    KeySet, MATCHES_COLUMN, OptionalRequest, ProviderCapabilities, ProviderChoice, ProviderError,
    SeedBound, TableColumn, TableKey, TieBreak, TieTerm, Window,
};
use sdm_contract::ops::{OperationResult, QueryValidation};
use sdm_contract::{ColumnType, CoreError, Detail, ErrorCode, ErrorKind, Scalar, Step, Unit};
use sdm_core::{ArrowData, Asker, Attachment, CompositionRoot, FetchResult, Reply, Run};
use sdm_engine::time::text::Reader;

const US: i64 = 1_000_000;

/// The one table every scan reads: `user`, `at` (microseconds), `v`, `day`
/// (text, which the fallback reads no time from).
fn table() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("user", DataType::Int64, true),
        Field::new("at", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("v", DataType::Utf8, true),
        Field::new("day", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                None,
                Some(3),
            ])),
            Arc::new(TimestampMicrosecondArray::from(vec![
                Some(10 * US),
                Some(30 * US),
                Some(20 * US),
                Some(5 * US),
                None,
                Some(40 * US),
                Some(50 * US),
            ])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("c"),
                Some("b"),
                Some("d"),
                Some("e"),
                Some("f"),
                None,
            ])),
            Arc::new(StringArray::from(vec![Some("2024-01-01"); 7])),
        ],
    )
    .unwrap()
}

fn limits(max_rows: u64, max_bytes: u64) -> FallbackLimits {
    FallbackLimits {
        max_rows,
        max_bytes,
    }
}

fn host(optional: &[OptionalRequest], fallback: Option<FallbackLimits>) -> ProviderChoice {
    ProviderChoice {
        capabilities: ProviderCapabilities {
            opaque_vendor: None,
            compares_stored_times: false,
            samples_by_key_dtype: false,
            reads_nan_as_missing: false,
            derived_relations: false,
            grouped_relations: false,
            group_memberships: false,
            group_member_reads: false,
            group_member_paths: false,
            grouped_parts: false,
            derived_times: false,
            stable_inference: false,
            join_paths: false,
            neighbor_lookback: false,
            keys_optional: false,
            key_enforcement: false,
            sample_rows: false,
            optional: optional.iter().copied().collect::<BTreeSet<_>>(),
            filters: Default::default(),
            max_keys_per_request: None,
            max_seed: u64::MAX,
            text_times: None,
            null_order: None,
            index_advice: None,
            sampling: Determinism::SeededStable,
            fallback_text_order: Some(sdm_contract::data::FallbackTextOrder::BinaryUtf8),
            fallback,
            database: None,
            column_affinities: false,
            reads_tables_as_they_stand: false,
            namespace: Vec::new(),
            tries_upper_case_names: false,
            namespace_first: false,
            view: None,
        },
    }
}

/// What a run gave: its answer, or its error, and the requests it asked.
struct Ran {
    answer: Result<RecordBatch, CoreError>,
    asked: Vec<DataRequest>,
}

/// Runs one fetch of `request` (with `seeds`, for a request that takes
/// them) on `provider`, each scan answered from `rows` by `answer`.
fn run_with(
    provider: ProviderChoice,
    request: DataRequest,
    seeds: Option<RecordBatch>,
    answer: impl Fn(&DataRequest) -> FetchResult,
) -> Ran {
    let root = CompositionRoot::default();
    let kept: Arc<Mutex<Option<ArrowData>>> = Arc::default();
    let into = Arc::clone(&kept);
    let mut run = Run::with_data(
        root.data_access(&provider)
            .unwrap()
            .reading_text_by(Reader::new(2024)),
        move |asker: Asker| async move {
            let mut request = request;
            if let Some(seeds) = seeds {
                let id = asker.attach(Attachment::Arrow(ArrowData::new(
                    seeds.schema(),
                    vec![seeds],
                )))?;
                match &mut request {
                    DataRequest::Neighbors { seeds, .. } | DataRequest::Lookup { seeds, .. } => {
                        seeds.attachment = id;
                    }
                    _ => unreachable!(),
                }
            }
            match asker.fetch(request)?.await {
                Reply::Fetch(FetchResult::Data(data)) => {
                    *into.lock().unwrap() = Some(data);
                    Ok(OperationResult::ValidateQuery(QueryValidation {
                        accepted: true,
                        diagnostics: vec![],
                        query: None,
                    }))
                }
                Reply::Fetch(FetchResult::Error(error)) => Err(CoreError::provider(&error)),
                Reply::Fetch(FetchResult::Refused(error)) => Err(error),
                _ => unreachable!(),
            }
        },
    );
    let mut asked = vec![];
    let ended = loop {
        match run.next() {
            Ok(Step::Fetch { requests }) => {
                for step in requests {
                    asked.push(step.request.clone());
                    run.submit_fetch(step.id, answer(&step.request)).unwrap();
                }
            }
            Ok(Step::Done { .. }) => break Ok(()),
            Ok(other) => panic!("{other:?}"),
            Err(error) => break Err(error),
        }
    };
    let answer = ended.map(|()| {
        let data = kept.lock().unwrap().take().unwrap();
        arrow_select::concat::concat_batches(&data.schema, &data.batches).unwrap()
    });
    Ran { answer, asked }
}

/// The fallback's answer on the table, its limits ample.
fn fallback(request: DataRequest, seeds: Option<RecordBatch>) -> Ran {
    run_with(
        host(&[], Some(limits(1_000, 1 << 30))),
        request,
        seeds,
        scan_of(table()),
    )
}

/// A host that answers a scan from `rows`: its columns by name, its
/// not-null filters (no value filter), then its limit.
fn scan_of(rows: RecordBatch) -> impl Fn(&DataRequest) -> FetchResult {
    move |request| {
        let DataRequest::Scan {
            columns,
            filters,
            limit,
            ..
        } = request
        else {
            panic!("the fallback asked for {request:?}")
        };
        let mut kept: Vec<u32> = (0..rows.num_rows() as u32).collect();
        for filter in filters {
            match filter {
                Filter::NotNull { column } => {
                    let column = rows.column_by_name(column).unwrap();
                    kept.retain(|&row| column.is_valid(row as usize));
                }
                // A value, key or time filter may return more rows than
                // it holds for: this host applies none.
                other if other.kind().is_some() => {}
                Filter::KeyIn { .. } | Filter::TimeRange { .. } => {}
                other => panic!("{other:?}"),
            }
        }
        if let Some(limit) = limit {
            kept.truncate(*limit as usize);
        }
        let at = arrow_array::UInt32Array::from(kept);
        let fields: Vec<Field> = columns
            .iter()
            .map(|c| rows.schema().field_with_name(c).unwrap().clone())
            .collect();
        let arrays: Vec<ArrayRef> = columns
            .iter()
            .map(|c| arrow_select::take::take(rows.column_by_name(c).unwrap(), &at, None).unwrap())
            .collect();
        let schema = Arc::new(Schema::new(fields));
        FetchResult::Data(ArrowData::new(
            Arc::clone(&schema),
            vec![RecordBatch::try_new(schema, arrays).unwrap()],
        ))
    }
}

fn int64(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_primitive::<Int64Type>()
        .iter()
        .collect()
}

fn text(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    batch
        .column_by_name(name)
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|v| v.map(str::to_owned))
        .collect()
}

fn keys(columns: &[(&str, Vec<Option<i64>>)]) -> Vec<sdm_contract::Field> {
    columns
        .iter()
        .map(|(name, _)| sdm_contract::data::field(name, ColumnType::Int64, true))
        .collect()
}

/// Seeds of `key` values, batch positions 0.., and a window's upper bound
/// in seconds.
fn seeds(key: &[Option<i64>], upper: &[i64]) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("batch", DataType::Int64, false),
            Field::new(
                "upper",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ])),
        vec![
            Arc::new(Int64Array::from(key.to_vec())),
            Arc::new(Int64Array::from((0..key.len() as i64).collect::<Vec<_>>())),
            Arc::new(TimestampNanosecondArray::from(
                upper.iter().map(|s| s * 1_000_000_000).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

fn key_set(batch: &RecordBatch) -> KeySet {
    let mut columns = keys(&[("key", vec![]), ("batch", vec![])]);
    columns.push(sdm_contract::data::field(
        "upper",
        ColumnType::Timestamp {
            unit: Unit::Ns,
            zone: None,
        },
        true,
    ));
    let _ = batch;
    KeySet {
        attachment: AttachmentId(0),
        columns,
    }
}

fn neighbors(window: bool, per_seed: Option<u64>, seeds: &RecordBatch) -> DataRequest {
    DataRequest::Neighbors {
        table: "events".into(),
        key: vec!["user".into()],
        columns: vec!["v".into(), "at".into()],
        seeds: key_set(seeds),
        window: window.then(|| Window {
            source_type: None,
            column: "at".into(),
            lower: None,
            upper: Some(SeedBound {
                seed_column: "upper".into(),
                inclusive: true,
            }),
        }),
        per_seed: per_seed.map(Into::into),
        order: per_seed.map(|_| {
            TieBreak(vec![TieTerm {
                string_like: false,
                column: "at".into(),
                as_timestamp: true,
                descending: true,
                nulls_last: true,
            }])
        }),
    }
}

fn refusal(ran: &Ran) -> &CoreError {
    ran.answer.as_ref().expect_err("an error")
}

fn field<'a>(error: &'a CoreError, name: &str) -> Option<&'a Detail> {
    error.fields.get(name)
}

#[test]
fn neighbors_keep_each_seeds_latest_rows_within_its_window() {
    // Seed 0 is user 1 up to 25 s, seed 1 user 2 up to 100 s, seed 2 a
    // user no row holds, seed 3 user 1 up to 100 s: the latest two rows of
    // each within its window, by `at` descending, in batch order.
    let seeds = seeds(&[Some(1), Some(2), Some(9), Some(1)], &[25, 100, 100, 100]);
    let ran = fallback(neighbors(true, Some(2), &seeds), Some(seeds.clone()));
    let answer = ran.answer.unwrap();
    assert_eq!(answer.schema().field(0).name(), BATCH_COLUMN);
    assert_eq!(
        int64(&answer, BATCH_COLUMN),
        [Some(0), Some(0), Some(1), Some(3), Some(3)]
    );
    assert_eq!(
        text(&answer, "v"),
        ["b", "a", "d", "c", "b"].map(|v| Some(v.to_owned()))
    );
    // One scan of the columns the request reads, each once, of the whole
    // table: the host declares no `in` or `compare`, so is sent no key
    // filter or time range, as a source of its own written to apply only
    // a not-null filter expects.
    let [
        DataRequest::Scan {
            columns, filters, ..
        },
    ] = ran.asked.as_slice()
    else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(columns, &["user", "v", "at"]);
    assert_eq!(filters, &[]);
    // A host declaring them is asked for the rows whose key a seed holds,
    // within the widest window, a day wider each way, and gives the same
    // answer.
    let mut provider = host(&[], Some(limits(1_000, 1 << 30)));
    let ProviderChoice { capabilities } = &mut provider;
    capabilities.filters = [FilterKind::In, FilterKind::Compare].into();
    let ran = run_with(
        provider,
        neighbors(true, Some(2), &seeds),
        Some(seeds.clone()),
        scan_of(table()),
    );
    assert_eq!(ran.answer.unwrap(), answer);
    let [
        DataRequest::Scan {
            columns, filters, ..
        },
    ] = ran.asked.as_slice()
    else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(columns, &["user", "v", "at"]);
    let [
        Filter::KeyIn { columns: keyed, .. },
        Filter::TimeRange {
            column,
            lower,
            upper,
        },
    ] = filters.as_slice()
    else {
        panic!("{filters:?}")
    };
    assert_eq!(keyed, &["user"]);
    assert_eq!(column, "at");
    let day = 86_400_000_000_000_i64;
    assert_eq!(lower, &None);
    assert_eq!(
        upper,
        &Some(sdm_contract::data::Bound {
            value: sdm_contract::Scalar::Timestamp {
                unit: sdm_contract::types::Unit::Ns,
                zone: None,
                value: 100_000_000_000 + day,
            },
            inclusive: true,
        })
    );
}

#[test]
fn neighbors_without_a_limit_give_every_row_of_each_seed() {
    let seeds = seeds(&[Some(2), Some(1), None, Some(2)], &[0; 4]);
    let answer = run_with(
        host(&[], Some(limits(100, 8192))),
        neighbors(false, None, &seeds),
        Some(seeds),
        paged(table(), 2),
    )
    .answer
    .unwrap();
    // Each occurrence of key 2 gets both pages. Null keys never match.
    assert_eq!(
        int64(&answer, BATCH_COLUMN),
        [0, 0, 1, 1, 1, 3, 3].map(Some)
    );
    assert_eq!(
        text(&answer, "v"),
        ["d", "e", "a", "c", "b", "d", "e"].map(|v| Some(v.to_owned()))
    );
}

#[test]
fn a_key_of_another_integer_width_joins_its_seeds_exactly() {
    // The table's key as int32, the seeds int64, as an INTEGER key meets
    // the core's seeds.
    let mut rows = table();
    let narrow: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(1),
        Some(1),
        Some(1),
        Some(2),
        Some(2),
        None,
        Some(3),
    ]));
    let mut fields: Vec<Field> = rows
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields[0] = Field::new("user", DataType::Int32, true);
    let mut columns = rows.columns().to_vec();
    columns[0] = narrow;
    rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    let seeds = seeds(&[Some(3), Some(9), Some(1)], &[0, 0, 0]);
    let request = DataRequest::Lookup {
        table: "events".into(),
        key: vec!["user".into()],
        columns: vec!["v".into()],
        seeds: key_set(&seeds),
    };
    let ran = run_with(
        host(&[], Some(limits(1_000, 1 << 30))),
        request,
        Some(seeds),
        scan_of(rows),
    );
    let answer = ran.answer.unwrap();
    assert_eq!(int64(&answer, BATCH_COLUMN), [Some(0), Some(2)]);
    assert_eq!(int64(&answer, MATCHES_COLUMN), [Some(1), Some(3)]);
}

#[test]
fn a_lookup_gives_one_row_per_seed_found_with_its_count() {
    let seeds = seeds(&[Some(3), Some(9), Some(1)], &[0, 0, 0]);
    let request = DataRequest::Lookup {
        table: "events".into(),
        key: vec!["user".into()],
        columns: vec!["user".into()],
        seeds: key_set(&seeds),
    };
    let answer = fallback(request, Some(seeds)).answer.unwrap();
    let names: Vec<String> = answer
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names, [BATCH_COLUMN, MATCHES_COLUMN, "user"]);
    assert_eq!(int64(&answer, BATCH_COLUMN), [Some(0), Some(2)]);
    assert_eq!(int64(&answer, MATCHES_COLUMN), [Some(1), Some(3)]);
    assert_eq!(int64(&answer, "user"), [Some(3), Some(1)]);
}

#[test]
fn key_counts_count_rows_distinct_keys_and_rows_missing_one() {
    let request = DataRequest::KeyCounts {
        keys: vec![
            TableKey {
                unique: false,
                table: "events".into(),
                columns: vec!["user".into()],
                label: None,
            },
            TableKey {
                unique: false,
                table: "events".into(),
                columns: vec!["user".into(), "v".into()],
                label: None,
            },
        ],
    };
    let answer = fallback(request, None).answer.unwrap();
    let column = |i: usize| answer.column(i).clone();
    assert_eq!(
        column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values(),
        &[0, 1]
    );
    assert_eq!(int64(&answer, "n"), [Some(7), Some(7)]);
    assert_eq!(int64(&answer, "d"), [Some(3), Some(5)]);
    assert_eq!(int64(&answer, "z"), [Some(1), Some(2)]);
}

#[test]
fn time_bounds_are_each_columns_smallest_and_largest_time() {
    let request = DataRequest::TimeBounds {
        columns: vec![TableColumn {
            table: "events".into(),
            column: "at".into(),
        }],
    };
    let answer = fallback(request, None).answer.unwrap();
    let times = |name: &str| -> Vec<Option<i64>> {
        answer
            .column_by_name(name)
            .unwrap()
            .as_primitive::<TimestampNanosecondType>()
            .iter()
            .collect()
    };
    assert_eq!(times("min_date"), [Some(5 * US * 1_000)]);
    assert_eq!(times("max_date"), [Some(50 * US * 1_000)]);
}

#[test]
fn column_ranges_and_a_repeated_key_read_every_row() {
    let ranges = fallback(
        DataRequest::ColumnRanges {
            table: "events".into(),
            columns: vec!["user".into(), "v".into()],
        },
        None,
    )
    .answer
    .unwrap();
    assert_eq!(ranges.num_columns(), 7);
    assert_eq!(ranges.num_rows(), 1);
    let count = |i: usize| ranges.column(i).as_primitive::<Int64Type>().value(0);
    assert_eq!((count(0), count(3), count(6)), (7, 6, 6));
    assert_eq!(ranges.column(1).as_primitive::<Int64Type>().value(0), 1);
    assert_eq!(ranges.column(2).as_primitive::<Int64Type>().value(0), 3);
    assert_eq!(ranges.column(4).as_string::<i32>().value(0), "a");
    assert_eq!(ranges.column(5).as_string::<i32>().value(0), "f");

    let repeated = fallback(
        DataRequest::RepeatedKey {
            table: "events".into(),
            key: vec!["user".into()],
        },
        None,
    )
    .answer
    .unwrap();
    assert_eq!(int64(&repeated, "user"), [Some(1)]);
    let none = fallback(
        DataRequest::RepeatedKey {
            table: "events".into(),
            key: vec!["v".into()],
        },
        None,
    )
    .answer
    .unwrap();
    assert_eq!(none.num_rows(), 0);
}

#[test]
fn a_preview_is_the_first_rows() {
    let answer = fallback(
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 2,
        },
        None,
    )
    .answer
    .unwrap();
    assert_eq!(text(&answer, "v"), [Some("a".into()), Some("c".into())]);
}

#[test]
fn a_count_reads_the_rows_its_filters_keep() {
    let ran = fallback(
        DataRequest::CountRows {
            table: "events".into(),
            filters: vec![Filter::NotNull {
                column: "at".into(),
            }],
        },
        None,
    );
    assert_eq!(int64(&ran.answer.unwrap(), "rows"), [Some(6)]);
    let [DataRequest::Scan { columns, .. }] = ran.asked.as_slice() else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(columns, &["at"]);
}

fn sample(n: u64, seed: u64) -> DataRequest {
    DataRequest::SampleEntities {
        inference: false,
        rows: None,
        table: "events".into(),
        key: vec!["user".into()],
        n,
        seed: Scalar::UInt64(seed),
        columns: vec!["user".into(), "v".into()],
        filters: vec![Filter::NotNull {
            column: "user".into(),
        }],
        key_dtype: None,
    }
}

#[test]
fn a_sample_is_the_same_rows_whatever_order_the_provider_scans_in() {
    let drawn = |rows: RecordBatch| -> Vec<Option<String>> {
        let ran = run_with(
            host(&[], Some(limits(1_000, 1 << 30))),
            sample(3, 7),
            None,
            scan_of(rows),
        );
        text(&ran.answer.unwrap(), "v")
    };
    let forward = drawn(table());
    let reversed: Vec<u32> = (0..table().num_rows() as u32).rev().collect();
    let at = arrow_array::UInt32Array::from(reversed);
    let backward = arrow_select::take::take_record_batch(&table(), &at).unwrap();
    assert_eq!(forward.len(), 3);
    assert_eq!(forward, drawn(backward));
    // Another seed, another draw of the six rows holding a key.
    assert_ne!(
        forward,
        text(&fallback(sample(3, 8), None).answer.unwrap(), "v")
    );
    assert_eq!(
        text(&fallback(sample(10, 7), None).answer.unwrap(), "v").len(),
        6
    );
}

fn older_than(age: i64) -> Filter {
    Filter::Compare {
        column: "user".into(),
        op: sdm_contract::data::CompareOp::Gt,
        value: Scalar::Int64(age),
    }
}

#[test]
fn a_sample_draws_from_the_rows_its_value_filters_keep_where_the_host_applies_none() {
    let mut request = sample(10, 7);
    let DataRequest::SampleEntities { filters, .. } = &mut request else {
        unreachable!()
    };
    filters.push(older_than(1));
    let ran = fallback(request, None);
    let answer = ran.answer.unwrap();
    // Users 2 and 3 only: the two rows of user 2 and the one of user 3.
    let mut users = int64(&answer, "user");
    users.sort_unstable();
    assert_eq!(users, [Some(2), Some(2), Some(3)]);
    // The host declares no value filter: its scan carries none.
    assert!(!ran.asked.is_empty());
    for request in &ran.asked {
        let DataRequest::Scan { filters, .. } = request else {
            panic!("{request:?}")
        };
        assert!(filters.iter().all(|f| f.kind().is_none()), "{filters:?}");
    }
}

#[test]
fn a_count_sends_its_host_only_the_filters_it_declares() {
    // A host declaring no value filter: the count's `all_of` is applied
    // here to the rows its scan reads, never sent.
    let both = Filter::AllOf {
        filters: vec![older_than(1), older_than(2)],
    };
    let ran = fallback(
        DataRequest::CountRows {
            table: "events".into(),
            filters: vec![both],
        },
        None,
    );
    let [DataRequest::Scan { filters, .. }] = ran.asked.as_slice() else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(filters, &[]);
    // The one row of user 3.
    assert_eq!(int64(&ran.answer.unwrap(), "rows"), [Some(1)]);
}

#[test]
fn a_host_declaring_a_value_filter_gets_it_on_its_scan() {
    let mut provider = host(&[], Some(limits(1_000, 1 << 30)));
    let ProviderChoice { capabilities } = &mut provider;
    capabilities.filters = [FilterKind::Compare].into();
    let mut request = sample(10, 7);
    let DataRequest::SampleEntities { filters, .. } = &mut request else {
        unreachable!()
    };
    filters.push(older_than(1));
    filters.push(Filter::AnyOf {
        filters: vec![older_than(2)],
    });
    let ran = run_with(provider, request, None, scan_of(table()));
    let [DataRequest::Scan { filters, .. }] = ran.asked.as_slice() else {
        panic!("{:?}", ran.asked)
    };
    // The comparison it declares goes to it; the `AnyOf` it does not is
    // applied here, and reads its column.
    assert!(filters.contains(&older_than(1)), "{filters:?}");
    assert!(!filters.iter().any(|f| matches!(f, Filter::AnyOf { .. })));
    let mut users = int64(&ran.answer.unwrap(), "user");
    users.sort_unstable();
    assert_eq!(users, [Some(3)]);
}

#[test]
fn rows_past_the_limit_fail_by_name_and_no_scan_moves_more() {
    let ran = run_with(
        host(&[], Some(limits(4, 1 << 30))),
        DataRequest::RepeatedKey {
            table: "events".into(),
            key: vec!["user".into()],
        },
        None,
        scan_of(table()),
    );
    let error = refusal(&ran);
    assert_eq!(
        (error.kind, error.code),
        (ErrorKind::Unsupported, ErrorCode::UnsupportedRequest)
    );
    assert_eq!(field(error, "request"), Some(&Detail::text("repeated_key")));
    assert_eq!(field(error, "rule"), Some(&Detail::text("fallback_limit")));
    assert_eq!(field(error, "limit"), Some(&Detail::text("max_rows")));
    assert_eq!(
        field(error, "most"),
        Some(&Detail::Scalar(Scalar::UInt64(4)))
    );
    let [DataRequest::Scan { limit, .. }] = ran.asked.as_slice() else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(*limit, Some(5));
    // At the limit, it answers.
    let ran = run_with(
        host(&[], Some(limits(7, 1 << 30))),
        DataRequest::RepeatedKey {
            table: "events".into(),
            key: vec!["user".into()],
        },
        None,
        scan_of(table()),
    );
    assert!(ran.answer.is_ok());
}

#[test]
fn a_scan_no_row_limit_bounds_is_sent_without_a_limit() {
    // As when the provider declares no fallback limits: a LIMIT of the
    // largest u64 is past what Postgres takes.
    let ran = run_with(
        host(&[], Some(limits(u64::MAX, 1 << 30))),
        DataRequest::TimeBounds {
            columns: vec![TableColumn {
                table: "events".into(),
                column: "at".into(),
            }],
        },
        None,
        scan_of(table()),
    );
    assert!(ran.answer.is_ok());
    let [DataRequest::Scan { limit, .. }] = ran.asked.as_slice() else {
        panic!("{:?}", ran.asked)
    };
    assert_eq!(*limit, None);
}

#[test]
fn bytes_past_the_limit_fail_by_name() {
    let ran = run_with(
        host(&[], Some(limits(1_000, 32))),
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 5,
        },
        None,
        scan_of(table()),
    );
    let error = refusal(&ran);
    assert_eq!(field(error, "limit"), Some(&Detail::text("max_bytes")));
    assert_eq!(
        field(error, "most"),
        Some(&Detail::Scalar(Scalar::UInt64(32)))
    );
}

#[test]
fn a_time_the_fallback_does_not_read_fails_by_name() {
    let request = DataRequest::TimeBounds {
        columns: vec![TableColumn {
            table: "events".into(),
            column: "day".into(),
        }],
    };
    let ran = fallback(request, None);
    let error = refusal(&ran);
    assert_eq!(error.code, ErrorCode::UnsupportedRequest);
    assert_eq!(field(error, "rule"), Some(&Detail::text("fallback")));
    assert_eq!(field(error, "field"), Some(&Detail::text("columns")));
}

#[test]
fn a_time_held_as_text_is_read_by_the_reading_the_source_declares() {
    // `day` holds dates as text; a source declaring how its text times
    // read has them read so, as every other read of them is.
    let mut provider = host(&[], Some(limits(1_000, 1 << 30)));
    provider.capabilities.text_times = Some(sdm_contract::data::TextTimes::ClientRules);
    let ran = run_with(
        provider,
        DataRequest::TimeBounds {
            columns: vec![TableColumn {
                table: "events".into(),
                column: "day".into(),
            }],
        },
        None,
        scan_of(table()),
    );
    let answer = ran.answer.unwrap();
    // 2024-01-01 at midnight, in nanoseconds.
    let midnight = 1_704_067_200_000_000_000;
    for column in [1, 2] {
        let bound = answer
            .column(column)
            .as_primitive::<TimestampNanosecondType>()
            .value(0);
        assert_eq!(bound, midnight);
    }
}

#[test]
fn a_scan_the_provider_fails_is_the_requests_failure() {
    let ran = run_with(
        host(&[], Some(limits(1_000, 1 << 30))),
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 5,
        },
        None,
        |_| {
            FetchResult::Error(ProviderError {
                error_class: None,
                driver_message: None,
                kind: ErrorKind::DataSource,
                retryable: true,
                sqlstate: Some("08006".into()),
                vendor_code: None,
                facts: None,
            })
        },
    );
    let error = refusal(&ran);
    assert_eq!(error.code, ErrorCode::ProviderError);
    assert!(error.retryable);
    assert_eq!(field(error, "sqlstate"), Some(&Detail::text("08006")));
}

#[test]
fn a_declared_request_is_the_providers_and_none_undeclared_without_limits() {
    // Declared: planned for the provider, never the fallback's scans.
    let ran = run_with(
        host(&[OptionalRequest::Preview], Some(limits(1_000, 1 << 30))),
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 2,
        },
        None,
        |_| FetchResult::Data(ArrowData::new(Arc::new(Schema::empty()), vec![])),
    );
    assert!(matches!(
        ran.asked.as_slice(),
        [DataRequest::Preview { .. }]
    ));
    // Undeclared with no limits: refused, as before.
    let ran = run_with(
        host(&[], None),
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 2,
        },
        None,
        scan_of(table()),
    );
    let error = refusal(&ran);
    assert_eq!(error.code, ErrorCode::UnsupportedRequest);
    assert_eq!(field(error, "rule"), None);
    assert!(ran.asked.is_empty());
}

#[test]
fn portable_neighbors_keep_signed_bounds_and_refuse_sql_code_explicitly() {
    use sdm_contract::data::NeighborLimit;
    let seeds = seeds(&[Some(1)], &[100]);
    let mut request = neighbors(true, Some(1), &seeds);
    let DataRequest::Neighbors { per_seed, .. } = &mut request else {
        unreachable!()
    };
    *per_seed = Some(NeighborLimit::Negative {
        value: sdm_contract::data::NegativeNeighborBound::new("-1".into()).unwrap(),
    });
    let negative = fallback(request, Some(seeds.clone()));
    assert_eq!(negative.answer.unwrap().num_rows(), 0);
    assert_eq!(negative.asked.len(), 1, "the ordinary scan still runs");
    let mut request = neighbors(true, Some(1), &seeds);
    let DataRequest::Neighbors { per_seed, .. } = &mut request else {
        unreachable!()
    };
    *per_seed = Some(NeighborLimit::Expression {
        text: "3 OR TRUE".into(),
    });
    let expression = fallback(request, Some(seeds));
    assert_eq!(refusal(&expression).code, ErrorCode::UnsupportedRequest);
    assert_eq!(
        field(refusal(&expression), "field"),
        Some(&Detail::text("per_seed"))
    );
    assert!(
        expression.asked.is_empty(),
        "SQL code is not guessed from source rows"
    );
}

#[test]
fn preview_budget_counts_returned_slice_not_its_large_parent() {
    let parent = Arc::new(StringArray::from(vec!["x".repeat(1024); 100]));
    let page = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, false)])),
        vec![Arc::new(parent.slice(50, 1))],
    )
    .unwrap();
    let ran = run_with(
        host(&[], Some(limits(10, 3000))),
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 1,
        },
        None,
        |_| FetchResult::Data(ArrowData::new(page.schema(), vec![page.clone()])),
    );
    assert_eq!(ran.answer.unwrap().num_rows(), 1);
}

#[test]
fn a_range_budget_refusal_can_recover_with_preview_in_the_same_run() {
    let root = CompositionRoot::default();
    let provider = host(&[], Some(limits(1, 4096)));
    let mut run = Run::with_data(root.data_access(&provider).unwrap(), |asker| async move {
        let failed = asker
            .fetch(DataRequest::ColumnRanges {
                table: "events".into(),
                columns: vec!["v".into()],
            })?
            .await;
        let Reply::Fetch(FetchResult::Refused(error)) = failed else {
            panic!("expected a recoverable range refusal");
        };
        assert_eq!(
            field(&error, "request"),
            Some(&Detail::text("column_ranges"))
        );
        let preview = asker
            .fetch(DataRequest::Preview {
                table: "events".into(),
                columns: vec!["v".into()],
                limit: 1,
            })?
            .await;
        assert!(matches!(preview, Reply::Fetch(FetchResult::Data(_))));
        Ok(OperationResult::ValidateQuery(QueryValidation {
            accepted: true,
            diagnostics: vec![],
            query: None,
        }))
    });
    let mut scans = 0;
    loop {
        match run.next().unwrap() {
            Step::Fetch { requests } => {
                for request in requests {
                    scans += 1;
                    let rows = if scans == 1 { 2 } else { 1 };
                    let batch = RecordBatch::try_new(
                        Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)])),
                        vec![Arc::new(Int64Array::from(vec![1; rows]))],
                    )
                    .unwrap();
                    run.submit_fetch(
                        request.id,
                        FetchResult::Data(ArrowData::new(batch.schema(), vec![batch])),
                    )
                    .unwrap();
                }
            }
            Step::Done { .. } => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(scans, 2);
}

#[test]
fn text_comparisons_need_a_declared_order_only_where_the_source_compares_text_itself() {
    let repeated = || DataRequest::RepeatedKey {
        table: "events".into(),
        key: vec!["v".into()],
    };
    // A source answering only `describe` and `scan` compares no text
    // itself: every comparison is the fallback's, by its bytes, so no
    // order need be declared.
    let mut provider = host(&[], Some(limits(100, 1 << 20)));
    provider.capabilities.fallback_text_order = None;
    let answered = run_with(provider, repeated(), None, scan_of(table()));
    assert!(answered.answer.is_ok());
    // One answering a lookup itself compares text its own way: the
    // fallback compares it by bytes only where the source declares the
    // same order, and refuses by name otherwise.
    let mut provider = host(&[OptionalRequest::Lookup], Some(limits(100, 1 << 20)));
    provider.capabilities.fallback_text_order = None;
    let rejected = run_with(provider.clone(), repeated(), None, scan_of(table()));
    let error = refusal(&rejected);
    assert_eq!(error.code, ErrorCode::UnsupportedRequest);
    assert_eq!(field(error, "rule"), Some(&Detail::text("fallback")));
    assert_eq!(
        field(error, "field"),
        Some(&Detail::text("fallback_text_order"))
    );
    // A preview compares nothing.
    let preview = run_with(
        provider,
        DataRequest::Preview {
            table: "events".into(),
            columns: vec!["v".into()],
            limit: 2,
        },
        None,
        scan_of(table()),
    );
    assert_eq!(preview.answer.unwrap().num_rows(), 2);
    // Declared exact UTF-8 comparisons: distinct cases and accents are
    // not silently collapsed like locale collations.
    let mut provider = host(&[OptionalRequest::Lookup], Some(limits(100, 1 << 20)));
    provider.capabilities.fallback_text_order =
        Some(sdm_contract::data::FallbackTextOrder::BinaryUtf8);
    assert!(
        run_with(provider, repeated(), None, scan_of(table()))
            .answer
            .is_ok()
    );
}

#[test]
fn a_count_releases_pages_before_reading_the_next_within_its_byte_limit() {
    let page = Cell::new(0);
    let ran = run_with(
        host(&[], Some(limits(100, 64))),
        DataRequest::CountRows {
            table: "events".into(),
            filters: vec![Filter::NotNull {
                column: "user".into(),
            }],
        },
        None,
        |_| {
            let at = page.get();
            page.set(at + 1);
            let batch = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "user",
                    DataType::Int64,
                    false,
                )])),
                vec![Arc::new(Int64Array::from(vec![at as i64]))],
            )
            .unwrap();
            let data = ArrowData::new(batch.schema(), vec![batch]);
            if at == 99 {
                FetchResult::Data(data)
            } else {
                FetchResult::Page {
                    data,
                    continuation: (at + 1).to_string(),
                }
            }
        },
    );
    assert_eq!(int64(&ran.answer.unwrap(), "rows"), [Some(100)]);
    assert_eq!(page.get(), 100);
}

fn paged(rows: RecordBatch, size: usize) -> impl Fn(&DataRequest) -> FetchResult {
    let offset = Cell::new(0usize);
    let source = scan_of(rows);
    move |request| {
        let FetchResult::Data(data) = source(request) else {
            unreachable!()
        };
        let batch = &data.batches[0];
        let at = offset.get();
        let count = size.min(batch.num_rows().saturating_sub(at));
        let next = at + count;
        let data = ArrowData::new(data.schema, vec![batch.slice(at, count)]);
        if next < batch.num_rows() {
            offset.set(next);
            FetchResult::Page {
                data,
                continuation: next.to_string(),
            }
        } else {
            offset.set(0);
            FetchResult::Data(data)
        }
    }
}

#[test]
fn paged_samples_match_fixed_numpy_permutations_and_keep_duplicate_rows() {
    for (seed, expected) in [
        (7, vec![None, Some("c"), Some("a")]),
        (8, vec![Some("a"), Some("d"), None]),
        (999, vec![Some("b"), Some("c"), Some("a")]),
    ] {
        let ran = run_with(
            host(&[], Some(limits(100, 1 << 20))),
            sample(3, seed),
            None,
            paged(table(), 2),
        );
        let expected: Vec<_> = expected
            .into_iter()
            .map(|value| value.map(str::to_owned))
            .collect();
        assert_eq!(text(&ran.answer.unwrap(), "v"), expected);
    }
    let rows =
        arrow_select::concat::concat_batches(&table().schema(), &[table(), table()]).unwrap();
    let ran = run_with(
        host(&[], Some(limits(100, 1 << 20))),
        sample(100, 7),
        None,
        paged(rows, 2),
    );
    assert_eq!(ran.answer.unwrap().num_rows(), 12);
}

#[test]
fn sampled_ranks_use_the_whole_row_even_with_shared_prefixes_and_tight_limits() {
    let n = 2_048_i64;
    let mut pairs: Vec<_> = (0..n)
        .map(|i| (i % 3, format!("long shared prefix {:04}", i % 100)))
        .collect();
    let rows = RecordBatch::try_from_iter([
        (
            "user",
            Arc::new(Int64Array::from_iter_values(pairs.iter().map(|p| p.0))) as ArrayRef,
        ),
        (
            "v",
            Arc::new(StringArray::from_iter_values(pairs.iter().map(|p| &p.1))) as ArrayRef,
        ),
    ])
    .unwrap();
    pairs.sort();
    // NumPy default_rng(7).permutation(2048)[:5]
    let expected = [523, 175, 1755, 1305, 1730].map(|rank| pairs[rank].clone());
    for bytes in [20_000, 1 << 20] {
        let ran = run_with(
            host(&[], Some(limits(n as u64, bytes))),
            sample(5, 7),
            None,
            paged(rows.clone(), 32),
        );
        let got = ran.answer.unwrap();
        let actual: Vec<_> = int64(&got, "user")
            .into_iter()
            .zip(text(&got, "v"))
            .map(|(id, v)| (id.unwrap(), v.unwrap()))
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn a_larger_page_can_displace_the_sample_index_without_losing_rows() {
    // The second page fits on its own but not alongside 128 retained prefixes.
    let second = Cell::new(false);
    let ran = run_with(
        host(&[], Some(limits(384, 27_500))),
        sample(3, 7),
        None,
        |_| {
            let last = second.replace(!second.get());
            let (id, len) = if last { (2, 256) } else { (1, 128) };
            let values = Arc::new(Int64Array::from(vec![id; len])) as ArrayRef;
            let batch =
                RecordBatch::try_from_iter([("user", values.clone()), ("v", values)]).unwrap();
            let data = ArrowData::new(batch.schema(), vec![batch]);
            if last {
                FetchResult::Data(data)
            } else {
                FetchResult::Page {
                    data,
                    continuation: "128".into(),
                }
            }
        },
    );
    // NumPy default_rng(7).permutation(384)[:3] selects ranks 99, 125 and 311.
    assert_eq!(
        int64(&ran.answer.unwrap(), "user"),
        [Some(1), Some(1), Some(2)]
    );
    assert_eq!(ran.asked.len(), 6); // initial pass, retry and rank lookup
}

#[test]
fn a_shrinking_source_cannot_return_a_partial_sample() {
    let first = Cell::new(true);
    let ran = run_with(
        host(&[], Some(limits(100, 1 << 20))),
        sample(3, 7),
        None,
        |request| {
            let rows = if first.replace(false) {
                table()
            } else {
                table().slice(1, 6)
            };
            scan_of(rows)(request)
        },
    );
    assert_eq!(ran.asked.len(), 2);
    assert_eq!(field(refusal(&ran), "field"), Some(&Detail::text("table")));
}

#[test]
fn sampled_float_bits_follow_the_registered_total_order() {
    use arrow_array::Float64Array;
    for bits in [
        vec![
            0,
            (-0.0f64).to_bits(),
            0,
            (-0.0f64).to_bits(),
            0,
            (-0.0f64).to_bits(),
        ],
        (0..6).rev().map(|at| f64::NAN.to_bits() + at).collect(),
    ] {
        let rows = RecordBatch::try_from_iter([
            ("user", Arc::new(Int64Array::from(vec![1; 6])) as ArrayRef),
            (
                "v",
                Arc::new(Float64Array::from(
                    bits.iter()
                        .map(|bits| f64::from_bits(*bits))
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        let ran = run_with(
            host(&[], Some(limits(100, 1 << 20))),
            sample(3, 7),
            None,
            paged(rows, 2),
        );
        let answer = ran.answer.unwrap();
        let got: Vec<_> = answer
            .column_by_name("v")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        // Float total order preserves signed zero and NaN payload bits.
        // NumPy's seed-7 permutation of sorted ranks starts 5, 2, 0.
        let mut sorted = bits.clone();
        sorted.sort_by(|a, b| f64::from_bits(*a).total_cmp(&f64::from_bits(*b)));
        assert_eq!(got, [sorted[5], sorted[2], sorted[0]]);
    }
}

#[test]
fn key_counts_and_examples_detect_duplicates_across_pages() {
    let request = DataRequest::KeyCounts {
        keys: vec![TableKey {
            unique: false,
            table: "events".into(),
            columns: vec!["user".into()],
            label: None,
        }],
    };
    let ran = run_with(
        host(&[], Some(limits(100, 4096))),
        request,
        None,
        paged(table(), 1),
    );
    let answer = ran.answer.unwrap();
    assert_eq!(int64(&answer, "n"), [Some(7)]);
    assert_eq!(int64(&answer, "d"), [Some(3)]);
    assert_eq!(int64(&answer, "z"), [Some(1)]);
    let request = DataRequest::RepeatedKey {
        table: "events".into(),
        key: vec!["user".into()],
    };
    let ran = run_with(
        host(&[], Some(limits(100, 4096))),
        request,
        None,
        paged(table(), 1),
    );
    assert_eq!(int64(&ran.answer.unwrap(), "user"), [Some(1)]);
}

#[test]
fn paged_lookup_counts_every_match_and_capped_neighbors_keep_global_order() {
    let rows =
        arrow_select::concat::concat_batches(&table().schema(), &vec![table(); 200]).unwrap();
    let seeds = seeds(&[Some(1), Some(1), Some(3)], &[100, 100, 100]);
    let request = DataRequest::Lookup {
        table: "events".into(),
        key: vec!["user".into()],
        columns: vec!["v".into()],
        seeds: key_set(&seeds),
    };
    let ran = run_with(
        host(&[], Some(limits(2000, 8192))),
        request,
        Some(seeds.clone()),
        paged(rows.clone(), 7),
    );
    let answer = ran.answer.unwrap();
    assert_eq!(
        int64(&answer, MATCHES_COLUMN),
        [Some(600), Some(600), Some(200)]
    );
    assert_eq!(
        text(&answer, "v"),
        [Some("a".into()), Some("a".into()), None]
    );
    // Keeping all matches exceeds the same byte budget that fits the top two.
    let all = run_with(
        host(&[], Some(limits(2000, 8192))),
        neighbors(true, None, &seeds),
        Some(seeds.clone()),
        paged(rows.clone(), 7),
    );
    assert_eq!(
        field(refusal(&all), "limit"),
        Some(&Detail::text("max_bytes"))
    );
    let request = neighbors(true, Some(2), &seeds);
    let ran = run_with(
        host(&[], Some(limits(2000, 8192))),
        request,
        Some(seeds),
        paged(rows, 7),
    );
    assert_eq!(
        text(&ran.answer.unwrap(), "v"),
        [
            Some("c".into()),
            Some("c".into()),
            Some("c".into()),
            Some("c".into()),
            None,
            None
        ]
    );
}

#[test]
fn streaming_limits_count_discarded_rows_and_stop_before_another_page() {
    let ran = run_with(
        host(&[], Some(limits(4, 4096))),
        DataRequest::CountRows {
            table: "events".into(),
            filters: vec![older_than(9)],
        },
        None,
        paged(table(), 1),
    );
    assert_eq!(
        field(refusal(&ran), "limit"),
        Some(&Detail::text("max_rows"))
    );
    assert_eq!(ran.asked.len(), 5);
    let ran = run_with(
        host(&[], Some(limits(100, 64))),
        DataRequest::KeyCounts {
            keys: vec![TableKey {
                unique: false,
                table: "events".into(),
                columns: vec!["user".into()],
                label: None,
            }],
        },
        None,
        paged(table(), 1),
    );
    assert_eq!(
        field(refusal(&ran), "limit"),
        Some(&Detail::text("max_bytes"))
    );
    assert_eq!(ran.asked.len(), 1);
}
