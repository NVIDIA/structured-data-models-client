// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each combination of two columns of one table,
//! `FOR EACH customers.(city, segment)`, on frames, DuckDB, SQLite and the
//! minimal non-SQL provider (`sdm_testkit::memory`): one entity per
//! combination some customer holds, labelled by its own customers'
//! transactions; a combination is a past example at an anchor only where
//! one of its customers joined by then; its table, sent to the model,
//! holds its key and each column as a feature of the column's own type;
//! a combination no customer holds is refused as absent.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type};
use arrow_array::{ArrayRef, RecordBatch, StringArray, StructArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::{Detail, RefusalReason, Sentence, names};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{
    ANCHOR_NS, Asked, DAY_NS, FAR_JOIN, combination_labels, combinations, combinations_in, frames,
    frames_of, graph_of, grouped_requests, labelled, repository, scans_only, shop,
};

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// The context examples where customers have no time column, as `(city
/// segment, anchor's day, label)`, worked out by hand from the shop's
/// transactions over the 30 days after each anchor: Paris retail
/// (customers 1 and 5) 4.0 at 2023-12-02 (transaction 3), 0.0 at
/// 2024-01-01, 64.0 at 2024-01-31 (7); Paris corporate (customer 2) 2.0
/// (2), 0.0, 16.0 (5); Lyon retail (customer 3) 0.0, 8.0 (4), 32.0 (6);
/// Nice retail (customer 4) 0.0 at each, its one transaction, day -95, in
/// no window.
fn undated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon retail", "2023-12-02", 0.0),
        ("Lyon retail", "2024-01-01", 8.0),
        ("Lyon retail", "2024-01-31", 32.0),
        ("Nice retail", "2023-12-02", 0.0),
        ("Nice retail", "2024-01-01", 0.0),
        ("Nice retail", "2024-01-31", 0.0),
        ("Paris corporate", "2023-12-02", 2.0),
        ("Paris corporate", "2024-01-01", 0.0),
        ("Paris corporate", "2024-01-31", 16.0),
        ("Paris retail", "2023-12-02", 4.0),
        ("Paris retail", "2024-01-01", 0.0),
        ("Paris retail", "2024-01-31", 64.0),
    ])
}

/// [`undated_labels`] where customers are dated by `joined`: Lyon's one
/// customer joined on day -45, so Lyon retail is an example at 2024-01-31
/// only; Paris retail is an example at every anchor by customer 1, who
/// joined on day -200, though customer 5 joined on day -10.
fn dated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon retail", "2024-01-31", 32.0),
        ("Nice retail", "2023-12-02", 0.0),
        ("Nice retail", "2024-01-01", 0.0),
        ("Nice retail", "2024-01-31", 0.0),
        ("Paris corporate", "2023-12-02", 2.0),
        ("Paris corporate", "2024-01-01", 0.0),
        ("Paris corporate", "2024-01-31", 16.0),
        ("Paris retail", "2023-12-02", 4.0),
        ("Paris retail", "2024-01-01", 0.0),
        ("Paris retail", "2024-01-31", 64.0),
    ])
}

/// Each combination of city and segment is an entity of its own,
/// labelled by its own customers' transactions, the same on every source:
/// Paris's customers of two segments are two entities.
///
/// Assumptions:
/// - Customers have no time column, so every combination is an example at
///   every context anchor (2023-12-02, 2024-01-01, 2024-01-31).
/// - Each label is counted by hand ([`undated_labels`]).
#[test]
fn each_city_and_segment_is_labelled_by_its_own_customers() {
    let asked = Asked::cities_and_segments("Paris", "retail");
    for (source, payload) in asked.payloads(false, &SOURCES) {
        assert_eq!(combination_labels(&payload), undated_labels(), "{source}");
    }
}

/// A combination is a past example at an anchor only where one of its
/// customers joined by then, read from the customers' own time column:
/// its first customer's join date counts.
///
/// Assumptions:
/// - Customers are dated by `joined`: Lyon's customer on day -45, Paris's
///   customer 5 on day -10, every other on day -200.
/// - Each label is counted by hand ([`dated_labels`]).
#[test]
fn a_combination_is_an_example_only_once_one_of_its_customers_joined() {
    let asked = Asked::cities_and_segments("Paris", "retail");
    for (source, payload) in asked.payloads(true, &SOURCES) {
        assert_eq!(combination_labels(&payload), dated_labels(), "{source}");
    }
}

/// The table of combinations sent to the model holds its key, an
/// identifier with no semantic type, and each column once more as a
/// feature of the column's own semantic type and data type: the city a
/// category, the cohort a timestamp.
///
/// Assumptions:
/// - The payload's schema declares each column of each table it sends.
#[test]
fn the_table_of_combinations_holds_its_key_and_each_column_as_a_feature() {
    let key = names::folded_key(&["city".to_owned(), "cohort".to_owned()]);
    let asked = Asked::cities_and_cohorts("Paris", "2023-08-01");
    for (source, payload) in asked.payloads(true, &["frames", "duckdb"]) {
        for half in ["context", "predict"] {
            assert_eq!(
                combinations_in(&payload, half, "city", "cohort")["columns"],
                serde_json::json!([
                    "instance_id",
                    key,
                    "__kumo_group_city",
                    "__kumo_group_cohort"
                ]),
                "{source} {half}"
            );
        }
        let declared =
            &payload["schema"]["related_tables"][combinations("city", "cohort")]["columns"];
        let typed = |column: &str| {
            (
                declared[column]["dtype"].as_str().unwrap_or("-").to_owned(),
                declared[column]["stype"].as_str().unwrap_or("-").to_owned(),
            )
        };
        assert_eq!(
            typed("__kumo_group_city"),
            ("string".to_owned(), "categorical".to_owned()),
            "{source}: {declared}"
        );
        assert_eq!(
            typed("__kumo_group_cohort").1,
            "timestamp",
            "{source}: {declared}"
        );
        assert_eq!(typed(&key).1, "-", "{source}: {declared}");
    }
}

/// A combination no customer holds is refused as absent, though each of
/// its values is held: Lyon's one customer is of cohort 2024-01-01, and
/// cohort 2023-08-01's customers live in Paris and Nice.
///
/// Assumptions:
/// - The absent value's refusal names the columns as `customers.(city,
///   cohort)` and gives the reason `unknown_value`.
#[test]
fn a_combination_no_customer_holds_is_refused_as_absent() {
    let asked = Asked::cities_and_cohorts("Lyon", "2023-08-01");
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&asked.case(true), &bases).unwrap();
    let host::Answer::Error {
        fields,
        refusal_reason,
        ..
    } = &observed.answer
    else {
        panic!("{:?}", observed.answer)
    };
    assert_eq!(
        refusal_reason.as_deref(),
        Some("unknown_value"),
        "{fields:?}"
    );
    assert_eq!(fields["column"], "customers.(city, cohort)", "{fields:?}");

    let index = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "group",
            asked.frame_index().data_type().clone(),
            true,
        )])),
        vec![Arc::clone(asked.frame_index())],
    )
    .unwrap();
    let refused = frames::refusal(graph_of(&shop(), true), &asked.call(), &index);
    assert_eq!(refused.sentence, Sentence::ValuesAbsent, "{refused:?}");
    assert_eq!(
        refused.refusal_reason,
        Some(RefusalReason::UnknownValue),
        "{refused:?}"
    );
}

/// The labels operation, at one anchor on frames, gives each combination
/// as a tuple of its columns in the order the query writes them, and takes
/// a combination only where one of its customers joined by then.
///
/// Assumptions:
/// - Customers are dated by `joined`; the anchor is day -90 (2023-12-02),
///   before Lyon's customer joined (day -45).
/// - The labels are those of [`dated_labels`] at 2023-12-02.
#[test]
fn the_labels_at_an_anchor_give_each_combination_as_a_tuple() {
    let call = json!({"query": Asked::cities_and_segments("Paris", "retail").query,
        "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": (ANCHOR_NS - 90 * DAY_NS).to_string(),
            "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let rows = frames::labels(graph_of(&shop(), true), &call);
    let tuples = rows.column(0).as_struct();
    let names: Vec<&str> = tuples.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(names, ["city", "segment"]);
    let (cities, segments) = (
        tuples.column(0).as_string::<i32>(),
        tuples.column(1).as_string::<i32>(),
    );
    let labels = rows.column(2);
    let mut found: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            let label = match labels.data_type() {
                DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
                _ => labels.as_primitive::<Float64Type>().value(row),
            };
            (
                format!("{} {}", cities.value(row), segments.value(row)),
                label,
            )
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        found,
        [
            ("Nice retail".to_owned(), 0.0),
            ("Paris corporate".to_owned(), 2.0),
            ("Paris retail".to_owned(), 4.0),
        ]
    );
}

/// The labels' rows of `rows`, as `(city segment, label)`, sorted.
fn tuple_labels(rows: &RecordBatch) -> Vec<(String, f64)> {
    let tuples = rows.column(0).as_struct();
    let (cities, segments) = (
        tuples.column(0).as_string::<i32>(),
        tuples.column(1).as_string::<i32>(),
    );
    let labels = rows.column(2);
    let mut found: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            let label = match labels.data_type() {
                DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
                _ => labels.as_primitive::<Float64Type>().value(row),
            };
            (
                format!("{} {}", cities.value(row), segments.value(row)),
                label,
            )
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// A source that builds the table of combinations itself and answers
/// nothing but scans is asked each read of the table once in a run: the
/// read with each combination's count and first join, on both routes, and
/// on the materialize route the combinations the examples name. The run
/// draws the combinations itself, so the source is asked for no sample of
/// them. The labels are those of every other source.
///
/// Assumptions:
/// - The source is DuckDB declaring no optional request and the in-memory
///   fallback ([`scans_only`]), which reads the combinations by scans; it
///   was asked for the combinations alone three times on each route
///   before.
/// - Customers are dated by `joined`; the labels are [`dated_labels`], and
///   at day -90 (2023-12-02) those of that anchor: Nice retail 0.0, Paris
///   corporate 2.0, Paris retail 4.0.
#[test]
fn a_source_building_the_combinations_is_asked_each_read_of_them_once() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let segments = Asked::cities_and_segments("Paris", "retail");
    let counted = json!({"request": "scan",
        "columns": ["city", "segment", "__kumo_rows", "__kumo_first"], "filters": [],
        "limit": null});
    let observed = host::run_declaring(&segments.case(true), &bases, &scans_only()).unwrap();
    let materialized = observed
        .materialized
        .as_ref()
        .unwrap_or_else(|| panic!("not materialized: {:?}", observed.answer));
    assert_eq!(combination_labels(&materialized["payload"]), dated_labels());
    assert_eq!(
        grouped_requests(&observed.fetches),
        [
            counted.clone(),
            json!({"request": "scan", "columns": ["city", "segment"], "filters": ["key_in"],
                "limit": 1_000_001}),
        ]
    );
    let call = json!({"query": segments.query, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": (ANCHOR_NS - 90 * DAY_NS).to_string(), "unit": "ns",
            "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let (fetches, labels) =
        host::labels_fetched(&segments.case(true), &bases, Some(&scans_only()), &call).unwrap();
    let rows = labels.unwrap_or_else(|answer| panic!("not labelled: {answer:?}"));
    assert_eq!(
        tuple_labels(&rows),
        [
            ("Nice retail".to_owned(), 0.0),
            ("Paris corporate".to_owned(), 2.0),
            ("Paris retail".to_owned(), 4.0),
        ]
    );
    assert_eq!(grouped_requests(&fetches), [counted]);
}

/// A combination whose earliest customer joined on a day too far to hold,
/// beside a customer who joined later, is still a combination: an example
/// from that later join on, labelled as frames label it, on DuckDB, which
/// gives each combination's earliest join in the statement that builds the
/// table, on SQLite and on frames, on both routes.
///
/// Assumptions:
/// - Customer 6 of Lyon, retail, joined on 1600-01-01 ([`FAR_JOIN`]) and
///   has no transaction; Lyon retail's other customer, 3, joined on day
///   -45.
/// - Customer 6's row is left out, so the labels are [`dated_labels`]:
///   Lyon retail is an example at 2024-01-31 only, labelled 32.0; the
///   labels at day -30 (2024-01-31) are Lyon retail 32.0, Nice retail 0.0,
///   Paris corporate 16.0 and Paris retail 64.0, and at day -60 Lyon retail
///   has none.
#[test]
fn a_combination_whose_earliest_join_is_too_far_to_hold_is_an_example_from_the_next() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let segments = Asked::cities_and_segments("Paris", "retail");
    let mut given = segments.case(true);
    given
        .input
        .setup
        .as_mut()
        .unwrap()
        .push(FAR_JOIN.to_owned());
    let index = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "group",
            segments.frame_index().data_type().clone(),
            true,
        )])),
        vec![Arc::clone(segments.frame_index())],
    )
    .unwrap();
    let held = frames_of(&given);
    let payloads = [
        (
            "frames",
            frames::payload(graph_of(&held, true), &segments.call(), &index),
        ),
        (
            "duckdb",
            host::run(&given, &bases).unwrap().materialized.unwrap()["payload"].clone(),
        ),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository())
                .unwrap()
                .materialized
                .unwrap()["payload"]
                .clone(),
        ),
    ];
    for (source, payload) in &payloads {
        assert_eq!(combination_labels(payload), dated_labels(), "{source}");
    }
    for day in [-60, -30] {
        let call = json!({"query": segments.query, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": (ANCHOR_NS + day * DAY_NS).to_string(),
                "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let expected: Vec<(String, f64)> = if day == -60 {
            vec![
                ("Nice retail".to_owned(), 0.0),
                ("Paris corporate".to_owned(), 0.0),
                ("Paris retail".to_owned(), 0.0),
            ]
        } else {
            vec![
                ("Lyon retail".to_owned(), 32.0),
                ("Nice retail".to_owned(), 0.0),
                ("Paris corporate".to_owned(), 16.0),
                ("Paris retail".to_owned(), 64.0),
            ]
        };
        let on_frames = frames::labels(graph_of(&held, true), &call);
        assert_eq!(tuple_labels(&on_frames), expected, "frames, day {day}");
        let on_duckdb = host::labels_on(&given, &bases, None, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("duckdb: not labelled: {answer:?}"));
        assert_eq!(tuple_labels(&on_duckdb), expected, "duckdb, day {day}");
    }
}

/// An ID of the group with no city is refused saying what an ID of a
/// group holds, its columns named as the query writes them, on frames and
/// on DuckDB alike: not a key's declared order, which a group has none of.
///
/// Assumptions:
/// - The ID `(None, "retail")` names no city.
/// - The refusal is the sentence a key's tuple is refused with, its reason
///   the text said.
#[test]
fn an_id_missing_a_part_is_refused_saying_what_an_id_of_the_group_holds() {
    let said = "Each ID of customers.(city, segment) must hold one value for each of its \
                columns, in the order the query writes them, each of that column's type.";
    let segments = Asked::cities_and_segments("Paris", "retail");
    let missing: ArrayRef = Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("city", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("segment", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec![Some("retail")])) as ArrayRef,
        ),
    ]));
    let index = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "group",
            missing.data_type().clone(),
            true,
        )])),
        vec![Arc::clone(&missing)],
    )
    .unwrap();
    let on_frames = frames::refusal(graph_of(&shop(), true), &segments.call(), &index);
    assert_eq!(on_frames.sentence, Sentence::SchemaRefinement);
    assert_eq!(on_frames.fields.get("reason"), Some(&Detail::text(said)));
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut given = segments.case(true);
    given
        .core
        .as_mut()
        .unwrap()
        .materialize
        .as_mut()
        .unwrap()
        .tuples = Some(missing);
    let observed = host::run(&given, &bases).unwrap();
    let host::Answer::Error { code, fields, .. } = &observed.answer else {
        panic!("{:?}", observed.answer)
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(fields.get("reason").map(String::as_str), Some(said));
}

/// The grouped tables a run's requests name, as `(request, group)`.
fn grouped_reads(observed: &host::Observed) -> Vec<(String, Value)> {
    observed
        .fetches
        .iter()
        .filter_map(|f| {
            let group = f["request"]["table"].get("group")?;
            Some((
                f["request"]["request"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                group.clone(),
            ))
        })
        .collect()
}

/// A source reading groupings of several columns builds the table of
/// combinations itself, each part ordered by its own bytes, its count and
/// earliest member time in the same statement: DuckDB, and SQLite where
/// customers have no time; where SQLite stores the customers' time, or a
/// part, as text the run reads as times, the run builds it.
///
/// Assumptions:
/// - Both cities and segments are text; customers are dated by `joined`
///   where `dated`.
#[test]
fn a_source_builds_the_combinations_itself_where_it_can() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let segments = Asked::cities_and_segments("Paris", "retail");
    let duckdb = host::run(&segments.case(true), &bases).unwrap();
    let pushed = grouped_reads(&duckdb);
    assert!(
        pushed.iter().any(|(request, _)| request == "scan"),
        "{pushed:?}"
    );
    for (_, group) in &pushed {
        assert_eq!(
            group["columns"],
            json!(["city", "segment", "__kumo_rows", "__kumo_first"]),
            "{group}"
        );
        assert_eq!(
            group["parts"],
            json!([{"binary_order": true}, {"binary_order": true}]),
            "{group}"
        );
        assert_eq!(
            group["sides"][0]["columns"],
            json!(["city", "segment", "joined"]),
            "{group}"
        );
        assert!(group.get("binary_order").is_none(), "{group}");
    }
    let undated = host::run_sqlite(&segments.case(false), &bases, &repository()).unwrap();
    let pushed = grouped_reads(&undated);
    assert!(!pushed.is_empty(), "{:?}", undated.fetches);
    for (_, group) in &pushed {
        assert_eq!(
            group["columns"],
            json!(["city", "segment", "__kumo_rows"]),
            "{group}"
        );
    }
    let dated = host::run_sqlite(&segments.case(true), &bases, &repository()).unwrap();
    assert!(grouped_reads(&dated).is_empty(), "{:?}", dated.fetches);
    let cohorts = Asked::cities_and_cohorts("Paris", "2023-08-01");
    let text_time = host::run_sqlite(&cohorts.case(false), &bases, &repository()).unwrap();
    assert!(
        grouped_reads(&text_time).is_empty(),
        "{:?}",
        text_time.fetches
    );
}

/// A customer with no segment holds no combination on either route: its
/// transactions count for no group, and it is said as a row holding no
/// value; the labels are those of every other customer, the same whether
/// the source builds the table (DuckDB, SQLite) or the run does (the
/// non-SQL provider).
///
/// Assumptions:
/// - Customer 6, of Paris, has no segment and one transaction, 512.0 on
///   day -20, inside the window after 2024-01-31.
/// - Customers have no time column; the labels are [`undated_labels`],
///   which customer 6's transaction would change for Paris.
#[test]
fn a_customer_missing_a_part_holds_no_combination_on_either_route() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut given = Asked::cities_and_segments("Paris", "retail").case(false);
    given.input.setup.as_mut().unwrap().extend([
        "INSERT INTO customers VALUES (6, 'Paris', TIMESTAMP '2024-03-01' + INTERVAL (-200) DAY, \
         TIMESTAMP '2023-08-01', NULL, DATE '2023-08-01')"
            .to_owned(),
        "INSERT INTO transactions VALUES (10, 6, 512.0, TIMESTAMP '2024-03-01' + INTERVAL (-20) DAY)"
            .to_owned(),
    ]);
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository()).unwrap(),
        ),
        (
            "memory",
            host::run_memory(&given, &bases, &layer::root()).unwrap(),
        ),
    ] {
        let materialized = observed
            .materialized
            .as_ref()
            .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
        assert_eq!(
            combination_labels(&materialized["payload"]),
            undated_labels(),
            "{source}"
        );
        let left_out = observed.warnings.iter().any(|w| {
            w["code"] == "VALUE_ENTITY"
                && w["fields"]["column"]["v"] == "customers.(city, segment)"
                && w["fields"]["rows"]["v"] == "1"
        });
        assert!(left_out, "{source}: {:?}", observed.warnings);
    }
}
