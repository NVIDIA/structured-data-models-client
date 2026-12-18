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

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::{RefusalReason, Sentence, names};
use sdm_testkit::{bases, host};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{
    ANCHOR_NS, Asked, DAY_NS, at, context_labels, frames, graph_of, repository, shop, text,
};

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// The table of the combinations of `customers.(first, second)`.
fn combinations(first: &str, second: &str) -> String {
    names::value_table(
        "customers",
        &names::folded_key(&[first.to_owned(), second.to_owned()]),
    )
}

/// The table of combinations of `customers.(first, second)` in the
/// payload's `half`.
fn combinations_in<'p>(payload: &'p Value, half: &str, first: &str, second: &str) -> &'p Value {
    &payload[half]["related_tables"][combinations(first, second)]
}

/// Each key of the combinations of `customers.(city, segment)` in
/// `payload`, read back as `city segment` from the columns sent beside it.
fn shown_keys(payload: &Value) -> BTreeMap<String, String> {
    let mut shown = BTreeMap::new();
    for half in ["context", "predict"] {
        let table = combinations_in(payload, half, "city", "segment");
        let key = at(
            table,
            &names::folded_key(&["city".to_owned(), "segment".to_owned()]),
        );
        let city = at(table, &names::group_attribute("city"));
        let segment = at(table, &names::group_attribute("segment"));
        for row in table["rows"].as_array().unwrap() {
            shown.insert(
                text(&row[key]),
                format!("{} {}", text(&row[city]), text(&row[segment])),
            );
        }
    }
    shown
}

/// The context examples of `payload` as `(city segment, anchor's day,
/// label)`, sorted.
fn combination_labels(payload: &Value) -> Vec<(String, String, f64)> {
    let shown = shown_keys(payload);
    let mut labels: Vec<(String, String, f64)> = context_labels(payload)
        .into_iter()
        .map(|(key, day, label)| {
            let combination = shown
                .get(&key)
                .unwrap_or_else(|| panic!("no combination sent for {key:?}"));
            (combination.clone(), day, label)
        })
        .collect();
    labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    labels
}

fn labelled(rows: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    rows.iter()
        .map(|(group, day, label)| ((*group).to_owned(), (*day).to_owned(), *label))
        .collect()
}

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
