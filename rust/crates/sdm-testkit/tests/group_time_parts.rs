// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each combination of a city and a time, a timestamp
//! (`FOR EACH customers.(city, cohort)`) or a date
//! (`FOR EACH customers.(city, signup)`), on frames, DuckDB, SQLite,
//! which stores a time as text, and a source read through the core's
//! in-memory fallback: each source takes the same tuple, a time
//! named as a time, and gives the same groups, labels and table of groups
//! as frames.

use std::collections::BTreeMap;

use sdm_contract::names;
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{Asked, at, context_labels, text};

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "fallback"];

/// The table of the combinations of `customers.(city, time)`.
fn combinations(time: &str) -> String {
    names::value_table(
        "customers",
        &names::folded_key(&["city".to_owned(), time.to_owned()]),
    )
}

/// Each context example of `payload` as `(city day, anchor's day, label)`,
/// sorted: each group's key read back from the columns sent beside it.
fn labels(payload: &Value, time: &str) -> Vec<(String, String, f64)> {
    let mut shown = BTreeMap::new();
    for half in ["context", "predict"] {
        let table = &payload[half]["related_tables"][combinations(time)];
        let key = at(
            table,
            &names::folded_key(&["city".to_owned(), time.to_owned()]),
        );
        let city = at(table, &names::group_attribute("city"));
        let day = at(table, &names::group_attribute(time));
        for row in table["rows"].as_array().unwrap() {
            let day: String = text(&row[day]).chars().take(10).collect();
            shown.insert(text(&row[key]), format!("{} {day}", text(&row[city])));
        }
    }
    let mut found: Vec<(String, String, f64)> = context_labels(payload)
        .into_iter()
        .map(|(key, day, label)| (shown[&key].clone(), day, label))
        .collect();
    found.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    found
}

/// The context examples where customers are dated by `joined`, as `(city
/// day, anchor's day, label)`, worked out by hand from the shop's
/// transactions over the 30 days after each anchor: Paris 2023-08-01
/// (customers 1 and 2) 6.0 at 2023-12-02 (transactions 2 and 3), 0.0 at
/// 2024-01-01, 16.0 at 2024-01-31 (5); Nice 2023-08-01 (customer 4) 0.0 at
/// each; Lyon 2024-01-01 (customer 3, joined on day -45) at 2024-01-31
/// only, 32.0 (6); Paris 2024-02-01 (customer 5, joined on day -10) at no
/// anchor.
fn dated_labels() -> Vec<(String, String, f64)> {
    [
        ("Lyon 2024-01-01", "2024-01-31", 32.0),
        ("Nice 2023-08-01", "2023-12-02", 0.0),
        ("Nice 2023-08-01", "2024-01-01", 0.0),
        ("Nice 2023-08-01", "2024-01-31", 0.0),
        ("Paris 2023-08-01", "2023-12-02", 6.0),
        ("Paris 2023-08-01", "2024-01-01", 0.0),
        ("Paris 2023-08-01", "2024-01-31", 16.0),
    ]
    .iter()
    .map(|(group, day, label)| ((*group).to_owned(), (*day).to_owned(), *label))
    .collect()
}

/// What a payload holds of the groups: the type the groups' IDs are given
/// back in, and in each half its examples (each group's key, anchor and
/// label) and the table of the groups.
fn of_the_groups(payload: &Value, time: &str) -> Value {
    let mut found = json!({"ids": payload["client_entity_key"]["dtype"]});
    for half in ["context", "predict"] {
        found[half] = json!({
            "examples": payload[half]["instance_table"],
            "groups": payload[half]["related_tables"][combinations(time)],
        });
    }
    found
}

/// The payloads of `asked` on every source, customers dated, each checked
/// for the hand-counted labels and against frames' groups.
fn alike_on_every_source(asked: &Asked, time: &str) {
    let payloads = asked.payloads(true, &SOURCES);
    let frames = of_the_groups(&payloads[0].1, time);
    for (source, payload) in &payloads {
        assert_eq!(labels(payload, time), dated_labels(), "{source}");
        assert_eq!(of_the_groups(payload, time), frames, "{source}");
    }
}

/// A city and a timestamp: every source takes the tuple naming Paris's
/// customers of 2023-08-01 by a timestamp, and gives frames' groups, their
/// IDs a city and a timestamp, labels and table of groups.
///
/// Assumptions:
/// - Customers are dated by `joined`.
/// - Each label is counted by hand ([`dated_labels`]).
#[test]
fn a_city_and_a_timestamp_are_frames_groups_on_every_source() {
    alike_on_every_source(&Asked::cities_and_cohorts("Paris", "2023-08-01"), "cohort");
}

/// A city and a date: every source takes the tuple naming Paris's
/// customers who signed up on 2023-08-01 by a date, and gives frames'
/// groups, the date read as its midnight, labels and table of groups.
///
/// Assumptions:
/// - Each customer signed up on its cohort's day, so the labels are those
///   of the cohort ([`dated_labels`]).
#[test]
fn a_city_and_a_date_are_frames_groups_on_every_source() {
    alike_on_every_source(&Asked::cities_and_signups("Paris", "2023-08-01"), "signup");
}
