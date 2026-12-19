// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The limit on a request for groups, `max_groups`: a request for each
//! value of a column says how many groups it predicts for, in how many
//! model calls, and the limit; past the limit it is refused, before any
//! sample or label is read; a request for a table's key is not limited.

use std::collections::BTreeSet;

use sdm_contract::Sentence;
use sdm_testkit::case::{Case, Written};
use sdm_testkit::host::{self, Answer, Observed};
use sdm_testkit::layer;
use serde_json::{Value, json};

#[path = "support/shop_case.rs"]
mod shop_case;
#[path = "support/words.rs"]
mod words;

/// 2024-03-01, nanoseconds since the epoch.
const MARCH_2024: &str = "1709251200000000000";

const PER_COUNTRY: &str = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.country";

fn text(value: &str) -> Value {
    json!({"t": "utf8", "v": value})
}

/// The shop with a ninth user, from FR, asked [`PER_COUNTRY`] for
/// `countries`, `max_groups` as written where given.
fn per_country(countries: &[&str], max_groups: Option<&str>) -> Case {
    let mut given = shop_case::asked(
        PER_COUNTRY,
        countries.iter().map(|c| text(c)).collect(),
        MARCH_2024,
    );
    given.input.setup = Some(vec!["INSERT INTO users VALUES (8, 28, 'FR')".into()]);
    given.input.materialize.max_groups = max_groups.map(|m| Written(m.into()));
    given
}

/// Each statement of groups among `observed`'s warnings, in its words.
fn statements(observed: &Observed) -> Vec<String> {
    observed
        .warnings
        .iter()
        .filter(|w| w["code"] == "GROUP_CALLS")
        .map(|w| {
            let sentence = if w["fields"]["calls"]["v"] == "1" {
                Sentence::GroupCallsOne
            } else {
                Sentence::GroupCalls
            };
            words::said(sentence, &w["fields"])
        })
        .collect()
}

/// At the limit, a request for groups is answered, and says once how many
/// groups it predicts for, in how many calls, and the limit, on DuckDB and
/// on the minimal non-SQL provider.
///
/// Assumptions:
/// - Three countries asked, `max_groups` 3, one call (a call scores
///   10,000 rows by default).
#[test]
fn at_the_limit_a_request_for_groups_is_answered_and_says_so() {
    let given = per_country(&["US", "DE", "IN"], Some("3"));

    let duckdb = host::run(&given, &shop_case::shop()).unwrap();
    let memory = host::run_memory(&given, &shop_case::shop(), &layer::root()).unwrap();

    for (source, observed) in [("duckdb", &duckdb), ("memory", &memory)] {
        assert!(
            matches!(observed.answer, Answer::Materialized(_)),
            "{source}: {:?}",
            observed.answer
        );
        assert_eq!(
            statements(observed),
            [
                "You are predicting for each value of users.country. This request predicts for \
              3 of these groups in one model call; the limit is 3."
            ],
            "{source}"
        );
    }
}

/// With no `max_groups` the limit is 10,000; with two rows a call, three
/// groups take two calls.
///
/// Assumptions:
/// - Three countries asked, `rows_per_call` 2: ceil(3 / 2) = 2 calls.
#[test]
fn the_statement_counts_the_calls_and_the_default_limit() {
    let mut given = per_country(&["US", "DE", "IN"], None);
    given.input.materialize.rows_per_call = Some(Written("2".into()));

    let duckdb = host::run(&given, &shop_case::shop()).unwrap();

    assert!(
        matches!(duckdb.answer, Answer::Materialized(_)),
        "{:?}",
        duckdb.answer
    );
    assert_eq!(
        statements(&duckdb),
        [
            "You are predicting for each value of users.country. This request predicts for 3 of \
          these groups in 2 model calls; the limit is 10,000."
        ]
    );
}

/// A forecast for groups says so once, one call a step.
///
/// Assumptions:
/// - Three countries asked over 2 steps: 2 calls, said by the first step
///   only.
#[test]
fn a_forecast_for_groups_says_its_calls_once() {
    let mut given = per_country(&["US", "DE", "IN"], None);
    given.input.pql =
        "PREDICT SUM(orders.price, 0, 7, days) FORECAST 2 TIMEFRAMES FOR EACH users.country".into();

    let duckdb = host::run(&given, &shop_case::shop()).unwrap();

    assert!(
        matches!(duckdb.answer, Answer::Materialized(_)),
        "{:?}",
        duckdb.answer
    );
    assert_eq!(
        statements(&duckdb),
        [
            "You are predicting for each value of users.country. This request predicts for 3 of \
          these groups in 2 model calls; the limit is 10,000."
        ]
    );
}

/// The kinds of request `observed` read its source with.
fn reads(observed: &Observed) -> BTreeSet<String> {
    observed
        .fetches
        .iter()
        .map(|f| f["request"]["request"].as_str().unwrap().to_owned())
        .collect()
}

/// One group past the limit is refused with the reason
/// `too_many_combinations`, having read only the source's catalog, its
/// keys and, as the description does, its count of the orders' rows with
/// no date, while the same request within the limit reads more.
///
/// Assumptions:
/// - Four countries asked, every one held by a user, `max_groups` 3; then
///   the same four with `max_groups` 4.
#[test]
fn past_the_limit_a_request_for_groups_is_refused_before_any_sample() {
    let refused = host::run(
        &per_country(&["US", "DE", "IN", "FR"], Some("3")),
        &shop_case::shop(),
    )
    .unwrap();
    let answered = host::run(
        &per_country(&["US", "DE", "IN", "FR"], Some("4")),
        &shop_case::shop(),
    )
    .unwrap();

    let Answer::Error {
        code,
        refusal_reason,
        ..
    } = &refused.answer
    else {
        panic!("not refused: {:?}", refused.answer)
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(refusal_reason.as_deref(), Some("too_many_combinations"));
    assert_eq!(
        reads(&refused),
        BTreeSet::from(["count_rows", "describe", "key_counts", "preview"].map(String::from)),
    );
    assert!(
        reads(&answered).difference(&reads(&refused)).count() > 0,
        "{:?}",
        reads(&answered)
    );
}

/// A request for a table's key is not limited, and says nothing of groups.
///
/// Assumptions:
/// - Four users asked by their key, `max_groups` 3.
#[test]
fn a_request_for_a_key_is_not_limited() {
    let mut given = shop_case::asked(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id",
        [0, 1, 2, 3]
            .map(|key: i64| json!({"t": "i64", "v": key.to_string()}))
            .to_vec(),
        MARCH_2024,
    );
    given.input.materialize.max_groups = Some(Written("3".into()));

    let duckdb = host::run(&given, &shop_case::shop()).unwrap();

    assert!(
        matches!(duckdb.answer, Answer::Materialized(_)),
        "{:?}",
        duckdb.answer
    );
    assert_eq!(statements(&duckdb), Vec::<String>::new());
}

/// A limit below one is refused before the run reads anything for it,
/// naming `max_groups`.
///
/// Assumptions:
/// - `max_groups` 0, three countries asked.
#[test]
fn a_limit_below_one_is_refused_naming_max_groups() {
    let given = per_country(&["US", "DE", "IN"], Some("0"));

    let duckdb = host::run(&given, &shop_case::shop()).unwrap();

    let Answer::Error {
        code,
        fields,
        refusal_reason,
        ..
    } = &duckdb.answer
    else {
        panic!("not refused: {:?}", duckdb.answer)
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(fields["field"], "max_groups");
    assert_eq!(fields["reason"], "below_one");
    assert_eq!(refusal_reason, &None);
}
