// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What `materialize` says of the query it gathered on DuckDB's shop base
//! (`result_query`, a result's `metadata['query']` in every host): the
//! time its predictions are made at, as ISO text, beside the rest.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::Case;
use sdm_testkit::host;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// `base.regression` up to `materialize`, asking `pql` at `anchor` (an ISO
/// date and its nanoseconds since the epoch; none, the core's default).
fn case(pql: &str, anchor: Option<(&str, &str)>) -> Value {
    let mut case: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("contract/cases/s1/base.regression.json")).unwrap(),
    )
    .unwrap();
    case["id"] = json!("result-query.materialize");
    case["until"] = json!("materialize");
    // This host runs each operation the case names: none past `until`.
    case["core"].as_object_mut().unwrap().remove("predict");
    case["input"]["pql"] = json!(pql);
    case["expect"] = json!({"outcome": "success", "stage": "materialize"});
    match anchor {
        Some((date, nanos)) => {
            case["input"]["materialize"]["anchor_time"] = json!(date);
            case["core"]["materialize"]["anchor_time"]["v"] = json!(nanos);
        }
        None => {
            case["input"]["materialize"]
                .as_object_mut()
                .unwrap()
                .remove("anchor_time");
            case["core"]["materialize"]["anchor_time"] = Value::Null;
        }
    }
    case
}

/// What `materialize` said of the query `case` asks.
fn said(case: Value) -> Value {
    let case: Case = serde_json::from_value(case).unwrap();
    let bases = bases::load(&root().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&case, &bases).unwrap();
    let facts = observed
        .facts
        .unwrap_or_else(|| panic!("no facts: {:?}", observed.answer));
    facts["result_query"].clone()
}

/// 2024-03-01, as the case writes it and in nanoseconds since the epoch.
const MARCH: (&str, &str) = ("2024-03-01", "1709251200000000000");

/// The anchor given is the time the predictions are made at, beside what
/// `validate_query` says of the query.
///
/// Assumptions:
/// - Orders are dated by `ts`, their only date.
#[test]
fn materialize_says_the_anchor_it_was_given() {
    let query = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";
    assert_eq!(
        said(case(query, Some(MARCH))),
        json!({
            "text": query,
            "entity": "users.user_id",
            "filters": [],
            "window": [{"start": 0, "end": 30, "unit": "days"}],
            "on": ["orders.ts"],
            "anchor_time": "2024-03-01T00:00:00",
        })
    );
}

/// With no anchor given, the anchor is the latest time of the table the
/// window counts.
///
/// Assumptions:
/// - Order `i` is dated 2023-01-01 plus `7 * i` days, `i` from 0 to 79:
///   the latest, 553 days on, is 2024-07-07 (365 days to 2024-01-01, then
///   31, 29, 31, 30, 31 and 30 to 2024-07-01, and 6 more).
#[test]
fn materialize_says_the_latest_time_when_no_anchor_is_given() {
    let query = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";
    assert_eq!(
        said(case(query, None))["anchor_time"],
        "2024-07-07T00:00:00"
    );
}

/// A forecast says its first step's anchor and the window it was asked
/// with.
///
/// Assumptions:
/// - Each of the three steps is gathered at the anchor given.
#[test]
fn a_forecast_says_its_first_step_s_anchor() {
    let query =
        "PREDICT SUM(orders.price, 0, 7, days) FORECAST 3 TIMEFRAMES FOR EACH users.user_id";
    let said = said(case(query, Some(MARCH)));
    assert_eq!(said["anchor_time"], "2024-03-01T00:00:00");
    assert_eq!(said["text"], query);
    assert_eq!(
        said["window"],
        json!([{"start": 0, "end": 7, "unit": "days"}])
    );
}

/// A query over tables with no time says no anchor.
///
/// Assumptions:
/// - Only users is described, and it has no time column.
#[test]
fn a_query_with_no_time_says_no_anchor() {
    let mut case = case("PREDICT users.country FOR EACH users.user_id", None);
    case["core"]["describe_source"]["source"]["tables"] =
        json!([{"name": "users", "source": {"source": ["users"]}}]);
    let said = said(case);
    assert_eq!(said["anchor_time"], Value::Null);
    assert_eq!(said["window"], json!([]));
}
