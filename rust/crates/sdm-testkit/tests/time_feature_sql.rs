// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Execute type-family cases through the real DuckDB provider.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Observed};

const FAMILY: [&str; 2] = ["time.", "feature."];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn family_cases() -> (Vec<Case>, bases::Bases) {
    let contract = root().join("contract");
    let loaded = case::load_for(&[contract.join("cases")], case::Database::Duckdb).unwrap();
    let mut cases: Vec<Case> = loaded
        .into_iter()
        .map(|l| l.case)
        .filter(|c| FAMILY.iter().any(|p| c.id.starts_with(p)))
        .collect();
    cases.sort_by(|a, b| a.id.cmp(&b.id));
    assert_eq!(
        cases.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        [
            "feature.bool",
            "time.date",
            "time.feature-date-and-timestamp-with-null",
            "time.feature-interval",
            "time.feature-time-of-day",
            "time.text-declared",
            "time.text-iso-date",
            "time.text-one-bad-value",
            "time.text-us-date",
            "time.timestamp-ns",
            "time.timestamp-s",
            "time.timestamptz",
        ],
        "the family's twelve cases"
    );
    (cases, bases::load(&contract.join("bases.yaml")).unwrap())
}

/// Each case through this host, through `predict` against the scripted
/// endpoint, in process.
fn observed() -> Vec<(Case, Observed)> {
    let (cases, bases) = family_cases();
    cases
        .into_iter()
        .map(|case| {
            let seen = host::run(&case, &bases).unwrap_or_else(|e| panic!("{}: {e}", case.id));
            (case, seen)
        })
        .collect()
}

#[test]
fn family_cases_execute_with_expected_outcomes_and_encodable_results() {
    for (case, seen) in observed() {
        let (outcome, code) = seen.answer.outcome();
        // These cases record the historical DuckDB cast. The common reader
        // accepts unambiguous US dates and refuses malformed text itself.
        let expected = match case.id.as_str() {
            "time.text-us-date" => ("success", None),
            "time.text-one-bad-value" => ("refusal", Some("UNSUPPORTED_REQUEST")),
            "time.feature-interval" => ("refusal", Some("UNSUPPORTED_TYPE")),
            _ => (case.expect.outcome.as_str(), case.expect.code.as_deref()),
        };
        assert_eq!((outcome, code.as_deref()), expected, "{}", case.id);
        let driver = seen.driver.as_ref().expect("real DuckDB execution");
        let statements = driver["capture"]["statements"].as_array().unwrap();
        assert!(!statements.is_empty(), "{}: no database reads", case.id);
        assert_eq!(
            driver["query_log"]["differing"],
            serde_json::json!([]),
            "{}",
            case.id
        );
        for statement in statements {
            for result in statement["results"].as_array().unwrap() {
                assert_eq!(
                    result["values"]["unencodable"],
                    serde_json::json!([]),
                    "{}",
                    case.id
                );
                assert!(
                    result["schema"].is_array(),
                    "{}: missing Arrow schema",
                    case.id
                );
            }
        }
    }
}

/// The texts `seen`'s `stage` ran.
fn ran(seen: &Observed, stage: &str) -> Vec<String> {
    let driver = seen.driver.as_ref().expect("a driver record");
    driver["capture"]["statements"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["stage"] == stage)
        .map(|s| s["sql"].as_str().unwrap().to_owned())
        .collect()
}

/// Native dates keep UTC pushdown. Text dates keep key pruning but
/// are parsed before windows and ordering, including US dates.
#[test]
fn each_time_column_is_normalized_to_utc_in_every_bound_and_order() {
    let (mut native, mut parsed) = (0, 0);
    let mut iso = None;
    for (case, seen) in observed() {
        if seen.answer.outcome().0 != "success" {
            continue;
        }
        let time = if case.id == "time.text-declared" {
            "happened"
        } else {
            "ts"
        };
        let utc = |column: &str| {
            format!(
                "CASE WHEN CASE WHEN typeof({column}) = 'TIMESTAMP WITH TIME ZONE' THEN CAST({column} AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST({column} AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof({column}) = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST({column} AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST({column} AS TIMESTAMP_NS) END END"
            )
        };
        let cast = utc(&format!(r#"t."{time}""#));
        let materialized = ran(&seen, "materialize");
        let reads = |text: &str| materialized.iter().any(|sql| sql.contains(text));
        if case.id.starts_with("time.text-") {
            assert!(reads(&format!(
                r#"SELECT "{time}" FROM "orders" WHERE "{time}" IS NOT NULL"#
            )));
            assert!(reads(r#"ON t."user_id" = s."key""#));
            assert!(!reads(&format!(r#"MIN("{time}")"#)));
            assert!(!reads(&format!(r#"CAST(t."{time}" AS TIMESTAMP"#)));
            // The US-date case originally stopped at materialization.
            // Compare the actual training labels and histories to ISO.
            let payload = &seen.materialized.as_ref().unwrap()["payload"];
            match case.id.as_str() {
                "time.text-iso-date" => iso = Some(payload.clone()),
                "time.text-us-date" => {
                    let expected = iso.as_ref().unwrap();
                    for field in ["schema", "context", "predict"] {
                        assert!(payload[field].is_object());
                        assert_eq!(payload[field], expected[field], "{field}");
                    }
                }
                _ => {}
            }
            parsed += 1;
            continue;
        }
        let range = [("MIN", "min_raw"), ("MAX", "max_raw")].map(|(extreme, raw)| {
            [
                format!(r#"{extreme}("{time}") AS {raw}"#),
                format!(
                    "WHEN 'TIMESTAMP WITH TIME ZONE' THEN TRY(CAST(CAST({raw} AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS))"
                ),
            ]
        });
        assert!(
            materialized
                .iter()
                .any(|sql| range.iter().flatten().all(|text| sql.contains(text))),
            "{}: the range of times",
            case.id
        );
        assert!(
            reads(&format!("{cast} <= s.\"end\"\n AND {cast} > s.\"start\"")),
            "{}: the label window",
            case.id
        );
        assert!(
            reads(&format!("{cast} <= s.\"time\"")),
            "{}: the neighbors' bound",
            case.id
        );
        assert!(
            reads(&format!("ORDER BY {cast} DESC NULLS LAST")),
            "{}: newest first",
            case.id
        );
        native += 1;
    }
    assert_eq!((native, parsed), (7, 3));
}
