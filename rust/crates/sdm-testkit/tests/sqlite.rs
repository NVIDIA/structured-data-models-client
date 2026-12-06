// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQLite relation names and invalid qualification through the native provider,
//! and one case's journey on SQLite: its read budget and its keyed reads whole.

use std::path::PathBuf;

use sdm_contract::data::{DataRequest, DescribePart, Relation};
use sdm_contract::{Detail, ErrorCode};
use sdm_host::kit::SqlPlan;
use sdm_testkit::host::{self, Answer};
use sdm_testkit::sql_source::SqlSource;
use sdm_testkit::{bases, case};
use serde_json::{Value, json};

#[path = "support/shop_assertions.rs"]
mod shop_assertions;

const DATABASE: &str = "sqlite";

fn relation(parts: &[&str]) -> Relation {
    Relation {
        columns: Vec::new(),
        filter: None,
        found: false,
        group: None,
        mask: None,
        derived_time: None,
        source: parts.iter().map(|p| (*p).to_owned()).collect(),
    }
}

fn scan(parts: &[&str]) -> DataRequest {
    DataRequest::Scan {
        table: relation(parts),
        columns: vec!["v".into()],
        filters: vec![],
        limit: None,
    }
}

fn plan(request: &DataRequest) -> Result<SqlPlan, sdm_contract::CoreError> {
    SqlSource::of(DATABASE).plan(request)
}

fn source() -> rusqlite::Connection {
    let connection = rusqlite::Connection::open_in_memory().unwrap();
    connection
        .execute_batch(
            r#"
            CREATE TABLE t (v INTEGER PRIMARY KEY);
            INSERT INTO t VALUES (1);
            CREATE TABLE "a.b" (v INTEGER);
            INSERT INTO "a.b" VALUES (2);
            CREATE TABLE "say ""hi""" (v INTEGER);
            INSERT INTO "say ""hi""" VALUES (5);
            ATTACH ':memory:' AS other;
            CREATE TABLE other.u (v INTEGER PRIMARY KEY);
            INSERT INTO other.u VALUES (6);
            "#,
        )
        .unwrap();
    connection
}

#[test]
fn each_relation_form_sqlite_takes_reads_the_table_its_parts_name() {
    let connection = source();
    for (parts, from, value) in [
        (&["t"][..], r#""t""#, 1),
        // A dotted name is one table, never split on its dot.
        (&["a.b"], r#""a.b""#, 2),
        (&["main", "t"], r#""main"."t""#, 1),
        // Two parts naming an attached database.
        (&["other", "u"], r#""other"."u""#, 6),
        // A part holding a double quote, the quote doubled.
        (&["say \"hi\""], r#""say ""hi""""#, 5),
        (&["main", "say \"hi\""], r#""main"."say ""hi""""#, 5),
    ] {
        let SqlPlan { statements, .. } = plan(&scan(parts)).unwrap();

        let [statement] = &statements[..] else {
            panic!("{parts:?}: not one statement");
        };
        let text = &statement.text;
        assert!(text.contains(&format!(" FROM {from}")), "{parts:?}: {text}");
        let mut prepared = connection.prepare(text).unwrap();
        let read: Vec<i64> = prepared
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(read, [value], "{parts:?}: {text}");
    }
}

#[test]
fn a_relation_of_no_part_or_of_three_is_refused_by_name_on_sqlite() {
    for (parts, code) in [
        (&[][..], ErrorCode::InvalidRequest),
        (&["main", "s", "t"], ErrorCode::UnsupportedRequest),
    ] {
        for request in [
            scan(parts),
            DataRequest::Describe {
                tables: vec![relation(parts)],
                part: DescribePart::Columns,
            },
        ] {
            let err = plan(&request).unwrap_err();
            assert_eq!(err.code, code, "{parts:?}");
            assert_eq!(err.fields["rule"], Detail::text("relation"), "{parts:?}");
            let given = u64::try_from(parts.len()).unwrap();
            assert_eq!(
                err.fields["parts"],
                Detail::Scalar(sdm_contract::Scalar::UInt64(given))
            );
        }
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// A key-set parameter: its attachment, its relation, the key and batch
/// columns, then `more`.
fn key_set(attachment: u64, relation: &str, more: &[Value]) -> Value {
    let mut columns = vec![
        json!({"name": "key", "type": {"type": "int64"}, "nullable": true}),
        json!({"name": "batch", "type": {"type": "int64"}, "nullable": false}),
    ];
    columns.extend(more.iter().cloned());
    json!({
        "param": "key_set",
        "keys": {"attachment": attachment, "columns": columns},
        "relation": relation,
    })
}

/// base.regression on SQLite, as the DuckDB journey runs it: a fixed budget
/// of fetches, plan B's refreshes and statements, and the entity lookup and
/// the neighbor read whole, with the key sets they bind.
#[test]
fn base_regression_s_journey_reads_a_fixed_budget_on_sqlite() {
    let contract = root().join("contract");
    let loaded = case::load(&[contract.join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract.join("bases.yaml")).unwrap();
    let observed = host::run_sqlite(&loaded[0].case, &bases, &root()).unwrap();
    let Answer::Predicted(predicted) = &observed.answer else {
        panic!("expected a prediction, got {:?}", observed.answer);
    };
    shop_assertions::assert_shop_history(&predicted["body"]);
    // Each table's catalog, keys and preview are read again at materialize;
    // the sampler's index read of each table is the keys' own statement,
    // which the kit answers once a run. Parsing the text clock in core adds
    // one gather read without adding a catalog refresh.
    let refreshes = observed
        .fetches
        .iter()
        .filter(|f| f["purpose"] == sdm_testkit::plan_b::LOCATE)
        .count();
    assert_eq!((observed.fetches.len(), refreshes), (22, 6));
    let driver = observed.driver.as_ref().expect("a driver record");
    let statements = driver["capture"]["statements"].as_array().unwrap();
    let per_stage = |stage: &str| statements.iter().filter(|s| s["stage"] == stage).count();
    assert_eq!(
        (
            per_stage("from_source"),
            per_stage("materialize"),
            per_stage("predict")
        ),
        (10, 12, 0)
    );
    assert_eq!(driver["query_log"]["statements"].as_u64(), Some(22));

    let bindings = driver["capture"]["bindings"].as_array().unwrap();
    assert_eq!(bindings.len(), 3);
    let fetched = |wanted: &dyn Fn(&Value) -> bool| {
        let found: Vec<_> = observed
            .fetches
            .iter()
            .filter(|f| wanted(&f["request"]))
            .collect();
        assert_eq!(found.len(), 1, "one such read");
        found[0]
    };
    let lookup = fetched(&|r| r["request"] == "lookup");
    assert_eq!(
        lookup["plan"]["statements"],
        json!([{
            "dialect": "sqlite",
            "text": r#"SELECT s."batch" AS "__kumo_batch__", (SELECT COUNT(*) FROM "users" WHERE "user_id" == s."key") AS "__kumo_matches__", t."user_id", t."age", t."country"
FROM temp."__sdm_seeds_d737d380b5775bd2__" s
JOIN "users" t
  ON t.rowid = (
    SELECT rowid
    FROM "users"
    WHERE "user_id" == s."key"
    LIMIT 1
)"#,
            "params": [key_set(4, "__sdm_seeds_d737d380b5775bd2__", &[])],
        }])
    );
    let history = fetched(&|r| {
        r["request"] == "neighbors"
            && r["columns"]
                .as_array()
                .unwrap()
                .contains(&json!("order_id"))
    });
    let request = &history["request"];
    assert_eq!(request["table"]["source"], json!(["orders"]));
    assert_eq!(request["key"], json!(["user_id"]));
    assert_eq!(request["columns"], json!(["order_id", "price", "ts"]));
    // Raw text clocks stay out of SQL time predicates and ordering. The
    // history oracle above checks the parsed window and newest-first rows.
    for field in ["window", "per_seed", "order"] {
        assert!(request[field].is_null(), "raw history {field}");
    }
    assert_eq!(
        history["plan"]["statements"],
        json!([{
            "dialect": "sqlite",
            "text": r#"SELECT s."batch" AS "__kumo_batch__", t."order_id", t."price", t."ts"
FROM temp."__sdm_seeds_a11525b9f95ddfc0__" s
JOIN "orders" t
  ON t."user_id" = s."key""#,
            "params": [key_set(7, "__sdm_seeds_a11525b9f95ddfc0__", &[json!({
                "name": "time",
                "type": {"type": "timestamp", "unit": "ns", "zone": null},
                "nullable": false,
            })])],
        }])
    );
    let instances: usize = ["context", "predict"]
        .iter()
        .map(|side| {
            predicted["body"][side]["instance_table"]["rows"]
                .as_array()
                .unwrap()
                .len()
        })
        .sum();
    for fetch in [lookup, history] {
        let parameter = &fetch["plan"]["statements"][0]["params"][0];
        assert_eq!(parameter["keys"], fetch["request"]["seeds"]);
        let bound: Vec<_> = bindings
            .iter()
            .filter(|binding| binding["name"] == parameter["relation"])
            .collect();
        assert_eq!(bound.len(), 1, "one binding for each keyed read");
        assert_eq!(bound[0]["stage"], "materialize");
        assert_eq!(bound[0]["rows"], instances);
    }
}
