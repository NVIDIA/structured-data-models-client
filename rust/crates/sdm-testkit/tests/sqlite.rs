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
        membership: None,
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
    // which the kit answers once a run. Text-clock inference replays four
    // scoped reads (two clock scans, labels, history), with no extra refresh.
    // For the report of the rows the route's link leaves unlinked, two scans
    // read the key and the link's values, and one count counts the link's
    // empty rows. The description counts the orders with no date once.
    let refreshes = observed
        .fetches
        .iter()
        .filter(|f| f["purpose"] == sdm_testkit::plan_b::LOCATE)
        .count();
    assert_eq!((observed.fetches.len(), refreshes), (30, 6));
    let driver = observed.driver.as_ref().expect("a driver record");
    let statements = driver["capture"]["statements"].as_array().unwrap();
    let per_stage = |stage: &str| statements.iter().filter(|s| s["stage"] == stage).count();
    assert_eq!(
        (
            per_stage("from_source"),
            per_stage("materialize"),
            per_stage("predict")
        ),
        (11, 19, 0)
    );
    assert_eq!(driver["query_log"]["statements"].as_u64(), Some(30));

    let bindings = driver["capture"]["bindings"].as_array().unwrap();
    assert_eq!(
        bindings.len(),
        5,
        "labels twice, entity once, history twice"
    );
    assert_eq!(driver["query_log"]["bindings"], 5);
    assert_eq!(driver["query_log"]["differing"], json!([]));
    let fetched = |wanted: &dyn Fn(&Value) -> bool| {
        observed
            .fetches
            .iter()
            .filter(|f| wanted(&f["request"]))
            .collect::<Vec<_>>()
    };
    for (filters, sql) in [
        (json!([]), r#"SELECT "ts" FROM "orders""#),
        (
            json!([{"filter": "not_null", "column": "ts"}]),
            r#"SELECT "ts" FROM "orders" WHERE "ts" IS NOT NULL"#,
        ),
    ] {
        // The clock's scans of `ts`, not the report's reads of the link.
        let scans = fetched(&|r| {
            r["request"] == "scan" && r["filters"] == filters && r["columns"] == json!(["ts"])
        });
        assert_eq!(scans.len(), 2, "clock inference and its replay");
        assert_eq!(scans[0], scans[1], "replay the same clock scope");
        assert_eq!(scans[0]["request"]["table"]["source"], json!(["orders"]));
        assert_eq!(scans[0]["request"]["columns"], json!(["ts"]));
        assert!(scans[0]["request"]["limit"].is_null());
        assert_eq!(
            scans[0]["plan"]["statements"],
            json!([{"dialect": "sqlite", "text": sql, "params": []}])
        );
    }
    assert_eq!(fetched(&|r| r["request"] == "sample_entities").len(), 1);
    let lookups = fetched(&|r| r["request"] == "lookup");
    assert_eq!(lookups.len(), 1, "the clock-free root is read once");
    let lookup = lookups[0];
    let lookup_parameter = &lookup["plan"]["statements"][0]["params"][0];
    let lookup_relation = lookup_parameter["relation"].as_str().unwrap();
    let lookup_attachment = lookup["request"]["seeds"]["attachment"].as_u64().unwrap();
    assert_eq!(
        lookup["plan"]["statements"],
        json!([{
            "dialect": "sqlite",
            "text": format!(r#"SELECT s."batch" AS "__kumo_batch__", (SELECT COUNT(*) FROM "users" WHERE "user_id" == s."key") AS "__kumo_matches__", t."user_id", t."age", t."country"
FROM temp."{lookup_relation}" s
JOIN "users" t
  ON t.rowid = (
    SELECT rowid
    FROM "users"
    WHERE "user_id" == s."key"
    LIMIT 1
)"#),
            "params": [key_set(lookup_attachment, lookup_relation, &[])],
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
    let bound = |fetch: &Value| {
        let parameter = &fetch["plan"]["statements"][0]["params"][0];
        assert_eq!(parameter["keys"], fetch["request"]["seeds"]);
        let bound: Vec<_> = bindings
            .iter()
            .filter(|binding| binding["name"] == parameter["relation"])
            .collect();
        assert_eq!(bound.len(), 1, "one binding for each keyed read");
        assert_eq!(bound[0]["stage"], "materialize");
        assert_eq!(bound[0]["values"]["unencodable"], json!([]));
        bound[0]
    };
    assert_eq!(bound(lookup)["rows"], instances);
    assert_eq!(
        bound(lookup)["schema"],
        json!([{"name": "key", "type": "int64"}, {"name": "batch", "type": "int64"}])
    );
    for (columns, projection, clocks, rows) in [
        (
            json!(["price", "ts"]),
            r#"t."price", t."ts""#,
            vec!["end", "start"],
            8,
        ),
        (
            json!(["order_id", "price", "ts"]),
            r#"t."order_id", t."price", t."ts""#,
            vec!["time"],
            instances,
        ),
    ] {
        let reads = fetched(&|r| r["request"] == "neighbors" && r["columns"] == columns);
        assert_eq!(reads.len(), 2, "clock inference and its keyed replay");
        let normalized = |fetch: &Value| {
            let mut request = fetch["request"].clone();
            request["seeds"]
                .as_object_mut()
                .unwrap()
                .remove("attachment");
            request
        };
        assert_eq!(normalized(reads[0]), normalized(reads[1]));
        assert_ne!(
            reads[0]["request"]["seeds"]["attachment"],
            reads[1]["request"]["seeds"]["attachment"]
        );
        // The replay must bind exactly the same keys, batches and cutoffs.
        assert_eq!(bound(reads[0])["values"], bound(reads[1])["values"]);
        let more: Vec<_> = clocks
            .iter()
            .map(|name| {
                json!({
                    "name": name,
                    "type": {"type": "timestamp", "unit": "ns", "zone": null},
                    "nullable": false,
                })
            })
            .collect();
        let mut schema = vec![
            json!({"name": "key", "type": "int64"}),
            json!({"name": "batch", "type": "int64"}),
        ];
        schema.extend(
            clocks
                .iter()
                .map(|name| json!({"name": name, "type": "timestamp[ns]"})),
        );
        for fetch in reads {
            let request = &fetch["request"];
            assert_eq!(request["table"]["source"], json!(["orders"]));
            assert_eq!(request["key"], json!(["user_id"]));
            // Raw text clocks stay out of SQL time predicates and ordering.
            // The history oracle checks parsed windows and newest-first rows.
            for field in ["window", "per_seed", "order"] {
                assert!(request[field].is_null(), "raw neighbors {field}");
            }
            let parameter = &fetch["plan"]["statements"][0]["params"][0];
            let relation = parameter["relation"].as_str().unwrap();
            let attachment = request["seeds"]["attachment"].as_u64().unwrap();
            assert_eq!(
                fetch["plan"]["statements"],
                json!([{
                    "dialect": "sqlite",
                    "text": format!(r#"SELECT s."batch" AS "__kumo_batch__", {projection}
FROM temp."{relation}" s
JOIN "orders" t
  ON t."user_id" = s."key""#),
                    "params": [key_set(attachment, relation, &more)],
                }])
            );
            assert_eq!(bound(fetch)["schema"], json!(schema));
            assert_eq!(bound(fetch)["rows"], rows);
        }
    }
}

/// The report of the rows the route's link leaves unlinked has SQLite count
/// the link's empty rows, where the run derives the orders' time from its
/// text: no row is read to count them.
///
/// Assumptions:
/// - base.regression on SQLite, which holds the orders' `ts` as text, so the
///   run derives their time; SQLite declares `count_rows` with `is_null`.
#[test]
fn the_report_has_sqlite_count_a_link_s_empty_rows() {
    let contract = root().join("contract");
    let loaded = case::load(&[contract.join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract.join("bases.yaml")).unwrap();
    let observed = host::run_sqlite(&loaded[0].case, &bases, &root()).unwrap();
    let empty: Vec<&Value> = observed
        .fetches
        .iter()
        .filter(|f| f["request"]["filters"] == json!([{"filter": "is_null", "column": "user_id"}]))
        .collect();
    assert_eq!(empty.len(), 1, "{empty:?}");
    assert_eq!(empty[0]["request"]["request"], "count_rows");
    assert_eq!(
        empty[0]["plan"]["statements"],
        json!([{"dialect": "sqlite",
            "text": r#"SELECT COUNT(*) AS "rows" FROM "orders" WHERE "user_id" IS NULL"#,
            "params": []}])
    );
}
