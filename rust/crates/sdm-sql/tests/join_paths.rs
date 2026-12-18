// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A join path's totals in one statement (`path_totals`), rendered in
//! every dialect: the text of each pinned in `tests/join_paths/`, one file
//! per dialect and request (written again with `SDM_WRITE_SQL_GOLDENS=1`).
//! DuckDB, SQLite and Postgres run these statements in the client's suites
//! (`test_join_paths_in_one_statement.py`); Snowflake and Databricks are
//! held by their text here alone.

#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its pinned statements, and writes them when asked"
)]

use std::path::PathBuf;

use sdm_contract::data::DataRequest;
use sdm_sql::Sql;
use sdm_sql::plan::{Dialect, SqlChoice, SqlParam, SqlPlan};

const DIALECTS: [&str; 5] = ["duckdb", "sqlite", "postgres", "databricks", "snowflake"];

/// A relation of `table` as `dialect` names one.
fn relation(dialect: &str, table: &str) -> serde_json::Value {
    let parts = match dialect {
        "databricks" | "snowflake" => vec!["c", "s", table],
        "postgres" => vec!["public", table],
        _ => vec![table],
    };
    serde_json::json!({ "source": parts })
}

/// A route through a shared parent: `facts -> accounts -> branches <-
/// cards`, walked from the cards: up to the branch (the climb), down to
/// its accounts, down to their facts, read by `account_id`.
fn path(dialect: &str, bounded: bool) -> serde_json::Value {
    let timestamp = serde_json::json!({"type": "timestamp", "unit": "ns", "zone": null});
    let mut seeds = vec![
        serde_json::json!({"name": "key", "nullable": true, "type": {"type": "int64"}}),
        serde_json::json!({"name": "batch", "nullable": false, "type": {"type": "int64"}}),
        serde_json::json!({"name": "end", "nullable": false, "type": timestamp}),
    ];
    if bounded {
        seeds.push(serde_json::json!({"name": "start", "nullable": false, "type": timestamp}));
    }
    serde_json::json!({
        "seeds": {"attachment": 1, "columns": seeds},
        "hops": [
            {"table": relation(dialect, "cards"), "key": "card_id", "column": "branch_id"},
            {"table": relation(dialect, "accounts"), "key": "branch_id", "column": "account_id"}
        ],
        "climb": 1,
        "table": relation(dialect, "facts"),
        "key": "account_id",
        "window": {
            "column": "ts",
            "lower": if bounded {
                serde_json::json!({"seed_column": "start", "inclusive": false})
            } else {
                serde_json::Value::Null
            },
            "upper": {"seed_column": "end", "inclusive": true}
        }
    })
}

/// Each request rendered, by the name its file is held under.
fn requests(dialect: &str) -> Vec<(&'static str, DataRequest)> {
    let read = |value: serde_json::Value| serde_json::from_value::<DataRequest>(value).unwrap();
    vec![
        (
            "sum",
            read(serde_json::json!({
                "request": "path_totals", "path": path(dialect, true),
                "total": {"aggregation": "sum", "column": "qty"}
            })),
        ),
        (
            "count-open",
            read(serde_json::json!({
                "request": "path_totals", "path": path(dialect, false),
                "total": {"aggregation": "count", "column": null}
            })),
        ),
        (
            "min",
            read(serde_json::json!({
                "request": "path_totals", "path": path(dialect, true),
                "total": {"aggregation": "min", "column": "qty"}
            })),
        ),
        (
            "max-open",
            read(serde_json::json!({
                "request": "path_totals", "path": path(dialect, false),
                "total": {"aggregation": "max", "column": "qty"}
            })),
        ),
    ]
}

fn plan(dialect: &str, request: &DataRequest) -> SqlPlan {
    let provider = SqlChoice {
        dialect: Dialect::new(dialect),
        namespace: vec![],
        view: None,
        timestamp_encoding: None,
    };
    Sql::new().plan(request, &provider).unwrap()
}

#[test]
fn each_dialect_writes_a_join_path_as_its_pinned_statement() {
    let held = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/join_paths");
    let write = std::env::var_os("SDM_WRITE_SQL_GOLDENS").is_some();
    for dialect in DIALECTS {
        for (name, request) in requests(dialect) {
            let SqlPlan { statements, .. } = plan(dialect, &request);
            assert_eq!(statements.len(), 1, "{dialect} {name}: one statement");
            let statement = &statements[0];
            // The one key set the statement binds: the seeds.
            assert!(
                matches!(statement.params.as_slice(), [SqlParam::KeySet { .. }]),
                "{dialect} {name}: {:?}",
                statement.params
            );
            let file = held.join(format!("{dialect}-{name}.sql"));
            let text = format!("{}\n", statement.text);
            if write {
                std::fs::create_dir_all(&held).unwrap();
                std::fs::write(&file, &text).unwrap();
            }
            let pinned = std::fs::read_to_string(&file)
                .unwrap_or_else(|_| panic!("{} is not written", file.display()));
            assert_eq!(text, pinned, "{dialect} {name}");
        }
    }
}

/// The walk's rules, in every dialect's text: each (entity, key) pair once,
/// one group per key the climb ends at where each entity's ends at one,
/// the rows a group's widest window holds, and the sum in two exact parts.
#[test]
fn every_dialect_keeps_the_walk_s_rules() {
    for dialect in DIALECTS {
        for (name, request) in requests(dialect) {
            let text = plan(dialect, &request).statements[0].text.clone();
            let at = |what: &str| assert!(text.contains(what), "{dialect} {name}: {what}\n{text}");
            at("SELECT DISTINCT");
            at("THEN 1 ELSE 0 END");
            at("DENSE_RANK() OVER");
            at("LEFT JOIN");
            if name == "sum" {
                at("% 4294967296) + 4294967296) % 4294967296");
                at("ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW");
            }
            if name == "min" {
                at("GROUP BY");
            }
        }
    }
}

#[test]
fn snowflake_qualifies_the_clock_inside_the_utc_conversion() {
    for kind in ["TIMESTAMP_LTZ(6)", "TIMESTAMP_TZ(9)"] {
        let mut route = path("snowflake", true);
        route["window"]["source_type"] = serde_json::json!(kind);
        let request = serde_json::from_value(serde_json::json!({
            "request": "path_totals", "path": route,
            "total": {"aggregation": "sum", "column": "qty"}
        }))
        .unwrap();
        let sql = &plan("snowflake", &request).statements[0].text;
        let utc = r#"CONVERT_TIMEZONE('UTC', t."ts")::TIMESTAMP_NTZ"#;
        assert!(sql.contains(&format!("{utc} <= k.\"hi\"")), "{sql}");
        assert!(sql.contains(&format!("{utc} > k.\"lo\"")), "{sql}");
        assert!(!sql.contains("t.CONVERT_TIMEZONE"));
    }
}
