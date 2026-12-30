// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where a schema's keys and semantic types came from, as the core records
//! them on DuckDB for the schema report: `key_inferred`, the tables whose
//! key the client picked itself, and `stype_declared`, the columns whose
//! type the caller gave; through `describe_source` and after edits.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::Case;
use sdm_testkit::host::{self, Observed};
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// `base.regression` on the shop base with `setup` run after it, through
/// `until`, described with `source` and edited by `edits`.
fn run(setup: &[&str], source: Value, edits: Value, until: &str) -> Observed {
    let mut case: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("contract/cases/s1/base.regression.json")).unwrap(),
    )
    .unwrap();
    case["id"] = json!("schema-provenance");
    case["until"] = json!(until);
    // The case format takes neither list empty.
    if !setup.is_empty() {
        case["input"]["setup"] = json!(setup);
    }
    if edits.as_array().is_some_and(|edits| !edits.is_empty()) {
        case["input"]["edits"] = edits;
    }
    case["core"]["describe_source"]["source"] = source;
    case["expect"] = json!({"outcome": "success", "stage": until});
    // This host runs each operation the case names: none past `until`.
    let core = case["core"].as_object_mut().unwrap();
    core.remove("predict");
    if until == "from_source" {
        core.remove("materialize");
    }
    let case: Case = serde_json::from_value(case).unwrap();
    let bases = bases::load(&root().join("contract/bases.yaml")).unwrap();
    host::run(&case, &bases).unwrap()
}

/// The source as the shop case describes it: every table, nothing named.
fn every_table() -> Value {
    json!({"tables": [], "primary_keys": {}, "time_columns": {}})
}

/// A key the database declares primary, one the caller names, and the one
/// a table holds unique are told apart: only the picks are marked, the
/// unique column's and the one found by name and values. The time column
/// the caller names is a declared type; no other column's is.
///
/// Assumptions:
/// - Shop's users and orders declare no key; plans declares `plan_id` its
///   primary key, coupons declares `code` unique and nothing primary.
/// - The caller names orders' key and its time column, `ts`.
#[test]
fn describe_marks_only_the_keys_the_client_picked() {
    let observed = run(
        &[
            "CREATE TABLE plans (plan_id INTEGER PRIMARY KEY, name VARCHAR)",
            "INSERT INTO plans VALUES (1, 'basic'), (2, 'pro')",
            "CREATE TABLE coupons (code VARCHAR UNIQUE, pct DOUBLE)",
            "INSERT INTO coupons VALUES ('A', 0.1), ('B', 0.2)",
        ],
        json!({
            "tables": [],
            "primary_keys": {"orders": {"value": ["order_id"]}},
            "time_columns": {"orders": {"value": "ts"}},
        }),
        json!([]),
        "from_source",
    );
    let described = observed.described.expect("described");
    let key = |table: &str| {
        described["tables"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == table)
            .unwrap()["primary_key"]
            .clone()
    };
    assert_eq!(key("plans"), json!(["plan_id"]));
    assert_eq!(key("coupons"), json!(["code"]));
    assert_eq!(key("users"), json!(["user_id"]));
    let record = &described["inference"];
    assert_eq!(record["key_inferred"], json!(["coupons", "users"]));
    assert_eq!(record["key_declared"], json!(["orders"]));
    assert_eq!(
        record["stype_declared"],
        json!([{"table": "orders", "column": "ts"}])
    );
}

/// A table given no key in `primary_keys` is described with none, though
/// left out its key is inferred; the key is then no pick of the client's.
///
/// Assumptions:
/// - `items` holds `item_id` 0 to 4, unique and named for the table, and
///   `v`.
#[test]
fn a_table_given_none_as_its_key_has_no_key() {
    let described = |keys: Value| {
        let observed = run(
            &[
                "CREATE TABLE items AS SELECT i::BIGINT AS item_id, 1.0::DOUBLE AS v FROM \
                 range(5) t(i)",
            ],
            json!({"tables": [], "primary_keys": keys, "time_columns": {}}),
            json!([]),
            "from_source",
        );
        observed
            .described
            .unwrap_or_else(|| panic!("not described: {:?}", observed.answer))
    };
    let key = |described: &Value| {
        described["tables"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "items")
            .unwrap()["primary_key"]
            .clone()
    };
    let left_out = described(json!({}));
    let given_none = described(json!({"items": {"value": null}}));
    assert_eq!(
        (key(&left_out), key(&given_none)),
        (json!(["item_id"]), json!([]))
    );
    let inferred = |described: &Value| {
        described["inference"]["key_inferred"]
            .as_array()
            .unwrap()
            .contains(&json!("items"))
    };
    assert_eq!((inferred(&left_out), inferred(&given_none)), (true, false));
}

/// A key and a type set by edits are declared: the key's table is no
/// longer marked, the column's type is listed. The time column inference
/// took is no declared type.
///
/// Assumptions:
/// - Shop's keys and its time column, orders' `ts`, are all inferred.
/// - The edits set users' key and `users.age`'s type, as
///   `edit.accepted-meaning-key-links` does.
#[test]
fn a_key_and_a_type_set_by_edits_are_declared() {
    let observed = run(
        &[],
        every_table(),
        json!([
            {"op": "set_primary_key", "table": "users", "column": "user_id"},
            {"op": "set_stype", "table": "users", "column": "age", "stype": "categorical"},
        ]),
        "materialize",
    );
    let described = &observed.described.expect("described")["inference"];
    assert_eq!(described["key_inferred"], json!(["orders", "users"]));
    assert_eq!(described["stype_declared"], json!([]));
    let edited = &observed.inputs.last().expect("materialized")["schema"]["inference"];
    assert_eq!(edited["key_inferred"], json!(["orders"]));
    assert_eq!(edited["key_declared"], json!(["users"]));
    assert_eq!(
        edited["stype_declared"],
        json!([{"table": "users", "column": "age"}])
    );
}
