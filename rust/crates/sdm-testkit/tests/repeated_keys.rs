// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A primary key a source's table holds in more than one row, read as
//! frames read it, on DuckDB: the first row the source returns of a key is
//! kept for the run, the later rows are dropped and counted, labels and the
//! model input read only kept rows, and predicting for such a key answers
//! with the kept row.

use std::path::PathBuf;

use sdm_contract::data::{FallbackLimits, OptionalRequest};
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Observed};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, layer};
use serde_json::{Value, json};

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn bases() -> bases::Bases {
    bases::load(&repository().join("contract/bases.yaml")).unwrap()
}

/// Each customer's score, read from its own row.
const SCORE: &str = "PREDICT customers.score FOR EACH customers.cid";

/// Customers 0 to 99, the even ones retail and the odd ones corporate,
/// each scored its own number; then a second row of customer 7, retail and
/// scored 1007. So one row in 101 repeats a key.
fn customers() -> Vec<String> {
    vec![
        "CREATE TABLE customers AS SELECT i::BIGINT AS cid, CASE WHEN i % 2 = 0 THEN 'retail' \
         ELSE 'corporate' END AS segment, i::DOUBLE AS score FROM range(0, 100) t(i)"
            .into(),
        "INSERT INTO customers VALUES (7, 'retail', 1007.0)".into(),
    ]
}

/// `base.binary`, its tables replaced by `setup`, the schema given `keys`,
/// no time column and `links`, asked `query` for `indices`.
fn asked(setup: Vec<String>, keys: Value, links: Value, query: &str, indices: &[i64]) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let mut statements = vec![
        "DROP TABLE orders".to_owned(),
        "DROP TABLE users".to_owned(),
    ];
    statements.extend(setup);
    given.input.setup = Some(statements);
    given.input.pql = query.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": keys,
        "time_columns": {},
        "relationships": links,
    });
    core.materialize.as_mut().unwrap().indices = indices
        .iter()
        .map(|i| json!({"t": "i64", "v": i.to_string()}))
        .collect();
    given
}

/// The rows of `table` the payload's `part` sends, each as its column
/// values by name.
fn rows_of(observed: &Observed, part: &str, table: &str) -> Vec<serde_json::Map<String, Value>> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    let rows = &materialized["payload"][part]["related_tables"][table];
    let columns: Vec<String> = rows["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            columns
                .iter()
                .cloned()
                .zip(row.as_array().unwrap().iter().cloned())
                .collect()
        })
        .collect()
}

/// A cell's value as text, a number's by its digits.
fn text(cell: &Value) -> String {
    match cell {
        Value::String(text) => text.clone(),
        Value::Object(number) if number.contains_key("number") => {
            number["number"].as_str().unwrap().to_owned()
        }
        other => other.to_string(),
    }
}

/// The summaries of the rows a run says it dropped.
fn dropped(observed: &Observed) -> Vec<String> {
    observed
        .warnings
        .iter()
        .filter_map(|w| w["fields"].get("summary"))
        .map(|summary| summary["v"].as_str().unwrap_or_default().to_owned())
        .collect()
}

/// Each context example of `entity`, as `(anchor, label)`.
fn labels_of(observed: &Observed, entity: &str) -> Vec<(String, String)> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    materialized["payload"]["context"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| text(&row[1]) == entity)
        .map(|row| (text(&row[2]), text(&row[3])))
        .collect()
}

/// [`SCORE`] over [`customers`], keys counted, asked for `indices`.
fn scored(indices: &[i64]) -> Observed {
    let keys = json!({"customers": {"value": ["cid"]}});
    host::run(
        &asked(customers(), keys, json!([]), SCORE, indices),
        &bases(),
    )
    .unwrap()
}

/// A context example of a key two rows hold takes its label and its
/// features from one row.
///
/// Assumptions:
/// - Customer 7's first row is corporate and scored 7; its second retail
///   and scored 1007. Customer 2 is predicted for, so customer 7 is in the
///   context.
#[test]
fn a_context_example_of_a_repeated_key_takes_label_and_features_from_one_row() {
    let observed = scored(&[2]);
    let labels = labels_of(&observed, "7");
    assert_eq!(labels.len(), 1, "{labels:?}");
    let segments: Vec<String> = rows_of(&observed, "context", "customers")
        .iter()
        .filter(|row| text(&row["cid"]) == "7")
        .map(|row| text(&row["segment"]))
        .collect();
    let read = (labels[0].1.as_str(), segments.as_slice());
    assert!(
        matches!(read, ("7.0", [s]) if s == "corporate")
            || matches!(read, ("1007.0", [s]) if s == "retail"),
        "label and features of customer 7: {read:?}"
    );
}

/// Predicting for a key two rows hold answers with one of them.
///
/// Assumptions:
/// - Customer 7 is held by two rows; the schema counts that one repeat.
#[test]
fn predicting_for_a_repeated_key_answers_with_one_row() {
    let observed = scored(&[7]);
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    let predicted = rows_of(&observed, "predict", "customers");
    assert_eq!(predicted.len(), 1, "{predicted:?}");
    assert_eq!(text(&predicted[0]["cid"]), "7");
}

/// With no count of repeats in the schema, predicting for a key two rows
/// hold answers with the row the source gives.
///
/// Assumptions:
/// - The schema is described with its keys unchecked, so it holds no
///   count; customer 7 is held by two rows.
#[test]
fn with_no_count_of_repeats_a_repeated_key_is_predicted_for() {
    let mut given = asked(
        customers(),
        json!({"customers": {"value": ["cid"]}}),
        json!([]),
        SCORE,
        &[7],
    );
    given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .check_keys = false;
    let observed = host::run(&given, &bases()).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    assert_eq!(rows_of(&observed, "predict", "customers").len(), 1);
    assert!(dropped(&observed).is_empty(), "{:?}", observed.warnings);
}

/// The rows a repeated key drops are said once for their table, in the
/// words frames use.
///
/// Assumptions:
/// - Customers hold 101 rows, one of them a second row of customer 7.
#[test]
fn the_rows_a_repeated_key_drops_are_said_for_their_table() {
    assert_eq!(
        dropped(&scored(&[2])),
        ["[customers: 1 of 101 rows dropped (1 with a repeated primary key)]"]
    );
}

/// The rows a repeated key drops are said with the table's every row
/// counted, on a source that counts no rows itself: the core's in-memory
/// fallback counts them by a scan.
///
/// Assumptions:
/// - [`customers`], read by the minimal non-SQL provider, which declares
///   every read it answers but the count of rows, and fallback limits.
/// - Customers hold 101 rows, one of them a second row of customer 7.
#[test]
fn the_rows_a_repeated_key_drops_are_said_of_every_row_on_a_source_that_counts_none() {
    let connection = sdm_testkit::duck::open().unwrap();
    connection.execute_batch(&customers().join(";")).unwrap();
    let mut memory = Memory::from_duckdb(&connection).unwrap();
    let mut declared = Memory::capabilities();
    declared.optional.remove(&OptionalRequest::CountRows);
    declared.fallback = Some(FallbackLimits {
        max_rows: 1_000_000,
        max_bytes: 1 << 30,
    });
    memory.declared = Some(declared);
    let keys = json!({"customers": {"value": ["cid"]}});
    let given = asked(customers(), keys, json!([]), SCORE, &[2]);
    let observed = host::run_memory_over(&given, &memory, &layer::root()).unwrap();
    assert_eq!(
        dropped(&observed),
        ["[customers: 1 of 101 rows dropped (1 with a repeated primary key)]"],
        "{:?}",
        observed.answer
    );
}

/// Each customer's spending in the 30 days after an anchor.
const SPENT: &str = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH customers.cid";

/// Customers 0 to 9; orders 0 to 99, order `i` of customer `i % 10`, of
/// amount 1, on day `i` from 2023-11-28; then a second row of order 5, of
/// amount 100, on the same day as its first, 2023-12-03.
fn shop() -> Vec<String> {
    vec![
        "CREATE TABLE customers AS SELECT i::BIGINT AS cid FROM range(0, 10) t(i)".into(),
        "CREATE TABLE orders AS SELECT i::BIGINT AS oid, (i % 10)::BIGINT AS cid, 1.0::DOUBLE AS \
         amount, TIMESTAMP '2023-11-28' + INTERVAL (i) DAY AS at FROM range(0, 100) t(i)"
            .into(),
        "INSERT INTO orders VALUES (5, 5, 100.0, TIMESTAMP '2023-12-03')".into(),
    ]
}

/// [`SPENT`] over [`shop`], keys counted, for customer 2.
fn spent() -> Observed {
    let mut given = asked(
        shop(),
        json!({"customers": {"value": ["cid"]}, "orders": {"value": ["oid"]}}),
        json!([[{"table": "orders", "column": "cid"}, {"table": "customers", "column": "cid"}]]),
        SPENT,
        &[2],
    );
    given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source["time_columns"] = json!({"orders": {"value": "at"}, "customers": {"value": null}});
    host::run(&given, &bases()).unwrap()
}

/// An aggregation counts a repeated key's first row only, and the model
/// input holds no later row of it; the drop is said for orders.
///
/// Assumptions:
/// - By hand, customer 5's orders in the 30 days after 2023-12-02 are
///   orders 5 (12-03), 15 (12-13) and 25 (12-23), each of amount 1, so 3;
///   counting order 5's second row too would give 103.
/// - The source returns order 5's rows in the order they were written.
#[test]
fn an_aggregation_counts_a_repeated_key_s_first_row_only() {
    let observed = spent();
    let labels = labels_of(&observed, "5");
    let at_first = labels
        .iter()
        .find(|(anchor, _)| anchor.starts_with("2023-12-02"))
        .map(|(_, label)| label.as_str());
    assert_eq!(at_first, Some("3.0"), "{labels:?}");
    let amounts: Vec<String> = rows_of(&observed, "context", "orders")
        .iter()
        .map(|row| text(&row["amount"]))
        .collect();
    assert!(!amounts.iter().any(|a| a == "100.0"), "{amounts:?}");
    assert_eq!(
        dropped(&observed),
        ["[orders: 1 of 101 rows dropped (1 with a repeated primary key)]"]
    );
}
