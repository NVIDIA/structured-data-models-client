// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A primary key a source's table holds in more than one row, read as
//! frames read it, on DuckDB: the first row the source returns of a key is
//! kept for the run, the later rows are dropped and counted, labels and the
//! model input read only kept rows, and predicting for such a key answers
//! with the kept row.

use std::path::PathBuf;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type};
use arrow_schema::DataType;

use sdm_contract::data::{DataRequest, FallbackLimits, OptionalRequest};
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
    shop_repeating(5)
}

/// [`shop`] with the second row of order `oid` in place of order 5's: of
/// customer `oid % 10`, amount 100, on the same day as its first.
fn shop_repeating(oid: i64) -> Vec<String> {
    vec![
        "CREATE TABLE customers AS SELECT i::BIGINT AS cid FROM range(0, 10) t(i)".into(),
        "CREATE TABLE orders AS SELECT i::BIGINT AS oid, (i % 10)::BIGINT AS cid, 1.0::DOUBLE AS \
         amount, TIMESTAMP '2023-11-28' + INTERVAL (i) DAY AS at FROM range(0, 100) t(i)"
            .into(),
        format!(
            "INSERT INTO orders VALUES ({oid}, {}, 100.0, TIMESTAMP '2023-11-28' + INTERVAL \
             ({oid}) DAY)",
            oid % 10
        ),
    ]
}

/// [`SPENT`] over `setup`, keys counted, for `indices`.
fn spent_over(setup: Vec<String>, indices: &[i64]) -> Case {
    let mut given = asked(
        setup,
        json!({"customers": {"value": ["cid"]}, "orders": {"value": ["oid"]}}),
        json!([[{"table": "orders", "column": "cid"}, {"table": "customers", "column": "cid"}]]),
        SPENT,
        indices,
    );
    given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source["time_columns"] = json!({"orders": {"value": "at"}, "customers": {"value": null}});
    given
}

/// [`SPENT`] over [`shop`], keys counted, for customer 2.
fn spent() -> Observed {
    host::run(&spent_over(shop(), &[2]), &bases()).unwrap()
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

/// A seed read for its latest rows is given as many kept rows as asked: a
/// later row of a repeated key among them is dropped and the next row
/// read in its place.
///
/// Assumptions:
/// - [`shop_repeating`] order 35: customer 5's orders not after
///   2024-01-03 are 5 (12-03), 15 (12-13), 25 (12-23) and 35 (01-02), the
///   last held by two rows.
/// - One hop of two neighbors a seed: by hand, customer 5's prediction
///   input holds orders 35 and 25; one row of order 35 alone would be
///   the source's two latest rows less the one dropped.
#[test]
fn a_seed_s_latest_rows_are_as_many_kept_rows_as_asked() {
    let mut given = spent_over(shop_repeating(35), &[5]);
    given.input.materialize.num_neighbors = Some(case::AsWritten("[2]".into()));
    given
        .core
        .as_mut()
        .unwrap()
        .materialize
        .as_mut()
        .unwrap()
        .anchor_time = json!({"t": "ts", "v": "1704240000000000000", "unit": "ns", "zone": null});
    let observed = host::run(&given, &bases()).unwrap();
    assert!(observed.materialized.is_some(), "{:?}", observed.answer);
    let rows = rows_of(&observed, "predict", "orders");
    let mut days: Vec<String> = rows
        .iter()
        .map(|row| text(&row["at"])[..10].into())
        .collect();
    days.sort();
    assert_eq!(days, ["2023-12-23", "2024-01-02"], "{rows:?}");
}

/// A provider sizing its sample by a table's rows is given the rows kept:
/// the table's rows less those repeating a key.
///
/// Assumptions:
/// - [`customers`], read by the minimal non-SQL provider declaring
///   `sample_rows`, which counts rows itself.
/// - By hand: 101 rows, one of them a second row of customer 7, so 100.
#[test]
fn a_sample_sized_by_rows_names_the_rows_kept() {
    let connection = sdm_testkit::duck::open().unwrap();
    connection.execute_batch(&customers().join(";")).unwrap();
    let mut memory = Memory::from_duckdb(&connection).unwrap();
    let mut declared = Memory::capabilities();
    declared.sample_rows = true;
    memory.declared = Some(declared);
    let keys = json!({"customers": {"value": ["cid"]}});
    let given = asked(customers(), keys, json!([]), SCORE, &[2]);
    host::run_memory_over(&given, &memory, &layer::root()).unwrap();
    let sized: Vec<Option<u64>> = memory
        .asked
        .lock()
        .unwrap()
        .iter()
        .filter_map(|request| match request {
            DataRequest::SampleEntities { rows, .. } => Some(*rows),
            _ => None,
        })
        .collect();
    assert_eq!(sized, [Some(100)]);
}

/// Each product's sales in the 30 days after an anchor.
const SOLD: &str = "PREDICT SUM(lines.amount, 0, 30, days) FOR EACH products.pid";

/// Products 1 to 3; lines 10 to 14, as `(lid, pid, amount, day)`: 10 of
/// product 1, 5.0 on 2024-03-05; 11 of product 2, 3.0 on 03-06; 12 of
/// product 1, 2.0 on 03-07; 13 of product 1 and 14 of product 2, 1.0 each
/// on 02-20; lines 100 to 199 of product 3, 0.0 on 2023-06-01; then a
/// second row of line 10, of product 2, 7.0 on 03-08. So one row in 106
/// repeats a key.
fn lines() -> Vec<String> {
    vec![
        "CREATE TABLE products AS SELECT i::BIGINT AS pid FROM range(1, 4) t(i)".into(),
        "CREATE TABLE lines (lid BIGINT, pid BIGINT, amount DOUBLE, sold_at TIMESTAMP)".into(),
        "INSERT INTO lines VALUES (10, 1, 5.0, TIMESTAMP '2024-03-05'), (11, 2, 3.0, TIMESTAMP \
         '2024-03-06'), (12, 1, 2.0, TIMESTAMP '2024-03-07'), (13, 1, 1.0, TIMESTAMP \
         '2024-02-20'), (14, 2, 1.0, TIMESTAMP '2024-02-20')"
            .into(),
        "INSERT INTO lines SELECT i::BIGINT, 3, 0.0, TIMESTAMP '2023-06-01' FROM range(100, 200) \
         t(i)"
            .into(),
        "INSERT INTO lines VALUES (10, 2, 7.0, TIMESTAMP '2024-03-08')".into(),
    ]
}

/// [`SOLD`] over [`lines`] on DuckDB, keys counted, for products 1 and 2,
/// anchored at 2024-04-01.
fn sold() -> Observed {
    let mut given = asked(
        lines(),
        json!({"products": {"value": ["pid"]}, "lines": {"value": ["lid"]}}),
        json!([[{"table": "lines", "column": "pid"}, {"table": "products", "column": "pid"}]]),
        SOLD,
        &[1, 2],
    );
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source["time_columns"] =
        json!({"lines": {"value": "sold_at"}, "products": {"value": null}});
    core.materialize.as_mut().unwrap().anchor_time =
        json!({"t": "ts", "v": "1711929600000000000", "unit": "ns", "zone": null});
    host::run(&given, &bases()).unwrap()
}

/// The amounts of the lines in product `pid`'s prediction input, sorted.
fn input_amounts(observed: &Observed, pid: &str) -> Vec<String> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    let examples: Vec<String> = materialized["payload"]["predict"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| text(&row[1]) == pid)
        .map(|row| text(&row[0]))
        .collect();
    let mut amounts: Vec<String> = rows_of(observed, "predict", "lines")
        .iter()
        .filter(|row| examples.contains(&text(&row["instance_id"])))
        .map(|row| text(&row["amount"]))
        .collect();
    amounts.sort();
    amounts
}

/// A later row of a repeated key read for another parent is left out, not
/// given the row kept, which is another parent's: each product's label
/// and input hold its own lines only.
///
/// Assumptions:
/// - [`lines`]; the source returns line 10's rows in the order they were
///   written, so its first row, product 1's, is kept.
/// - By hand, the 30 days after 2024-03-02: product 1 lines 10 (5.0) and
///   12 (2.0), so 7.0; product 2 line 11, so 3.0, where giving it the row
///   kept of line 10 would make 8.0.
/// - Product 2's prediction input holds lines 14 (1.0) and 11 (3.0).
#[test]
fn a_later_row_of_a_repeated_key_read_for_another_parent_is_left_out() {
    let observed = sold();
    let label = |pid: &str| {
        labels_of(&observed, pid)
            .into_iter()
            .find(|(anchor, _)| anchor.starts_with("2024-03-02"))
            .map(|(_, label)| label)
    };
    assert_eq!(label("1").as_deref(), Some("7.0"), "{:?}", observed.answer);
    assert_eq!(label("2").as_deref(), Some("3.0"));
    assert_eq!(input_amounts(&observed, "2"), ["1.0", "3.0"]);
    assert_eq!(input_amounts(&observed, "1"), ["1.0", "2.0", "5.0"]);
    assert_eq!(
        dropped(&observed),
        ["[lines: 1 of 106 rows dropped (1 with a repeated primary key)]"]
    );
}

/// Each gender's customers who joined in the 365 days after an anchor.
const JOINED: &str = "PREDICT COUNT(customers.*, 0, 365, days) FOR EACH customers.gender";

/// Customers 0 to 199, the even ones `M` and the odd ones `F`, customer `i`
/// joined on 2023-07-01 plus `i` days; then a second row of customer 41,
/// `M`, joined on 2023-08-20, and of customer 50, `X`, joined on
/// 2023-07-02. So two rows in 202 repeat a key.
fn genders() -> Vec<String> {
    vec![
        "CREATE TABLE customers AS SELECT i::BIGINT AS cid, CASE WHEN i % 2 = 0 THEN 'M' ELSE \
         'F' END AS gender, TIMESTAMP '2023-07-01' + INTERVAL (i) DAY AS joined FROM range(0, \
         200) t(i)"
            .into(),
        "INSERT INTO customers VALUES (41, 'M', TIMESTAMP '2023-08-20'), (50, 'X', TIMESTAMP \
         '2023-07-02')"
            .into(),
    ]
}

/// The labels of [`JOINED`] over [`genders`] on DuckDB, keys counted, at
/// 2023-08-01: each gender and its count.
fn joined_labels() -> Vec<(String, f64)> {
    let mut given = asked(
        genders(),
        json!({"customers": {"value": ["cid"]}}),
        json!([]),
        JOINED,
        &[],
    );
    given
        .core
        .as_mut()
        .unwrap()
        .describe_source
        .as_mut()
        .unwrap()
        .source["time_columns"] = json!({"customers": {"value": "joined"}});
    let call = json!({"query": JOINED, "size": 100, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": "1690848000000000000", "unit": "ns", "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let rows = host::labels_on(&given, &bases(), None, &call)
        .unwrap()
        .unwrap_or_else(|answer| panic!("no labels: {answer:?}"));
    let entities = rows.column(0).as_string::<i32>();
    let targets = rows.column(2);
    let target = |row: usize| match targets.data_type() {
        DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => targets.as_primitive::<Float64Type>().value(row),
        other => panic!("a count as {other}"),
    };
    let mut labels: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| (entities.value(row).to_owned(), target(row)))
        .collect();
    labels.sort_by(|a, b| a.0.cmp(&b.0));
    labels
}

/// A count grouped by a column of a table whose key repeats counts each
/// key's first row only, and a value only a dropped row holds is no group,
/// on a source that groups the values itself.
///
/// Assumptions:
/// - [`genders`] on DuckDB, which builds the table of genders itself and
///   returns customer 41's rows in the order written.
/// - By hand, the 365 days after 2023-08-01 hold customers 32 to 199: 84
///   `M` and 84 `F`, customer 41 counted once, as `F`, its first row; its
///   second row, `M`, would make `M` 85.
/// - `X` is held by customer 50's second row alone, which is dropped.
#[test]
fn a_count_grouped_by_a_column_counts_each_key_s_first_row_only() {
    assert_eq!(
        joined_labels(),
        [("F".to_owned(), 84.0), ("M".to_owned(), 84.0)]
    );
}
