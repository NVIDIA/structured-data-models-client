// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A primary key a source's table holds in more than one row, read as
//! frames read it, on DuckDB: the first row the source returns of a key is
//! kept for the run, the later rows are dropped and counted, labels and the
//! model input read only kept rows, and predicting for such a key answers
//! with the kept row.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray};
use arrow_schema::DataType;

use sdm_contract::data::{DataRequest, FallbackLimits, OptionalRequest};
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Observed};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, layer};
use serde_json::{Value, json};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;

#[path = "support/context_examples.rs"]
mod context_examples;
use context_examples::context_examples;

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
    rows_in(&materialized["payload"][part]["related_tables"][table])
}

/// The rows of a payload's table `rows`, each as its column values by name.
fn rows_in(rows: &Value) -> Vec<serde_json::Map<String, Value>> {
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

/// Each gender's spending on order lines in the 30 days after an anchor,
/// along a route that climbs from the lines through their orders to the
/// customers.
const CLIMBED: &str = "PREDICT SUM(orders.customer_id -> orders.order_id -> order_lines.order_id \
     -> order_lines.amount, 0, 30, days) FOR EACH customers.gender";

/// 2024-03-01, the anchor [`CLIMBED`] is asked at.
const MARCH: &str = "1709251200000000000";

/// 2024-03-20, the anchor [`CLIMBED`] is materialized at.
const LATE_MARCH: &str = "1710892800000000000";

/// Each group and its label, and the summaries of the rows the run dropped.
type Labelled = (Vec<(String, f64)>, Vec<String>);

/// A refusal's code and the target it names.
type Refused = (String, String);

/// The shop [`CLIMBED`] climbs through: customers 0 to 199, the even ones
/// `M` and the odd ones `F`, then, where `repeated`, a second row of
/// customer 41, `M`; orders 0 to 2 of customer 41, 3 and 4 of customer 2,
/// 5 and 6 of customer 3, 7 to 9 of customer 4; one line for each order
/// `i`, of whole amount `i + 1`, made on 2024-03-02 plus `i` days; and line 10,
/// of order 0 and amount 100, made on 2024-01-01, before any anchor's
/// window.
struct Climbing {
    repeated: bool,
}

impl Climbing {
    const OWNERS: [i64; 10] = [41, 41, 41, 2, 2, 3, 3, 4, 4, 4];

    /// The shop as tables of a source.
    fn sql(&self) -> Vec<String> {
        let mut statements = vec![
            "CREATE TABLE customers AS SELECT i::BIGINT AS cid, CASE WHEN i % 2 = 0 THEN 'M' \
             ELSE 'F' END AS gender FROM range(0, 200) t(i)"
                .to_owned(),
        ];
        if self.repeated {
            statements.push("INSERT INTO customers VALUES (41, 'M')".to_owned());
        }
        let orders: Vec<String> = Self::OWNERS
            .iter()
            .enumerate()
            .map(|(order, owner)| format!("({order}::BIGINT, {owner}::BIGINT)"))
            .collect();
        statements.push(format!(
            "CREATE TABLE orders AS SELECT * FROM (VALUES {}) t(order_id, customer_id)",
            orders.join(", ")
        ));
        statements.push(
            "CREATE TABLE order_lines AS SELECT i::BIGINT AS line_id, i::BIGINT AS order_id, \
             (i + 1)::BIGINT AS amount, TIMESTAMP '2024-03-02' + INTERVAL (i) DAY AS created_at \
             FROM range(0, 10) t(i)"
                .to_owned(),
        );
        statements
            .push("INSERT INTO order_lines VALUES (10, 0, 100, TIMESTAMP '2024-01-01')".to_owned());
        statements
    }

    /// The shop on a source, keys counted where `counted`.
    fn case(&self, counted: bool) -> Case {
        let mut given = asked(
            self.sql(),
            json!({"customers": {"value": ["cid"]}, "orders": {"value": ["order_id"]},
                "order_lines": {"value": ["line_id"]}}),
            json!([
                [{"table": "orders", "column": "customer_id"}, {"table": "customers", "column": "cid"}],
                [{"table": "order_lines", "column": "order_id"}, {"table": "orders", "column": "order_id"}]
            ]),
            CLIMBED,
            &[],
        );
        let spec = given
            .core
            .as_mut()
            .unwrap()
            .describe_source
            .as_mut()
            .unwrap();
        spec.check_keys = counted;
        spec.source["time_columns"] = json!({"customers": {"value": null},
            "orders": {"value": null}, "order_lines": {"value": "created_at"}});
        given
    }

    /// The shop as frames, its repeats counted where `counted`, and the
    /// warnings preparing them gave.
    fn graph(&self, counted: bool) -> (sdm_host::Attachment, Vec<Value>) {
        let mut cids: Vec<i64> = (0..200).collect();
        let mut genders: Vec<&str> = cids
            .iter()
            .map(|i| if i % 2 == 0 { "M" } else { "F" })
            .collect();
        if self.repeated {
            cids.push(41);
            genders.push("M");
        }
        let customers = RecordBatch::try_from_iter([
            ("cid", Arc::new(Int64Array::from(cids)) as ArrayRef),
            ("gender", Arc::new(StringArray::from(genders)) as ArrayRef),
        ])
        .unwrap();
        let orders = RecordBatch::try_from_iter([
            (
                "order_id",
                Arc::new(Int64Array::from_iter_values(0..10)) as ArrayRef,
            ),
            (
                "customer_id",
                Arc::new(Int64Array::from(Self::OWNERS.to_vec())) as ArrayRef,
            ),
        ])
        .unwrap();
        let day = 86_400_000_000_000_i64;
        let made = (0..10)
            .map(|i| 1_709_337_600_000_000_000 + i * day)
            .chain([1_704_067_200_000_000_000]);
        let lines = RecordBatch::try_from_iter([
            (
                "line_id",
                Arc::new(Int64Array::from_iter_values(0..11)) as ArrayRef,
            ),
            (
                "order_id",
                Arc::new(Int64Array::from_iter_values((0..10).chain([0]))) as ArrayRef,
            ),
            (
                "amount",
                Arc::new(Int64Array::from_iter_values((1..=10).chain([100]))) as ArrayRef,
            ),
            (
                "created_at",
                Arc::new(TimestampNanosecondArray::from_iter_values(made)) as ArrayRef,
            ),
        ])
        .unwrap();
        let repeats = usize::from(self.repeated).to_string();
        Frames::new(vec![("customers", customers), ("orders", orders), ("order_lines", lines)])
            .graph_warned(|schema| {
                for table in schema["tables"].as_array_mut().unwrap() {
                    let (key, time) = match table["name"].as_str().unwrap() {
                        "customers" => ("cid", None),
                        "orders" => ("order_id", None),
                        _ => ("line_id", Some("created_at")),
                    };
                    table["primary_key"] = json!([key]);
                    table["time_column"] = time.map_or(Value::Null, Value::from);
                    table["duplicate_keys"] = if !counted {
                        Value::Null
                    } else if key == "cid" {
                        json!({"t": "u64", "v": repeats})
                    } else {
                        json!({"t": "u64", "v": "0"})
                    };
                }
                schema["links"] = json!([
                    [{"table": "orders", "column": "customer_id"}, {"table": "customers", "column": "cid"}],
                    [{"table": "order_lines", "column": "order_id"}, {"table": "orders", "column": "order_id"}]
                ]);
                if let Some(inference) = schema.get_mut("inference") {
                    inference["links"] = json!([]);
                }
            })
    }

    /// The model input of [`CLIMBED`] for `F` and `M` at [`LATE_MARCH`] in
    /// memory (`frames`), on DuckDB or on SQLite, keys counted, as
    /// `{"payload"}`; and the summaries of the rows the run dropped.
    fn materialized(&self, on: &str) -> (Value, Vec<String>) {
        if on == "frames" {
            let call = json!({"candidate_prediction": null, "query": CLIMBED, "candidates": null,
                "anchor_time": {"t": "ts", "v": LATE_MARCH, "unit": "ns", "zone": null},
                "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
                "most_parts": null});
            let genders = RecordBatch::try_from_iter([(
                "gender",
                Arc::new(StringArray::from(vec!["F", "M"])) as ArrayRef,
            )])
            .unwrap();
            // Frames say the rows they drop as their graph is prepared.
            let (graph, mut said) = self.graph(true);
            let (payload, warnings) = frames::payload_warned(graph, &call, &genders);
            said.extend(warnings);
            return (json!({"payload": payload}), summaries(&said));
        }
        let mut given = self.case(true);
        let materialize = given.core.as_mut().unwrap().materialize.as_mut().unwrap();
        materialize.indices = vec![
            json!({"t": "utf8", "v": "F"}),
            json!({"t": "utf8", "v": "M"}),
        ];
        materialize.anchor_time = json!({"t": "ts", "v": LATE_MARCH, "unit": "ns", "zone": null});
        let observed = match on {
            "duckdb" => host::run(&given, &bases()),
            _ => host::run_sqlite(&given, &bases(), &repository()),
        }
        .unwrap();
        let materialized = observed
            .materialized
            .clone()
            .unwrap_or_else(|| panic!("{on}: not materialized: {:?}", observed.answer));
        (materialized, dropped(&observed))
    }

    /// The labels call of [`CLIMBED`] at [`MARCH`].
    fn call() -> Value {
        json!({"query": CLIMBED, "size": 100, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": MARCH, "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false})
    }

    /// The labels run of [`Self::call`] on DuckDB or, where `sqlite` names
    /// the repository, SQLite, keys counted where `counted`; and what the
    /// host saw.
    fn observed(
        &self,
        counted: bool,
        sqlite: Option<&std::path::Path>,
    ) -> (Result<RecordBatch, host::Answer>, Observed) {
        host::labels_observed_on(&self.case(counted), &bases(), sqlite, &Self::call()).unwrap()
    }

    /// The labels of [`CLIMBED`] at [`MARCH`] in memory (`frames`), on
    /// DuckDB or on SQLite, keys counted where `counted`: each gender and its
    /// sum, and the summaries of the rows the run dropped; or the refusal's
    /// code and the target it names.
    fn labels(&self, on: &str, counted: bool) -> Result<Labelled, Refused> {
        let (rows, warnings) = match on {
            "frames" => {
                // Frames say the rows they drop as their graph is prepared.
                let (graph, mut said) = self.graph(counted);
                match frames::labels_warned(graph, &Self::call()) {
                    Ok((rows, warnings)) => {
                        said.extend(warnings);
                        (rows, said)
                    }
                    Err(error) => {
                        let error = serde_json::to_value(&error).unwrap();
                        return Err((
                            error["code"].as_str().unwrap().to_owned(),
                            error["fields"]["target"]["v"]
                                .as_str()
                                .unwrap_or_default()
                                .to_owned(),
                        ));
                    }
                }
            }
            source => {
                let sqlite = (source == "sqlite").then(repository);
                let (rows, observed) = self.observed(counted, sqlite.as_deref());
                match rows {
                    Ok(rows) => (rows, observed.warnings),
                    Err(host::Answer::Error { code, fields, .. }) => {
                        return Err((code, fields.get("target").cloned().unwrap_or_default()));
                    }
                    Err(other) => panic!("{source}: {other:?}"),
                }
            }
        };
        let entities = rows.column(0).as_string::<i32>();
        let targets = rows.column(2);
        let target = |row: usize| match targets.data_type() {
            DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
            DataType::Float64 => targets.as_primitive::<Float64Type>().value(row),
            DataType::Int64 => targets.as_primitive::<Int64Type>().value(row) as f64,
            other => panic!("a sum as {other}"),
        };
        let mut labels: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| (entities.value(row).to_owned(), target(row)))
            .collect();
        labels.sort_by(|a, b| a.0.cmp(&b.0));
        Ok((labels, summaries(&warnings)))
    }
}

/// The summaries of the rows `warnings` say were dropped.
fn summaries(warnings: &[Value]) -> Vec<String> {
    warnings
        .iter()
        .filter_map(|w| w["fields"].get("summary"))
        .map(|summary| summary["v"].as_str().unwrap_or_default().to_owned())
        .collect()
}

/// For each line of customer 41's orders the payload's `part` sends (its
/// amounts 1, 2, 3 and 100), the genders of the customer rows its order
/// names. A link names a row by its node where the payload numbers rows,
/// as a source's does, or by its key within its example, as frames' does.
fn owners_of_41(materialized: &Value, part: &str) -> Vec<Vec<String>> {
    let table = |name: &str| rows_in(&materialized["payload"][part]["related_tables"][name]);
    let (lines, orders, customers) = (table("order_lines"), table("orders"), table("customers"));
    let named = |rows: &[serde_json::Map<String, Value>],
                 key: &str,
                 of: &serde_json::Map<String, Value>,
                 link: &str| {
        rows.iter()
            .filter(|row| match row.get("__node_id") {
                Some(node) => text(node) == text(&of[link]),
                None => {
                    text(&row[key]) == text(&of[link])
                        && text(&row["instance_id"]) == text(&of["instance_id"])
                }
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    lines
        .iter()
        .filter(|line| ["1", "2", "3", "100"].contains(&text(&line["amount"]).as_str()))
        .map(|line| {
            named(&orders, "order_id", line, "order_id")
                .iter()
                .flat_map(|order| named(&customers, "cid", order, "customer_id"))
                .map(|customer| text(&customer["gender"]))
                .collect()
        })
        .collect()
}

/// The payload's rows of `table` in `part` dated after their example's
/// anchor, by their `time` column.
fn after_anchor(materialized: &Value, part: &str, table: &str, time: &str) -> usize {
    let anchors: BTreeMap<String, String> =
        rows_in(&materialized["payload"][part]["instance_table"])
            .iter()
            .map(|row| (text(&row["instance_id"]), text(&row["__kumo_anchor_time"])))
            .collect();
    rows_in(&materialized["payload"][part]["related_tables"][table])
        .iter()
        .filter(|row| text(&row[time]) > anchors[&text(&row["instance_id"])])
        .count()
}

/// A route climbing through a table whose key repeats, with the repeats
/// counted, keeps each key's first row, as a shorter route does, and says
/// the row it drops: in memory, on DuckDB and on SQLite alike.
///
/// Assumptions:
/// - [`Climbing`] with customer 41 repeated, keys counted.
/// - By hand, the lines made in the 30 days after 2024-03-01 are lines 0
///   to 9. Customer 41 keeps its first row, `F`. `F` sums orders 0 to 2
///   (customer 41: 1 + 2 + 3) and 5 and 6 (customer 3: 6 + 7), so 19; `M`
///   sums orders 3 and 4 (customer 2: 4 + 5) and 7 to 9 (customer 4:
///   8 + 9 + 10), so 36. Counting 41's second row too would make `M` 42.
#[test]
fn a_route_climbing_through_a_repeated_key_keeps_each_key_s_first_row() {
    let shop = Climbing { repeated: true };
    for on in ["frames", "duckdb", "sqlite"] {
        assert_eq!(
            shop.labels(on, true),
            Ok((
                vec![("F".to_owned(), 19.0), ("M".to_owned(), 36.0)],
                vec![
                    "[customers: 1 of 201 rows dropped (1 with a repeated primary key)]".to_owned()
                ]
            )),
            "{on}"
        );
    }
}

/// With its repeats not counted, a route climbing through a table whose key
/// repeats is refused as before, naming the key: in memory, on DuckDB and
/// on SQLite alike.
///
/// Assumptions:
/// - [`Climbing`] with customer 41 repeated, keys not counted.
#[test]
fn with_no_count_of_repeats_a_route_climbing_through_a_repeated_key_is_refused() {
    let shop = Climbing { repeated: true };
    for on in ["frames", "duckdb", "sqlite"] {
        assert_eq!(
            shop.labels(on, false),
            Err(("INVALID_REQUEST".to_owned(), "customers.cid".to_owned())),
            "{on}"
        );
    }
}

/// Each fetch's kind, in order.
fn kinds(observed: &Observed) -> Vec<&str> {
    observed
        .fetches
        .iter()
        .map(|f| f["request"]["request"].as_str().unwrap())
        .collect()
}

/// On a source, a route climbing through a table whose key repeats nowhere
/// is summed in one statement, as before.
///
/// Assumptions:
/// - [`Climbing`] with no repeated customer, keys counted, on DuckDB, which
///   sums whole numbers along a route itself.
/// - By hand, as in
///   [`a_route_climbing_through_a_repeated_key_keeps_each_key_s_first_row`]:
///   customer 41's one row is `F`, so `F` 19 and `M` 36.
#[test]
fn a_route_climbing_through_a_key_that_repeats_nowhere_is_summed_in_one_statement() {
    let shop = Climbing { repeated: false };
    assert_eq!(
        shop.labels("duckdb", true),
        Ok((vec![("F".to_owned(), 19.0), ("M".to_owned(), 36.0)], vec![]))
    );
    let (_, observed) = shop.observed(true, None);
    assert!(kinds(&observed).contains(&"path_totals"));
    assert!(!kinds(&observed).contains(&"neighbors"));
}

/// On a source, a route climbing through a table whose counted key repeats
/// is read a step at a time, its later rows left out of every read.
///
/// Assumptions:
/// - [`Climbing`] with customer 41 repeated, keys counted, on DuckDB.
#[test]
fn a_route_climbing_through_a_repeated_key_is_read_a_step_at_a_time() {
    let (_, observed) = Climbing { repeated: true }.observed(true, None);
    assert!(!kinds(&observed).contains(&"path_totals"));
    assert!(kinds(&observed).contains(&"neighbors"));
}

/// The model input of a route climbing through a table whose counted key
/// repeats holds each key's first row, labels its examples by the same
/// rows, says the row dropped, and holds no row dated after its example's
/// anchor: in memory, on DuckDB and on SQLite alike.
///
/// Assumptions:
/// - [`Climbing`] with customer 41 repeated, keys counted, materialized for
///   `F` and `M` at 2024-03-20, whose context examples are at 2024-02-19
///   and 2024-01-20.
/// - By hand: the 30 days after 2024-02-19 hold lines 0 to 9, so `F` 19
///   and `M` 36, as in
///   [`a_route_climbing_through_a_repeated_key_keeps_each_key_s_first_row`];
///   the 30 days after 2024-01-20 hold no line, so 0 each.
/// - Customer 41's lines (amounts 1, 2, 3, and 100 on 2024-01-01) each
///   reach, through their order, one customer row: its first, `F`.
#[test]
fn the_model_input_of_a_route_climbing_through_a_repeated_key_holds_its_first_row() {
    let shop = Climbing { repeated: true };
    for on in ["frames", "duckdb", "sqlite"] {
        let (materialized, dropped) = shop.materialized(on);
        let labels: Vec<(String, String, f64)> = context_examples(&materialized)
            .into_iter()
            .map(|(gender, anchor, label)| (text(&gender), anchor[..10].to_owned(), label))
            .collect();
        assert_eq!(
            labels,
            [
                ("M".to_owned(), "2024-02-19".to_owned(), 36.0),
                ("F".to_owned(), "2024-02-19".to_owned(), 19.0),
                ("F".to_owned(), "2024-01-20".to_owned(), 0.0),
                ("M".to_owned(), "2024-01-20".to_owned(), 0.0)
            ],
            "{on}"
        );
        let owners: Vec<Vec<String>> = ["context", "predict"]
            .iter()
            .flat_map(|part| owners_of_41(&materialized, part))
            .collect();
        assert!(!owners.is_empty(), "{on}");
        assert!(
            owners.iter().all(|genders| genders == &["F"]),
            "{on}: {owners:?}"
        );
        assert_eq!(
            dropped,
            ["[customers: 1 of 201 rows dropped (1 with a repeated primary key)]"],
            "{on}"
        );
        for part in ["context", "predict"] {
            assert_eq!(
                after_anchor(&materialized, part, "order_lines", "created_at"),
                0,
                "{on} {part}"
            );
        }
    }
}

/// Each customer's spending on order lines in the 30 days after an anchor,
/// each line dated by its order.
const DATED_LINES: &str = "PREDICT SUM(orders.cid -> orders.oid -> lines.oid -> lines.amount, \
     0, 30, days ON lines.oid -> orders.oid -> orders.at) FOR EACH customers.cid";

/// [`DATED_LINES`] for each gender.
const DATED_LINES_BY_GENDER: &str = "PREDICT SUM(orders.cid -> orders.oid -> lines.oid -> \
     lines.amount, 0, 30, days ON lines.oid -> orders.oid -> orders.at) FOR EACH customers.gender";

/// A shop whose order lines hold no date of their own, each dated by its
/// order: customers 0 and 2 `M`, 1 `F`; order 1 of customer 0 on
/// 2024-03-05, 2 of customer 1 on 2024-03-06, 3 of customer 2 on
/// 2023-06-01; lines keyed by order and line number: (1, 1) of 5.0,
/// (2, 1) of 3.0, (3, 1) to (3, 100) of 0.0, then a second row of (1, 1),
/// of 500.0. So one row in 103 repeats a key.
struct LinesDated {
    query: &'static str,
}

impl LinesDated {
    fn sql() -> Vec<String> {
        vec![
            "CREATE TABLE customers AS SELECT * FROM (VALUES (0::BIGINT, 'M'), (1, 'F'), \
             (2, 'M')) t(cid, gender)"
                .to_owned(),
            "CREATE TABLE orders AS SELECT oid, cid, placed AS at FROM (VALUES (1::BIGINT, \
             0::BIGINT, TIMESTAMP '2024-03-05'), (2, 1, TIMESTAMP '2024-03-06'), (3, 2, \
             TIMESTAMP '2023-06-01')) t(oid, cid, placed)"
                .to_owned(),
            "CREATE TABLE lines AS SELECT * FROM (VALUES (1::BIGINT, 1::BIGINT, 5.0::DOUBLE), \
             (2, 1, 3.0)) t(oid, line_no, amount)"
                .to_owned(),
            "INSERT INTO lines SELECT 3, i, 0.0 FROM range(1, 101) t(i)".to_owned(),
            "INSERT INTO lines VALUES (1, 1, 500.0)".to_owned(),
        ]
    }

    /// The shop on a source, keys counted.
    fn case(&self) -> Case {
        let mut given = asked(
            Self::sql(),
            json!({"customers": {"value": ["cid"]}, "orders": {"value": ["oid"]},
                "lines": {"value": ["oid", "line_no"]}}),
            Self::links(),
            self.query,
            &[],
        );
        given
            .core
            .as_mut()
            .unwrap()
            .describe_source
            .as_mut()
            .unwrap()
            .source["time_columns"] = json!({"customers": {"value": null},
            "orders": {"value": "at"}, "lines": {"value": null}});
        given
    }

    fn links() -> Value {
        json!([
            [{"table": "orders", "column": "cid"}, {"table": "customers", "column": "cid"}],
            [{"table": "lines", "column": "oid"}, {"table": "orders", "column": "oid"}]
        ])
    }

    /// The labels call of the query at [`MARCH`].
    fn call(&self) -> Value {
        json!({"query": self.query, "size": 100, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": MARCH, "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false})
    }

    /// The shop in the minimal non-SQL provider: answering what it
    /// declares itself (`pushed`), or reading by scans alone, the core's
    /// in-memory fallback answering the rest.
    fn memory(&self, pushed: bool) -> Memory {
        let mut memory = host::memory_of(&self.case(), &bases()).unwrap();
        if !pushed {
            let mut declared = Memory::capabilities();
            declared.optional = Default::default();
            declared.fallback = Some(FallbackLimits {
                max_rows: 1_000_000,
                max_bytes: 1 << 30,
            });
            memory.declared = Some(declared);
        }
        memory
    }

    /// The labels of the query at [`MARCH`] in memory (`frames`), on DuckDB,
    /// on SQLite, or on the minimal non-SQL provider (`custom pushed`,
    /// `custom scans`): each entity and its sum; and the summaries of the
    /// rows the run said it dropped.
    fn labels(&self, on: &str) -> Labelled {
        let (rows, warnings) = match on {
            "frames" => {
                let memory = self.memory(true);
                let tables = ["customers", "orders", "lines"].map(|name| {
                    let rows = memory.tables.iter().find(|t| t.name == name).unwrap();
                    (name, rows.rows.clone())
                });
                // Frames say the rows they drop as their graph is prepared.
                let (graph, mut said) = Frames::new(tables.to_vec()).graph_warned(|schema| {
                    for table in schema["tables"].as_array_mut().unwrap() {
                        let (key, time) = match table["name"].as_str().unwrap() {
                            "customers" => (json!(["cid"]), Value::Null),
                            "orders" => (json!(["oid"]), json!("at")),
                            _ => (json!(["oid", "line_no"]), Value::Null),
                        };
                        table["primary_key"] = key;
                        table["time_column"] = time;
                    }
                    schema["links"] = Self::links();
                    if let Some(inference) = schema.get_mut("inference") {
                        inference["links"] = json!([]);
                    }
                });
                let (rows, warnings) = frames::labels_warned(graph, &self.call())
                    .unwrap_or_else(|error| panic!("frames: no labels: {error:?}"));
                said.extend(warnings);
                (rows, said)
            }
            source => {
                let (rows, observed) = match source {
                    "duckdb" => {
                        host::labels_observed_on(&self.case(), &bases(), None, &self.call())
                    }
                    "sqlite" => host::labels_observed_on(
                        &self.case(),
                        &bases(),
                        Some(&repository()),
                        &self.call(),
                    ),
                    custom => host::labels_observed_on_memory(
                        &self.case(),
                        &self.memory(custom == "custom pushed"),
                        &layer::root(),
                        &self.call(),
                    ),
                }
                .unwrap();
                let rows = rows.unwrap_or_else(|answer| panic!("{on}: no labels: {answer:?}"));
                (rows, observed.warnings)
            }
        };
        let (entities, targets) = (rows.column(0), rows.column(2));
        let entity = |row: usize| match entities.data_type() {
            DataType::Int64 => entities.as_primitive::<Int64Type>().value(row).to_string(),
            _ => entities.as_string::<i32>().value(row).to_owned(),
        };
        let target = |row: usize| match targets.data_type() {
            DataType::Float32 => f64::from(targets.as_primitive::<Float32Type>().value(row)),
            DataType::Float64 => targets.as_primitive::<Float64Type>().value(row),
            other => panic!("{on}: a sum as {other}"),
        };
        let mut labels: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| (entity(row), target(row)))
            .collect();
        labels.sort_by(|a, b| a.0.cmp(&b.0));
        (labels, summaries(&warnings))
    }
}

/// What every route says of [`LinesDated`]'s lines.
const LINES_DROPPED: &str = "[lines: 1 of 103 rows dropped (1 with a repeated primary key)]";

/// Every route [`LinesDated`] is asked on.
const LINES_DATED_ON: [&str; 5] = [
    "frames",
    "duckdb",
    "sqlite",
    "custom pushed",
    "custom scans",
];

/// A sum over a table dated through links, whose key repeats with its
/// repeats counted, counts each key's first row only and says the row it
/// drops, on every route.
///
/// Assumptions:
/// - [`LinesDated`]: line (1, 1)'s first row, 5.0, is written first.
/// - By hand, the lines whose order is placed in the 30 days after
///   2024-03-01 are (1, 1) of customer 0 and (2, 1) of customer 1; customer
///   2's order is earlier. So 5.0, 3.0 and 0.0; counting (1, 1)'s second
///   row too would make customer 0 505.0.
#[test]
fn a_sum_over_a_table_dated_through_links_counts_a_repeated_key_s_first_row_only() {
    let shop = LinesDated { query: DATED_LINES };
    for on in LINES_DATED_ON {
        assert_eq!(
            shop.labels(on),
            (
                vec![
                    ("0".to_owned(), 5.0),
                    ("1".to_owned(), 3.0),
                    ("2".to_owned(), 0.0)
                ],
                vec![LINES_DROPPED.to_owned()]
            ),
            "{on}"
        );
    }
}

/// [`a_sum_over_a_table_dated_through_links_counts_a_repeated_key_s_first_row_only`]
/// for each gender.
///
/// Assumptions:
/// - [`LinesDated`] by gender: `M` holds customers 0 and 2, `F` customer 1.
/// - By hand: `M` 5.0 + 0.0, `F` 3.0; counting (1, 1)'s second row too
///   would make `M` 505.0.
#[test]
fn a_group_s_sum_over_a_table_dated_through_links_counts_a_repeated_key_s_first_row_only() {
    let shop = LinesDated {
        query: DATED_LINES_BY_GENDER,
    };
    for on in LINES_DATED_ON {
        assert_eq!(
            shop.labels(on),
            (
                vec![("F".to_owned(), 3.0), ("M".to_owned(), 5.0)],
                vec![LINES_DROPPED.to_owned()]
            ),
            "{on}"
        );
    }
}
