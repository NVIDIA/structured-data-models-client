// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link to a column declared unique, read by DuckDB's SQL and by the
//! minimal non-SQL provider (`sdm_testkit::memory`): each example's label
//! joins on the link's own columns, and the model input reaches the rows
//! the link names.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Observed};
use sdm_testkit::layer;
use serde_json::{Value, json};

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn bases() -> bases::Bases {
    bases::load(&repository().join("contract/bases.yaml")).unwrap()
}

/// Products, each keyed by `product_key` with a unique `product_code`, as
/// `(key, code)`.
const PRODUCTS: [(i64, i64); 4] = [(1, 101), (2, 102), (3, 103), (4, 104)];

/// Sales, as `(key, product code, amount, day)`, days counted from the
/// anchor, 2024-03-01.
const SALES: [(i64, i64, f64, i64); 11] = [
    (10, 101, 5.0, 2),
    (11, 102, 4.0, 10),
    (12, 101, 6.0, 20),
    (13, 103, 8.0, 40),
    (14, 104, 1.0, -5),
    (15, 102, 2.0, 25),
    (16, 103, 3.0, -50),
    (17, 104, 9.0, -70),
    (18, 101, 7.0, -10),
    (19, 102, 3.0, -40),
    (20, 101, 2.0, -100),
];

/// `base.binary`, its tables replaced by products and sales, sales linked
/// to the products' unique code, asked each product's sales in the 30
/// days after an anchor for products 1 and 2.
fn sold() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let products: Vec<String> = PRODUCTS
        .iter()
        .map(|(key, code)| format!("({key}, {code})"))
        .collect();
    let sales: Vec<String> = SALES
        .iter()
        .map(|(key, code, amount, day)| {
            format!("({key}, {code}, {amount}, TIMESTAMP '2024-03-01' + INTERVAL ({day}) DAY)")
        })
        .collect();
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE products (product_key BIGINT, product_code BIGINT)".into(),
        format!("INSERT INTO products VALUES {}", products.join(", ")),
        "CREATE TABLE sales (sale_key BIGINT, product_code BIGINT, amount DOUBLE, sold_at \
         TIMESTAMP)"
            .into(),
        format!("INSERT INTO sales VALUES {}", sales.join(", ")),
    ]);
    given.input.pql = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH products.product_key".into();
    let core = given.core.as_mut().unwrap();
    let link = |child: &str, parent: &str, column: &str| json!([{"table": child, "column": column}, {"table": parent, "column": column}]);
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "products": {"value": ["product_key"]},
            "sales": {"value": ["sale_key"]}
        },
        "time_columns": {"products": {"value": null}, "sales": {"value": "sold_at"}},
        "unique_columns": {"products": {"value": ["product_code"]}},
        "relationships": [link("sales", "products", "product_code")]
    });
    let indices = vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    core.materialize.as_mut().unwrap().indices = indices;
    given
}

/// Each context example of a run's payload, as `(product, anchor, label)`,
/// sorted.
fn context_labels(observed: &Observed) -> Vec<(i64, String, f64)> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    let examples = &materialized["payload"]["context"]["instance_table"];
    let at = |name: &str| {
        examples["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == name)
            .unwrap()
    };
    let number = |cell: &Value| cell["number"].as_str().unwrap().parse::<f64>().unwrap();
    let (entity, anchor, target) = (
        at("__kumo_entity_ref_0"),
        at("__kumo_anchor_time"),
        at("TARGET"),
    );
    let mut labels: Vec<(i64, String, f64)> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                number(&row[entity]) as i64,
                row[anchor].as_str().unwrap().to_owned(),
                number(&row[target]),
            )
        })
        .collect();
    labels.sort_by(|a, b| a.partial_cmp(b).unwrap());
    labels
}

/// The day an anchor the payload writes falls on, counted from 2024-03-01.
fn day(anchor: &str) -> i64 {
    let calendar = sdm_testkit::duck::open().unwrap();
    calendar
        .query_row(
            "SELECT date_diff('day', DATE '2024-03-01', CAST(? AS TIMESTAMP))",
            [anchor],
            |row| row.get(0),
        )
        .unwrap()
}

/// Each example's label is the sum of its product's sales, by the link to
/// the product's unique code, in the 30 days after the example's anchor,
/// on SQL and on a custom source alike.
///
/// Assumptions:
/// - Sales name products only by code; no code equals a product's key.
/// - The context holds every product at anchors before the prediction
///   anchor; by hand, at -30 product 1 has 7.0 (sale 18, day -10) and
///   product 4 1.0 (sale 14, day -5), and at -60 products 2 and 3 have 3.0
///   each (sales 19, day -40, and 16, day -50).
/// - The expected label is computed here from `SALES`, independently of
///   the core: amounts of sales naming the product's code dated after the
///   anchor and at most 30 days after it.
#[test]
fn labels_join_on_the_unique_column_on_sql_and_a_custom_source() {
    let bases = bases();
    let given = sold();
    let on_duckdb = host::run(&given, &bases).unwrap();
    let swapped = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (provider, observed) in [("duckdb", &on_duckdb), ("memory", &swapped)] {
        labels_match_sales(provider, observed);
    }
}

/// Checks each context example's label against `SALES`: the amounts of
/// sales naming the product's code dated after the example's anchor and at
/// most 30 days after it.
fn labels_match_sales(provider: &str, observed: &Observed) {
    let labels = context_labels(observed);
    assert!(!labels.is_empty(), "{provider}: no context examples");
    for (product, anchor, label) in labels {
        let code = PRODUCTS.iter().find(|(key, _)| *key == product).unwrap().1;
        let from = day(&anchor);
        let expected: f64 = SALES
            .iter()
            .filter(|(_, sold, _, at)| *sold == code && *at > from && *at <= from + 30)
            .map(|(_, _, amount, _)| amount)
            .sum();
        assert_eq!(label, expected, "{provider}: product {product} at {anchor}");
    }
}

/// Each predicted product's sales in its model input, as
/// `(product, sale key)`, sorted: each sale known by its day, which no two
/// sales share (the payload numbers rows in place of their key).
fn predicted_sales(observed: &Observed) -> Vec<(i64, i64)> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    let predict = &materialized["payload"]["predict"];
    let at = |rows: &Value, name: &str| {
        rows["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == name)
            .unwrap()
    };
    let number = |cell: &Value| cell["number"].as_str().unwrap().parse::<i64>().unwrap();
    let examples = &predict["instance_table"];
    let (example, entity) = (
        at(examples, "instance_id"),
        at(examples, "__kumo_entity_ref_0"),
    );
    let product_of: std::collections::BTreeMap<i64, i64> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (number(&row[example]), number(&row[entity])))
        .collect();
    let sales = &predict["related_tables"]["sales"];
    let (instance, sold_at) = (at(sales, "instance_id"), at(sales, "sold_at"));
    let sale_on = |anchor: &Value| {
        let on = day(anchor.as_str().unwrap());
        SALES.iter().find(|sale| sale.3 == on).unwrap().0
    };
    let mut found: Vec<(i64, i64)> = sales["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (product_of[&number(&row[instance])], sale_on(&row[sold_at])))
        .collect();
    found.sort_unstable();
    found
}

/// Each predicted product's model input holds the sales whose link names
/// its unique code and that are dated before the anchor, on SQL and on a
/// custom source alike.
///
/// Assumptions:
/// - Products 1 (code 101) and 2 (code 102) are predicted at the anchor.
/// - By hand: sales 18 (day -10) and 20 (day -100) name code 101, and
///   sale 19 (day -40) names 102; every other sale of those codes falls
///   after the anchor.
#[test]
fn the_model_input_reaches_the_rows_a_unique_link_names() {
    let bases = bases();
    let given = sold();
    let on_duckdb = host::run(&given, &bases).unwrap();
    let swapped = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (provider, observed) in [("duckdb", &on_duckdb), ("memory", &swapped)] {
        assert_eq!(
            predicted_sales(observed),
            [(1, 18), (1, 20), (2, 19)],
            "{provider}"
        );
    }
}

/// A value a link to a unique column points at, held by more than one row,
/// stops the run on SQL and on a custom source alike, naming the column.
///
/// Assumptions:
/// - Product 5 holds code 102, as product 2 does.
#[test]
fn a_repeated_unique_value_stops_the_run_naming_the_column() {
    let bases = bases();
    let mut given = sold();
    given
        .input
        .setup
        .get_or_insert_with(Vec::new)
        .push("INSERT INTO products VALUES (5, 102)".into());
    let on_duckdb = host::run(&given, &bases).unwrap();
    let swapped = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (provider, observed) in [("duckdb", &on_duckdb), ("memory", &swapped)] {
        let host::Answer::Error { fields, .. } = &observed.answer else {
            panic!("{provider}: not refused: {:?}", observed.answer)
        };
        // The answer keeps a refusal's text fields: the column it names.
        assert_eq!(
            fields.get("target").map(String::as_str),
            Some("products.product_code"),
            "{provider}: {fields:?}"
        );
    }
}

/// A link's empty and unmatched values are reported, counted, for the link
/// the route follows, on SQL and on a custom source alike, and the rows
/// holding them count for no entity.
///
/// Assumptions:
/// - Sale 21 names no code and sale 22 names code 999, which no product
///   holds; both fall two days before the anchor, inside the context's
///   latest window.
/// - The labels are those of `SALES` alone ([`labels_match_sales`]).
#[test]
fn empty_and_unmatched_link_values_are_reported_per_link() {
    let bases = bases();
    let mut given = sold();
    given.input.setup.get_or_insert_with(Vec::new).push(
        "INSERT INTO sales VALUES (21, NULL, 50.0, TIMESTAMP '2024-02-28'), (22, 999, 60.0, \
         TIMESTAMP '2024-02-28')"
            .into(),
    );
    let on_duckdb = host::run(&given, &bases).unwrap();
    let swapped = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (provider, observed) in [("duckdb", &on_duckdb), ("memory", &swapped)] {
        // Each field is written `{"t": type, "v": value}`.
        let field = |warning: &Value, name: &str| warning["fields"][name]["v"].clone();
        let reported: Vec<[Value; 4]> = observed
            .warnings
            .iter()
            .filter(|w| field(w, "source") == "sales.product_code")
            .map(|w| {
                [
                    field(w, "source"),
                    field(w, "target"),
                    field(w, "missing"),
                    field(w, "unmatched"),
                ]
            })
            .collect();
        assert_eq!(
            reported,
            [[
                json!("sales.product_code"),
                json!("products.product_code"),
                json!("1"),
                json!("1")
            ]],
            "{provider}: {:?}",
            observed.warnings
        );
        labels_match_sales(provider, observed);
    }
}

/// The model input names a link to a unique column by that column: the
/// relationship points at it, it is an ID, and each linked row keeps the
/// code it names, on SQL and on a custom source alike.
///
/// Assumptions:
/// - Sales name products only by code; products 1 and 2 are predicted.
/// - By hand: the predicted rows are sales 18 and 20 (code 101) and 19
///   (code 102).
#[test]
fn the_model_input_names_the_unique_column() {
    let bases = bases();
    let given = sold();
    let on_duckdb = host::run(&given, &bases).unwrap();
    let swapped = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (provider, observed) in [("duckdb", &on_duckdb), ("memory", &swapped)] {
        let payload = &observed.materialized.as_ref().expect("materialized")["payload"];
        let schema = &payload["schema"];
        assert!(
            schema["relationships"].as_array().unwrap().contains(
                &json!({"source_table": "sales", "source_columns": ["product_code"],
                    "target_table": "products", "target_columns": ["product_code"]})
            ),
            "{provider}: {}",
            schema["relationships"]
        );
        assert_eq!(
            schema["related_tables"]["products"]["columns"]["product_code"]["stype"], "ID",
            "{provider}"
        );
        let sales = &payload["predict"]["related_tables"]["sales"];
        let at = sales["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == "product_code")
            .unwrap();
        let mut codes: Vec<i64> = sales["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row[at]["number"].as_str().unwrap().parse().unwrap())
            .collect();
        codes.sort_unstable();
        assert_eq!(codes, [101, 101, 102], "{provider}");
    }
}
