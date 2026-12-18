// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The notice that the predicted column is hidden from the model with the
//! link it holds: given once a run, in the decided words, on DuckDB,
//! SQLite, the minimal non-SQL provider and frames; not given when the
//! predicted column holds no link.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::{Sentence, wording};
use sdm_testkit::case::{self, Case, Until, Written};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/frames.rs"]
mod frames;

/// The decided text, for `PREDICT Products.CategoryKey`.
const SAID: &str = "You are predicting Products.CategoryKey. The model is not shown that \
                    column, because it holds the answer. For the same reason it cannot follow \
                    the link from Products to Categories, so these predictions do not use data \
                    from Categories through that link.";

const CATEGORY: &str = "PREDICT Products.CategoryKey FOR EACH Products.ProductKey";
const PRICE: &str = "PREDICT Products.Price FOR EACH Products.ProductKey";

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Each `TARGET_HIDDEN` warning among `warnings`, its template filled with
/// its fields as a host fills a `{name}`: the field as its text.
fn hidden(warnings: &[Value]) -> Vec<String> {
    warnings
        .iter()
        .filter(|w| w["code"] == "TARGET_HIDDEN")
        .map(|w| {
            let mut text = wording::template(Sentence::TargetHidden).text.to_owned();
            for (name, value) in w["fields"].as_object().unwrap() {
                text = text.replace(&format!("{{{name}}}"), value["v"].as_str().unwrap());
            }
            text
        })
        .collect()
}

/// `base.binary`'s tables replaced by 30 products, each in category
/// `i % 3 + 1`, and the three categories, products linked to categories by
/// `CategoryKey`; asked `pql` for products 23, 24 and 25, one a call,
/// through `materialize`.
fn catalog(pql: &str) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE Categories AS SELECT i::BIGINT AS CategoryKey, ['a', 'b', 'c'][i] AS \
         Name FROM range(1, 4) t(i)"
            .into(),
        "CREATE TABLE Products AS SELECT i::BIGINT AS ProductKey, (i % 3 + 1)::BIGINT AS \
         CategoryKey, (10 + i)::DOUBLE AS Price FROM range(0, 30) t(i)"
            .into(),
    ]);
    given.input.pql = pql.into();
    given.input.materialize.rows_per_call = Some(Written("1".into()));
    given.until = Until::Materialize;
    let core = given.core.as_mut().unwrap();
    core.predict = None;
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "Products": {"value": ["ProductKey"]},
            "Categories": {"value": ["CategoryKey"]}
        },
        "time_columns": {"Products": {"value": null}, "Categories": {"value": null}},
        "relationships": [[
            {"table": "Products", "column": "CategoryKey"},
            {"table": "Categories", "column": "CategoryKey"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices = [23, 24, 25]
        .map(|key| json!({"t": "i64", "v": key.to_string()}))
        .to_vec();
    given
}

/// The same tables as frames, asked `pql` for products 23, 24 and 25: the
/// warnings it gave.
fn on_frames(pql: &str) -> Vec<Value> {
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let products = batch(
        vec![
            Field::new("ProductKey", DataType::Int64, true),
            Field::new("CategoryKey", DataType::Int64, true),
            Field::new("Price", DataType::Float64, true),
        ],
        vec![
            Arc::new(Int64Array::from((0..30).collect::<Vec<i64>>())),
            Arc::new(Int64Array::from(
                (0..30).map(|i| i % 3 + 1).collect::<Vec<i64>>(),
            )),
            Arc::new(Float64Array::from(
                (0..30).map(|i| 10.0 + f64::from(i)).collect::<Vec<_>>(),
            )),
        ],
    );
    let categories = batch(
        vec![
            Field::new("CategoryKey", DataType::Int64, true),
            Field::new("Name", DataType::Utf8, true),
        ],
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["a", "b", "c"])),
        ],
    );
    let tables = [
        frames::Frame {
            name: "Products",
            rows: products,
            key: "ProductKey",
            time: None,
        },
        frames::Frame {
            name: "Categories",
            rows: categories,
            key: "CategoryKey",
            time: None,
        },
    ];
    let links = json!([[
        {"table": "Products", "column": "CategoryKey"},
        {"table": "Categories", "column": "CategoryKey"}
    ]]);
    let indices = batch(
        vec![Field::new("ProductKey", DataType::Int64, true)],
        vec![Arc::new(Int64Array::from(vec![23, 24, 25]))],
    );
    let (warnings, outcome) = frames::materialize(&tables, links, pql, &indices, Value::Null);
    assert!(outcome.is_ok(), "{outcome:?}");
    warnings
}

/// Predicting a column that holds a link says once, in the decided words,
/// that the model is shown neither the column nor what the link leads to,
/// on every source.
///
/// Assumptions:
/// - `Products.CategoryKey` holds the link to `Categories`, which is
///   dropped from what the model is given.
/// - Three products are asked one a call: three calls, one run.
#[test]
fn predicting_a_link_says_once_what_the_model_is_not_shown() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = catalog(CATEGORY);
    let duckdb = host::run(&given, &bases).unwrap();
    let sqlite = host::run_sqlite(&given, &bases, &repository()).unwrap();
    let memory = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (source, observed) in [
        ("duckdb", &duckdb),
        ("sqlite", &sqlite),
        ("memory", &memory),
    ] {
        let host::Answer::Materialized(state) = &observed.answer else {
            panic!("{source}: {:?}", observed.answer)
        };
        // The first of the three calls scores one product.
        let scored = &state["payload"]["predict"]["instance_table"]["rows"];
        assert_eq!(scored.as_array().map(Vec::len), Some(1), "{source}");
    }

    for (source, warnings) in [
        ("frames", on_frames(CATEGORY)),
        ("duckdb", duckdb.warnings),
        ("sqlite", sqlite.warnings),
        ("memory", memory.warnings),
    ] {
        assert_eq!(hidden(&warnings), [SAID], "{source}: {warnings:?}");
    }
}

/// Predicting one column of a link of several columns says so of that
/// link, naming the column predicted.
///
/// Assumptions:
/// - Users are keyed by `(user_id, region)`, and each order names its
///   user by both, a foreign key the catalog declares, so
///   `orders.region` is one column of the link from orders to users.
#[test]
fn predicting_a_column_of_a_link_of_several_says_so_of_that_link() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let path = repository().join("contract/cases/s1/rule.composite-foreign-key-declared.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.pql = "PREDICT orders.region FOR EACH orders.order_id".into();
    given.until = Until::Materialize;
    let core = given.core.as_mut().unwrap();
    core.predict = None;
    core.materialize.as_mut().unwrap().indices = [78, 79]
        .map(|key| json!({"t": "i64", "v": key.to_string()}))
        .to_vec();

    let duckdb = host::run(&given, &bases).unwrap();

    assert!(
        matches!(duckdb.answer, host::Answer::Materialized(_)),
        "{:?}",
        duckdb.answer
    );
    assert_eq!(
        hidden(&duckdb.warnings),
        [
            "You are predicting orders.region. The model is not shown that column, because it \
             holds the answer. For the same reason it cannot follow the link from orders to \
             users, so these predictions do not use data from users through that link."
        ]
    );
}

/// Predicting a column that holds no link says nothing of it.
///
/// Assumptions:
/// - `Products.Price` is a number no link holds.
#[test]
fn predicting_a_column_that_holds_no_link_says_nothing_of_it() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let duckdb = host::run(&catalog(PRICE), &bases).unwrap();
    assert!(
        matches!(duckdb.answer, host::Answer::Materialized(_)),
        "{:?}",
        duckdb.answer
    );

    for (source, warnings) in [("frames", on_frames(PRICE)), ("duckdb", duckdb.warnings)] {
        assert_eq!(
            hidden(&warnings),
            Vec::<String>::new(),
            "{source}: {warnings:?}"
        );
    }
}
