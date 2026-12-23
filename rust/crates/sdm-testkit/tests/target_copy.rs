// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The warning that a column sent with the examples is a copy of the
//! answer: on each example's own row, equal to the label on every labelled
//! example sent, with two labels or more. Given alike on frames, DuckDB,
//! SQLite and the minimal non-SQL provider; the column is still sent.

use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::Sentence;
use sdm_testkit::case::{self, Case, Until};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/frames.rs"]
mod frames;
#[path = "support/words.rs"]
mod words;

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Product `i` of 0 to 29: priced `10 + i`, with `PriceCopy` the same
/// price as a whole number, and `Almost` the same but for product 0's,
/// 999; of kind `a`, `b` or `c` by `i % 3`, with `KindCopy` the same; and
/// `Flat`, 5.0 on every product, with `FlatCopy` the same.
const PRODUCTS: &str = "CREATE TABLE Products AS SELECT i::BIGINT AS ProductKey, (10 + i)::DOUBLE \
                        AS Price, (10 + i)::BIGINT AS PriceCopy, CASE WHEN i = 0 THEN 999 ELSE \
                        10 + i END::BIGINT AS Almost, ['a', 'b', 'c'][1 + i % 3] AS Kind, ['a', \
                        'b', 'c'][1 + i % 3] AS KindCopy, 5.0::DOUBLE AS Flat, 5.0::DOUBLE AS \
                        FlatCopy FROM range(0, 30) t(i)";

/// `base.binary`'s tables replaced by [`PRODUCTS`], asked `pql` for
/// products 23, 24 and 25 through `materialize`.
fn catalog(pql: &str) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        PRODUCTS.into(),
    ]);
    given.input.pql = pql.into();
    given.until = Until::Materialize;
    let core = given.core.as_mut().unwrap();
    core.predict = None;
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"Products": {"value": ["ProductKey"]}},
        "time_columns": {"Products": {"value": null}},
        "relationships": []
    });
    core.materialize.as_mut().unwrap().indices = [23, 24, 25]
        .map(|key| json!({"t": "i64", "v": key.to_string()}))
        .to_vec();
    given
}

/// The same products as frames, asked `pql` for products 23, 24 and 25:
/// the warnings it gave.
fn on_frames(pql: &str) -> Vec<Value> {
    let float = |f: &dyn Fn(i64) -> f64| {
        Arc::new(Float64Array::from((0..30).map(f).collect::<Vec<_>>())) as ArrayRef
    };
    let int = |f: &dyn Fn(i64) -> i64| {
        Arc::new(Int64Array::from((0..30).map(f).collect::<Vec<_>>())) as ArrayRef
    };
    let kind = || {
        Arc::new(StringArray::from(
            (0..30).map(|i| ["a", "b", "c"][i % 3]).collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let names = [
        ("ProductKey", DataType::Int64),
        ("Price", DataType::Float64),
        ("PriceCopy", DataType::Int64),
        ("Almost", DataType::Int64),
        ("Kind", DataType::Utf8),
        ("KindCopy", DataType::Utf8),
        ("Flat", DataType::Float64),
        ("FlatCopy", DataType::Float64),
    ];
    let products = RecordBatch::try_new(
        Arc::new(Schema::new(
            names
                .iter()
                .map(|(name, dtype)| Field::new(*name, dtype.clone(), true))
                .collect::<Vec<_>>(),
        )),
        vec![
            int(&|i| i),
            float(&|i| 10.0 + i as f64),
            int(&|i| 10 + i),
            int(&|i| if i == 0 { 999 } else { 10 + i }),
            kind(),
            kind(),
            float(&|_| 5.0),
            float(&|_| 5.0),
        ],
    )
    .unwrap();
    let tables = [frames::Frame {
        name: "Products",
        rows: products,
        key: "ProductKey",
        time: None,
    }];
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "ProductKey",
            DataType::Int64,
            true,
        )])),
        vec![Arc::new(Int64Array::from(vec![23, 24, 25])) as ArrayRef],
    )
    .unwrap();
    let (warnings, outcome) = frames::materialize(&tables, json!([]), pql, &indices, Value::Null);
    assert!(outcome.is_ok(), "{outcome:?}");
    warnings
}

/// The `TARGET_COPY` warnings `pql` gives on each route, in their words.
fn said(pql: &str) -> Vec<(&'static str, Vec<String>)> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = catalog(pql);
    let copies = |warnings: &[Value]| -> Vec<String> {
        warnings
            .iter()
            .filter(|w| w["code"] == "TARGET_COPY")
            .map(|w| words::said(Sentence::TargetCopy, &w["fields"]))
            .collect()
    };
    let mut routes = vec![("frames", copies(&on_frames(pql)))];
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases)),
        ("sqlite", host::run_sqlite(&given, &bases, &repository())),
        ("memory", host::run_memory(&given, &bases, &layer::root())),
    ] {
        let observed = observed.unwrap();
        assert!(
            matches!(observed.answer, host::Answer::Materialized(_)),
            "{source}: {:?}",
            observed.answer
        );
        routes.push((source, copies(&observed.warnings)));
    }
    routes
}

/// A number column equal to a number label on every labelled example
/// sent is said, compared as numbers; one equal on all but one is not.
///
/// Assumptions:
/// - `PREDICT Products.Price`, products 23 to 25 scored, so the other 27
///   are the labelled examples sent, priced 10 to 39 but 33 to 35.
/// - `PriceCopy`, a whole number, equals each price; `Almost` differs on
///   product 0 (999 for 10).
#[test]
fn a_number_column_equal_to_the_label_on_every_example_is_said() {
    for (route, said) in said("PREDICT Products.Price FOR EACH Products.ProductKey") {
        assert_eq!(
            said,
            [
                "Products.PriceCopy equals the answer on all 27 labelled examples sent, so it may \
                 be a copy of the answer. The model is still shown this column."
            ],
            "{route}"
        );
    }
}

/// A text column equal to a text label on every labelled example sent is
/// said.
///
/// Assumptions:
/// - `PREDICT Products.Kind`, kinds `a`, `b` and `c`; `KindCopy` the same
///   text; the 27 products not scored are the labelled examples sent.
#[test]
fn a_text_column_equal_to_the_label_on_every_example_is_said() {
    for (route, said) in said("PREDICT Products.Kind FOR EACH Products.ProductKey") {
        assert_eq!(
            said,
            [
                "Products.KindCopy equals the answer on all 27 labelled examples sent, so it may \
                 be a copy of the answer. The model is still shown this column."
            ],
            "{route}"
        );
    }
}

/// A column equal to a label that is the same on every example is not
/// said: a constant label leaves nothing to copy.
///
/// Assumptions:
/// - `PREDICT Products.Flat`, 5.0 on every product; `FlatCopy` the same.
#[test]
fn a_copy_of_a_constant_label_is_not_said() {
    for (route, said) in said("PREDICT Products.Flat FOR EACH Products.ProductKey") {
        assert_eq!(said, Vec::<String>::new(), "{route}");
    }
}
