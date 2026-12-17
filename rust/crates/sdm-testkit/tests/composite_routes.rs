// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A route over a link of several columns, written as column tuples, run on
//! DuckDB: each context example's label is the plain SQL join of its
//! store's budgets and their sales by both columns, and a date read through
//! that link dates the counted sales as the join does.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Observed};
use serde_json::{Value, json};

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Budgets, keyed by store and month, each opened on its day, as
/// `(store, month, day)`; days are counted from the anchor, 2024-03-01.
const BUDGETS: [(i64, i64, i64); 4] = [(1, 1, -90), (1, 2, -50), (2, 1, -35), (2, 2, -10)];

/// Sales, as `(sale, store, month, amount, day)`: sale 11 names no month and
/// sale 12 a month no budget holds.
const SALES: [(i64, i64, Option<i64>, f64, i64); 12] = [
    (1, 1, Some(1), 5.0, -95),
    (2, 1, Some(2), 7.0, -80),
    (3, 2, Some(1), 3.0, -70),
    (4, 2, Some(2), 4.0, -55),
    (5, 1, Some(1), 2.0, -40),
    (6, 2, Some(1), 6.0, -25),
    (7, 1, Some(2), 1.0, -12),
    (8, 2, Some(2), 8.0, -3),
    (9, 1, Some(1), 9.0, 2),
    (10, 2, Some(1), 4.0, 10),
    (11, 1, None, 3.0, -20),
    (12, 2, Some(9), 5.0, -30),
];

/// Each store's sales in the 30 days after an anchor, through its budgets.
const BY_STORE: &str = "PREDICT SUM(budget.store_key -> budget.(store_key, month) -> \
                        sales.(store_key, month) -> sales.amount, 0, 30, days) FOR EACH \
                        stores.store_key";

/// Each store's sales in the 30 days after an anchor, each dated by its
/// budget's opening.
const BY_OPENING: &str = "PREDICT COUNT(budget.store_key -> budget.(store_key, month) -> \
                          sales.(store_key, month) -> sales.*, 0, 30, days ON \
                          sales.(store_key, month) -> budget.(store_key, month) -> \
                          budget.opened) FOR EACH stores.store_key";

/// The statements making the stores, [`BUDGETS`] and [`SALES`].
fn tables() -> Vec<String> {
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let budgets: Vec<String> = BUDGETS
        .iter()
        .map(|(store, month, at)| format!("({store}, {month}, {})", day(*at)))
        .collect();
    let sales: Vec<String> = SALES
        .iter()
        .map(|(sale, store, month, amount, at)| {
            let month = month.map_or("NULL".to_owned(), |m| m.to_string());
            format!("({sale}, {store}, {month}, {amount}, {})", day(*at))
        })
        .collect();
    vec![
        "CREATE TABLE stores AS SELECT i::BIGINT AS store_key FROM range(1, 3) t(i)".into(),
        "CREATE TABLE budget (store_key BIGINT, month BIGINT, opened TIMESTAMP)".into(),
        format!("INSERT INTO budget VALUES {}", budgets.join(", ")),
        "CREATE TABLE sales (sale_key BIGINT, store_key BIGINT, month BIGINT, amount DOUBLE, \
         sold_at TIMESTAMP)"
            .into(),
        format!("INSERT INTO sales VALUES {}", sales.join(", ")),
    ]
}

/// `base.binary`, its tables replaced by [`tables`], budgets keyed by store
/// and month, sales linked to them by both columns, asked `query` for
/// stores 1 and 2; dated by their sales' days where `sales_dated`, else by
/// their budgets' openings.
fn routed(query: &str, sales_dated: bool) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let mut setup = vec![
        "DROP TABLE orders".to_owned(),
        "DROP TABLE users".to_owned(),
    ];
    setup.extend(tables());
    given.input.setup = Some(setup);
    given.input.pql = query.into();
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    let (sales_time, budget_time) = if sales_dated {
        (json!("sold_at"), Value::Null)
    } else {
        (Value::Null, json!("opened"))
    };
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "stores": {"value": ["store_key"]},
            "budget": {"value": ["store_key", "month"]},
            "sales": {"value": ["sale_key"]}
        },
        "time_columns": {
            "stores": {"value": null},
            "budget": {"value": budget_time},
            "sales": {"value": sales_time}
        },
        "relationships": [
            [at("budget", "store_key"), at("stores", "store_key")],
            [at("sales", "store_key"), at("sales", "month"),
             at("budget", "store_key"), at("budget", "month")]
        ]
    });
    core.materialize.as_mut().unwrap().indices =
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    given
}

/// Each context example of a run's payload, as `(store, anchor, label)`.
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
    examples["rows"]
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
        .collect()
}

/// The plain SQL join a label is checked against: the stores' budgets and
/// their sales by both columns, in a database of [`tables`] of its own.
struct PlainJoin(duckdb::Connection);

impl PlainJoin {
    fn new() -> PlainJoin {
        let join = sdm_testkit::duck::open().unwrap();
        for statement in tables() {
            join.execute_batch(&statement).unwrap();
        }
        PlainJoin(join)
    }

    /// `aggregate` of `store`'s sales joined to its budgets, whose `dated`
    /// falls in the 30 days after `anchor`, as the payload writes it.
    fn label(&self, aggregate: &str, dated: &str, store: i64, anchor: &str) -> f64 {
        let sql = format!(
            "SELECT CAST(COALESCE({aggregate}, 0) AS DOUBLE) FROM sales s JOIN budget b \
             ON s.store_key = b.store_key AND s.month = b.month \
             WHERE b.store_key = ? AND {dated} > CAST(? AS TIMESTAMP) \
             AND {dated} <= CAST(? AS TIMESTAMP) + INTERVAL 30 DAY"
        );
        self.0
            .query_row(&sql, duckdb::params![store, anchor, anchor], |row| {
                row.get(0)
            })
            .unwrap()
    }
}

/// A hop of several columns in the middle of a written route labels each
/// context example as the plain SQL join of its store's budgets and their
/// sales by both columns.
///
/// Assumptions:
/// - Sales are dated by their own day; sale 11 names no month and sale 12 a
///   month no budget holds, so the join holds neither.
/// - The context holds examples at several anchors before the prediction
///   anchor, some with sales in their window.
#[test]
fn a_hop_of_several_columns_labels_as_a_plain_join_on_duckdb() {
    let observed = host::run(&routed(BY_STORE, true), &bases()).unwrap();
    let labels = context_labels(&observed);
    assert!(
        labels.iter().any(|(_, _, label)| *label > 0.0),
        "{labels:?}"
    );
    let join = PlainJoin::new();
    for (store, anchor, label) in labels {
        let expected = join.label("SUM(s.amount)", "s.sold_at", store, &anchor);
        assert_eq!(label, expected, "store {store} at {anchor}");
    }
}

/// A date read through a link of several columns dates each counted sale
/// by its budget's opening, as the plain SQL join does, on a source.
///
/// Assumptions:
/// - Sales have no date of their own; budgets are dated by their opening.
/// - Sales 11 and 12 reach no budget, so no date, and count for no store.
#[test]
fn a_date_through_a_link_of_several_columns_counts_as_a_plain_join_on_duckdb() {
    let observed = host::run(&routed(BY_OPENING, false), &bases()).unwrap();
    let labels = context_labels(&observed);
    assert!(
        labels.iter().any(|(_, _, label)| *label > 0.0),
        "{labels:?}"
    );
    let join = PlainJoin::new();
    for (store, anchor, label) in labels {
        let expected = join.label("COUNT(*)", "b.opened", store, &anchor);
        assert_eq!(label, expected, "store {store} at {anchor}");
    }
}

fn bases() -> bases::Bases {
    bases::load(&repository().join("contract/bases.yaml")).unwrap()
}
