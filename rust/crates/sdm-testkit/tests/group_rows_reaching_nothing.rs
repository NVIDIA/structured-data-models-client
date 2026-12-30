// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sales a group across tables counts that reach no row on a step of a
//! part's path going down into a table, a sale with no row in the bridge,
//! are said with a count, `UNLINKED_ROWS`: they count for no group. The
//! same on frames, DuckDB, which builds the membership rows itself and
//! counts them, SQLite and the minimal non-SQL provider. A sale already
//! said by the report of a link going up, one naming no promotion, is not
//! said again.

use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::{Sentence, wording};
use sdm_testkit::case::{self, Case};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
#[path = "support/sales.rs"]
#[allow(
    dead_code,
    reason = "the shared sales fixture serves several test files"
)]
mod sales;

use groups::{ANCHOR_NS, frames, grouping_source, repository};
use sales::Asked;

/// Every source a group is asked on.
const SOURCES: [&str; 5] = ["frames", "duckdb", "sqlite", "memory", "memory_full"];

/// The customer's two groups: female customers with promotion 1, male
/// customers with promotion 2.
const BOTH: [(&str, i64); 2] = [("F", 1), ("M", 2)];

/// The fields of each `UNLINKED_ROWS` warning among `warnings`, in the
/// order given.
fn unlinked(warnings: &[Value]) -> Vec<Value> {
    warnings
        .iter()
        .filter(|w| w["code"] == "UNLINKED_ROWS")
        .map(|w| w["fields"].clone())
        .collect()
}

/// The fields of the warning that `rows` rows of `source` match no row of
/// `target`.
fn unmatched(source: &str, target: &str, rows: u64) -> Value {
    json!({
        "source": {"t": "utf8", "v": source},
        "target": {"t": "utf8", "v": target},
        "unmatched": {"t": "u64", "v": rows.to_string()},
    })
}

/// A sale with no row in the bridge is said with a count: one row of
/// `sales.sale_id` matches no row of `sale_promotions.sale_id` and counts
/// for no group, on every source alike.
///
/// Assumptions:
/// - The promotion is read through the bridge; sale 4 alone has no bridge
///   row (sales 1, 2, 3 and 5 each have one or more).
/// - No bridge row names a sale that does not exist, so the link's own
///   report says nothing.
#[test]
fn a_sale_with_no_bridge_row_is_said_to_count_for_no_group() {
    let asked = Asked::genders_and_bridged_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        assert_eq!(
            unlinked(&run.warnings),
            [unmatched("sales.sale_id", "sale_promotions.sale_id", 1)],
            "{}",
            run.source
        );
    }
}

/// A sale naming no promotion, through a link going up, is said once, by
/// the report of that link, and not again as reaching no row.
///
/// Assumptions:
/// - The promotion is the sale's own link; sale 4 names none.
/// - The link's report counts one row with no value and none unmatched.
#[test]
fn a_sale_naming_no_promotion_is_said_once_by_its_link() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        assert_eq!(
            unlinked(&run.warnings),
            [json!({
                "source": {"t": "utf8", "v": "sales.promotion_id"},
                "target": {"t": "utf8", "v": "promotions.promotion_id"},
                "missing": {"t": "u64", "v": "1"},
                "unmatched": {"t": "u64", "v": "0"},
            })],
            "{}",
            run.source
        );
    }
}

/// The text a host says `warning`'s fields in by `sentence`'s template:
/// each field as written, a count's thousands grouped.
fn said(sentence: Sentence, fields: &Value) -> String {
    let mut text = wording::template(sentence).text.to_owned();
    for (name, value) in fields.as_object().unwrap() {
        let written = value["v"].as_str().unwrap().to_owned();
        let grouped = match value["t"].as_str() {
            Some("u64") => {
                let digits: Vec<char> = written.chars().collect();
                let mut out = String::new();
                for (at, digit) in digits.iter().enumerate() {
                    if at > 0 && (digits.len() - at).is_multiple_of(3) {
                        out.push(',');
                    }
                    out.push(*digit);
                }
                out
            }
            _ => written.clone(),
        };
        text = text
            .replace(&format!("{{{name}:,}}"), &grouped)
            .replace(&format!("{{{name}}}"), &written);
    }
    text
}

/// Where reading the step leaving the sales whole would pass the memory
/// the run may take, on a source counting no `has_rows`, the rows reaching
/// no bridge row are said not counted: they count for no group.
///
/// Assumptions:
/// - SQLite declares no `has_rows`, so the step is read whole; the run
///   says its process may take 100,000 bytes, less than the bridge's 2,007
///   rows take read so (64 bytes a row and more).
/// - The 2,000 rows added to the bridge are sale 1's promotion 1 on the
///   web.
#[test]
fn rows_past_the_memory_left_are_said_not_counted_for_no_group() {
    let mut asked = Asked::promotions_and_channels(1, "web");
    for link in 100..2_100 {
        asked = asked.with_link((link, 1, 1, Some("web")));
    }
    let bases = sdm_testkit::bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::held_to(100_000, || {
        host::run_sqlite(&asked.case(ANCHOR_NS, None), &bases, &repository())
    })
    .unwrap();
    let uncounted: Vec<Value> = unlinked(&observed.warnings)
        .into_iter()
        .filter(|fields| fields["source"]["v"] == "sales.sale_id" && fields.get("limit").is_some())
        .collect();
    assert_eq!(uncounted.len(), 1, "{:?}", observed.warnings);
    assert_eq!(
        said(Sentence::UnlinkedRowsUncountedGroup, &uncounted[0]),
        "sales.sale_id: the rows that match no row of sale_promotions.sale_id were not counted, \
         because reading them would pass max_bytes (100,000). Such rows count for no group."
    );
}

/// Orders, as `(order_id, channel)`.
const ORDERS: [(i64, &str); 3] = [(1, "web"), (2, "app"), (3, "web")];

/// Order lines, as `(line_id, order_id, amount, day)`, days counted from
/// 2024-03-01: lines 12 and 14 are of order 2.
const LINES: [(i64, i64, f64, i64); 5] = [
    (10, 1, 5.0, -50),
    (11, 1, 7.0, -40),
    (12, 2, 9.0, -30),
    (13, 3, 11.0, -20),
    (14, 2, 13.0, -10),
];

/// The promotions each order had, as `(link_id, order_id, promotion_id)`:
/// order 2 had none.
const ORDER_PROMOTIONS: [(i64, i64, i64); 2] = [(100, 1, 1), (101, 3, 2)];

/// Promotions, as `(promotion_id, name)`.
const PROMOTIONS: [(i64, &str); 2] = [(1, "spring"), (2, "summer")];

/// Each promotion's lines: up from the lines to their order, then down
/// into the promotions' bridge, a step that starts past the summed table.
const PROMOTED: &str = "PREDICT SUM(order_lines.amount, 0, 30, days) FOR EACH \
                        order_lines.order_id -> orders.order_id -> order_promotions.order_id \
                        -> order_promotions.promotion_id";

/// `base.binary`, its tables replaced by [`ORDERS`], [`LINES`],
/// [`ORDER_PROMOTIONS`] and [`PROMOTIONS`], asked [`PROMOTED`] for
/// promotions 1 and 2 at 2024-03-01.
fn promoted() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let rows = |rows: Vec<String>| rows.join(", ");
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE orders (order_id BIGINT, channel VARCHAR)".into(),
        format!(
            "INSERT INTO orders VALUES {}",
            rows(
                ORDERS
                    .iter()
                    .map(|(o, c)| format!("({o}, '{c}')"))
                    .collect()
            )
        ),
        "CREATE TABLE order_lines (line_id BIGINT, order_id BIGINT, amount DOUBLE, sold_at \
         TIMESTAMP)"
            .into(),
        format!(
            "INSERT INTO order_lines VALUES {}",
            rows(
                LINES
                    .iter()
                    .map(|(l, o, a, d)| format!("({l}, {o}, {a:?}, {})", day(*d)))
                    .collect()
            )
        ),
        "CREATE TABLE order_promotions (link_id BIGINT, order_id BIGINT, promotion_id BIGINT)"
            .into(),
        format!(
            "INSERT INTO order_promotions VALUES {}",
            rows(
                ORDER_PROMOTIONS
                    .iter()
                    .map(|(l, o, p)| format!("({l}, {o}, {p})"))
                    .collect()
            )
        ),
        "CREATE TABLE promotions (promotion_id BIGINT, name VARCHAR)".into(),
        format!(
            "INSERT INTO promotions VALUES {}",
            rows(
                PROMOTIONS
                    .iter()
                    .map(|(p, n)| format!("({p}, '{n}')"))
                    .collect()
            )
        ),
    ]);
    given.input.pql = PROMOTED.into();
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "orders": {"value": ["order_id"]},
            "order_lines": {"value": ["line_id"]},
            "order_promotions": {"value": ["link_id"]},
            "promotions": {"value": ["promotion_id"]}
        },
        "time_columns": {
            "orders": {"value": null},
            "order_lines": {"value": "sold_at"},
            "order_promotions": {"value": null},
            "promotions": {"value": null}
        },
        "relationships": [
            [at("order_lines", "order_id"), at("orders", "order_id")],
            [at("order_promotions", "order_id"), at("orders", "order_id")],
            [at("order_promotions", "promotion_id"), at("promotions", "promotion_id")]
        ]
    });
    let materialize = core.materialize.as_mut().unwrap();
    materialize.anchor_time =
        json!({"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null});
    materialize.indices = vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    core.predict = None;
    given.until = case::Until::Materialize;
    given
}

/// The warnings a materialize of [`promoted`] gives on `source`: on
/// frames, its tables as DuckDB builds them, keyed and linked alike.
fn promoted_warnings(source: &str) -> Vec<Value> {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = promoted();
    let observed = match source {
        "frames" => {
            let connection = sdm_testkit::duck::open().unwrap();
            let base = bases.get(&given.input.base).expect("the case's base");
            for statement in base.iter().chain(given.input.setup.iter().flatten()) {
                connection.execute_batch(statement).unwrap();
            }
            let held = Memory::from_duckdb(&connection).unwrap();
            let rows = |name: &str| {
                held.tables
                    .iter()
                    .find(|t| t.name == name)
                    .map(|t| t.rows.clone())
                    .unwrap()
            };
            let graph = frames::Frames::new(vec![
                ("orders", rows("orders")),
                ("order_lines", rows("order_lines")),
                ("order_promotions", rows("order_promotions")),
                ("promotions", rows("promotions")),
            ])
            .graph(|schema| {
                for table in schema["tables"].as_array_mut().unwrap() {
                    let (key, time) = match table["name"].as_str().unwrap() {
                        "orders" => ("order_id", Value::Null),
                        "order_lines" => ("line_id", json!("sold_at")),
                        "promotions" => ("promotion_id", Value::Null),
                        _ => ("link_id", Value::Null),
                    };
                    table["primary_key"] = json!([key]);
                    table["time_column"] = time;
                }
                schema["links"] = json!([
                    [{"table": "order_lines", "column": "order_id"},
                     {"table": "orders", "column": "order_id"}],
                    [{"table": "order_promotions", "column": "order_id"},
                     {"table": "orders", "column": "order_id"}],
                    [{"table": "order_promotions", "column": "promotion_id"},
                     {"table": "promotions", "column": "promotion_id"}]
                ]);
                if let Some(inference) = schema.get_mut("inference") {
                    inference["links"] = json!([]);
                }
            });
            let call = json!({"candidate_prediction": null, "query": PROMOTED,
                "candidates": null,
                "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns",
                    "zone": null},
                "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
                "most_parts": null});
            let index = RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "group",
                    DataType::Int64,
                    true,
                )])),
                vec![Arc::new(Int64Array::from(vec![1, 2]))],
            )
            .unwrap();
            return frames::payload_warned(graph, &call, &index).1;
        }
        "duckdb" => host::run(&given, &bases),
        "sqlite" => host::run_sqlite(&given, &bases, &repository()),
        "memory" => host::run_memory(&given, &bases, &layer::root()),
        "memory_full" => {
            host::run_memory_over(&given, &grouping_source(&given, &bases), &layer::root())
        }
        other => panic!("no source {other}"),
    }
    .unwrap();
    assert!(
        observed.materialized.is_some(),
        "{source}: not materialized: {:?}",
        observed.answer
    );
    observed.warnings
}

/// Lines whose order had no promotion reach the order but no row of the
/// promotions' bridge: they are said as rows of the lines, the summed
/// table, with the column they reach, on every source that counts them.
///
/// Assumptions:
/// - [`PROMOTED`]: the step into the bridge starts at orders, past the
///   lines the group sums.
/// - Counted by hand: lines 12 and 14 are of order 2, which had no
///   promotion; every line names an order.
/// - SQLite and the memory provider answering the group in full declare no
///   `has_rows`, so they count no step that starts past the summed table,
///   as before.
#[test]
fn rows_reaching_no_row_past_the_summed_table_are_said_as_its_rows() {
    let said_as = json!({
        "table": {"t": "utf8", "v": "order_lines"},
        "source": {"t": "utf8", "v": "orders.order_id"},
        "target": {"t": "utf8", "v": "order_promotions.order_id"},
        "unmatched": {"t": "u64", "v": "2"},
    });
    for source in ["frames", "duckdb", "memory"] {
        assert_eq!(
            unlinked(&promoted_warnings(source)),
            std::slice::from_ref(&said_as),
            "{source}"
        );
    }
    assert_eq!(
        said(Sentence::UnlinkedRowsReachedSeveralGroup, &said_as),
        "order_lines: 2 rows reach orders.order_id but no row of order_promotions.order_id. \
         These rows count for no group."
    );
    for source in ["sqlite", "memory_full"] {
        assert_eq!(
            unlinked(&promoted_warnings(source)),
            Vec::<Value>::new(),
            "{source}"
        );
    }
}
