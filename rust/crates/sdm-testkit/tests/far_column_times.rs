// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A time outside the years 1677 to 2262 in a column that is not a
//! table's time, on frames, DuckDB, SQLite and the minimal non-SQL
//! provider alike, the column stored as timestamps or as text: labels run,
//! a `materialize` whose model input holds no such time runs, and one
//! whose input holds one is refused naming the table and the column.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use sdm_testkit::case::Case;
use sdm_testkit::{host, layer};
use serde_json::{Value, json};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frame_graph;
#[path = "support/shop_case.rs"]
mod shop_case;
#[path = "support/words.rs"]
mod words;
use shop_case::{asked, repository, shop};

/// Each user's spending over the 30 days after the anchor.
const SPENT: &str = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id";

/// 2024-03-01 and 2024-07-31, nanoseconds since the epoch, as text.
const MARCH: &str = "1709251200000000000";
const JULY: &str = "1722384000000000000";

/// Every way the shop stores `orders.shipped_at`.
const STORED: [Stored; 2] = [Stored::Timestamp, Stored::Text];

/// A refusal as a host reads it: its code, its text fields, its reason
/// and its words.
type Refusal = (String, BTreeMap<String, String>, Option<String>, String);

/// How `orders.shipped_at` is stored: as timestamps, or as their text.
#[derive(Debug, Clone, Copy)]
enum Stored {
    Timestamp,
    Text,
}

impl Stored {
    /// The routes the shop is asked on: frames read a column of text as
    /// text, never as times, so they hold the timestamps only.
    fn routes(self) -> &'static [&'static str] {
        match self {
            Stored::Timestamp => &["duckdb", "sqlite", "memory", "frames"],
            Stored::Text => &["duckdb", "sqlite", "memory"],
        }
    }
}

/// The shop with `orders.shipped_at`, a day after each order was placed,
/// but 2400-01-01 for orders 70 (user 6, placed 2024-05-05) and 75 (user
/// 3, placed 2024-06-09), asked [`SPENT`] for `users` at `anchor`.
struct Shipped {
    case: Case,
    stored: Stored,
    anchor: &'static str,
    users: Vec<i64>,
}

impl Shipped {
    fn new(stored: Stored, anchor: &'static str, users: &[i64]) -> Shipped {
        let indices = users
            .iter()
            .map(|u| json!({"t": "i64", "v": u.to_string()}))
            .collect();
        let mut case = asked(SPENT, indices, anchor);
        let mut setup = vec![
            "ALTER TABLE orders ADD COLUMN shipped_at TIMESTAMP".to_owned(),
            "UPDATE orders SET shipped_at = ts + INTERVAL 1 DAY".to_owned(),
            "UPDATE orders SET shipped_at = TIMESTAMP '2400-01-01' WHERE order_id IN (70, 75)"
                .to_owned(),
        ];
        if let Stored::Text = stored {
            setup.push("ALTER TABLE orders ALTER COLUMN shipped_at TYPE VARCHAR".to_owned());
        }
        case.input.setup = Some(setup);
        case.core
            .as_mut()
            .unwrap()
            .describe_source
            .as_mut()
            .unwrap()
            .source = json!({
            "tables": [],
            "primary_keys": {"users": {"value": ["user_id"]}, "orders": {"value": ["order_id"]}},
            "time_columns": {"orders": {"value": "ts"}, "users": {"value": null}},
            "relationships": links(),
        });
        Shipped {
            case,
            stored,
            anchor,
            users: users.to_vec(),
        }
    }

    /// The shop in the minimal non-SQL provider, reading a time stored as
    /// text value by value, as Postgres's provider declares.
    fn memory(&self) -> sdm_testkit::memory::Memory {
        let mut memory = host::memory_of(&self.case, &shop()).unwrap();
        if let Stored::Text = self.stored {
            let mut declared = sdm_testkit::memory::Memory::capabilities();
            declared.text_times = Some(sdm_contract::data::TextTimes::ValueByValue);
            memory.declared = Some(declared);
        }
        memory
    }

    fn anchor(&self) -> Value {
        json!({"t": "ts", "v": self.anchor, "unit": "ns", "zone": null})
    }

    /// The shop's tables as frames, read from the database the other
    /// routes read, keyed, timed and linked as the case says.
    fn frames(&self) -> sdm_host::Attachment {
        let memory = self.memory();
        let rows = |name: &str| {
            memory
                .tables
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .rows
                .clone()
        };
        frame_graph::Frames::new(vec![("users", rows("users")), ("orders", rows("orders"))]).graph(
            |schema| {
                for table in schema["tables"].as_array_mut().unwrap() {
                    let users = table["name"] == "users";
                    table["primary_key"] = json!([if users { "user_id" } else { "order_id" }]);
                    table["time_column"] = if users { Value::Null } else { json!("ts") };
                }
                schema["links"] = links();
                if let Some(inference) = schema.get_mut("inference") {
                    inference["links"] = json!([]);
                }
            },
        )
    }

    /// The `materialize` on `route`: done, or its refusal.
    fn materialized(&self, route: &str) -> Result<(), Refusal> {
        let answer = match route {
            "frames" => {
                let call = json!({"candidate_prediction": null, "query": SPENT,
                    "candidates": null, "anchor_time": self.anchor(), "seed": null,
                    "unseeded": false, "anchor_entity": false, "options": [],
                    "most_parts": null});
                let indices = RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "user_id",
                        DataType::Int64,
                        true,
                    )])),
                    vec![Arc::new(Int64Array::from(self.users.clone())) as ArrayRef],
                )
                .unwrap();
                return match frame_graph::materialized(self.frames(), &call, &indices) {
                    Ok(()) => Ok(()),
                    Err(error) => Err(refusal(&host::answer_of(&error).unwrap())),
                };
            }
            "duckdb" => host::run(&self.case, &shop()),
            "sqlite" => host::run_sqlite(&self.case, &shop(), &repository()),
            "memory" => host::run_memory_over(&self.case, &self.memory(), &layer::root()),
            other => panic!("no route {other}"),
        }
        .unwrap()
        .answer;
        match answer {
            host::Answer::Materialized(_) => Ok(()),
            other => Err(refusal(&other)),
        }
    }

    /// The labels at the anchor on `route`: each user's spending.
    fn labels(&self, route: &str) -> Vec<(i64, f64)> {
        let call = json!({"query": SPENT, "size": 100, "max_iterations": 1,
            "anchor_time": self.anchor(), "anchor_entity": false, "seed": null,
            "unseeded": false});
        let rows = match route {
            "frames" => frame_graph::labels(self.frames(), &call),
            "duckdb" => host::labels_on(&self.case, &shop(), None, &call)
                .unwrap()
                .unwrap(),
            "sqlite" => host::labels_on(&self.case, &shop(), Some(&repository()), &call)
                .unwrap()
                .unwrap(),
            "memory" => host::labels_on_memory(&self.case, &self.memory(), &layer::root(), &call)
                .unwrap()
                .unwrap(),
            other => panic!("no route {other}"),
        };
        let (users, spent) = (rows.column(0), rows.column(2));
        let user = |row: usize| match users.data_type() {
            DataType::Int64 => users.as_primitive::<Int64Type>().value(row),
            DataType::Utf8 => users.as_string::<i32>().value(row).parse().unwrap(),
            other => panic!("{route}: a user as {other}"),
        };
        let sum = |row: usize| match spent.data_type() {
            DataType::Float32 => f64::from(spent.as_primitive::<Float32Type>().value(row)),
            DataType::Float64 => spent.as_primitive::<Float64Type>().value(row),
            other => panic!("{route}: a sum as {other}"),
        };
        let mut labels: Vec<(i64, f64)> = (0..rows.num_rows())
            .map(|row| (user(row), sum(row)))
            .collect();
        labels.sort_by_key(|(user, _)| *user);
        labels
    }
}

/// The shop's one link: each order to its user.
fn links() -> Value {
    json!([[
        {"table": "orders", "column": "user_id"},
        {"table": "users", "column": "user_id"}
    ]])
}

/// `answer`'s refusal, as a host reads it, its sentence filled with its
/// text fields.
fn refusal(answer: &host::Answer) -> Refusal {
    let host::Answer::Error {
        code,
        fields,
        refusal_reason,
        sentence: Some(sentence),
        ..
    } = answer
    else {
        panic!("not refused by the core: {answer:?}")
    };
    let sentence = serde_json::from_value(json!(sentence)).unwrap();
    let filled: serde_json::Map<String, Value> = fields
        .iter()
        .map(|(name, text)| (name.clone(), json!({"v": text})))
        .collect();
    let words = words::said(sentence, &Value::Object(filled));
    (code.clone(), fields.clone(), refusal_reason.clone(), words)
}

/// Labels run where a column that is not a time holds a far time, alike
/// on every route, the column stored as timestamps or as text.
///
/// Assumptions:
/// - [`Shipped`] at 2024-03-01: orders 61 to 65 are placed in the 30 days
///   after it, the window holding its last day.
/// - By hand: order `i` is user `i % 8`'s, priced `10 + 1.5 * i`, so users
///   5, 6, 7, 0 and 1 spend 101.5, 103, 104.5, 106 and 107.5; users 2, 3
///   and 4 spend nothing.
/// - Each storage is asked on its routes ([`Stored::routes`]).
#[test]
fn labels_run_where_a_column_holds_a_far_time() {
    let expected = [
        (0, 106.0),
        (1, 107.5),
        (2, 0.0),
        (3, 0.0),
        (4, 0.0),
        (5, 101.5),
        (6, 103.0),
        (7, 104.5),
    ];
    for stored in STORED {
        let shop = Shipped::new(stored, MARCH, &[0, 1]);
        for &route in stored.routes() {
            assert_eq!(shop.labels(route), expected, "{stored:?} on {route}");
        }
    }
}

/// A `materialize` whose model input holds no far time runs on every
/// route, the column stored as timestamps or as text.
///
/// Assumptions:
/// - [`Shipped`] at 2024-03-01 for users 0 and 1: orders 70 and 75 are
///   placed after it, so no example's input holds them.
/// - Each storage is asked on its routes ([`Stored::routes`]).
#[test]
fn a_materialize_writing_no_far_time_runs() {
    for stored in STORED {
        let shop = Shipped::new(stored, MARCH, &[0, 1]);
        for &route in stored.routes() {
            assert_eq!(shop.materialized(route), Ok(()), "{stored:?} on {route}");
        }
    }
}

/// A `materialize` whose model input holds a far time is refused alike on
/// every route, its words and its details naming the table and the
/// column, the column stored as timestamps or as text.
///
/// Assumptions:
/// - [`Shipped`] at 2024-07-31 for user 3, whose latest order, 75, was
///   shipped on 2400-01-01.
/// - Each storage is asked on its routes ([`Stored::routes`]).
#[test]
fn a_materialize_writing_a_far_time_is_refused_naming_its_column() {
    let expected = (
        "VALUE_OUT_OF_RANGE".to_owned(),
        BTreeMap::from([
            ("column".to_owned(), "shipped_at".to_owned()),
            ("table".to_owned(), "orders".to_owned()),
        ]),
        None,
        "column 'orders.shipped_at' holds a time past what nanoseconds since the epoch hold, \
         the years 1677 to 2262"
            .to_owned(),
    );
    for stored in STORED {
        let shop = Shipped::new(stored, JULY, &[3]);
        for &route in stored.routes() {
            assert_eq!(
                shop.materialized(route),
                Err(expected.clone()),
                "{stored:?} on {route}"
            );
        }
    }
}
