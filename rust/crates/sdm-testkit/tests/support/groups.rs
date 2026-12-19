// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A shop asked for each value of one of its columns: customers, each of a
// city, a cohort and a join date, and their transactions. Asked on frames
// and on sources, and read back from the request each sends.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::names;
use sdm_testkit::case::{self, Case};
use sdm_testkit::memory::Memory;
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "context_examples.rs"]
mod context_examples;

#[path = "frame_graph.rs"]
pub mod frames;
use frames::Frames;

pub fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// The prediction's anchor, 2024-03-01, in nanoseconds.
pub const ANCHOR_NS: i64 = 1_709_251_200_000_000_000;
pub const DAY_NS: i64 = 86_400_000_000_000;

/// Customers, as `(cid, city, day joined, cohort, segment)`, days counted
/// from the anchor, the cohort a midnight: Lyon's one customer joins 45 days
/// before the anchor, between two context anchors; Paris's customer 5 joins
/// 10 days before it, after every context anchor. Each customer's sign-up
/// day, a date, is its cohort's day.
pub const CUSTOMERS: [(i64, &str, i64, &str, &str); 5] = [
    (1, "Paris", -200, "2023-08-01", "retail"),
    (2, "Paris", -200, "2023-08-01", "corporate"),
    (3, "Lyon", -45, "2024-01-01", "retail"),
    (4, "Nice", -200, "2023-08-01", "retail"),
    (5, "Paris", -10, "2024-02-01", "retail"),
];

/// Each cohort of [`CUSTOMERS`] in nanoseconds since 1970-01-01.
pub fn cohort_ns(cohort: &str) -> i64 {
    let days = match cohort {
        "2023-08-01" => 19_570,
        "2024-01-01" => 19_723,
        "2024-02-01" => 19_754,
        other => panic!("no cohort {other}"),
    };
    days * DAY_NS
}

/// Transactions, as `(tid, cid, amount, day)`, none on a window's edge:
/// the earliest, 100 days before the anchor, puts the context anchors 30,
/// 60 and 90 days before it.
pub const TRANSACTIONS: [(i64, i64, f64, i64); 9] = [
    (1, 1, 1.0, -100),
    (2, 2, 2.0, -80),
    (3, 1, 4.0, -70),
    (4, 3, 8.0, -40),
    (5, 2, 16.0, -20),
    (6, 3, 32.0, -15),
    (7, 5, 64.0, -5),
    (8, 1, 128.0, 10),
    (9, 4, 256.0, -95),
];

/// A query asked for one entity: its text, and the entity as a frame's
/// index column and as a case's index; none for a tuple, which a case
/// writes no index of and is given as the frame's.
pub struct Asked {
    pub query: &'static str,
    column: &'static str,
    frame_index: ArrayRef,
    case_index: Option<Value>,
}

impl Asked {
    /// Each city's customers' spending in the 30 days after an anchor,
    /// asked for Paris.
    pub fn cities() -> Asked {
        Asked {
            query: "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city",
            column: "city",
            frame_index: Arc::new(StringArray::from(vec!["Paris"])),
            case_index: Some(json!({"t": "utf8", "v": "Paris"})),
        }
    }

    /// Each customer's spending as its transactions name it, asked for
    /// customer 1: the transactions' link to their customer, an ID, is the
    /// grouping column.
    pub fn transaction_customers() -> Asked {
        Asked {
            query: "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH transactions.cid",
            column: "cid",
            frame_index: Arc::new(Int64Array::from(vec![1])),
            case_index: Some(json!({"t": "i64", "v": "1"})),
        }
    }

    /// Each cohort's customers' spending, asked for 2023-08-01.
    pub fn cohorts() -> Asked {
        Asked {
            query: "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cohort",
            column: "cohort",
            frame_index: Arc::new(TimestampNanosecondArray::from(vec![cohort_ns(
                "2023-08-01",
            )])),
            case_index: Some(json!({"t": "ts", "v": cohort_ns("2023-08-01").to_string(),
                "unit": "ns", "zone": null})),
        }
    }

    /// Each city and cohort's customers' spending, asked for the
    /// combination `(city, cohort)`.
    pub fn cities_and_cohorts(city: &str, cohort: &str) -> Asked {
        Asked::tuple(
            "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.(city, cohort)",
            vec![
                ("city", Arc::new(StringArray::from(vec![city])) as ArrayRef),
                (
                    "cohort",
                    Arc::new(TimestampNanosecondArray::from(vec![cohort_ns(cohort)])),
                ),
            ],
        )
    }

    /// Each city and sign-up day's customers' spending, asked for the
    /// combination `(city, signup)`, the day a date.
    pub fn cities_and_signups(city: &str, signup: &str) -> Asked {
        let day = i32::try_from(cohort_ns(signup) / DAY_NS).unwrap();
        Asked::tuple(
            "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.(city, signup)",
            vec![
                ("city", Arc::new(StringArray::from(vec![city])) as ArrayRef),
                ("signup", Arc::new(Date32Array::from(vec![day]))),
            ],
        )
    }

    /// Each city and segment's customers' spending, asked for the
    /// combination `(city, segment)`.
    pub fn cities_and_segments(city: &str, segment: &str) -> Asked {
        Asked::tuple(
            "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.(city, segment)",
            vec![
                ("city", Arc::new(StringArray::from(vec![city])) as ArrayRef),
                ("segment", Arc::new(StringArray::from(vec![segment]))),
            ],
        )
    }

    /// `query`, asked for the one tuple of `parts`.
    fn tuple(query: &'static str, parts: Vec<(&str, ArrayRef)>) -> Asked {
        let tuple = StructArray::from(
            parts
                .into_iter()
                .map(|(name, values)| {
                    (
                        Arc::new(Field::new(name, values.data_type().clone(), true)),
                        values,
                    )
                })
                .collect::<Vec<_>>(),
        );
        Asked {
            query,
            column: "group",
            frame_index: Arc::new(tuple),
            case_index: None,
        }
    }

    /// The entity as a frame's index column holds it.
    pub fn frame_index(&self) -> &ArrayRef {
        &self.frame_index
    }

    /// `base.binary`, its tables replaced by [`CUSTOMERS`] and
    /// [`TRANSACTIONS`], customers dated by `joined` where `dated`, asked
    /// this query.
    pub fn case(&self, dated: bool) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
        let customers: Vec<String> = CUSTOMERS
            .iter()
            .map(|(cid, city, joined, cohort, segment)| {
                format!(
                    "({cid}, '{city}', {}, TIMESTAMP '{cohort}', '{segment}', DATE '{cohort}')",
                    day(*joined)
                )
            })
            .collect();
        let transactions: Vec<String> = TRANSACTIONS
            .iter()
            .map(|(tid, cid, amount, at)| format!("({tid}, {cid}, {amount:?}, {})", day(*at)))
            .collect();
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            "CREATE TABLE customers (cid BIGINT, city VARCHAR, joined TIMESTAMP, cohort TIMESTAMP, \
             segment VARCHAR, signup DATE)"
                .into(),
            format!("INSERT INTO customers VALUES {}", customers.join(", ")),
            "CREATE TABLE transactions (tid BIGINT, cid BIGINT, amount DOUBLE, paid TIMESTAMP)"
                .into(),
            format!(
                "INSERT INTO transactions VALUES {}",
                transactions.join(", ")
            ),
        ]);
        given.input.pql = self.query.into();
        let core = given.core.as_mut().unwrap();
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": {"customers": {"value": ["cid"]}, "transactions": {"value": ["tid"]}},
            "time_columns": {
                "customers": {"value": if dated { json!("joined") } else { Value::Null }},
                "transactions": {"value": "paid"}
            },
            "relationships": [[
                {"table": "transactions", "column": "cid"},
                {"table": "customers", "column": "cid"}
            ]]
        });
        let materialize = core.materialize.as_mut().unwrap();
        match &self.case_index {
            Some(index) => materialize.indices = vec![index.clone()],
            // A tuple's prediction is not run: this host records no tuple
            // among a result's columns.
            None => {
                materialize.indices = Vec::new();
                materialize.tuples = Some(Arc::clone(&self.frame_index));
                core.predict = None;
                given.until = case::Until::Materialize;
            }
        }
        given
    }

    /// The materialize call of this query at the anchor over frames.
    pub fn call(&self) -> Value {
        json!({"candidate_prediction": null, "query": self.query, "candidates": null,
            "anchor_time": {"t": "ts", "v": ANCHOR_NS.to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null})
    }

    /// The payload a materialize of this query sends on each of `sources`
    /// (`frames`, `duckdb`, `sqlite`, `memory`, `fallback`), customers dated where
    /// `dated`.
    pub fn payloads(&self, dated: bool, sources: &[&'static str]) -> Vec<(&'static str, Value)> {
        self.steps(dated, sources)
            .into_iter()
            .map(|(source, mut steps)| (source, steps.remove(0)))
            .collect()
    }

    /// [`Asked::payloads`] of each step of a forecast, in step order: one
    /// payload where the query asks no forecast.
    pub fn steps(&self, dated: bool, sources: &[&'static str]) -> Vec<(&'static str, Vec<Value>)> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case(dated);
        sources
            .iter()
            .map(|&source| {
                let observed = match source {
                    "frames" => {
                        let index = RecordBatch::try_new(
                            Arc::new(Schema::new(vec![Field::new(
                                self.column,
                                self.frame_index.data_type().clone(),
                                true,
                            )])),
                            vec![Arc::clone(&self.frame_index)],
                        )
                        .unwrap();
                        let graph = graph_of(&shop(), dated);
                        return (source, frames::steps_warned(graph, &self.call(), &index).0);
                    }
                    "duckdb" => host::run(&given, &bases),
                    "sqlite" => host::run_sqlite(&given, &bases, &repository()),
                    "memory" => host::run_memory(&given, &bases, &layer::root()),
                    "fallback" => host::run_memory_over(
                        &given,
                        &fallback_source(&given, &bases),
                        &layer::root(),
                    ),
                    "memory_full" => host::run_memory_over(
                        &given,
                        &grouping_source(&given, &bases),
                        &layer::root(),
                    ),
                    other => panic!("no source {other}"),
                }
                .unwrap();
                let materialized = observed
                    .materialized
                    .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
                let mut steps = vec![materialized["payload"].clone()];
                steps.extend(observed.forecast);
                (source, steps)
            })
            .collect()
    }
}

/// `given`'s base and setup in the minimal non-SQL provider, which then
/// answers scans alone: every other read is the core's in-memory
/// fallback's, of its scans.
pub fn fallback_source(given: &Case, bases: &bases::Bases) -> Memory {
    let connection = sdm_testkit::duck::open().unwrap();
    let base = bases.get(&given.input.base).expect("the case's base");
    for statement in base.iter().chain(given.input.setup.iter().flatten()) {
        connection.execute_batch(statement).unwrap();
    }
    let mut memory = Memory::from_duckdb(&connection).unwrap();
    let mut declared = Memory::capabilities();
    declared.optional = Default::default();
    declared.fallback = Some(sdm_contract::data::FallbackLimits {
        max_rows: 1_000_000,
        max_bytes: 1 << 30,
    });
    memory.declared = Some(declared);
    memory
}

/// A customer of Lyon, 6, who joined on 1600-01-01, a day too far to hold
/// (the years 1677 to 2262), and has no transaction: as a setup statement.
pub const FAR_JOIN: &str = "INSERT INTO customers VALUES (6, 'Lyon', TIMESTAMP '1600-01-01', \
                            TIMESTAMP '2024-01-01', 'retail', DATE '2024-01-01')";

/// `given`'s customers and transactions as its base and setup build them in
/// DuckDB, held as frames: each time as DuckDB hands it over, in
/// microseconds, which hold a day too far for nanoseconds.
pub fn frames_of(given: &Case) -> Frames {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let connection = sdm_testkit::duck::open().unwrap();
    let base = bases.get(&given.input.base).expect("the case's base");
    for statement in base.iter().chain(given.input.setup.iter().flatten()) {
        connection.execute_batch(statement).unwrap();
    }
    let held = sdm_testkit::memory::Memory::from_duckdb(&connection).unwrap();
    let rows = |name: &str| {
        held.tables
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.rows.clone())
            .unwrap()
    };
    Frames::new(vec![
        ("customers", rows("customers")),
        ("transactions", rows("transactions")),
    ])
}

/// `given`'s base and setup in the minimal non-SQL provider declaring a
/// group across tables answered in full
/// ([`sdm_testkit::memory::memberships`]): it builds the membership and
/// grouped relations itself and answers every read of them.
pub fn grouping_source(given: &Case, bases: &bases::Bases) -> Memory {
    let connection = sdm_testkit::duck::open().unwrap();
    let base = bases.get(&given.input.base).expect("the case's base");
    for statement in base.iter().chain(given.input.setup.iter().flatten()) {
        connection.execute_batch(statement).unwrap();
    }
    let mut memory = Memory::from_duckdb(&connection).unwrap();
    memory.declared = Some(sdm_testkit::memory::memberships::capabilities());
    memory
}

/// The shop's rows as frames.
pub fn shop() -> Frames {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let days = |days: Vec<i64>| {
        Arc::new(TimestampNanosecondArray::from(
            days.into_iter()
                .map(|d| ANCHOR_NS + d * DAY_NS)
                .collect::<Vec<_>>(),
        )) as ArrayRef
    };
    let time = || Field::new("", DataType::Timestamp(TimeUnit::Nanosecond, None), true);
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let customers = batch(
        vec![
            Field::new("cid", DataType::Int64, true),
            Field::new("city", DataType::Utf8, true),
            time().with_name("joined"),
            time().with_name("cohort"),
            Field::new("segment", DataType::Utf8, true),
            Field::new("signup", DataType::Date32, true),
        ],
        vec![
            ints(CUSTOMERS.iter().map(|c| c.0).collect()),
            Arc::new(StringArray::from(
                CUSTOMERS.iter().map(|c| c.1).collect::<Vec<_>>(),
            )),
            days(CUSTOMERS.iter().map(|c| c.2).collect()),
            Arc::new(TimestampNanosecondArray::from(
                CUSTOMERS.iter().map(|c| cohort_ns(c.3)).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                CUSTOMERS.iter().map(|c| c.4).collect::<Vec<_>>(),
            )),
            Arc::new(Date32Array::from(
                CUSTOMERS
                    .iter()
                    .map(|c| i32::try_from(cohort_ns(c.3) / DAY_NS).unwrap())
                    .collect::<Vec<_>>(),
            )),
        ],
    );
    let transactions = batch(
        vec![
            Field::new("tid", DataType::Int64, true),
            Field::new("cid", DataType::Int64, true),
            Field::new("amount", DataType::Float64, true),
            time().with_name("paid"),
        ],
        vec![
            ints(TRANSACTIONS.iter().map(|t| t.0).collect()),
            ints(TRANSACTIONS.iter().map(|t| t.1).collect()),
            Arc::new(Float64Array::from(
                TRANSACTIONS.iter().map(|t| t.2).collect::<Vec<_>>(),
            )),
            days(TRANSACTIONS.iter().map(|t| t.3).collect()),
        ],
    );
    Frames::new(vec![
        ("customers", customers),
        ("transactions", transactions),
    ])
}

/// The frame graph of `frames`, the shop's, customers dated by `joined`
/// where `dated`.
pub fn graph_of(frames: &Frames, dated: bool) -> sdm_host::Attachment {
    frames.graph(|schema| {
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("cid", dated.then_some("joined")),
                _ => ("tid", Some("paid")),
            };
            table["primary_key"] = json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        schema["links"] = json!([[
            {"table": "transactions", "column": "cid"},
            {"table": "customers", "column": "cid"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = json!([]);
        }
    })
}

/// A cell of a payload as text: a text as it is, a number as its digits.
pub fn text(cell: &Value) -> String {
    match cell {
        Value::String(text) => text.clone(),
        Value::Object(number) if number.contains_key("number") => {
            number["number"].as_str().unwrap().to_owned()
        }
        other => panic!("not a text or a number: {other}"),
    }
}

/// What the DuckDB provider declares, but no optional request and the
/// in-memory fallback: a source that builds a table of groups itself and
/// answers nothing but scans, every other read the core's, as a source of
/// the caller's own may ([`host::run_declaring`]).
pub fn scans_only() -> sdm_contract::data::ProviderCapabilities {
    let mut declared = sdm_testkit::sql_source::SqlSource::of("duckdb")
        .provider()
        .unwrap()
        .capabilities;
    declared.optional = Default::default();
    declared.fallback = Some(sdm_contract::data::FallbackLimits {
        max_rows: 1_000_000,
        max_bytes: 1 << 30,
    });
    declared
}

/// Each request among `fetches` that reads a grouped relation, as
/// `{"request", "columns", "filters", "limit"}`, each filter by its kind.
pub fn grouped_requests(fetches: &[Value]) -> Vec<Value> {
    fetches
        .iter()
        .map(|f| &f["request"])
        .filter(|r| r["table"].get("group").is_some())
        .map(|r| {
            let kinds: Vec<&Value> = r["filters"]
                .as_array()
                .map(|filters| filters.iter().map(|f| &f["filter"]).collect())
                .unwrap_or_default();
            json!({"request": r["request"], "columns": r["columns"], "filters": kinds,
                "limit": r["limit"]})
        })
        .collect()
}

/// Each context example of `payload`, as `(entity, anchor's day, label)`,
/// sorted, the entity as [`text`] writes it.
pub fn context_labels(payload: &Value) -> Vec<(String, String, f64)> {
    let mut labels: Vec<(String, String, f64)> =
        context_examples::context_examples(&json!({ "payload": payload }))
            .into_iter()
            .map(|(entity, anchor, label)| (text(&entity), anchor[..10].to_owned(), label))
            .collect();
    labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    labels
}

/// The table of the combinations of `customers.(first, second)`.
pub fn combinations(first: &str, second: &str) -> String {
    names::value_table(
        "customers",
        &names::folded_key(&[first.to_owned(), second.to_owned()]),
    )
}

/// The table of combinations of `customers.(first, second)` in the
/// payload's `half`.
pub fn combinations_in<'p>(payload: &'p Value, half: &str, first: &str, second: &str) -> &'p Value {
    &payload[half]["related_tables"][combinations(first, second)]
}

/// Each key of the combinations of `customers.(city, segment)` in
/// `payload`, read back as `city segment` from the columns sent beside it.
pub fn shown_keys(payload: &Value) -> BTreeMap<String, String> {
    let mut shown = BTreeMap::new();
    for half in ["context", "predict"] {
        let table = combinations_in(payload, half, "city", "segment");
        let key = at(
            table,
            &names::folded_key(&["city".to_owned(), "segment".to_owned()]),
        );
        let city = at(table, &names::group_attribute("city"));
        let segment = at(table, &names::group_attribute("segment"));
        for row in table["rows"].as_array().unwrap() {
            shown.insert(
                text(&row[key]),
                format!("{} {}", text(&row[city]), text(&row[segment])),
            );
        }
    }
    shown
}

/// The context examples of `payload` as `(city segment, anchor's day,
/// label)`, sorted.
pub fn combination_labels(payload: &Value) -> Vec<(String, String, f64)> {
    let shown = shown_keys(payload);
    let mut labels: Vec<(String, String, f64)> = context_labels(payload)
        .into_iter()
        .map(|(key, day, label)| {
            let combination = shown
                .get(&key)
                .unwrap_or_else(|| panic!("no combination sent for {key:?}"));
            (combination.clone(), day, label)
        })
        .collect();
    labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    labels
}

pub fn labelled(rows: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    rows.iter()
        .map(|(group, day, label)| ((*group).to_owned(), (*day).to_owned(), *label))
        .collect()
}

/// The position of the column `name` among the columns of `rows`.
pub fn at(rows: &Value, name: &str) -> usize {
    let columns = rows["columns"].as_array().unwrap();
    columns
        .iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("no {name}: {columns:?}"))
}

/// Each row of `table` in the payload's `half` (`context` or `predict`):
/// the day of each of `columns` (the first ten characters of its text) and
/// its example's anchor's day, sorted.
pub fn dated_rows(
    payload: &Value,
    half: &str,
    table: &str,
    columns: &[&str],
) -> Vec<(Vec<String>, String)> {
    let examples = &payload[half]["instance_table"];
    let (id, anchor) = (
        at(examples, "instance_id"),
        at(examples, "__kumo_anchor_time"),
    );
    let anchors: Vec<(Value, String)> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row[id].clone(),
                row[anchor].as_str().unwrap()[..10].to_owned(),
            )
        })
        .collect();
    let rows = &payload[half]["related_tables"][table];
    let example = at(rows, "instance_id");
    let read: Vec<usize> = columns.iter().map(|c| at(rows, c)).collect();
    let mut found: Vec<(Vec<String>, String)> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let anchor = &anchors
                .iter()
                .find(|(id, _)| *id == row[example])
                .unwrap()
                .1;
            let values = read
                .iter()
                .map(|&at| row[at].as_str().unwrap().chars().take(10).collect())
                .collect();
            (values, anchor.clone())
        })
        .collect();
    found.sort();
    found
}
