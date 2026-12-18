// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each value of a date or timestamp column,
//! `FOR EACH customers.born`, on frames, DuckDB and SQLite, which stores a
//! time as text: each source gives the same groups, read as times, the
//! same labels and the same model input.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, TimestampNanosecondType};
use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::names;
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{context_labels, fallback_source, frames, repository};

const DAY_NS: i64 = 86_400_000_000_000;

/// The days since 1970-01-01 of `date`, `YYYY-MM-DD`, by H. Hinnant's
/// `days_from_civil`.
fn days(date: &str) -> i64 {
    let part = |range: std::ops::Range<usize>| date[range].parse::<i64>().unwrap();
    let (year, month, day) = (part(0..4), part(5..7), part(8..10));
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Customers and their transactions, each customer of a birth day held as
/// a date or as a timestamp, every customer joined on 2023-01-01.
struct Births {
    /// Whether the birth day is a `DATE`; else a `TIMESTAMP`.
    date: bool,
    /// Whether customers are dated by the day they joined; else they have
    /// no time column, and a source builds the table of birth days itself.
    dated: bool,
    /// `(cid, born)`.
    customers: Vec<(i64, &'static str)>,
    /// `(tid, cid, amount, day)`.
    transactions: Vec<(i64, i64, f64, &'static str)>,
    /// The prediction's anchor.
    anchor: &'static str,
    /// The birth day predicted for.
    asked: &'static str,
}

/// The query, the same on every source.
const QUERY: &str = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.born";

impl Births {
    /// `base.binary`, its tables replaced by these, asked [`QUERY`] for
    /// [`Births::asked`] at [`Births::anchor`].
    fn case(&self) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        let kind = if self.date { "DATE" } else { "TIMESTAMP" };
        let customers: Vec<String> = self
            .customers
            .iter()
            .map(|(cid, born)| format!("({cid}, {kind} '{born}', TIMESTAMP '2023-01-01')"))
            .collect();
        let transactions: Vec<String> = self
            .transactions
            .iter()
            .map(|(tid, cid, amount, at)| format!("({tid}, {cid}, {amount:?}, TIMESTAMP '{at}')"))
            .collect();
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            format!("CREATE TABLE customers (cid BIGINT, born {kind}, joined TIMESTAMP)"),
            format!("INSERT INTO customers VALUES {}", customers.join(", ")),
            "CREATE TABLE transactions (tid BIGINT, cid BIGINT, amount DOUBLE, paid TIMESTAMP)"
                .into(),
            format!(
                "INSERT INTO transactions VALUES {}",
                transactions.join(", ")
            ),
        ]);
        given.input.pql = QUERY.into();
        let core = given.core.as_mut().unwrap();
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": {"customers": {"value": ["cid"]}, "transactions": {"value": ["tid"]}},
            "time_columns": {
                "customers": {"value": if self.dated { json!("joined") } else { Value::Null }},
                "transactions": {"value": "paid"}
            },
            "relationships": [[
                {"table": "transactions", "column": "cid"},
                {"table": "customers", "column": "cid"}
            ]]
        });
        let materialize = core.materialize.as_mut().unwrap();
        materialize.indices = vec![json!({"t": "ts", "v": self.ns(self.asked).to_string(),
            "unit": "ns", "zone": null})];
        materialize.anchor_time = json!({"t": "ts", "v": self.ns(self.anchor).to_string(),
            "unit": "ns", "zone": null});
        given
    }

    fn ns(&self, date: &str) -> i64 {
        days(date) * DAY_NS
    }

    /// The tables as frames, described as on a source.
    fn graph(&self) -> sdm_host::Attachment {
        let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let times = |dates: Vec<&str>| {
            Arc::new(TimestampNanosecondArray::from(
                dates.into_iter().map(|d| self.ns(d)).collect::<Vec<_>>(),
            )) as ArrayRef
        };
        let time =
            |name: &str| Field::new(name, DataType::Timestamp(TimeUnit::Nanosecond, None), true);
        let born: Vec<&str> = self.customers.iter().map(|c| c.1).collect();
        let (born_field, born_values) = if self.date {
            (
                Field::new("born", DataType::Date32, true),
                Arc::new(Date32Array::from(
                    born.iter()
                        .map(|d| i32::try_from(days(d)).unwrap())
                        .collect::<Vec<_>>(),
                )) as ArrayRef,
            )
        } else {
            (time("born"), times(born))
        };
        let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
            RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
        };
        let customers = batch(
            vec![
                Field::new("cid", DataType::Int64, true),
                born_field,
                time("joined"),
            ],
            vec![
                ints(self.customers.iter().map(|c| c.0).collect()),
                born_values,
                times(vec!["2023-01-01"; self.customers.len()]),
            ],
        );
        let transactions = batch(
            vec![
                Field::new("tid", DataType::Int64, true),
                Field::new("cid", DataType::Int64, true),
                Field::new("amount", DataType::Float64, true),
                time("paid"),
            ],
            vec![
                ints(self.transactions.iter().map(|t| t.0).collect()),
                ints(self.transactions.iter().map(|t| t.1).collect()),
                Arc::new(Float64Array::from(
                    self.transactions.iter().map(|t| t.2).collect::<Vec<_>>(),
                )),
                times(self.transactions.iter().map(|t| t.3).collect()),
            ],
        );
        frames::Frames::new(vec![
            ("customers", customers),
            ("transactions", transactions),
        ])
        .graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "customers" => ("cid", self.dated.then_some("joined")),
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

    /// The payload of the materialize on each of `sources` (`frames`,
    /// `duckdb`, `sqlite`).
    fn payloads(&self, sources: &[&'static str]) -> Vec<(&'static str, Value)> {
        let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
        let given = self.case();
        sources
            .iter()
            .map(|&source| {
                let observed = match source {
                    "frames" => {
                        let index = RecordBatch::try_new(
                            Arc::new(Schema::new(vec![Field::new(
                                "born",
                                DataType::Timestamp(TimeUnit::Nanosecond, None),
                                true,
                            )])),
                            vec![Arc::new(TimestampNanosecondArray::from(vec![
                                self.ns(self.asked),
                            ]))],
                        )
                        .unwrap();
                        let call = json!({"candidate_prediction": null, "query": QUERY,
                            "candidates": null,
                            "anchor_time": {"t": "ts", "v": self.ns(self.anchor).to_string(),
                                "unit": "ns", "zone": null},
                            "seed": null, "unseeded": false, "anchor_entity": false,
                            "options": [], "most_parts": null});
                        return (source, frames::payload(self.graph(), &call, &index));
                    }
                    "duckdb" => host::run(&given, &bases),
                    "sqlite" => host::run_sqlite(&given, &bases, &repository()),
                    "fallback" => host::run_memory_over(
                        &given,
                        &fallback_source(&given, &bases),
                        &layer::root(),
                    ),
                    other => panic!("no source {other}"),
                }
                .unwrap();
                let materialized = observed
                    .materialized
                    .unwrap_or_else(|| panic!("{source}: not materialized: {:?}", observed.answer));
                (source, materialized["payload"].clone())
            })
            .collect()
    }
}

/// The rows of `table` in the payload's prediction half.
fn predicted_rows(payload: &Value, table: &str) -> usize {
    payload["predict"]["related_tables"][table]["rows"]
        .as_array()
        .map_or(0, Vec::len)
}

/// Each context example of `payload` as `(birth day, anchor's day, label)`,
/// the birth day the first ten characters of its key's text.
fn labels(payload: &Value) -> Vec<(String, String, f64)> {
    context_labels(payload)
        .into_iter()
        .map(|(born, day, label)| (born[..10].to_owned(), day, label))
        .collect()
}

/// The reproduction: two customers born on 1990-01-01, one transaction
/// each in the 30 days after 2024-02-01 (1.0 on 2024-02-05, 2.0 on
/// 2024-02-20) and one long before (4.0 on 2023-06-01).
fn twins() -> Births {
    Births {
        date: false,
        dated: true,
        customers: vec![(1, "1990-01-01"), (2, "1990-01-01")],
        transactions: vec![
            (1, 1, 1.0, "2024-02-05"),
            (2, 2, 2.0, "2024-02-20"),
            (3, 1, 4.0, "2023-06-01"),
        ],
        anchor: "2024-03-02",
        asked: "1990-01-01",
    }
}

/// A birth day held as a timestamp sums its customers' transactions on
/// every source: 3.0 after 2024-02-01, and the prediction's model input
/// holds both customers.
///
/// Assumptions:
/// - The prediction's anchor is 2024-03-02, so a context anchor falls on
///   2024-02-01, the anchors stepping back by the 30-day window.
/// - Every other context anchor's window holds no transaction: the one
///   before them all, 2023-06-01, precedes the earliest anchor.
/// - The label at 2024-02-01 is counted by hand: 1.0 + 2.0 = 3.0.
#[test]
fn a_birth_day_sums_its_customers_transactions_on_every_source() {
    for (source, payload) in twins().payloads(&["frames", "duckdb", "sqlite"]) {
        let found = labels(&payload);
        assert!(
            found.contains(&("1990-01-01".to_owned(), "2024-02-01".to_owned(), 3.0)),
            "{source}: {found:?}"
        );
        assert!(
            found
                .iter()
                .all(|(_, day, label)| day == "2024-02-01" || *label == 0.0),
            "{source}: {found:?}"
        );
        assert_eq!(predicted_rows(&payload, "customers"), 2, "{source}");
    }
}

/// Four customers of three birth days, and their transactions around two
/// past anchors.
fn three_birth_days(date: bool, dated: bool) -> Births {
    Births {
        date,
        dated,
        customers: vec![
            (1, "1990-01-01"),
            (2, "1990-01-01"),
            (3, "1985-06-15"),
            (4, "2000-12-31"),
        ],
        transactions: vec![
            (1, 1, 1.0, "2023-12-10"),
            (2, 2, 2.0, "2024-01-10"),
            (3, 3, 4.0, "2024-01-20"),
            (4, 1, 8.0, "2024-02-05"),
            (5, 4, 16.0, "2024-02-20"),
            (6, 3, 32.0, "2024-03-05"),
        ],
        anchor: "2024-03-01",
        asked: "1990-01-01",
    }
}

/// The context examples of [`three_birth_days`], as `(birth day, anchor's
/// day, label)`, worked out by hand: the anchors are 2024-01-01 and
/// 2024-01-31, the earliest transaction (2023-12-10) after 2023-12-02;
/// 1990-01-01 (customers 1 and 2) 2.0 (transaction 2), then 8.0 (4);
/// 1985-06-15 (customer 3) 4.0 (3), then 0.0, its transaction 6 after the
/// prediction's anchor; 2000-12-31 (customer 4) 0.0, then 16.0 (5).
fn three_labels() -> Vec<(String, String, f64)> {
    [
        ("1985-06-15", "2024-01-01", 4.0),
        ("1985-06-15", "2024-01-31", 0.0),
        ("1990-01-01", "2024-01-01", 2.0),
        ("1990-01-01", "2024-01-31", 8.0),
        ("2000-12-31", "2024-01-01", 0.0),
        ("2000-12-31", "2024-01-31", 16.0),
    ]
    .iter()
    .map(|(born, day, label)| ((*born).to_owned(), (*day).to_owned(), *label))
    .collect()
}

/// What a payload holds of the groups: in each half, its examples (each
/// group's key, anchor and label), the table of the groups, and each
/// example's customers by their birth day and join day.
fn of_the_groups(payload: &Value) -> Value {
    let table = names::value_table("customers", "born");
    let mut found = json!({});
    for half in ["context", "predict"] {
        found[half] = json!({
            "examples": payload[half]["instance_table"],
            "groups": payload[half]["related_tables"][&table],
            "customers": format!(
                "{:?}",
                groups::dated_rows(payload, half, "customers", &["born", "joined"])
            ),
        });
    }
    found
}

/// Three birth days held as timestamps give the same groups, labels and
/// model input on every source: SQLite's payload is DuckDB's, and both,
/// like a source read through the core's in-memory fallback, hold what
/// frames hold of the groups.
///
/// Assumptions:
/// - Each label is counted by hand ([`three_labels`]).
/// - Frames and a source's payloads differ apart from the groups, a
///   source's tables keyed by generated keys; what they hold of the groups
///   is compared ([`of_the_groups`]).
#[test]
fn three_birth_days_held_as_timestamps_are_alike_on_every_source() {
    let payloads =
        three_birth_days(false, true).payloads(&["frames", "duckdb", "sqlite", "fallback"]);
    for (source, payload) in &payloads {
        assert_eq!(labels(payload), three_labels(), "{source}");
    }
    let (frames, duckdb, sqlite) = (&payloads[0].1, &payloads[1].1, &payloads[2].1);
    assert_eq!(sqlite, duckdb);
    assert_eq!(of_the_groups(sqlite), of_the_groups(frames));
    assert_eq!(of_the_groups(&payloads[3].1), of_the_groups(frames));
}

/// Three birth days held as dates give the same groups, each a midnight,
/// labels and model input on frames, on DuckDB, which holds a date, on
/// SQLite, which stores a date as its text, and on a source read through
/// the core's in-memory fallback.
///
/// Assumptions:
/// - Each label is counted by hand ([`three_labels`]).
/// - What the payloads hold of the groups is compared ([`of_the_groups`]).
#[test]
fn three_birth_days_held_as_dates_are_alike_on_every_source() {
    let payloads =
        three_birth_days(true, true).payloads(&["frames", "duckdb", "sqlite", "fallback"]);
    for (source, payload) in &payloads {
        assert_eq!(labels(payload), three_labels(), "{source}");
        assert_eq!(
            context_labels(payload)[0].0,
            "1985-06-15T00:00:00.000000Z",
            "{source}"
        );
    }
    for (source, payload) in &payloads[1..] {
        assert_eq!(
            of_the_groups(payload),
            of_the_groups(&payloads[0].1),
            "{source}"
        );
    }
}

/// The labels at 2024-01-01 of [`three_birth_days`], as `(birth day,
/// label)`, worked out by hand over the 30 days after: 1985-06-15 4.0
/// (transaction 3), 1990-01-01 2.0 (2), 2000-12-31 0.0.
fn labels_at_new_year() -> Vec<(String, f64)> {
    [
        ("1985-06-15", 4.0),
        ("1990-01-01", 2.0),
        ("2000-12-31", 0.0),
    ]
    .iter()
    .map(|(born, label)| ((*born).to_owned(), *label))
    .collect()
}

/// The labels' rows as `(birth day, label)`, sorted, each birth day read
/// from its entity, which must be its midnight's timestamp in
/// nanoseconds, as frames give a date.
fn labelled(source: &str, rows: &RecordBatch) -> Vec<(String, f64)> {
    let entity = rows.column(0);
    assert_eq!(
        entity.data_type(),
        &DataType::Timestamp(TimeUnit::Nanosecond, None),
        "{source}"
    );
    let entity = entity.as_primitive::<TimestampNanosecondType>();
    let target = rows.column(2).as_primitive::<Float32Type>();
    let mut found: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            let ns = entity.value(row);
            assert_eq!(ns % DAY_NS, 0, "{source}: not a midnight");
            (civil(ns / DAY_NS), f64::from(target.value(row)))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// The date `YYYY-MM-DD` of `days` since 1970-01-01, by H. Hinnant's
/// `civil_from_days`.
fn civil(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// On the labels route, a birth day held as a date is given back as its
/// midnight's timestamp on frames, DuckDB, SQLite and a source read
/// through the core's in-memory fallback, each labelled with its
/// customers' spending.
///
/// Assumptions:
/// - The labels are asked at 2024-01-01; every customer joined before.
/// - Each label is counted by hand ([`labels_at_new_year`]).
#[test]
fn a_birth_day_held_as_a_date_is_its_midnight_on_the_labels_route() {
    let births = three_birth_days(true, true);
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let call = json!({"query": QUERY, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": births.ns("2024-01-01").to_string(), "unit": "ns",
            "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let on = |sqlite: Option<&std::path::Path>| {
        host::labels_on(&births.case(), &bases, sqlite, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("not labelled: {answer:?}"))
    };
    assert_eq!(
        labelled("frames", &frames::labels(births.graph(), &call)),
        labels_at_new_year()
    );
    assert_eq!(labelled("duckdb", &on(None)), labels_at_new_year());
    assert_eq!(
        labelled("sqlite", &on(Some(&repository()))),
        labels_at_new_year()
    );
    let given = births.case();
    let fallback = host::labels_on_memory(
        &given,
        &fallback_source(&given, &bases),
        &layer::root(),
        &call,
    )
    .unwrap()
    .unwrap_or_else(|answer| panic!("fallback: not labelled: {answer:?}"));
    assert_eq!(labelled("fallback", &fallback), labels_at_new_year());
}

/// On the materialize route, a birth day held as a date is the text of its
/// midnight in the prediction's examples on frames, DuckDB, SQLite and a
/// source read through the core's in-memory fallback, and in the
/// prediction rows on DuckDB, SQLite and that source.
///
/// Assumptions:
/// - The prediction is asked for 1990-01-01; this host predicts on a
///   source only, through its scripted endpoint.
#[test]
fn a_birth_day_held_as_a_date_is_its_midnight_on_the_materialize_route() {
    let births = three_birth_days(true, true);
    let midnight = "1990-01-01T00:00:00.000000Z";
    for (source, payload) in births.payloads(&["frames", "duckdb", "sqlite", "fallback"]) {
        let examples = &payload["predict"]["instance_table"];
        let entity = groups::at(examples, "__kumo_entity_ref_0");
        assert_eq!(examples["rows"][0][entity], midnight, "{source}");
    }
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    for (source, observed) in [
        ("duckdb", host::run(&births.case(), &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&births.case(), &bases, &repository()).unwrap(),
        ),
        (
            "fallback",
            host::run_memory_over(
                &births.case(),
                &fallback_source(&births.case(), &bases),
                &layer::root(),
            )
            .unwrap(),
        ),
    ] {
        let host::Answer::Predicted(answer) = &observed.answer else {
            panic!("{source}: not predicted: {:?}", observed.answer)
        };
        let ids: Vec<&Value> = answer["result"]["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| &row[1])
            .collect();
        assert_eq!(ids, [&json!({"utf8": midnight})], "{source}");
    }
}

/// Where customers have no time column, a source builds the table of
/// birth days itself: SQLite's, read as times, are the groups frames and
/// DuckDB give, asked for by a timestamp, with the same labels.
///
/// Assumptions:
/// - Every customer joined before the context anchors, so the labels are
///   those where customers are dated ([`three_labels`]).
#[test]
fn three_birth_days_of_undated_customers_are_alike_on_every_source() {
    let payloads = three_birth_days(false, false).payloads(&["frames", "duckdb", "sqlite"]);
    for (source, payload) in &payloads {
        assert_eq!(labels(payload), three_labels(), "{source}");
    }
    assert_eq!(payloads[2].1, payloads[1].1);
    assert_eq!(of_the_groups(&payloads[2].1), of_the_groups(&payloads[0].1));
}
