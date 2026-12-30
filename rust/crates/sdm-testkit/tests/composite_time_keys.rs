// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A key of several columns with a time part, `budget.(store_key,
//! opened)`, with sales linked to it by both columns. SQLite stores the
//! time as text. Frames, DuckDB and SQLite each take and give back the
//! time part as a time, with the same labels. SQLite sends the model what
//! DuckDB sends it.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Float32Type, Int64Type, TimestampMicrosecondType, TimestampNanosecondType,
};
use arrow_array::{
    Array, ArrayRef, Date32Array, Float64Array, Int64Array, RecordBatch, StringArray, StructArray,
    TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::{Detail, Scalar};
use sdm_testkit::bases::{self, Bases};
use sdm_testkit::case::{self, Case};
use sdm_testkit::host::{self, Answer};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{context_labels, frames, repository};

/// A day, in nanoseconds.
const DAY: i64 = 86_400_000_000_000;
/// 2024-01-01 and 2024-02-01, in days since 1970.
const JAN1: i32 = 19_723;
const FEB1: i32 = 19_754;
const QUERY: &str = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH budget.(store_key, opened)";
/// Why a source refuses IDs not of its key's types.
const NOT_TYPED: &str = "Scoring IDs must be complete typed tuples in declared primary-key order.";
const SOURCES: [&str; 3] = ["frames", "duckdb", "sqlite"];

/// The SQL type of `opened`, the key's time part.
#[derive(Clone, Copy, Debug)]
enum Opened {
    Timestamp,
    Date,
}

/// Three budgets keyed by `(store_key, opened)`, with no time of their
/// own, and four sales linked to them by both columns, dated by `sold_at`:
///
/// | sale | budget          | amount | sold_at    |
/// |------|-----------------|--------|------------|
/// | 1    | (1, 2024-01-01) | 1.0    | 2024-01-20 |
/// | 2    | (1, 2024-02-01) | 2.0    | 2024-02-10 |
/// | 3    | (2, 2024-01-01) | 4.0    | 2024-02-15 |
/// | 4    | (1, 2024-01-01) | 8.0    | 2023-12-01 |
///
/// Budget (2, 2024-02-01) does not exist.
struct Budgets {
    opened: Opened,
    bases: Bases,
}

impl Budgets {
    fn new(opened: Opened) -> Budgets {
        Budgets {
            opened,
            bases: bases::load(&repository().join("contract/bases.yaml")).unwrap(),
        }
    }

    fn kind(&self) -> &'static str {
        match self.opened {
            Opened::Timestamp => "TIMESTAMP",
            Opened::Date => "DATE",
        }
    }

    /// `days` as frames hold `opened`.
    fn held(&self, days: &[i32]) -> ArrayRef {
        match self.opened {
            Opened::Timestamp => Arc::new(TimestampNanosecondArray::from(
                days.iter().map(|d| i64::from(*d) * DAY).collect::<Vec<_>>(),
            )),
            Opened::Date => Arc::new(Date32Array::from(days.to_vec())),
        }
    }

    /// 2024-01-01 as SQLite stores `opened`.
    fn stored(&self) -> &'static str {
        match self.opened {
            Opened::Timestamp => "2024-01-01 00:00:00",
            Opened::Date => "2024-01-01",
        }
    }

    /// The type `source` gives `opened` in its IDs.
    fn declared(&self, source: &str) -> DataType {
        match (source, self.opened) {
            ("sqlite", _) => DataType::Timestamp(TimeUnit::Nanosecond, None),
            (_, Opened::Date) => DataType::Date32,
            ("duckdb", _) => DataType::Timestamp(TimeUnit::Microsecond, None),
            _ => DataType::Timestamp(TimeUnit::Nanosecond, None),
        }
    }

    /// The case over a SQL source asking `ids`.
    fn case(&self, ids: &ArrayRef) -> Case {
        let path = repository().join("contract/cases/s1/base.binary.json");
        let mut given = case::load(&[path]).unwrap().remove(0).case;
        let kind = self.kind();
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            format!("CREATE TABLE budget (store_key BIGINT, opened {kind}, note VARCHAR)"),
            format!(
                "INSERT INTO budget VALUES (1, {kind} '2024-01-01', 'a'), \
                 (1, {kind} '2024-02-01', 'b'), (2, {kind} '2024-01-01', 'c')"
            ),
            format!(
                "CREATE TABLE sales (sale_key BIGINT, store_key BIGINT, opened {kind}, \
                 amount DOUBLE, sold_at TIMESTAMP)"
            ),
            format!(
                "INSERT INTO sales VALUES \
                 (1, 1, {kind} '2024-01-01', 1.0, TIMESTAMP '2024-01-20'), \
                 (2, 1, {kind} '2024-02-01', 2.0, TIMESTAMP '2024-02-10'), \
                 (3, 2, {kind} '2024-01-01', 4.0, TIMESTAMP '2024-02-15'), \
                 (4, 1, {kind} '2024-01-01', 8.0, TIMESTAMP '2023-12-01')"
            ),
        ]);
        given.input.pql = QUERY.into();
        let core = given.core.as_mut().unwrap();
        core.describe_source.as_mut().unwrap().source = json!({
            "tables": [],
            "primary_keys": {
                "budget": {"value": ["store_key", "opened"]},
                "sales": {"value": ["sale_key"]}
            },
            "time_columns": {"budget": {"value": null}, "sales": {"value": "sold_at"}},
            "relationships": [link()]
        });
        let materialize = core.materialize.as_mut().unwrap();
        materialize.indices = vec![];
        materialize.tuples = Some(Arc::clone(ids));
        core.predict = None;
        given.until = case::Until::Materialize;
        given
    }

    /// The same tables as frames.
    fn graph(&self) -> sdm_host::Attachment {
        let ints = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
        let field =
            |name: &str, array: &ArrayRef| Field::new(name, array.data_type().clone(), true);
        let opened = self.held(&[JAN1, FEB1, JAN1]);
        let budget = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("store_key", DataType::Int64, true),
                field("opened", &opened),
                Field::new("note", DataType::Utf8, true),
            ])),
            vec![
                ints(vec![1, 1, 2]),
                opened,
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .unwrap();
        let opened = self.held(&[JAN1, FEB1, JAN1, JAN1]);
        let day = |days: i32| i64::from(days) * DAY;
        let sold: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![
            day(JAN1 + 19),
            day(FEB1 + 9),
            day(FEB1 + 14),
            day(JAN1 - 31),
        ]));
        let sales = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("sale_key", DataType::Int64, true),
                Field::new("store_key", DataType::Int64, true),
                field("opened", &opened),
                Field::new("amount", DataType::Float64, true),
                field("sold_at", &sold),
            ])),
            vec![
                ints(vec![1, 2, 3, 4]),
                ints(vec![1, 1, 2, 1]),
                opened,
                Arc::new(Float64Array::from(vec![1.0, 2.0, 4.0, 8.0])),
                sold,
            ],
        )
        .unwrap();
        frames::Frames::new(vec![("budget", budget), ("sales", sales)]).graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                if table["name"] == "budget" {
                    table["primary_key"] = json!(["store_key", "opened"]);
                    table["time_column"] = Value::Null;
                } else {
                    table["primary_key"] = json!(["sale_key"]);
                    table["time_column"] = json!("sold_at");
                }
            }
            schema["links"] = json!([]);
            let inference = schema.get_mut("inference").unwrap();
            inference["links"] = json!([]);
            inference["composite_links"] = json!([link()]);
        })
    }

    /// A materialize of `ids` at 2024-03-01 over frames.
    fn frames_call() -> Value {
        json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
            "anchor_time": {"t": "ts", "v": (19_783 * DAY).to_string(), "unit": "ns", "zone": null},
            "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
            "most_parts": null})
    }

    /// The payload `source` materializes for `ids`.
    fn payload(&self, source: &str, ids: &ArrayRef) -> Value {
        let observed = match source {
            "frames" => return frames::payload(self.graph(), &Self::frames_call(), &index(ids)),
            "duckdb" => host::run(&self.case(ids), &self.bases),
            _ => host::run_sqlite(&self.case(ids), &self.bases, &repository()),
        }
        .unwrap();
        match observed.materialized {
            Some(materialized) => materialized["payload"].clone(),
            None => panic!("{source}: not materialized: {:?}", observed.answer),
        }
    }

    /// Why `source` refuses to materialize `ids`.
    fn refusal(&self, source: &str, ids: &ArrayRef) -> String {
        let answer = match source {
            "frames" => {
                let error = frames::refusal(self.graph(), &Self::frames_call(), &index(ids));
                return match error.fields.get("reason") {
                    Some(Detail::Scalar(Scalar::Utf8(reason))) => reason.clone(),
                    _ => panic!("frames: refused for no reason: {error:?}"),
                };
            }
            "duckdb" => host::run(&self.case(ids), &self.bases),
            _ => host::run_sqlite(&self.case(ids), &self.bases, &repository()),
        }
        .unwrap()
        .answer;
        match answer {
            Answer::Error { fields, .. } => fields["reason"].clone(),
            other => panic!("{source}: not refused: {other:?}"),
        }
    }

    /// The labels `source` gives at 2024-01-17.
    fn labels(&self, source: &str) -> RecordBatch {
        let call = json!({"query": QUERY, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": (i64::from(JAN1 + 16) * DAY).to_string(),
                "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let sqlite = repository();
        let on = match source {
            "frames" => return frames::labels(self.graph(), &call),
            "duckdb" => None,
            _ => Some(sqlite.as_path()),
        };
        host::labels_on(&self.case(&self.asked()), &self.bases, on, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("{source}: not labelled: {answer:?}"))
    }

    /// Budget (1, 2024-01-01), its time part a timestamp.
    fn asked(&self) -> ArrayRef {
        ids(Arc::new(TimestampNanosecondArray::from(vec![
            i64::from(JAN1) * DAY,
        ])))
    }
}

/// Sales to budgets by both columns.
fn link() -> Value {
    let at = |table: &str, column: &str| json!({"table": table, "column": column});
    json!([
        at("sales", "store_key"),
        at("sales", "opened"),
        at("budget", "store_key"),
        at("budget", "opened")
    ])
}

/// Store 1's budget, `opened` as given.
fn ids(opened: ArrayRef) -> ArrayRef {
    Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("store_key", DataType::Int64, true)),
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("opened", opened.data_type().clone(), true)),
            opened,
        ),
    ]))
}

/// `ids` as the batch a frames call is given.
fn index(ids: &ArrayRef) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "k",
            ids.data_type().clone(),
            true,
        )])),
        vec![Arc::clone(ids)],
    )
    .unwrap()
}

/// A budget's key as the payload holds it: both parts folded, the time as
/// nanoseconds since 1970.
fn key(store: i64, opened: i32) -> String {
    format!("i{store}\u{1f}t{}", i64::from(opened) * DAY)
}

/// The type of a budget's IDs as a payload's `client_entity_key` writes
/// it, `opened` of the type given.
fn written(opened: &DataType) -> Value {
    let opened = match opened {
        DataType::Date32 => json!({"type": "date32"}),
        DataType::Timestamp(TimeUnit::Microsecond, None) => {
            json!({"type": "timestamp", "unit": "us", "zone": null})
        }
        _ => json!({"type": "timestamp", "unit": "ns", "zone": null}),
    };
    json!({"type": "struct", "fields": [
        {"name": "store_key", "type": {"type": "int64"}, "nullable": false},
        {"name": "opened", "type": opened, "nullable": false}
    ]})
}

/// Each context example at 2024-03-01, counted by hand: its budget, its
/// anchor 30, 60 or 90 days before, and the budget's sales in the 30 days
/// after it. Sale 4 is before every window.
fn context_by_hand() -> Vec<(String, String, f64)> {
    let mut labels = Vec::new();
    for (budget, anchor, label) in [
        (key(1, JAN1), "2023-12-02", 0.0),
        (key(1, JAN1), "2024-01-01", 1.0),
        (key(1, JAN1), "2024-01-31", 0.0),
        (key(1, FEB1), "2023-12-02", 0.0),
        (key(1, FEB1), "2024-01-01", 0.0),
        (key(1, FEB1), "2024-01-31", 2.0),
        (key(2, JAN1), "2023-12-02", 0.0),
        (key(2, JAN1), "2024-01-01", 0.0),
        (key(2, JAN1), "2024-01-31", 4.0),
    ] {
        labels.push((budget, anchor.to_owned(), label));
    }
    labels
}

/// The instant of `times`' row `at`, in nanoseconds; a date's midnight.
fn instant(times: &ArrayRef, at: usize) -> i64 {
    match times.data_type() {
        DataType::Date32 => i64::from(times.as_primitive::<Date32Type>().value(at)) * DAY,
        DataType::Timestamp(TimeUnit::Microsecond, None) => {
            times.as_primitive::<TimestampMicrosecondType>().value(at) * 1_000
        }
        DataType::Timestamp(TimeUnit::Nanosecond, None) => {
            times.as_primitive::<TimestampNanosecondType>().value(at)
        }
        other => panic!("not a time: {other}"),
    }
}

/// Each label of `rows` by its budget, sorted: the store and the day
/// opened, in days since 1970. Each budget must be an integer and a time
/// of the type `opened`.
fn labelled(source: &str, rows: &RecordBatch, opened: &DataType) -> Vec<((i64, i64), f32)> {
    let entity = rows.column_by_name("ENTITY").unwrap().as_struct();
    assert_eq!(entity.column_names(), ["store_key", "opened"], "{source}");
    assert_eq!(
        [entity.column(0).data_type(), entity.column(1).data_type()],
        [&DataType::Int64, opened],
        "{source}"
    );
    let target = rows
        .column_by_name("TARGET")
        .unwrap()
        .as_primitive::<Float32Type>();
    let stores = entity.column(0).as_primitive::<Int64Type>();
    let mut found: Vec<((i64, i64), f32)> = (0..rows.num_rows())
        .map(|at| {
            let opened = instant(entity.column(1), at);
            assert_eq!(opened % DAY, 0, "{source}: not a midnight");
            ((stores.value(at), opened / DAY), target.value(at))
        })
        .collect();
    found.sort_by_key(|label| label.0);
    found
}

/// What `payload` sends the model, its examples in no order: every part
/// but the client's own key types, and each example's rows beside its
/// entity, anchor and label, the example's number left out.
fn sent(payload: &Value) -> (Value, BTreeMap<String, Vec<String>>) {
    let mut rest = payload.clone();
    let parts = rest.as_object_mut().unwrap();
    parts.remove("client_entity_key");
    let mut examples = BTreeMap::new();
    for half in ["context", "predict"] {
        let sent = parts.remove(half).unwrap();
        let mut named = BTreeMap::new();
        for (number, row) in by_instance(&sent["instance_table"]) {
            named.insert(number, format!("{half} {row}"));
        }
        let mut rows: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (table, held) in sent["related_tables"].as_object().unwrap() {
            for (number, row) in by_instance(held) {
                rows.entry(named[&number].clone())
                    .or_default()
                    .push(format!("{table} {} {row}", held["columns"]));
            }
        }
        for example in named.into_values() {
            let mut beside = rows.remove(&example).unwrap_or_default();
            beside.sort();
            examples.insert(example, beside);
        }
    }
    (rest, examples)
}

/// Each row of `table` by its example's number, without it.
fn by_instance(table: &Value) -> Vec<(String, Value)> {
    let at = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .position(|c| c == "instance_id")
        .unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let mut row = row.as_array().unwrap().clone();
            let number = row.remove(at);
            (number.to_string(), Value::from(row))
        })
        .collect()
}

/// Budget (1, 2024-01-01), asked by a timestamp, is predicted for on every
/// source. Each source declares the IDs' time part as a time. Every source
/// gives the same context examples and labels.
///
/// Assumptions:
/// - The prediction is at 2024-03-01; its context examples are every budget
///   at 2024-01-31, 2024-01-01 and 2023-12-02 ([`context_by_hand`]).
/// - DuckDB holds a timestamp in microseconds and frames in nanoseconds;
///   both hold a date as a date. SQLite holds text, read as nanoseconds.
#[test]
fn a_time_part_of_a_key_is_asked_and_given_back_as_a_time_on_every_source() {
    for opened in [Opened::Timestamp, Opened::Date] {
        let budgets = Budgets::new(opened);
        for source in SOURCES {
            let payload = budgets.payload(source, &budgets.asked());
            let named = format!("{source} {opened:?}");

            assert_eq!(
                payload["client_entity_key"]["dtype"],
                written(&budgets.declared(source)),
                "{named}"
            );
            assert_eq!(
                payload["predict"]["instance_table"]["rows"][0][1],
                json!(key(1, JAN1)),
                "{named}"
            );
            assert_eq!(context_labels(&payload), context_by_hand(), "{named}");
        }
    }
}

/// SQLite sends the model what DuckDB sends it: the same schema, the time
/// part as a time, and the same rows beside each example.
///
/// Assumptions:
/// - Both run the same materialize of budget (1, 2024-01-01); only the
///   client's own key types differ, by how each source holds a time.
#[test]
fn sqlite_sends_the_model_what_duckdb_sends_for_a_key_with_a_time_part() {
    for opened in [Opened::Timestamp, Opened::Date] {
        let budgets = Budgets::new(opened);

        let on_sqlite = sent(&budgets.payload("sqlite", &budgets.asked()));
        let on_duckdb = sent(&budgets.payload("duckdb", &budgets.asked()));

        assert_eq!(on_sqlite.0, on_duckdb.0, "{opened:?}");
        assert_eq!(on_sqlite.1, on_duckdb.1, "{opened:?}");
    }
}

/// The labels route gives each budget back with its time part as a time,
/// labelled by the sales of that budget alone, on every source.
///
/// Assumptions:
/// - At 2024-01-17, sales 1, 2 and 3 are in the 30 days after; sale 4 is
///   before. Linked by store alone, budget (1, 2024-01-01) would have 3.0.
#[test]
fn the_labels_of_a_key_with_a_time_part_join_its_sales_by_both_columns() {
    for opened in [Opened::Timestamp, Opened::Date] {
        let budgets = Budgets::new(opened);
        for source in SOURCES {
            let rows = budgets.labels(source);

            assert_eq!(
                labelled(source, &rows, &budgets.declared(source)),
                [
                    ((1, i64::from(JAN1)), 1.0),
                    ((1, i64::from(FEB1)), 2.0),
                    ((2, i64::from(JAN1)), 4.0)
                ],
                "{source} {opened:?}"
            );
        }
    }
}

/// Budget (1, 2024-01-01), asked by the text SQLite stores its time part
/// as, is refused on every source: text is not the part's type.
///
/// Assumptions:
/// - The loader stores a timestamp as `2024-01-01 00:00:00` and a date as
///   `2024-01-01`.
#[test]
fn a_key_asked_by_the_stored_text_of_its_time_part_is_refused_on_every_source() {
    for opened in [Opened::Timestamp, Opened::Date] {
        let budgets = Budgets::new(opened);
        let as_text = ids(Arc::new(StringArray::from(vec![budgets.stored()])));
        for source in SOURCES {
            assert_eq!(
                budgets.refusal(source, &as_text),
                NOT_TYPED,
                "{source} {opened:?}"
            );
        }
    }
}
