// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The report of the rows each link a route follows leaves unlinked: the
//! same counts on frames, DuckDB's SQL, SQLite and the minimal non-SQL
//! provider (`sdm_testkit::memory`), for the same rows; a link to a key of
//! one date counted as well; each link counted once a run; and a link to a
//! table the run holds in memory read whole, the run answering.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::AttachmentId;
use sdm_contract::ops::{Operation, OperationResult};
use sdm_contract::run::StartRun;
use sdm_contract::{CONTRACT_VERSION, ControlMessage, Step};
use sdm_host::{ArrowData, Attachment, Attachments, HostRun, default_root, encode, read};
use sdm_testkit::case::{self, Case};
use sdm_testkit::{bases, host, layer};
use serde_json::{Value, json};

#[path = "support/context_examples.rs"]
mod context_examples;
use context_examples::context_examples;

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Each child's link to its parent's key, a float: one names parent 1,
/// one parent 3, one no parent (2.5), and two are empty (NaN, null).
const LINKS: [Option<f64>; 5] = [Some(1.0), Some(3.0), Some(2.5), Some(f64::NAN), None];

/// The same links as integers: 1, 3, one naming no parent (9), and two
/// empty.
const WHOLE: [Option<i64>; 5] = [Some(1), Some(3), Some(9), None, None];

/// Each child's day, and the same in seconds since the epoch.
const DAYS: [(&str, i64); 5] = [
    ("2023-11-01", 1_698_796_800),
    ("2023-12-01", 1_701_388_800),
    ("2024-01-10", 1_704_844_800),
    ("2024-02-01", 1_706_745_600),
    ("2024-02-20", 1_708_387_200),
];

const QUERY: &str = "PREDICT COUNT(children.*, 0, 30, days) FOR EACH parents.pid";

/// Each child's link as SQL writes it: [`LINKS`] as floats, NaN loaded as
/// the null a source with no NaN stores where `nan_as_null`; else
/// [`WHOLE`].
fn written(float: bool, nan_as_null: bool) -> Vec<String> {
    if !float {
        return WHOLE
            .iter()
            .map(|link| link.map_or("NULL".to_owned(), |v| v.to_string()))
            .collect();
    }
    LINKS
        .iter()
        .map(|link| match link {
            Some(value) if value.is_nan() && nan_as_null => "NULL".to_owned(),
            Some(value) if value.is_nan() => "'NaN'::DOUBLE".to_owned(),
            Some(value) => format!("{value:?}"),
            None => "NULL".to_owned(),
        })
        .collect()
}

/// `base.binary`, its tables replaced by parents keyed 1 to 3 and children
/// linked to them ([`written`]), asked [`QUERY`].
fn linked(float: bool, nan_as_null: bool) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let children: Vec<String> = written(float, nan_as_null)
        .iter()
        .enumerate()
        .map(|(at, link)| format!("({at}, {link}, TIMESTAMP '{}')", DAYS[at].0))
        .collect();
    let link_type = if float { "DOUBLE" } else { "BIGINT" };
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE parents AS SELECT i::BIGINT AS pid FROM range(1, 4) t(i)".into(),
        format!("CREATE TABLE children (cid BIGINT, pid {link_type}, seen TIMESTAMP)"),
        format!("INSERT INTO children VALUES {}", children.join(", ")),
    ]);
    given.input.pql = QUERY.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"parents": {"value": ["pid"]}, "children": {"value": ["cid"]}},
        "time_columns": {"parents": {"value": null}, "children": {"value": "seen"}},
        "relationships": [[
            {"table": "children", "column": "pid"},
            {"table": "parents", "column": "pid"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices =
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    given
}

/// Each report of unlinked rows among `warnings`, as `[source, target,
/// missing, unmatched]`, each field's value (`{"t": type, "v": value}`).
fn reported(warnings: &[Value]) -> Vec<[Value; 4]> {
    let field = |warning: &Value, name: &str| warning["fields"][name]["v"].clone();
    warnings
        .iter()
        .filter(|w| w["fields"].get("unmatched").is_some())
        .map(|w| {
            [
                field(w, "source"),
                field(w, "target"),
                field(w, "missing"),
                field(w, "unmatched"),
            ]
        })
        .collect()
}

/// Runs `operation` over frames to its result, the warnings it gave added
/// to `warnings` as `{"code", "fields"}`.
fn run(
    operation: Value,
    attachments: Attachments,
    warnings: &mut Vec<Value>,
) -> (HostRun, OperationResult) {
    let operation: Operation = serde_json::from_value(operation).unwrap();
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation,
    })))
    .unwrap();
    let handle = HostRun::start(&default_root(), &message, attachments).unwrap();
    let next = handle.next().unwrap();
    if let Ok(Some(out)) = handle.take_warnings()
        && let Ok(ControlMessage::Warnings { warnings: given }) = read(&out)
    {
        warnings.extend(
            given
                .into_iter()
                .map(|w| json!({"code": w.code, "fields": w.fields})),
        );
    }
    let ControlMessage::Step(Step::Done { result }) = read(&next).unwrap() else {
        panic!("a frames run asked for data")
    };
    (handle, result)
}

fn bytes(value: &Value) -> Attachment {
    Attachment::Bytes(serde_json::to_vec(value).unwrap())
}

fn taken(handle: &HostRun, id: AttachmentId) -> Value {
    match handle.take_attachment(id).unwrap() {
        Some(Attachment::Bytes(bytes)) => serde_json::from_slice(&bytes).unwrap(),
        _ => panic!("no bytes attachment {id:?}"),
    }
}

/// The warnings a materialize of [`QUERY`] gives over the same rows as
/// frames, the links floats or integers.
fn on_frames(float: bool) -> Vec<Value> {
    let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let parents = batch(
        vec![Field::new("pid", DataType::Int64, true)],
        vec![ints(vec![1, 2, 3])],
    );
    let children = batch(
        vec![
            Field::new("cid", DataType::Int64, true),
            Field::new(
                "pid",
                if float {
                    DataType::Float64
                } else {
                    DataType::Int64
                },
                true,
            ),
            Field::new(
                "seen",
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                true,
            ),
        ],
        vec![
            ints((0..LINKS.len() as i64).collect()),
            if float {
                Arc::new(Float64Array::from(LINKS.to_vec())) as ArrayRef
            } else {
                Arc::new(Int64Array::from(WHOLE.to_vec()))
            },
            Arc::new(TimestampNanosecondArray::from(
                DAYS.iter()
                    .map(|(_, seconds)| seconds * 1_000_000_000)
                    .collect::<Vec<_>>(),
            )),
        ],
    );
    let tables = [("parents", parents), ("children", children)];
    let names: Vec<&str> = tables.iter().map(|(n, _)| *n).collect();
    let arrow =
        |rows: &RecordBatch| Attachment::Arrow(ArrowData::new(rows.schema(), vec![rows.clone()]));
    let mut warnings = Vec::new();
    let mut attached: Attachments = BTreeMap::from([(AttachmentId(1), bytes(&json!(names)))]);
    for (at, (_, rows)) in tables.iter().enumerate() {
        attached.insert(AttachmentId(2 + at as u32), arrow(rows));
    }
    let (handle, result) = run(
        json!({"op": "describe_frame_tables", "names": 1, "tables": [2, 3]}),
        attached,
        &mut warnings,
    );
    let OperationResult::DirectValue(value) = result else {
        panic!("the frames were not described")
    };
    let mut schema = taken(&handle, value.value);
    for table in schema["tables"].as_array_mut().unwrap() {
        let (key, time) = match table["name"].as_str().unwrap() {
            "parents" => (json!(["pid"]), Value::Null),
            _ => (json!(["cid"]), json!("seen")),
        };
        table["primary_key"] = key;
        table["time_column"] = time;
    }
    schema["links"] = json!([[
        {"table": "children", "column": "pid"},
        {"table": "parents", "column": "pid"}
    ]]);
    if let Some(inference) = schema.get_mut("inference") {
        inference["links"] = json!([]);
    }
    let mut attached: Attachments = BTreeMap::from([
        (AttachmentId(1), bytes(&schema)),
        (AttachmentId(2), bytes(&json!(names))),
    ]);
    for (at, (_, rows)) in tables.iter().enumerate() {
        attached.insert(AttachmentId(3 + at as u32), arrow(rows));
    }
    let (handle, result) = run(
        json!({"op": "prepare_frame_graph", "schema": 1, "names": 2, "tables": [3, 4]}),
        attached,
        &mut warnings,
    );
    let OperationResult::PreparedFrameGraph(prepared) = result else {
        panic!("the frame graph was not prepared")
    };
    let graph = handle.take_attachment(prepared.graph).unwrap().unwrap();
    let call = json!({"candidate_prediction": null, "query": QUERY, "candidates": null,
        "anchor_time": {"t": "ts", "v": "1709251200000000000", "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("pid", DataType::Int64, true)])),
        vec![ints(vec![1, 2])],
    )
    .unwrap();
    let mut materialized = Vec::new();
    run(
        json!({"op": "materialize_frames", "graph": 1, "input": 2, "indices": 3}),
        BTreeMap::from([
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), arrow(&indices)),
        ]),
        &mut materialized,
    );
    materialized
}

/// The count a report gives every source for [`LINKS`] and [`WHOLE`]:
/// two empty, one unmatched.
fn two_empty_one_unmatched() -> [[Value; 4]; 1] {
    [[
        json!("children.pid"),
        json!("parents.pid"),
        json!("2"),
        json!("1"),
    ]]
}

/// A float link's empty values, NaN and null, and its value that names no
/// parent are counted alike on frames, DuckDB and SQLite: two empty, one
/// unmatched.
///
/// Assumptions:
/// - Parents are keyed 1, 2 and 3; the children's links are 1.0 and 3.0,
///   which name parents, 2.5, which names none, NaN and null.
/// - SQLite holds no NaN: its loader refuses one, so SQLite's row holds the
///   null it would store; the counts are the same.
/// - The memory provider compares no float key with integer seeds, before
///   this change too: it refuses the run's read, so it is held to the same
///   counts with integer links ([`whole_links_are_counted_alike_on_every_source`]).
#[test]
fn empty_and_unmatched_float_links_are_counted_alike() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let duckdb = host::run(&linked(true, false), &bases).unwrap();
    let sqlite = host::run_sqlite(&linked(true, true), &bases, &repository()).unwrap();
    for (source, warnings) in [
        ("frames", on_frames(true)),
        ("duckdb", duckdb.warnings),
        ("sqlite", sqlite.warnings),
    ] {
        assert_eq!(
            reported(&warnings),
            two_empty_one_unmatched(),
            "{source}: {warnings:?}"
        );
    }
}

/// The same links as integers, two empty and one naming no parent, are
/// counted alike on frames, DuckDB, SQLite and the memory provider.
///
/// Assumptions:
/// - Parents are keyed 1, 2 and 3; the children's links are 1, 3, 9 and
///   two nulls.
#[test]
fn whole_links_are_counted_alike_on_every_source() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = linked(false, false);
    let duckdb = host::run(&given, &bases).unwrap();
    let sqlite = host::run_sqlite(&given, &bases, &repository()).unwrap();
    let memory = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (source, warnings) in [
        ("frames", on_frames(false)),
        ("duckdb", duckdb.warnings),
        ("sqlite", sqlite.warnings),
        ("memory", memory.warnings),
    ] {
        assert_eq!(
            reported(&warnings),
            two_empty_one_unmatched(),
            "{source}: {warnings:?}"
        );
    }
}

/// [`linked`] with float links whose 1,100 empty rows come before any
/// value, more rows than a driver reads to type a column: children 0 to
/// 1,099 link to nothing, 1,100 to 1.0, 1,101 to 3.0 and 1,102 to 2.5,
/// which names no parent.
fn empty_first() -> Case {
    let mut given = linked(true, true);
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE parents AS SELECT i::BIGINT AS pid FROM range(1, 4) t(i)".into(),
        "CREATE TABLE children AS SELECT i::BIGINT AS cid, CASE WHEN i < 1100 THEN NULL \
         WHEN i = 1100 THEN 1.0 WHEN i = 1101 THEN 3.0 ELSE 2.5 END::DOUBLE AS pid, \
         TIMESTAMP '2023-11-01' + INTERVAL (i % 100) DAY AS seen FROM range(0, 1103) t(i)"
            .into(),
    ]);
    given
}

/// A float link whose empty rows come first is counted on SQLite as on
/// DuckDB, and the run answers: 1,100 rows empty, one unmatched.
///
/// Assumptions:
/// - [`empty_first`]'s children; SQLite returns them in the order loaded,
///   and its driver types a column by its first 1,024 rows.
/// - The memory provider compares no float key with integer seeds, as
///   above, so it is left out.
#[test]
fn a_float_link_whose_empty_rows_come_first_is_counted_on_sqlite() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = empty_first();
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases)),
        ("sqlite", host::run_sqlite(&given, &bases, &repository())),
    ] {
        let observed = observed.unwrap();
        assert!(
            !matches!(observed.answer, host::Answer::Error { .. }),
            "{source}: {:?}",
            observed.answer
        );
        assert_eq!(
            reported(&observed.warnings),
            [[
                json!("children.pid"),
                json!("parents.pid"),
                json!("1100"),
                json!("1")
            ]],
            "{source}"
        );
    }
}

/// The request each read of `observed` that counts or reads `children`'s
/// rows by `pid` holding no value is: `count_rows` or `scan`.
fn empty_link_reads(observed: &host::Observed) -> Vec<String> {
    observed
        .fetches
        .iter()
        .map(|fetch| &fetch["request"])
        .filter(|request| {
            request["table"]["source"] == json!(["children"])
                && request["filters"] == json!([{"filter": "is_null", "column": "pid"}])
        })
        .map(|request| request["request"].as_str().unwrap().to_owned())
        .collect()
}

/// A source of the caller's own that counts rows holding no value is asked
/// to count a link's empty rows, even where the run derives the table's
/// time from its text: no row is read to count them.
///
/// Assumptions:
/// - [`linked`]'s integer links, two empty and one naming no parent, each
///   child's day held as text.
/// - The minimal non-SQL provider declares `count_rows` with `is_null`,
///   and reads and compares times stored as text as SQLite does, so the run
///   derives the children's time.
#[test]
fn a_source_counting_empty_rows_is_asked_to_count_a_link_s() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut given = linked(false, false);
    for statement in given.input.setup.iter_mut().flatten() {
        *statement = statement.replace("seen TIMESTAMP)", "seen VARCHAR)");
    }
    let mut memory = host::memory_of(&given, &bases).unwrap();
    let mut declared = sdm_testkit::memory::Memory::capabilities();
    declared.filters = [sdm_contract::data::FilterKind::IsNull].into();
    declared.compares_stored_times = true;
    declared.text_times = Some(sdm_contract::data::TextTimes::ValueByValue);
    memory.declared = Some(declared);
    let observed = host::run_memory_over(&given, &memory, &layer::root()).unwrap();
    assert!(
        !matches!(observed.answer, host::Answer::Error { .. }),
        "{:?}",
        observed.answer
    );
    assert_eq!(reported(&observed.warnings), two_empty_one_unmatched());
    assert_eq!(empty_link_reads(&observed), ["count_rows"]);
}

/// A link every row of which names a parent is not reported.
///
/// Assumptions:
/// - `base.binary`'s orders each name one of its users.
#[test]
fn a_link_every_row_of_which_matches_is_not_reported() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let path = repository().join("contract/cases/s1/base.binary.json");
    let given = case::load(&[path]).unwrap().remove(0).case;
    let duckdb = host::run(&given, &bases).unwrap();
    let memory = host::run_memory(&given, &bases, &layer::root()).unwrap();
    for (source, observed) in [("duckdb", duckdb), ("memory", memory)] {
        assert!(
            !matches!(observed.answer, host::Answer::Error { .. }),
            "{source}: {:?}",
            observed.answer
        );
        assert_eq!(
            reported(&observed.warnings),
            Vec::<[Value; 4]>::new(),
            "{source}"
        );
    }
}

/// `base.binary`, its tables replaced by accounts; balances, one a day for
/// 120 days, keyed by their date, which is also their time; and events,
/// each naming a balance by that date, asked each account's events in 30
/// days along the route through its balances. Event 300 names no date and
/// event 301 a date no balance holds.
fn dated() -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        "CREATE TABLE accounts AS SELECT i::BIGINT AS account_id FROM range(1, 4) t(i)".into(),
        "CREATE TABLE balances AS SELECT (DATE '2023-12-01' + INTERVAL (i) DAY)::DATE AS \
         snapshot, (i % 3 + 1)::BIGINT AS account_id FROM range(0, 120) t(i)"
            .into(),
        "CREATE TABLE events AS SELECT i::BIGINT AS eid, (DATE '2023-12-01' + INTERVAL (i % \
         120) DAY)::DATE AS snapshot, TIMESTAMP '2023-12-01 05:00:00' + INTERVAL (i % 120) DAY \
         AS seen FROM range(0, 300) t(i)"
            .into(),
        "INSERT INTO events VALUES (300, NULL, TIMESTAMP '2024-02-01 05:00:00'), (301, DATE \
         '2025-01-01', TIMESTAMP '2024-02-02 05:00:00')"
            .into(),
    ]);
    given.input.pql = "PREDICT COUNT(balances.account_id -> balances.snapshot -> \
                       events.snapshot -> events.*, 0, 30, days) FOR EACH accounts.account_id"
        .into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {
            "accounts": {"value": ["account_id"]},
            "balances": {"value": ["snapshot"]},
            "events": {"value": ["eid"]}
        },
        "time_columns": {
            "accounts": {"value": null},
            "balances": {"value": "snapshot"},
            "events": {"value": "seen"}
        },
        "relationships": [
            [{"table": "balances", "column": "account_id"}, {"table": "accounts", "column": "account_id"}],
            [{"table": "events", "column": "snapshot"}, {"table": "balances", "column": "snapshot"}]
        ]
    });
    core.materialize.as_mut().unwrap().indices =
        vec![json!({"t": "i64", "v": "1"}), json!({"t": "i64", "v": "2"})];
    given
}

/// A link to a key of one date, which the run folds into a hidden column,
/// is counted and named by its own columns, once, on DuckDB, which counts
/// a link's rows itself, and on SQLite, whose columns are read whole; the
/// run answers.
///
/// Assumptions:
/// - Every event but 300 (no date) and 301 (a date no balance holds)
///   names a balance; every balance names an account.
#[test]
fn a_link_to_a_date_key_is_counted_and_the_run_answers() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = dated();
    let duckdb = host::run(&given, &bases).unwrap();
    let sqlite = host::run_sqlite(&given, &bases, &repository()).unwrap();
    for (source, observed) in [("duckdb", duckdb), ("sqlite", sqlite)] {
        assert_eq!(
            observed.answer.outcome().0,
            "success",
            "{source}: {:?}",
            observed.answer
        );
        assert_eq!(
            reported(&observed.warnings),
            [[
                json!("events.snapshot"),
                json!("balances.snapshot"),
                json!("1"),
                json!("1")
            ]],
            "{source}: {:?}",
            observed.warnings
        );
    }
}

/// A forecast's steps follow the same link, whose rows are counted once in
/// the run.
///
/// Assumptions:
/// - `forecast.steps-3` asks three steps along one link, orders to users,
///   on DuckDB, which counts it with three counts of rows (empty, present,
///   matched); the run counts rows for nothing else. Its description counts
///   the orders with no date once.
#[test]
fn a_forecast_counts_a_link_s_rows_once() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let path = repository().join("contract/cases/s1/forecast.steps-3.json");
    let given = case::load(&[path]).unwrap().remove(0).case;
    let observed = host::run(&given, &bases).unwrap();
    let counts = observed
        .fetches
        .iter()
        .filter(|fetch| fetch["request"]["request"] == "count_rows")
        .count();
    assert_eq!(counts, 4, "{:?}", observed.answer);
}

/// Customers, as `(cid, city, segment, score)`, each joined on
/// 2023-06-01: Paris and Lyon each have one retail customer, who alone
/// scores 1; Nice has none.
const CUSTOMERS: [(i64, &str, &str, f64); 5] = [
    (1, "Paris", "retail", 1.0),
    (2, "Paris", "corporate", 0.0),
    (3, "Lyon", "retail", 1.0),
    (4, "Lyon", "corporate", 0.0),
    (5, "Nice", "corporate", 0.0),
];

/// Transactions, as `(tid, cid, amount, status, day)`, days counted from
/// the anchor, 2024-03-01, none on a window's edge: transaction 10 names
/// no customer, 11 none at all.
const TRANSACTIONS: [(i64, Option<i64>, f64, &str, i64); 12] = [
    (1, Some(1), 1.0, "paid", -100),
    (2, Some(2), 2.0, "paid", -95),
    (3, Some(3), 4.0, "open", -80),
    (4, Some(1), 8.0, "paid", -70),
    (5, Some(4), 16.0, "open", -50),
    (6, Some(3), 32.0, "paid", -45),
    (7, Some(1), 64.0, "open", -20),
    (8, Some(2), 128.0, "paid", -15),
    (9, Some(5), 256.0, "paid", -10),
    (10, Some(99), 512.0, "paid", -40),
    (11, None, 1024.0, "paid", -25),
    (12, Some(3), 2048.0, "paid", 5),
];

/// Each city's retail customers' spending in the 30 days after an anchor:
/// the condition on the customers counted is inside the aggregation, as
/// `FOR EACH ... WHERE` only picks cities.
const RETAIL: &str = "PREDICT SUM(transactions.amount WHERE customers.segment=\"retail\", 0, 30, \
                      days) FOR EACH customers.city";

/// The same customers, chosen also by their score, a float.
const SCORED: &str = "PREDICT SUM(transactions.amount WHERE customers.segment=\"retail\" AND \
                      customers.score > 0.5, 0, 30, days) FOR EACH customers.city";

/// The statuses of each city's retail customers' transactions, ranked.
const RANKED: &str = "PREDICT LIST_DISTINCT(transactions.status WHERE \
                      customers.segment=\"retail\", 0, 30, days) RANK TOP 1 FOR EACH \
                      customers.city";

/// [`RETAIL`]'s label for each city at each context anchor's day, worked
/// out by hand from [`TRANSACTIONS`] for the retail customers, 1 in Paris
/// and 3 in Lyon: transactions 3 and 4 at 2023-12-02; 6 at 2024-01-01,
/// Lyon's corporate 5 left out; 7 at 2024-01-31, Paris's corporate 8 left
/// out. Nice, whose one customer is corporate, is a city all the same,
/// labelled 0 at each.
fn retail_labels() -> Vec<(String, String, f64)> {
    [
        ("Lyon", "2023-12-02", 4.0),
        ("Lyon", "2024-01-01", 32.0),
        ("Lyon", "2024-01-31", 0.0),
        ("Nice", "2023-12-02", 0.0),
        ("Nice", "2024-01-01", 0.0),
        ("Nice", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 8.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 64.0),
    ]
    .iter()
    .map(|(city, day, label)| ((*city).to_owned(), (*day).to_owned(), *label))
    .collect()
}

/// `base.binary`, its tables replaced by [`CUSTOMERS`] and
/// [`TRANSACTIONS`], customers joined at a time of type `clock`, asked
/// `query` for Paris.
fn members(query: &str, clock: &str) -> Case {
    let path = repository().join("contract/cases/s1/base.binary.json");
    let mut given = case::load(&[path]).unwrap().remove(0).case;
    let day = |at: i64| format!("TIMESTAMP '2024-03-01' + INTERVAL ({at}) DAY");
    let customers: Vec<String> = CUSTOMERS
        .iter()
        .map(|(cid, city, segment, score)| {
            format!("({cid}, '{city}', '{segment}', {score:?}, TIMESTAMP '2023-06-01')")
        })
        .collect();
    let transactions: Vec<String> = TRANSACTIONS
        .iter()
        .map(|(tid, cid, amount, status, at)| {
            let cid = cid.map_or("NULL".to_owned(), |c| c.to_string());
            format!("({tid}, {cid}, {amount:?}, '{status}', {})", day(*at))
        })
        .collect();
    let customers_table = format!(
        "CREATE TABLE customers (cid BIGINT, city VARCHAR, segment VARCHAR, score DOUBLE, \
         joined {clock})"
    );
    let transactions_table = "CREATE TABLE transactions (tid BIGINT, cid BIGINT, amount DOUBLE, \
                              status VARCHAR, paid TIMESTAMP)";
    given.input.setup = Some(vec![
        "DROP TABLE orders".into(),
        "DROP TABLE users".into(),
        customers_table,
        format!("INSERT INTO customers VALUES {}", customers.join(", ")),
        transactions_table.into(),
        format!(
            "INSERT INTO transactions VALUES {}",
            transactions.join(", ")
        ),
    ]);
    given.input.pql = query.into();
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {"customers": {"value": ["cid"]}, "transactions": {"value": ["tid"]}},
        "time_columns": {
            "customers": {"value": "joined"},
            "transactions": {"value": "paid"}
        },
        "relationships": [[
            {"table": "transactions", "column": "cid"},
            {"table": "customers", "column": "cid"}
        ]]
    });
    core.materialize.as_mut().unwrap().indices = vec![json!({"t": "utf8", "v": "Paris"})];
    given
}

/// Each context example of a run's payload, as `(city, anchor's day,
/// label)`, in order.
fn city_labels(observed: &host::Observed) -> Vec<(String, String, f64)> {
    let materialized = observed.materialized.as_ref().expect("materialized");
    let mut labels: Vec<(String, String, f64)> = context_examples(materialized)
        .into_iter()
        .map(|(city, anchor, label)| {
            (
                city.as_str().unwrap().to_owned(),
                anchor[..10].to_owned(),
                label,
            )
        })
        .collect();
    labels.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    labels
}

/// The one report the runs over [`TRANSACTIONS`] give: transaction 11
/// names no customer, 10 one no row holds.
fn one_empty_one_unmatched() -> [[Value; 4]; 1] {
    [[
        json!("transactions.cid"),
        json!("customers.cid"),
        json!("1"),
        json!("1"),
    ]]
}

/// A run that holds customers in memory answers on SQLite, a source that
/// counts a link's rows itself: the link to customers is counted by its
/// columns read whole, and each city's label sums only its retail
/// customers' transactions.
///
/// Assumptions:
/// - SQLite holds customers.joined as text, which the run reads into times
///   itself, so it holds customers and builds the table of values from its
///   own reads.
/// - The labels are worked out by hand ([`retail_labels`]).
#[test]
fn a_link_to_a_table_the_run_holds_is_counted_and_the_run_answers() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run_sqlite(&members(RETAIL, "TIMESTAMP"), &bases, &repository()).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    assert_eq!(
        reported(&observed.warnings),
        one_empty_one_unmatched(),
        "{:?}",
        observed.warnings
    );
    assert_eq!(city_labels(&observed), retail_labels());
}

/// A condition of two parts on the customers counted, one a float, inside
/// the aggregation, on DuckDB, which builds the table of values itself:
/// the run answers with the same report and the same labels.
///
/// Assumptions:
/// - customers.joined is a TIMESTAMP_NS.
/// - Only the retail customers score above 0.5, so the labels are
///   [`retail_labels`].
#[test]
fn a_condition_of_two_parts_inside_the_aggregation_labels_as_one_part() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&members(SCORED, "TIMESTAMP_NS"), &bases).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    assert_eq!(
        reported(&observed.warnings),
        one_empty_one_unmatched(),
        "{:?}",
        observed.warnings
    );
    assert_eq!(city_labels(&observed), retail_labels());
}

/// A ranking over the values of a column asks one question per candidate
/// in one run: the run answers, and the link to the held customers is
/// reported once.
///
/// Assumptions:
/// - SQLite holds customers.joined as text, so the run holds customers
///   from the first question on.
/// - The candidates are the statuses "paid" and "open".
/// - The scripted endpoint says how sure each answer is, as it does for
///   the ranking cases.
#[test]
fn a_ranking_over_values_counts_the_link_once_and_answers() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let mut given = members(RANKED, "TIMESTAMP");
    given.input.materialize.candidates = Some(vec![
        case::Index::Text("paid".into()),
        case::Index::Text("open".into()),
    ]);
    given.input.probabilities = Some(true);
    let observed = host::run_sqlite(&given, &bases, &repository()).unwrap();
    assert_eq!(
        observed.answer.outcome().0,
        "success",
        "{:?}",
        observed.answer
    );
    assert_eq!(
        reported(&observed.warnings),
        one_empty_one_unmatched(),
        "{:?}",
        observed.warnings
    );
}

/// `FOR EACH ... WHERE` with a condition on another column of the table
/// holding the values is refused: many rows hold each value, so the
/// condition says nothing of a value until it is written as a count.
///
/// Assumptions:
/// - customers, holding the cities, are dated by `joined`.
#[test]
fn a_condition_on_the_members_after_for_each_is_refused() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let query = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city \
                 WHERE customers.segment=\"retail\"";
    let observed = host::run(&members(query, "TIMESTAMP"), &bases).unwrap();
    let host::Answer::Error { fields, .. } = &observed.answer else {
        panic!("{:?}", observed.answer)
    };
    assert_eq!(
        fields["reason"], "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER",
        "{fields:?}"
    );
}

/// The condition written as a count picks the cities one of whose
/// customers holds it by the anchor, and each label sums every customer's
/// transactions of a picked city, on each source.
///
/// Assumptions:
/// - Every customer joined on 2023-06-01; Paris and Lyon each have a retail
///   customer, Nice none, so Nice is never an example.
/// - The labels are worked out by hand from [`TRANSACTIONS`]: Paris
///   (customers 1 and 2) 8.0 at 2023-12-02 (transaction 4), 0.0 at
///   2024-01-01, 192.0 at 2024-01-31 (7 and 8); Lyon (3 and 4) 4.0 at
///   2023-12-02 (3), 48.0 at 2024-01-01 (5 and 6), 0.0 at 2024-01-31.
#[test]
fn a_condition_on_the_members_written_as_a_count_picks_the_cities() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let query = "PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city \
                 WHERE COUNT(customers.* WHERE customers.segment=\"retail\", -INF, 0, days) > 0";
    let given = members(query, "TIMESTAMP");
    let expected: Vec<(String, String, f64)> = [
        ("Lyon", "2023-12-02", 4.0),
        ("Lyon", "2024-01-01", 48.0),
        ("Lyon", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 8.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 192.0),
    ]
    .iter()
    .map(|(city, day, label)| ((*city).to_owned(), (*day).to_owned(), *label))
    .collect();
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository()).unwrap(),
        ),
        (
            "memory",
            host::run_memory(&given, &bases, &layer::root()).unwrap(),
        ),
    ] {
        assert_eq!(
            observed.answer.outcome().0,
            "success",
            "{source}: {:?}",
            observed.answer
        );
        assert_eq!(city_labels(&observed), expected, "{source}");
    }
}
