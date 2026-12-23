// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pure-Rust host's DuckDB provider: `base.regression`'s
//! schema completes through `HostRun`, and, by `contract/provider-vectors.json`,
//! which the Python host's provider tests read too, a fetch the driver hands
//! over in several batches and an empty one are admitted as the vectors
//! say, and a `TIMESTAMPTZ` column reads as UTC instants regardless of the
//! database (`GLOBAL`) or source-session zone.
//! Each fetch is planned by the root's data layer for DuckDB and echoed back
//! by the test-only fetch, so what is compared is what the core admitted.
//! A date read through links that is missing, or reads as no date, is named
//! by its path as a query writes it. A whole number read as `YYYYMMDD` that
//! names no date stops the run; a date past the times held leaves its row
//! out, said with a count.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use duckdb::Connection;
use duckdb::arrow::array::{Array, Int32Array, Int64Array, StringArray, TimestampMicrosecondArray};
use duckdb::arrow::compute::concat_batches;
use duckdb::arrow::datatypes::DataType;
use duckdb::arrow::record_batch::RecordBatch;
use sdm_contract::data::{AttachmentId, DataRequest};
use sdm_contract::ops::{Operation, OperationResult};
use sdm_contract::run::{FetchOutcome, FetchReply, StartRun};
use sdm_contract::test_ops::{TestFetch, TestOperation, TestResult};
use sdm_contract::{CONTRACT_VERSION, ControlMessage, Step};
use sdm_host::{ArrowData, Attachment, HostRun, default_root, encode, read};
use sdm_testkit::host::{self, Answer};
use sdm_testkit::sql_source::SqlSource;
use sdm_testkit::{bases, case, duck};

use serde_json::Value;

#[path = "support/request_kind_assertions.rs"]
mod request_kind_assertions;
#[path = "support/shop_assertions.rs"]
mod shop_assertions;

fn contract() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../contract")
}

fn vectors() -> Value {
    serde_json::from_slice(&std::fs::read(contract().join("provider-vectors.json")).unwrap())
        .unwrap()
}

/// A database holding the vectors' tables, and the zone `zone` names set.
fn database(zone: Option<&str>) -> Connection {
    let connection = duck::open().unwrap();
    let vectors = vectors();
    for statement in vectors["setup"].as_array().unwrap() {
        connection
            .execute_batch(statement.as_str().unwrap())
            .unwrap();
    }
    if let Some(zone) = zone {
        connection
            .execute_batch(vectors[zone].as_str().unwrap())
            .unwrap();
    }
    connection
}

/// The fetch of `request`, planned by the root's data layer for DuckDB.
fn start(request: &Value) -> HostRun {
    let fetch = TestFetch {
        request: serde_json::from_value::<DataRequest>(request.clone()).unwrap(),
        plan: None,
        provider: Some(SqlSource::of("duckdb").provider().unwrap()),
        echo: true,
        undeclared: vec![],
        fallback: None,
    };
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation: Operation::Test(TestOperation::Fetch {
            fetch: AttachmentId(1),
        }),
    })))
    .unwrap();
    HostRun::start(
        &default_root(),
        &message,
        BTreeMap::from([(
            AttachmentId(1),
            Attachment::Bytes(serde_json::to_vec(&fetch).unwrap()),
        )]),
    )
    .map_err(|out| read(&out).unwrap())
    .unwrap()
}

/// The fetch step the run asks, answered with `batches` of `schema`; the
/// data the core admitted, echoed back.
fn admitted(
    run: &HostRun,
    answer: impl FnOnce(&sdm_contract::run::FetchStep) -> duck::Fetched,
) -> ArrowData {
    let ControlMessage::Step(Step::Fetch { requests }) = read(&run.next().unwrap()).unwrap() else {
        panic!("not a fetch");
    };
    let fetched = answer(&requests[0]);
    run.reply(
        &encode(&ControlMessage::FetchReply(FetchReply {
            id: requests[0].id,
            outcome: FetchOutcome::Data {
                data: AttachmentId(1),
                continuation: None,
            },
        }))
        .unwrap(),
        BTreeMap::from([(
            AttachmentId(1),
            Attachment::Arrow(ArrowData::new(fetched.schema, fetched.batches)),
        )]),
    )
    .map_err(|out| read(&out).unwrap())
    .unwrap();
    let ControlMessage::Step(Step::Done {
        result: OperationResult::Test(TestResult { data: Some(id), .. }),
    }) = read(&run.next().unwrap()).unwrap()
    else {
        panic!("the fetch echoes its data");
    };
    let Ok(Some(Attachment::Arrow(data))) = run.take_attachment(id) else {
        panic!("the echo is Arrow");
    };
    data
}

fn rows(data: &ArrowData) -> RecordBatch {
    concat_batches(&data.schema, &data.batches).unwrap()
}

/// A table as the test reads it: its name, each column's name, data and
/// semantic types, its key and its time column.
type Summary = (String, Vec<(String, String, String)>, Value, Value);

#[test]
fn base_regression_s_schema_completes_on_the_pure_rust_host() {
    let loaded = case::load(&[contract().join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded[0].case, &bases).unwrap();
    assert_eq!(
        observed.operations,
        ["describe_source", "materialize", "predict"]
    );
    let Some(described) = observed.described.clone() else {
        panic!("not described: {:?}", observed.answer);
    };
    let Some(materialized) = observed.materialized.clone() else {
        panic!("not materialized: {:?}", observed.answer);
    };
    let Answer::Predicted(predicted) = observed.answer.clone() else {
        panic!("not predicted: {:?}", observed.answer);
    };
    // The reference's schema of base.regression: keys and the time column
    // inferred, each column's type and meaning.
    let tables = described["tables"].as_array().unwrap();
    let summary: Vec<Summary> = tables
        .iter()
        .map(|t| {
            (
                t["name"].as_str().unwrap().to_owned(),
                t["columns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| {
                        (
                            c["name"].as_str().unwrap().to_owned(),
                            c["dtype"].as_str().unwrap().to_owned(),
                            c["stype"].as_str().unwrap().to_owned(),
                        )
                    })
                    .collect(),
                t["primary_key"].clone(),
                t["time_column"].clone(),
            )
        })
        .collect();
    let column = |n: &str, d: &str, s: &str| (n.to_owned(), d.to_owned(), s.to_owned());
    assert_eq!(
        summary,
        [
            (
                "orders".to_owned(),
                vec![
                    column("order_id", "int", "ID"),
                    column("user_id", "int", "ID"),
                    column("price", "float", "numerical"),
                    column("ts", "date", "timestamp"),
                ],
                serde_json::json!(["order_id"]),
                serde_json::json!("ts"),
            ),
            (
                "users".to_owned(),
                vec![
                    column("user_id", "int", "ID"),
                    column("age", "int", "numerical"),
                    column("country", "string", "categorical"),
                ],
                serde_json::json!(["user_id"]),
                Value::Null,
            ),
        ]
    );
    assert!(tables.iter().all(|t| t["duplicate_keys"]["v"] == "0"));
    // Inferred provenance follows the authored source schema: both keys
    // found by name and values, no type given.
    assert_eq!(
        described["inference"],
        serde_json::json!({
            "unknown_tables": [], "key_declared": [], "time_declared": [],
            "key_inferred": ["orders", "users"], "stype_declared": [],
            "times": {
                "orders": {"column": "ts", "only_unlinked": false},
                "users": {"column": null, "only_unlinked": false}
            },
            "links": [{
                "link": [
                    {"table": "orders", "column": "user_id"},
                    {"table": "users", "column": "user_id"}
                ],
                "origin": "inferred"
            }]
        })
    );
    assert_eq!(
        described["links"],
        serde_json::json!([[
            {"table":"orders", "column":"user_id"},
            {"table":"users", "column":"user_id"}
        ]])
    );
    for table in tables {
        let name = table["name"].as_str().unwrap();
        assert_eq!(table["source"], serde_json::json!({"source":[name]}));
        assert!(table["time_column_inferred"].is_null());
        for column in table["columns"].as_array().unwrap() {
            let name = column["name"].as_str().unwrap();
            let (declared, received) = match name {
                "age" => ("INTEGER", serde_json::json!({"type":"int32"})),
                "price" => ("DOUBLE", serde_json::json!({"type":"float64"})),
                "ts" => (
                    "TIMESTAMP",
                    serde_json::json!({"type":"timestamp", "unit":"us", "zone":null}),
                ),
                "country" => ("VARCHAR", serde_json::json!({"type":"utf8"})),
                _ => ("BIGINT", serde_json::json!({"type":"int64"})),
            };
            if name == "country" {
                assert!(column["declared_type"].is_null());
            } else {
                assert_eq!(column["declared_type"], declared);
            }
            assert_eq!(
                column["catalog"],
                serde_json::json!({
                    "declared_type": declared, "not_null": false,
                    "primary_key": false, "key_nullable": false, "unique": false
                })
            );
            assert_eq!(column["received"], received);
            assert_eq!(column["nullable"], true);
            assert_eq!(column["unique"], false);
            assert!(column["stype_before_key"].is_null());
        }
    }
    // An unchanged source needs only its two catalog refreshes, not key/preview rereads;
    // three counts report the rows the route's link leaves unlinked, and
    // one the description makes counts the orders with no date.
    assert_eq!(observed.fetches.len(), 22);
    let refreshed: Vec<_> = observed
        .fetches
        .iter()
        .filter(|f| f.get("purpose").is_some())
        .collect();
    assert_eq!(refreshed.len(), 2);
    assert!(refreshed.iter().all(|f| f["request"]["part"] == "columns"));
    assert_eq!(observed.inputs.len(), 3);
    let inputs = &observed.inputs;
    assert_eq!(
        inputs[0],
        serde_json::json!({
            "op":"describe_source", "provider":{"provider":"sql", "dialect":"duckdb"},
            "source":{"tables":[], "primary_keys":{}, "time_columns":{}}, "check_keys":true
        })
    );
    let input_tables = inputs[1]["schema"]["tables"].as_array().unwrap();
    assert_eq!(input_tables.len(), tables.len());
    for (input, source) in input_tables.iter().zip(tables) {
        for field in ["name", "source", "primary_key", "time_column"] {
            assert_eq!(input[field], source[field], "schema {field}");
        }
        let columns = input["columns"].as_array().unwrap();
        let source_columns = source["columns"].as_array().unwrap();
        assert_eq!(columns.len(), source_columns.len());
        for (column, source_column) in columns.iter().zip(source_columns) {
            assert_eq!(column["name"], source_column["name"]);
            assert_eq!(column["stype"], source_column["stype"]);
            for field in [
                "dtype",
                "received",
                "nullable",
                "unique",
                "declared_type",
                "catalog",
            ] {
                assert_eq!(column["source"][field], source_column[field]);
            }
            assert_eq!(column["source"]["relation"], source["source"]);
        }
    }
    assert_eq!(inputs[1]["schema"]["links"], described["links"]);
    assert_eq!(inputs[1]["op"], "materialize");
    assert_eq!(inputs[1]["provider"], inputs[0]["provider"]);
    assert_eq!(
        inputs[1]["query"],
        "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id"
    );
    assert_eq!(
        inputs[1]["indices"],
        serde_json::json!([{"t":"i64","v":"0"},{"t":"i64","v":"1"}])
    );
    assert_eq!(
        inputs[1]["anchor_time"],
        serde_json::json!({"t":"ts","unit":"ns","v":"1709251200000000000","zone":null})
    );
    assert!(inputs[1]["seed"].is_null());
    assert_eq!(inputs[2]["op"], "predict");
    assert_eq!(inputs[2]["model"], "kumo-relational");
    let kinds: std::collections::BTreeSet<_> = observed
        .fetches
        .iter()
        .map(|fetch| fetch["request"]["request"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        std::collections::BTreeSet::from([
            "describe",
            "preview",
            "key_counts",
            "time_bounds",
            "sample_entities",
            "neighbors",
            "lookup",
            "count_rows"
        ])
    );
    let mut history_reads = 0;
    for fetch in &observed.fetches {
        let request = &fetch["request"];
        match request["request"].as_str().unwrap() {
            "sample_entities" | "lookup" => {
                assert_eq!(request["table"]["source"], serde_json::json!(["users"]));
                assert_eq!(request["key"], serde_json::json!(["user_id"]));
            }
            "neighbors" => {
                assert_eq!(request["table"]["source"], serde_json::json!(["orders"]));
                assert_eq!(request["key"], serde_json::json!(["user_id"]));
                assert_eq!(request["window"]["column"], "ts");
                assert_eq!(request["window"]["upper"]["inclusive"], true);
                if !request["order"].is_null() {
                    history_reads += 1;
                    assert_eq!(
                        request["order"],
                        serde_json::json!([
                            {"column":"ts","descending":true,"nulls_last":true,"as_timestamp":true},
                            {"column":"order_id","descending":false,"nulls_last":true,"as_timestamp":false}
                        ])
                    );
                    assert!(request["window"]["lower"].is_null());
                    assert_eq!(request["window"]["upper"]["seed_column"], "time");
                    assert_eq!(request["per_seed"], 32);
                } else {
                    assert_eq!(
                        request["window"]["lower"],
                        serde_json::json!({"inclusive":false,"seed_column":"start"})
                    );
                    assert_eq!(request["window"]["upper"]["seed_column"], "end");
                }
            }
            _ => {}
        }
    }
    assert_eq!(history_reads, 1);
    shop_assertions::assert_shop_history(&predicted["body"]);
    let body = &predicted["body"];
    assert_eq!(
        materialized["payload"]["client_generated_keys"],
        serde_json::json!({"orders":"__node_id"})
    );
    assert_eq!(body["task"]["anchor_time_column"], "__kumo_anchor_time");
    assert_eq!(
        body["task"]["entity_table_names"],
        serde_json::json!(["users"])
    );
    assert_eq!(
        body["context"]["instance_table"]["columns"],
        serde_json::json!([
            "instance_id",
            "__kumo_entity_ref_0",
            "__kumo_anchor_time",
            "TARGET"
        ])
    );
    assert_eq!(
        body["predict"]["instance_table"]["columns"],
        serde_json::json!(["instance_id", "__kumo_entity_ref_0", "__kumo_anchor_time"])
    );
    for row in body["predict"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
    {
        assert_eq!(
            row.as_array().unwrap().len(),
            3,
            "prediction has no target label"
        );
    }

    let calendar = duck::open().unwrap();
    let mut grid = std::collections::BTreeSet::new();
    for row in body["context"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
    {
        let entity = shop_assertions::wire_number(&row[1]);
        let day: i64 = calendar
            .query_row(
                "SELECT date_diff('day', DATE '2023-01-01', CAST(? AS TIMESTAMP))",
                [row[2].as_str().unwrap()],
                |r| r.get(0),
            )
            .unwrap();
        assert!(grid.insert((entity, day)), "duplicate entity/anchor");
        // Orders occur every seven days, with price 10 + 1.5 * order id.
        // Labels sum the entity's orders strictly after the anchor through day 30.
        let expected: f64 = (0..80_i64)
            .filter(|i| i % 8 == entity && i * 7 > day && i * 7 <= day + 30)
            .map(|i| 10.0 + 1.5 * i as f64)
            .sum();
        let label: f64 = row[3]["number"].as_str().unwrap().parse().unwrap();
        assert_eq!(label, expected, "entity={entity} day={day}");
    }
    let expected_grid: std::collections::BTreeSet<_> = (0..8_i64)
        .flat_map(|entity| (0..14).map(move |n| (entity, 395 - n * 30)))
        .collect();
    assert_eq!(grid, expected_grid);
    for (entity, row) in body["predict"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(shop_assertions::wire_number(&row[1]), entity as i64);
        assert_eq!(row[2], "2024-03-01T00:00:00.000000Z");
    }
    assert_eq!(body["task"]["kind"], "regression");
    assert_eq!(
        body["task"]["target"],
        serde_json::json!({"column_name":"TARGET","dtype":"float32"})
    );
    assert_eq!(
        materialized["payload"]["output"],
        serde_json::json!({"fields":["prediction"]})
    );
    assert_eq!(
        body["inference"],
        serde_json::json!({"run_mode":"fast", "use_prediction_time":false})
    );
    assert_eq!(
        materialized["payload"]["inference"],
        serde_json::json!({
            "run_mode":"fast", "use_prediction_time":false,
            "inference_config": {"kind":"regression", "num_estimators":{"number":"1"},
                "column_shuffle":false, "category_shuffle":false, "hop_shuffle":false,
                "target_transforms":["quantile"], "output_type":"median"}
        })
    );
    for field in [
        "num_context_examples",
        "num_prediction_examples",
        "source_query",
    ] {
        assert_eq!(
            body["metadata"][field],
            materialized["payload"]["metadata"][field]
        );
    }
    assert_eq!(materialized["version"], 2);
    assert_eq!(
        materialized["query"],
        "PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id"
    );
    assert_eq!(body["metadata"]["source_query"], materialized["query"]);
    for field in ["context", "predict", "schema", "task", "model"] {
        assert_eq!(
            body[field], materialized["payload"][field],
            "state handoff: {field}"
        );
    }
    assert_eq!(
        predicted["result"]["columns"],
        serde_json::json!([
            {"name":"row_index","type":"int64"}, {"name":"id","type":"int64"},
            {"name":"prediction","type":"float64"}, {"name":"answer_index","type":"int64"}
        ])
    );
    // The state predict started with is the one materialize answered, as
    // this host held it between the runs.
    assert_eq!(observed.inputs[2]["state"], materialized);
    // Not vacuous: two rows, each its entity, a prediction of 1.0 and its
    // place in the endpoint's order (answer_index).
    let rows = predicted["result"]["rows"].as_array().unwrap();
    assert_eq!(
        rows,
        &[
            serde_json::json!([{"i64": "0"}, {"i64": "0"}, {"f64_bits": "3ff0000000000000"}, {"i64": "0"}]),
            serde_json::json!([{"i64": "1"}, {"i64": "1"}, {"f64_bits": "3ff0000000000000"}, {"i64": "1"}]),
        ]
    );
    assert_eq!(
        predicted["body"]["context"]["instance_table"]["rows"]
            .as_array()
            .unwrap()
            .len(),
        112
    );
    // Assert actual materialization cardinalities, independently of the recording:
    // 112 context examples and two predictions, with their related order history.
    let payload = &materialized["payload"];
    assert_eq!(
        payload["context"]["instance_table"]["rows"]
            .as_array()
            .unwrap()
            .len(),
        112
    );
    assert_eq!(
        payload["predict"]["instance_table"]["rows"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        payload["context"]["related_tables"]["orders"]["rows"]
            .as_array()
            .unwrap()
            .len(),
        408
    );
}

#[test]
fn a_time_of_day_is_passed_over_as_holding_no_time_and_said() {
    //: as the reference's engine reads a time of day as no time at
    // all, it is passed over as holding no value, and the run says so.
    let mut loaded = case::load(&[contract().join("cases/s1/base.regression.json")])
        .unwrap()
        .remove(0)
        .case;
    loaded.input.setup = Some(vec![
        "CREATE TABLE things (thing_id BIGINT, tod TIME)".into(),
        "INSERT INTO things SELECT i, TIME '01:00:00' + INTERVAL (i) MINUTE FROM range(30) t(i)"
            .into(),
    ]);
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded, &bases).unwrap();
    let described = observed.described.expect("described");
    let things = described["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "things")
        .unwrap();
    assert_eq!(things["time_column"], Value::Null);
    let codes: Vec<&str> = observed
        .warnings
        .iter()
        .map(|w| w["code"].as_str().unwrap())
        .collect();
    assert!(codes.contains(&"TIME_VALUES_UNREAD"), "{codes:?}");
    assert!(codes.contains(&"TIME_COLUMNS_GUESSED"), "{codes:?}");
}

/// `base.binary` with products, and items of an order and a product with
/// no time, after `setup`, asked `query`, which counts each user's
/// products through items dated by their order's `ts`.
fn basket(setup: &[&str]) -> case::Case {
    let mut loaded = case::load(&[contract().join("cases/s1/base.binary.json")])
        .unwrap()
        .remove(0)
        .case;
    let mut statements = vec![
        "CREATE TABLE products AS SELECT i::BIGINT AS product_id FROM range(5) t(i)".to_owned(),
        "CREATE TABLE items AS SELECT i::BIGINT AS item_id, i::BIGINT AS order_id, \
         (i % 5)::BIGINT AS product_id FROM range(80) t(i)"
            .to_owned(),
    ];
    statements.extend(setup.iter().map(|s| (*s).to_owned()));
    loaded.input.setup = Some(statements);
    loaded.input.pql = "PREDICT COUNT(orders.user_id -> orders.order_id -> items.order_id -> \
                        items.product_id -> products.product_id -> products.*, 0, 30, days ON \
                        orders.ts) FOR EACH users.user_id"
        .into();
    loaded
}

/// A counted row whose date, read through links in SQL, is missing is
/// reported by the path as a query writes it.
///
/// Assumptions:
/// - Item 80 names order 999, which there is none of; every other item
///   names its own order.
/// - The sentence writes the path as `{table}.{column}`.
#[test]
fn a_missing_date_read_through_links_in_sql_is_reported_by_its_written_path() {
    let loaded = basket(&["INSERT INTO items VALUES (80, 999, 0)"]);
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded, &bases).unwrap();
    // Each field is written `{"t": type, "v": value}`.
    let reported: Vec<&Value> = observed
        .warnings
        .iter()
        .filter(|w| w["fields"].get("unread").is_some() && w["fields"]["table"]["v"] == "items")
        .map(|w| &w["fields"]["column"]["v"])
        .collect();
    assert_eq!(
        reported,
        [&Value::from("order_id -> orders.order_id -> orders.ts")],
        "{:?}",
        observed.warnings
    );
}

/// A date read through links whose text names no date refuses the run,
/// naming the path as a query writes it.
///
/// Assumptions:
/// - Orders' `ts` is text, declared their time; order 3's reads as no date.
#[test]
fn an_unreadable_date_read_through_links_is_named_by_its_written_path() {
    let mut loaded = basket(&[
        "CREATE OR REPLACE TABLE orders AS SELECT order_id, user_id, price, CASE WHEN order_id = \
         3 THEN 'not-a-date' ELSE strftime(ts, '%Y-%m-%d %H:%M:%S') END AS ts FROM orders",
    ]);
    let core = loaded.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source["time_columns"] =
        serde_json::json!({"orders": {"value": "ts"}});
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded, &bases).unwrap();
    let Answer::Error { fields, .. } = &observed.answer else {
        panic!("not refused: {:?}", observed.answer)
    };
    assert_eq!(
        fields.get("column").map(String::as_str),
        Some("items.order_id -> orders.order_id -> orders.ts"),
        "{fields:?}"
    );
}

/// `base.regression` after `setup`, orders' `ts` first held as whole
/// numbers written `YYYYMMDD` (the date of each, `20230101` on) and declared
/// their time.
fn numbered(setup: &[&str]) -> case::Case {
    let mut loaded = case::load(&[contract().join("cases/s1/base.regression.json")])
        .unwrap()
        .remove(0)
        .case;
    let mut statements = vec![
        "CREATE OR REPLACE TABLE orders AS SELECT order_id, user_id, price, \
         CAST(strftime(ts, '%Y%m%d') AS BIGINT) AS ts FROM orders"
            .to_owned(),
    ];
    statements.extend(setup.iter().map(|s| (*s).to_owned()));
    loaded.input.setup = Some(statements);
    let core = loaded.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source["time_columns"] =
        serde_json::json!({"orders": {"value": "ts"}});
    loaded
}

/// `case` run on DuckDB, then on the non-SQL test provider, a custom
/// Source answering scans and the requests it declares through the second
/// data layer.
fn on_both(case: &case::Case) -> [host::Observed; 2] {
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    [
        host::run(case, &bases).unwrap(),
        host::run_memory(case, &bases, &sdm_testkit::layer::root()).unwrap(),
    ]
}

/// The refusal `observed` ended with: its column, format and value.
fn no_date(observed: &host::Observed) -> (Option<&str>, Option<&str>, Option<&str>) {
    let Answer::Error { fields, .. } = &observed.answer else {
        panic!("not refused: {:?}", observed.answer)
    };
    let field = |name: &str| fields.get(name).map(String::as_str);
    (field("column"), field("format"), field("example"))
}

/// A whole number of a time column read as `YYYYMMDD` that names no date
/// stops the run, naming the column, the format and the number: on DuckDB,
/// which reads the numbers as dates itself, and on a custom Source, whose
/// rows the core reads them on.
///
/// Assumptions:
/// - Orders' `ts` holds whole numbers, their time; order 3's is 20241399,
///   month 13.
#[test]
fn a_number_naming_no_date_stops_the_run_on_a_source() {
    let loaded = numbered(&["UPDATE orders SET ts = 20241399 WHERE order_id = 3"]);
    for observed in on_both(&loaded) {
        assert_eq!(
            no_date(&observed),
            (Some("orders.ts"), Some("YYYYMMDD"), Some("20241399"))
        );
    }
}

/// The same number, the date a window counts items by through `ON`, stops
/// the run too, on DuckDB and on a custom Source, naming the path the date
/// is read by as the query writes it.
///
/// Assumptions:
/// - Orders' `ts` holds whole numbers, their time; order 3's is 20241399.
///   Items have no time and are counted by their order's `ts`.
/// - The items' date is checked before the orders' own.
#[test]
fn a_number_naming_no_date_read_through_on_stops_the_run_on_a_source() {
    let mut loaded = basket(&[
        "CREATE OR REPLACE TABLE orders AS SELECT order_id, user_id, price, CASE WHEN order_id = \
         3 THEN 20241399 ELSE CAST(strftime(ts, '%Y%m%d') AS BIGINT) END AS ts FROM orders",
    ]);
    let core = loaded.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source["time_columns"] =
        serde_json::json!({"orders": {"value": "ts"}});
    for observed in on_both(&loaded) {
        assert_eq!(
            no_date(&observed),
            (
                Some("items.order_id -> orders.order_id -> orders.ts"),
                Some("YYYYMMDD"),
                Some("20241399")
            )
        );
    }
}

/// An empty date is a missing one: the run goes on, on DuckDB and on a
/// custom Source.
///
/// Assumptions:
/// - Orders' `ts` holds whole numbers, their time; order 3's is empty.
#[test]
fn an_empty_number_date_does_not_stop_the_run_on_a_source() {
    let loaded = numbered(&["UPDATE orders SET ts = NULL WHERE order_id = 3"]);
    for observed in on_both(&loaded) {
        assert!(
            matches!(observed.answer, Answer::Predicted(_)),
            "{:?}",
            observed.answer
        );
    }
}

/// A date past the times held (the years 1677 to 2262) leaves its row out,
/// on DuckDB and on a custom Source: the run goes on, says how many rows it
/// left out, takes its default anchor from the dates held and labels every
/// other row as before.
///
/// Assumptions:
/// - Shop orders: order `i` of user `i % 8`, priced `10 + 1.5 i`, placed `7 i`
///   days after 2023-01-01; order 5 (user 5) is moved to 3000-01-01 and
///   order 6 (user 6) to 1500-01-01. No anchor is given.
/// - The latest date held is order 79's, day 553, 2024-07-07: the
///   prediction anchor. The context's first anchor is 30 days before it,
///   day 523, then a step of 30 days back each.
/// - Hand rule, each context label: the user's orders placed after its
///   anchor day through 30 days later, orders 5 and 6 left out. At day 523:
///   order 75 for user 3 (122.5) to order 79 for user 7 (128.5), none for
///   users 0 to 2.
#[test]
fn a_date_past_the_times_held_leaves_its_row_out_on_a_source() {
    let mut loaded = case::load(&[contract().join("cases/s1/base.regression.json")])
        .unwrap()
        .remove(0)
        .case;
    loaded.input.setup = Some(vec![
        "UPDATE orders SET ts = TIMESTAMP '3000-01-01' WHERE order_id = 5".into(),
        "UPDATE orders SET ts = TIMESTAMP '1500-01-01' WHERE order_id = 6".into(),
    ]);
    loaded.input.materialize.anchor_time = None;
    loaded
        .core
        .as_mut()
        .unwrap()
        .materialize
        .as_mut()
        .unwrap()
        .anchor_time = Value::Null;
    for observed in on_both(&loaded) {
        far_dates_left_out(&observed);
    }
}

/// The far dates' run: said, anchored and labelled as
/// [`a_date_past_the_times_held_leaves_its_row_out_on_a_source`] says.
fn far_dates_left_out(observed: &host::Observed) {
    let far: Vec<&Value> = observed
        .warnings
        .iter()
        .filter(|w| w["code"] == "TIME_VALUES_UNREAD" && w["fields"].get("unread").is_none())
        .collect();
    assert_eq!(
        far.len(),
        1,
        "{:?} {:?}",
        observed.warnings,
        observed.answer
    );
    assert_eq!(far[0]["fields"]["table"]["v"], "orders");
    assert_eq!(far[0]["fields"]["column"]["v"], "orders.ts");
    assert_eq!(far[0]["fields"]["rows"]["v"], "2");
    let Answer::Predicted(predicted) = &observed.answer else {
        panic!("not predicted: {:?}", observed.answer)
    };
    let body = &predicted["body"];
    for row in body["predict"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
    {
        assert_eq!(row[2], "2024-07-07T00:00:00.000000Z");
    }
    let calendar = duck::open().unwrap();
    let mut first = std::collections::BTreeMap::new();
    for row in body["context"]["instance_table"]["rows"]
        .as_array()
        .unwrap()
    {
        let user = shop_assertions::wire_number(&row[1]);
        let day: i64 = calendar
            .query_row(
                "SELECT date_diff('day', DATE '2023-01-01', CAST(? AS TIMESTAMP))",
                [row[2].as_str().unwrap()],
                |r| r.get(0),
            )
            .unwrap();
        let expected: f64 = (0..80_i64)
            .filter(|i| ![5, 6].contains(i))
            .filter(|i| i % 8 == user && i * 7 > day && i * 7 <= day + 30)
            .map(|i| 10.0 + 1.5 * i as f64)
            .sum();
        let label: f64 = row[3]["number"].as_str().unwrap().parse().unwrap();
        assert_eq!(label, expected, "user={user} day={day}");
        if day == 523 {
            first.insert(user, label);
        }
    }
    assert_eq!(
        first.into_iter().collect::<Vec<_>>(),
        [
            (0, 0.0),
            (1, 0.0),
            (2, 0.0),
            (3, 122.5),
            (4, 124.0),
            (5, 125.5),
            (6, 127.0),
            (7, 128.5)
        ]
    );
    // Orders 5 and 6 enter no model input: no order there holds their dates.
    for half in ["context", "predict"] {
        let orders = &body[half]["related_tables"]["orders"];
        let ts = orders["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == "ts")
            .unwrap();
        let rows = orders["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{half}");
        for row in rows {
            let date = row[ts].as_str().unwrap();
            assert!(date.starts_with("202"), "{half}: {date}");
        }
    }
}

#[test]
fn a_fetch_in_several_batches_is_admitted_as_one_attachment_of_its_rows() {
    let connection = database(None);
    let several = &vectors()["several"];
    let mut handed = 0;
    let data = admitted(&start(&several["request"]), |step| {
        let fetched = duck::answer(&connection, step).unwrap();
        handed = fetched.batches.len();
        fetched
    });
    assert!(handed > 1, "the driver handed over {handed} batch");
    let whole = rows(&data);
    assert_eq!(whole.num_rows() as u64, several["rows"].as_u64().unwrap());
    // The same rows, handed over as one batch, are admitted the same.
    let one = admitted(&start(&several["request"]), |step| {
        let fetched = duck::answer(&connection, step).unwrap();
        let batch = concat_batches(&fetched.schema, &fetched.batches).unwrap();
        duck::Fetched {
            schema: fetched.schema,
            batches: vec![batch],
        }
    });
    assert_eq!(rows(&one), whole);
    assert_eq!(one.schema, data.schema);
    // Every row, as the vectors write them: n from 0 and name r<n>.
    let n = whole
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let name = whole
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let mut seen: Vec<i64> = (0..whole.num_rows()).map(|i| n.value(i)).collect();
    for i in 0..whole.num_rows() {
        assert_eq!(name.value(i), format!("r{}", n.value(i)));
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..5000).collect::<Vec<i64>>());
}

#[test]
fn an_empty_fetch_keeps_its_schema() {
    let connection = database(None);
    let empty = &vectors()["empty"];
    let data = admitted(&start(&empty["request"]), |step| {
        duck::answer(&connection, step).unwrap()
    });
    assert_eq!(rows(&data).num_rows(), 0);
    let fields: Vec<(String, DataType)> = data
        .schema
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect();
    assert_eq!(
        fields,
        [
            ("n".to_owned(), DataType::Int64),
            ("name".to_owned(), DataType::Utf8)
        ]
    );
    assert_eq!(empty["fields"][1][1], "utf8");
}

/// The time bounds' rows as counts, read under `zone`.
fn bounds(zone: Option<&str>) -> (Vec<Vec<i64>>, ArrowData) {
    let connection = database(zone);
    let data = admitted(&start(&vectors()["time_bounds"]["request"]), |step| {
        duck::answer(&connection, step).unwrap()
    });
    let whole = rows(&data);
    let position = whole
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let low = whole
        .column(1)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    let high = whole
        .column(2)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    assert!(low.timezone().is_none());
    assert!(high.timezone().is_none());
    let found = (0..whole.num_rows())
        .map(|i| vec![i64::from(position.value(i)), low.value(i), high.value(i)])
        .collect();
    (found, data)
}

#[test]
fn timestamptz_bounds_keep_utc_instants_in_every_database_and_session_zone() {
    let wanted: Vec<Vec<i64>> =
        serde_json::from_value(vectors()["time_bounds"]["rows"].clone()).unwrap();
    // The source rows span winter and summer, when New York has different
    // offsets. Both still denote the exact UTC instants inserted.
    for zone in [None, Some("zone"), Some("session_zone")] {
        assert_eq!(bounds(zone).0, wanted, "{zone:?}");
    }
}

#[test]
fn the_host_s_duckdb_links_the_reference_version_with_icu() {
    let connection = duck::open().unwrap();
    let autoload: String = connection
        .query_row(
            "SELECT current_setting('autoload_known_extensions')::VARCHAR",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(autoload, "false");
    let autoinstall: String = connection
        .query_row(
            "SELECT current_setting('autoinstall_known_extensions')::VARCHAR",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(autoinstall, "false");
}

/// The seeds of a key-set case: its keys, of the type named, as Arrow
/// built from their exact text, and their batch positions.
fn seeds_of(column_type: &Value, values: &[&str]) -> RecordBatch {
    use duckdb::arrow::array::{ArrayRef, Decimal128Array, UInt64Array};
    use duckdb::arrow::datatypes::{Field, Schema};
    let keys: ArrayRef = match column_type["type"].as_str().unwrap() {
        "uint64" => Arc::new(UInt64Array::from_iter_values(
            values.iter().map(|v| v.parse::<u64>().unwrap()),
        )),
        "int64" => Arc::new(Int64Array::from_iter_values(
            values.iter().map(|v| v.parse::<i64>().unwrap()),
        )),
        "decimal128" => {
            let precision = column_type["precision"].as_u64().unwrap() as u8;
            let scale = column_type["scale"].as_i64().unwrap() as i8;
            // The value's digits, the point dropped: its unscaled integer.
            let unscaled = values.iter().map(|v| {
                let (whole, fraction) = v.split_once('.').unwrap_or((v, ""));
                assert_eq!(fraction.len(), scale as usize);
                format!("{whole}{fraction}").parse::<i128>().unwrap()
            });
            Arc::new(
                Decimal128Array::from_iter_values(unscaled)
                    .with_precision_and_scale(precision, scale)
                    .unwrap(),
            )
        }
        other => panic!("no keys of {other}"),
    };
    let rows = keys.len();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("key", keys.data_type().clone(), false),
            Field::new("batch", DataType::Int64, false),
        ])),
        vec![keys, Arc::new(Int64Array::from_iter_values(0..rows as i64))],
    )
    .unwrap()
}

/// A lookup with seeds `keys`, through `HostRun`: the core attaches the
/// keys to the step as its own key set, the DuckDB provider binds them and
/// answers, and the core echoes what it admitted. Also the step's control
/// message, which the key set does not travel in.
fn keyed(connection: &Connection, request: &Value, keys: RecordBatch) -> (RecordBatch, Vec<u8>) {
    let mut request = request.clone();
    // The seeds' columns as the keys' own schema declares them.
    request["seeds"]["columns"] = serde_json::to_value(
        keys.schema()
            .fields()
            .iter()
            .map(|f| sdm_contract::Field {
                name: f.name().clone(),
                column_type: sdm_contract::ColumnType::from_arrow(f.name(), f.data_type()).unwrap(),
                nullable: f.is_nullable(),
                metadata: Default::default(),
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let fetch = TestFetch {
        request: serde_json::from_value::<DataRequest>(request).unwrap(),
        plan: None,
        provider: Some(SqlSource::of("duckdb").provider().unwrap()),
        echo: true,
        undeclared: vec![],
        fallback: None,
    };
    let message = encode(&ControlMessage::Start(Box::new(StartRun {
        contract: CONTRACT_VERSION,
        facts: host::facts().unwrap(),
        operation: Operation::Test(TestOperation::Keyed {
            fetch: AttachmentId(1),
            keys: AttachmentId(2),
        }),
    })))
    .unwrap();
    let run = HostRun::start(
        &default_root(),
        &message,
        BTreeMap::from([
            (
                AttachmentId(1),
                Attachment::Bytes(serde_json::to_vec(&fetch).unwrap()),
            ),
            (
                AttachmentId(2),
                Attachment::Arrow(ArrowData::new(keys.schema(), vec![keys])),
            ),
        ]),
    )
    .map_err(|out| read(&out).unwrap())
    .unwrap();
    let out = run.next().unwrap();
    let control = out.control.clone();
    let ControlMessage::Step(Step::Fetch { requests }) = read(&out).unwrap() else {
        panic!("not a fetch");
    };
    let step = &requests[0];
    let mut sets = BTreeMap::new();
    for set in step.plan.key_sets.iter().copied() {
        let Ok(Some(Attachment::Arrow(data))) = run.take_attachment(set) else {
            panic!("the key set is not attached");
        };
        sets.insert(
            set,
            duck::Fetched {
                schema: data.schema,
                batches: data.batches,
            },
        );
    }
    assert_eq!(sets.len(), 1, "the plan binds one key set");
    let fetched = duck::answer_with(connection, step, &sets).unwrap();
    run.reply(
        &encode(&ControlMessage::FetchReply(FetchReply {
            id: step.id,
            outcome: FetchOutcome::Data {
                data: AttachmentId(1),
                continuation: None,
            },
        }))
        .unwrap(),
        BTreeMap::from([(
            AttachmentId(1),
            Attachment::Arrow(ArrowData::new(fetched.schema, fetched.batches)),
        )]),
    )
    .map_err(|out| read(&out).unwrap())
    .unwrap();
    let ControlMessage::Step(Step::Done {
        result: OperationResult::Test(TestResult { data: Some(id), .. }),
    }) = read(&run.next().unwrap()).unwrap()
    else {
        panic!("the fetch echoes its data");
    };
    let Ok(Some(Attachment::Arrow(data))) = run.take_attachment(id) else {
        panic!("the echo is Arrow");
    };
    (rows(&data), control)
}

/// Whether each seed found exactly its own row, its label `labels`' in
/// batch order: the check a key that passed through a float fails.
fn each_seed_finds_its_own_row(result: &RecordBatch, labels: &[&str]) -> Result<(), String> {
    let batch = result
        .column_by_name("__kumo_batch__")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let matches = result
        .column_by_name("__kumo_matches__")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let label = result
        .column_by_name("label")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let mut found = vec![None; labels.len()];
    for row in 0..result.num_rows() {
        let at = batch.value(row) as usize;
        if matches.value(row) != 1 {
            return Err(format!("seed {at} matched {} rows", matches.value(row)));
        }
        if found[at].replace(label.value(row).to_owned()).is_some() {
            return Err(format!("seed {at} answered twice"));
        }
    }
    let found: Vec<Option<String>> = found;
    let wanted: Vec<Option<String>> = labels.iter().map(|l| Some((*l).to_owned())).collect();
    if found != wanted {
        return Err(format!("labels {found:?}, not {wanted:?}"));
    }
    Ok(())
}

#[test]
fn keys_that_collide_as_float64_bind_join_and_answer_exactly() {
    let vectors = vectors();
    let connection = database(None);
    let cases = vectors["keys"]["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let values: Vec<&str> = case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let labels: Vec<&str> = case["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let exact = seeds_of(&case["type"], &values);
        // The values do collide as float64: the check is not vacuous.
        let forced = {
            use duckdb::arrow::compute::cast;
            let key = cast(exact.column(0), &DataType::Float64).unwrap();
            let floats = key
                .as_any()
                .downcast_ref::<duckdb::arrow::array::Float64Array>()
                .unwrap();
            assert!(
                (1..floats.len()).any(|i| (0..i).any(|j| floats.value(i) == floats.value(j))),
                "{}: the values do not collide as float64",
                case["column"]
            );
            RecordBatch::try_new(
                Arc::new(duckdb::arrow::datatypes::Schema::new(vec![
                    duckdb::arrow::datatypes::Field::new("key", DataType::Float64, false),
                    duckdb::arrow::datatypes::Field::new("batch", DataType::Int64, false),
                ])),
                vec![key, Arc::clone(exact.column(1))],
            )
            .unwrap()
        };
        let (result, _) = keyed(&connection, &case["request"], exact);
        each_seed_finds_its_own_row(&result, &labels)
            .unwrap_or_else(|e| panic!("{}: {e}", case["column"]));
        // A forced conversion to float64 on the way fails the same check.
        let (result, _) = keyed(&connection, &case["request"], forced);
        assert!(
            each_seed_finds_its_own_row(&result, &labels).is_err(),
            "{}: keys forced to float64 still found their rows",
            case["column"]
        );
    }
}

#[test]
fn a_key_set_past_the_control_cap_travels_as_an_attachment() {
    let vectors = vectors();
    let large = &vectors["large"];
    let rows = large["rows"].as_u64().unwrap() as usize;
    let modulo = large["modulo"].as_u64().unwrap() as usize;
    let values: Vec<String> = (0..rows).map(|i| (i % modulo).to_string()).collect();
    let keys = seeds_of(
        &serde_json::json!({"type": "int64"}),
        &values.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    assert!(keys.get_array_memory_size() > 64 * 1024);
    let connection = database(None);
    let (result, control) = keyed(&connection, &large["request"], keys);
    // The step itself, not an attached one, is under the cap: the keys
    // travel beside it.
    assert!(control.len() < 64 * 1024);
    let step: Value = serde_json::from_slice(&control).unwrap();
    assert_eq!(step["message"], "step");
    assert_eq!(result.num_rows(), rows);
    let batch = result
        .column_by_name("__kumo_batch__")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let name = result
        .column_by_name("name")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for row in 0..rows {
        let seed = batch.value(row) as usize;
        assert_eq!(name.value(row), format!("r{}", seed % modulo));
    }
}

#[test]
fn two_key_sets_bound_to_one_name_are_refused() {
    use sdm_contract::data::KeySet;
    use sdm_host::kit::{Dialect, SqlParam, SqlPlan, SqlStatement};
    let connection = database(None);
    let set = |id| SqlParam::KeySet {
        keys: KeySet {
            attachment: AttachmentId(id),
            columns: vec![],
        },
        relation: "seeds".into(),
    };
    let plan = SqlPlan {
        result_conversions: Vec::new(),
        statements: vec![SqlStatement {
            dialect: Dialect::new("duckdb"),
            text: "SELECT 1".into(),
            params: vec![set(1), set(2)],
        }],
        expect: sdm_contract::data::ExpectedSchema::Discover {},
    };
    let keys = |values: &[&str]| {
        let batch = seeds_of(&serde_json::json!({"type": "int64"}), values);
        duck::Fetched {
            schema: batch.schema(),
            batches: vec![batch],
        }
    };
    let both = BTreeMap::from([
        (AttachmentId(1), keys(&["1"])),
        (AttachmentId(2), keys(&["2"])),
    ]);
    assert!(duck::run_plan(&connection, &plan, &both, &mut Default::default()).is_err());
}

/// Driver capture agrees with DuckDB's query log and binds real seed inputs.
/// Result semantics are checked by the schema test and request-kind tests.
#[test]
fn materialization_records_complete_encodable_database_reads() {
    let loaded = case::load(&[contract().join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded[0].case, &bases).unwrap();
    assert!(matches!(observed.answer, Answer::Predicted(_)));
    let driver = observed.driver.expect("a driver record");
    let statements = driver["capture"]["statements"].as_array().unwrap();
    let bindings = driver["capture"]["bindings"].as_array().unwrap();
    let logged = &driver["query_log"];
    assert_eq!(logged["statements"].as_u64(), Some(statements.len() as u64));
    assert_eq!(logged["bindings"].as_u64(), Some(bindings.len() as u64));
    assert_eq!(bindings.len(), 3, "label, entity and neighbor seed sets");
    let comparable = statements
        .iter()
        .filter(|statement| {
            !statement["sql"]
                .as_str()
                .unwrap()
                .trim_start()
                .to_uppercase()
                .starts_with("PRAGMA")
        })
        .count();
    assert!(comparable > 0);
    assert_eq!(logged["compared"].as_u64(), Some(comparable as u64));
    assert_eq!(logged["differing"], serde_json::json!([]));
    // The journey's budget: eleven reads describe the source, one counting
    // the orders with no date; materialize re-reads the two catalogs (plan
    // B's refreshes) and runs nine more, three of them counting the rows
    // the route's link leaves unlinked.
    let per_stage = |stage: &str| statements.iter().filter(|s| s["stage"] == stage).count();
    assert_eq!(
        (
            per_stage("from_source"),
            per_stage("materialize"),
            per_stage("predict")
        ),
        (11, 11, 0)
    );
    let refreshes = statements
        .iter()
        .filter(|s| s["purpose"] == sdm_testkit::plan_b::LOCATE)
        .count();
    assert_eq!(refreshes, 2);
    assert_eq!(logged["statements"].as_u64(), Some(22));
    // One whole entity lookup and one whole neighbor read, each with the
    // key set it binds.
    let (lookup, neighbors) = keyed_reads(&observed.fetches);
    assert_eq!(
        lookup,
        serde_json::json!([{
            "dialect": "duckdb",
            "text": r#"SELECT s."batch" AS "__kumo_batch__", COUNT(*) OVER (PARTITION BY s."batch") AS "__kumo_matches__", t."user_id", t."age", t."country"
FROM "__sdm_seeds__" s
JOIN "users" t
  ON t."user_id" = s."key"
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY s."batch"
) = 1"#,
            "params": [key_set(2, &[])],
        }])
    );
    assert_eq!(
        neighbors,
        serde_json::json!([{
            "dialect": "duckdb",
            "text": r#"SELECT s."batch" AS "__kumo_batch__", t."order_id", t."user_id", t."price", t."ts"
FROM "__sdm_seeds__" s
JOIN "orders" t
  ON t."user_id" = s."key"
 AND CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END <= s."time"
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY s."batch"
  ORDER BY CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END DESC NULLS LAST, t."order_id" ASC NULLS LAST
) <= 32
ORDER BY s."batch", CASE WHEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' ELSE CAST(t."ts" AS TIMESTAMP) END BETWEEN TIMESTAMP '1677-09-21 00:12:43.145225' AND TIMESTAMP '2262-04-11 23:47:16.854775' THEN CASE WHEN typeof(t."ts") = 'TIMESTAMP WITH TIME ZONE' THEN CAST(CAST(t."ts" AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS TIMESTAMP_NS) ELSE CAST(t."ts" AS TIMESTAMP_NS) END END DESC NULLS LAST, t."order_id" ASC NULLS LAST"#,
            "params": [key_set(3, &[serde_json::json!({
                "name": "time",
                "type": {"type": "timestamp", "unit": "ns", "zone": null},
                "nullable": false,
            })])],
        }])
    );
    for stage in ["from_source", "materialize"] {
        assert!(
            statements
                .iter()
                .any(|statement| statement["stage"] == stage)
        );
    }
    assert!(
        !statements
            .iter()
            .any(|statement| statement["stage"] == "predict")
    );
    for statement in statements {
        let [result] = statement["results"].as_array().unwrap().as_slice() else {
            panic!("each statement returns one table");
        };
        assert_eq!(result["values"]["unencodable"], serde_json::json!([]));
        let columns = result["values"]["columns"].as_array().unwrap();
        let schema = result["schema"].as_array().unwrap();
        assert_eq!(schema.len(), columns.len());
        for (column, field) in columns.iter().zip(schema) {
            assert_eq!(column, &field["name"]);
        }
    }
}

/// The planned statements of a run's entity lookup and of its neighbor
/// read with a per-seed cap.
fn keyed_reads(fetches: &[Value]) -> (Value, Value) {
    let planned = |wanted: &dyn Fn(&Value) -> bool| {
        let found: Vec<_> = fetches.iter().filter(|f| wanted(&f["request"])).collect();
        assert_eq!(found.len(), 1, "one such read");
        found[0]["plan"]["statements"].clone()
    };
    (
        planned(&|r| r["request"] == "lookup"),
        planned(&|r| r["request"] == "neighbors" && !r["per_seed"].is_null()),
    )
}

/// A key-set parameter bound as `__sdm_seeds__`: its attachment, the key
/// and batch columns, then `more`.
fn key_set(attachment: u64, more: &[Value]) -> Value {
    let mut columns = vec![
        serde_json::json!({"name": "key", "type": {"type": "int64"}, "nullable": true}),
        serde_json::json!({"name": "batch", "type": {"type": "int64"}, "nullable": false}),
    ];
    columns.extend(more.iter().cloned());
    serde_json::json!({
        "param": "key_set",
        "keys": {"attachment": attachment, "columns": columns},
        "relation": "__sdm_seeds__",
    })
}

/// The answer to the one statement the shipped data layer plans for the
/// columns of `table` on DuckDB, and that statement.
fn columns_of(connection: &Connection, table: &str) -> (String, Vec<RecordBatch>) {
    use sdm_contract::data::DescribePart;
    let request = DataRequest::Describe {
        tables: vec![table.into()],
        part: DescribePart::Columns,
    };
    let text = SqlSource::of("duckdb").plan(&request).unwrap().statements[0]
        .text
        .clone();
    let fetched = duck::run(connection, &text).unwrap();
    (text, fetched.batches)
}

#[test]
fn a_table_the_pragma_reads_as_another_name_is_read_by_its_own() {
    // Register entry P1B-5: PRAGMA table_info reads its argument as a
    // qualified name, so a name holding a double quote or a dot is read as
    // another; the data layer reads such a table by its own name, in the
    // pragma's columns and rows.
    let connection = duck::open().unwrap();
    let columns = "(id INTEGER, \"o\"\"dd\" VARCHAR NOT NULL, b DOUBLE DEFAULT 1.5, \
                   t TIMESTAMP, d DECIMAL(18, 3)[], s STRUCT(x INTEGER), PRIMARY KEY (id, b))";
    connection
        .execute_batch(&format!(
            "CREATE TABLE twin {columns};
             CREATE TABLE \"double\"\"quote\" {columns};
             CREATE TABLE \"a.b\" {columns};
             CREATE TABLE \"main.x\" {columns};
             CREATE TABLE \"\"\"lead\" {columns};
             CREATE TABLE x (other BIGINT);"
        ))
        .unwrap();
    let (text, twin) = columns_of(&connection, "twin");
    assert_eq!(text, "PRAGMA table_info(\"twin\")");
    let twin = concat_batches(&twin[0].schema(), &twin).unwrap();
    assert_eq!(twin.num_rows(), 6);
    for name in ["double\"quote", "a.b", "main.x", "\"lead"] {
        // The pragma itself fails, or reads `x` in `main.x`'s place.
        let pragma = format!("PRAGMA table_info(\"{}\")", name.replace('"', "\"\""));
        match duck::run(&connection, &pragma) {
            Err(_) => {}
            Ok(read) => assert_ne!(
                concat_batches(&read.schema, &read.batches).unwrap(),
                twin,
                "{name}"
            ),
        }
        let (text, answer) = columns_of(&connection, name);
        assert!(!text.starts_with("PRAGMA"), "{text}");
        let answer = concat_batches(&answer[0].schema(), &answer).unwrap();
        assert_eq!(answer, twin, "{name}");
    }
}

/// `value` with each `{"number": text}` the observation writes for a
/// number read back as that number (`host::numbers_as_text` undone).
fn numbers_again(value: Value) -> Value {
    match value {
        Value::Object(members) => match members.get("number") {
            Some(Value::String(text)) if members.len() == 1 => {
                serde_json::from_str(text).expect("a number's text")
            }
            _ => Value::Object(
                members
                    .into_iter()
                    .map(|(k, v)| (k, numbers_again(v)))
                    .collect(),
            ),
        },
        Value::Array(items) => Value::Array(items.into_iter().map(numbers_again).collect()),
        other => other,
    }
}

#[test]
fn every_payload_rust_host_materializes_is_the_locked_definition_s() {
    //: the request state's payload of each case the pure-Rust host
    // materializes, base.regression and the family cases among them,
    // against the contract's locked definition (`$defs/StatePayload`).
    let loaded = case::load_for(&[contract().join("cases")], case::Database::Duckdb).unwrap();
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let mut held = Vec::new();
    for one in &loaded {
        let observed = host::run(&one.case, &bases).unwrap();
        let Some(state) = observed.materialized else {
            continue;
        };
        let payload = numbers_again(state["payload"].clone());
        assert_eq!(
            sdm_contract::schema_check::check("StatePayload", &payload),
            Ok(()),
            "{}",
            one.case.id
        );
        held.push(one.case.id.clone());
    }
    assert!(held.contains(&"base.regression".to_owned()), "{held:?}");
    // At least one case of each family that reaches materialize.
    for family in ["key.", "null.", "time.", "empty."] {
        assert!(
            held.iter().any(|id| id.starts_with(family)),
            "{family} {held:?}"
        );
    }
}

/// A type spelled consistently when comparing admitted and source schemas.
fn spelled(data_type: &DataType) -> String {
    match data_type {
        DataType::Boolean => "bool".into(),
        DataType::Int8 => "int8".into(),
        DataType::Int16 => "int16".into(),
        DataType::Int32 => "int32".into(),
        DataType::Int64 => "int64".into(),
        DataType::UInt8 => "uint8".into(),
        DataType::UInt16 => "uint16".into(),
        DataType::UInt32 => "uint32".into(),
        DataType::UInt64 => "uint64".into(),
        DataType::Float32 => "float".into(),
        DataType::Float64 => "double".into(),
        DataType::Utf8 => "string".into(),
        DataType::Date32 => "date32[day]".into(),
        DataType::Timestamp(unit, zone) => {
            let unit = match unit {
                duckdb::arrow::datatypes::TimeUnit::Second => "s",
                duckdb::arrow::datatypes::TimeUnit::Millisecond => "ms",
                duckdb::arrow::datatypes::TimeUnit::Microsecond => "us",
                duckdb::arrow::datatypes::TimeUnit::Nanosecond => "ns",
            };
            match zone {
                None => format!("timestamp[{unit}]"),
                Some(zone) => format!("timestamp[{unit}, tz={zone}]"),
            }
        }
        DataType::Decimal128(precision, scale) => format!("decimal128({precision}, {scale})"),
        DataType::List(item) => format!("list<{}: {}>", item.name(), spelled(item.data_type())),
        other => panic!("no spelling for {other}"),
    }
}

/// A lossless comparison representation of cell `i`: null,
/// a boolean, text, an integer as its decimal text, a float as its
/// hexadecimal form (Python's `float.hex`), a timestamp or date as its
/// count, a list of such.
fn cell(array: &dyn Array, i: usize) -> Value {
    use duckdb::arrow::array::AsArray;
    use duckdb::arrow::datatypes as t;
    if array.is_null(i) {
        return Value::Null;
    }
    let text = |v: String| Value::String(v);
    match array.data_type() {
        DataType::Boolean => Value::Bool(array.as_boolean().value(i)),
        DataType::Int8 => text(array.as_primitive::<t::Int8Type>().value(i).to_string()),
        DataType::Int16 => text(array.as_primitive::<t::Int16Type>().value(i).to_string()),
        DataType::Int32 => text(array.as_primitive::<t::Int32Type>().value(i).to_string()),
        DataType::Int64 => text(array.as_primitive::<t::Int64Type>().value(i).to_string()),
        DataType::UInt8 => text(array.as_primitive::<t::UInt8Type>().value(i).to_string()),
        DataType::UInt16 => text(array.as_primitive::<t::UInt16Type>().value(i).to_string()),
        DataType::UInt32 => text(array.as_primitive::<t::UInt32Type>().value(i).to_string()),
        DataType::UInt64 => text(array.as_primitive::<t::UInt64Type>().value(i).to_string()),
        DataType::Float64 => text(hex_float(array.as_primitive::<t::Float64Type>().value(i))),
        DataType::Float32 => text(hex_float(f64::from(
            array.as_primitive::<t::Float32Type>().value(i),
        ))),
        DataType::Utf8 => text(array.as_string::<i32>().value(i).to_owned()),
        DataType::Date32 => text(array.as_primitive::<t::Date32Type>().value(i).to_string()),
        DataType::Timestamp(duckdb::arrow::datatypes::TimeUnit::Microsecond, _) => text(
            array
                .as_primitive::<t::TimestampMicrosecondType>()
                .value(i)
                .to_string(),
        ),
        DataType::Timestamp(duckdb::arrow::datatypes::TimeUnit::Nanosecond, _) => text(
            array
                .as_primitive::<t::TimestampNanosecondType>()
                .value(i)
                .to_string(),
        ),
        DataType::List(_) => {
            let items = array.as_list::<i32>().value(i);
            Value::Array((0..items.len()).map(|j| cell(items.as_ref(), j)).collect())
        }
        other => panic!("no cell of {other}"),
    }
}

/// `value` as Python's `float.hex` writes it.
fn hex_float(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0x0.0p+0"
        } else {
            "0x0.0p+0"
        }
        .into();
    }
    let bits = value.to_bits();
    let sign = if bits >> 63 == 1 { "-" } else { "" };
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let mantissa = bits & ((1 << 52) - 1);
    let (lead, exponent) = if exponent == 0 {
        (0, -1022)
    } else {
        (1, exponent - 1023)
    };
    format!("{sign}0x{lead}.{mantissa:013x}p{exponent:+}")
}

/// Rows in a lossless representation, sorted for unordered SQL comparisons.
fn canonical(data: &ArrowData) -> Vec<Value> {
    let mut rows = Vec::new();
    for batch in &data.batches {
        for i in 0..batch.num_rows() {
            rows.push(Value::Array(
                batch
                    .columns()
                    .iter()
                    .map(|column| cell(column.as_ref(), i))
                    .collect(),
            ));
        }
    }
    // Sorted by compact JSON, as the Python host sorts them.
    rows.sort_by_key(|row| serde_json::to_string(row).unwrap());
    rows
}

#[test]
fn every_request_kind_returns_source_data_on_every_base() {
    // Source values/types are obtained independently of the product planner.
    let kinds: Value =
        serde_json::from_slice(&std::fs::read(contract().join("request-kinds.json")).unwrap())
            .unwrap();
    let fetches = kinds["fetches"].as_array().unwrap();
    let names: std::collections::BTreeSet<&str> = fetches
        .iter()
        .map(|f| f["request"]["request"].as_str().unwrap())
        .collect();
    assert_eq!(names.len(), 9, "{names:?}");
    // Every kind on every base, not only every kind and every base.
    let pairs: std::collections::BTreeSet<(&str, &str)> = fetches
        .iter()
        .map(|f| {
            (
                f["request"]["request"].as_str().unwrap(),
                f["base"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(pairs.len(), names.len() * 3, "{pairs:?}");
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let mut held = 0;
    for fetch in fetches {
        let base = fetch["base"].as_str().unwrap();
        let connection = duck::open().unwrap();
        for statement in &bases[base] {
            connection.execute_batch(statement).unwrap();
        }
        let data = match fetch.get("keys") {
            Some(keys) => {
                let keys: Vec<i64> = keys
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|k| k.as_i64().unwrap())
                    .collect();
                let rows = keys.len() as i64;
                let seeds = RecordBatch::try_new(
                    Arc::new(duckdb::arrow::datatypes::Schema::new(vec![
                        duckdb::arrow::datatypes::Field::new("key", DataType::Int64, true),
                        duckdb::arrow::datatypes::Field::new("batch", DataType::Int64, true),
                    ])),
                    vec![
                        Arc::new(Int64Array::from(keys)),
                        Arc::new(Int64Array::from_iter_values(0..rows)),
                    ],
                )
                .unwrap();
                // The key set the seeds travel as, which keyed names in full.
                let mut request = fetch["request"].clone();
                request["seeds"] = serde_json::json!({"attachment": 0, "columns": []});
                let (batch, _) = keyed(&connection, &request, seeds);
                ArrowData::new(batch.schema(), vec![batch])
            }
            // A catalog's rows, as the source handed them over: the kit
            // hands the core them in the standard shape every source
            // answers a `describe` in.
            None if fetch["request"]["request"] == "describe" => {
                let request: DataRequest =
                    serde_json::from_value(fetch["request"].clone()).unwrap();
                let mut ran = duck::fetches(&connection, &request, &BTreeMap::new()).unwrap();
                let (_, fetched) = ran.pop().expect("a fetch");
                ArrowData::new(fetched.schema, fetched.batches)
            }
            None => {
                let run = start(&fetch["request"]);
                admitted(&run, |step| duck::answer(&connection, step).unwrap())
            }
        };
        let place = format!("{base}: {}", fetch["name"]);
        let expected = request_kind_assertions::source_answer(&connection, fetch);
        let shape = |data: &ArrowData| {
            data.schema
                .fields()
                .iter()
                .map(|f| (f.name().clone(), spelled(f.data_type())))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(&data), shape(&expected), "{place}");
        let rows = canonical(&data);
        let mut source = canonical(&expected);
        let limit = fetch["request"]["limit"].as_u64().map(|n| n as usize);
        if let Some(limit) = limit.filter(|n| *n < source.len()) {
            // Without ORDER BY, LIMIT promises cardinality and membership.
            assert_eq!(rows.len(), limit, "{place}");
            for row in rows {
                let at = source
                    .iter()
                    .position(|r| r == &row)
                    .expect("row from source");
                source.remove(at);
            }
        } else {
            assert_eq!(rows, source, "{place}");
        }
        held += 1;
    }
    assert_eq!(held, fetches.len());
    assert_eq!(held, 45);
}

#[test]
fn a_source_of_5000_columns_is_described_and_materialized_through_host_run() {
    // exit: describe_source and materialize on a generated source
    // of 5,000 columns run to Done through HostRun on this core runner
    // (the client's tests run them on python-core): base.regression with
    // its users widened to 5,000 columns, each a feature.
    let mut loaded = case::load(&[contract().join("cases/s1/base.regression.json")])
        .unwrap()
        .remove(0)
        .case;
    let features: Vec<String> = (3..5_000)
        .map(|i| format!("(user_id * {i}) % 7 AS f{i}"))
        .collect();
    loaded.input.setup = Some(vec![format!(
        "CREATE OR REPLACE TABLE users AS SELECT *, {} FROM users",
        features.join(", ")
    )]);
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let observed = host::run(&loaded, &bases).unwrap();
    let described = observed.described.expect("described");
    let users = described["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "users")
        .unwrap();
    assert_eq!(users["columns"].as_array().unwrap().len(), 5_000);
    assert_eq!(
        observed.operations,
        ["describe_source", "materialize", "predict"]
    );
    let state = observed.materialized.expect("materialized");
    // The payload's users carry every column, beside the instance's id.
    let sent = state["payload"]["context"]["related_tables"]["users"]["columns"]
        .as_array()
        .map(Vec::len);
    assert_eq!(sent, Some(5_001));
    assert!(
        matches!(observed.answer, Answer::Predicted(_)),
        "{:?}",
        observed.answer
    );
}

/// `base.regression` described with `source` as its core's SourceSpec,
/// over `setup`: what this host observed.
fn described_as(source: Value, setup: Vec<String>) -> host::Observed {
    let mut loaded = case::load(&[contract().join("cases/s1/base.regression.json")])
        .unwrap()
        .remove(0)
        .case;
    loaded.input.setup = Some(setup);
    let core = loaded.core.as_mut().unwrap();
    core.materialize = None;
    core.predict = None;
    core.describe_source.as_mut().unwrap().source = source;
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    host::run(&loaded, &bases).unwrap()
}

#[test]
fn a_named_table_the_source_lacks_is_the_caller_s_naming_refused() {
    // fix 1 (subagent P2-2): DuckDB fails reading a missing table's
    // columns; the core asks the table list then and refuses the naming
    // with the reference's INVALID_REQUEST, on this host as on python-core.
    let observed = described_as(
        serde_json::json!({"tables": [{"name": "x", "source": {"source": ["nope"]}}], "primary_keys": {}, "time_columns": {}}),
        vec![],
    );
    let Answer::Error { code, fields, .. } = &observed.answer else {
        panic!("{:?}", observed.answer);
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(fields["field"], "tables");
}

#[test]
fn a_source_table_named_twice_is_joined_under_its_last_name() {
    // fix 1: as the reference maps source names to the
    // schema's (`_declared_links`), a declared foreign key to a table named
    // twice joins the last name, by its exact source name or the one equal
    // in any case.
    for (parent, referenced) in [("parent", "parent"), ("\"Parent\"", "Parent")] {
        let observed = described_as(
            serde_json::json!({
                "tables": [
                    {"name": "first", "source": {"source": [referenced]}},
                    {"name": "children", "source": {"source": ["child"]}},
                    {"name": "second", "source": {"source": [referenced]}},
                ],
                "primary_keys": {},
                "time_columns": {},
            }),
            vec![
                format!("CREATE TABLE {parent} (id BIGINT PRIMARY KEY)"),
                format!("INSERT INTO {parent} SELECT i FROM range(4) t(i)"),
                "CREATE TABLE child (child_id BIGINT PRIMARY KEY, parent_id BIGINT REFERENCES parent (id))".into(),
                "INSERT INTO child SELECT i, i % 4 FROM range(9) t(i)".into(),
            ],
        );
        let described = observed.described.expect("described");
        assert_eq!(
            described["links"],
            serde_json::json!([[
                {"table": "children", "column": "parent_id"},
                {"table": "second", "column": "id"}
            ]]),
            "{parent}"
        );
    }
}

#[test]
fn the_source_says_which_relations_it_holds_under_a_name() {
    // fix 2: asked only once reading a named table's
    // columns has failed, the table list with the name asked answers the
    // relations, tables or views, DuckDB would read under it, matched as
    // DuckDB folds a name (ASCII letters only): the core matches no name
    // itself.
    let connection = duck::open().unwrap();
    connection
        .execute_batch(
            "CREATE TABLE parent (id BIGINT); CREATE VIEW parent_view AS SELECT * FROM parent; \
             CREATE TABLE \"Äpfel\" (id BIGINT); CREATE SCHEMA other; \
             CREATE TABLE other.elsewhere (id BIGINT); \
             CREATE VIEW other.elsewhere_view AS SELECT * FROM other.elsewhere; \
             ATTACH ':memory:' AS att; CREATE TABLE att.attached (id BIGINT)",
        )
        .unwrap();
    for (name, held) in [
        ("parent", 1),
        ("PARENT", 1),
        ("parent_view", 1),
        ("Parent_View", 1),
        ("Äpfel", 1),
        ("äpfel", 0),
        ("nope", 0),
        // Not what an unqualified name reads: another schema, another
        // attached database.
        ("elsewhere", 0),
        ("elsewhere_view", 0),
        ("attached", 0),
    ] {
        // The name asked as a relation of one part (contract v26).
        let run = start(&serde_json::json!(
            {"request": "describe", "tables": [{"source": [name]}], "part": "tables"}
        ));
        let data = admitted(&run, |step| duck::answer(&connection, step).unwrap());
        let rows: usize = data.batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, held, "{name}");
    }
}

#[test]
fn a_listed_table_the_schema_may_not_name_is_refused() {
    // fix 1, the listed path: a table the source lists under a name
    // the schema may not give (here a backtick) is refused, INVALID_REQUEST
    // naming the field, as the reference refuses it.
    let observed = described_as(
        serde_json::json!({"tables": [], "primary_keys": {}, "time_columns": {}}),
        vec![
            "CREATE TABLE \"a`b\" (id BIGINT PRIMARY KEY)".into(),
            "INSERT INTO \"a`b\" VALUES (1), (2)".into(),
        ],
    );
    let Answer::Error { code, fields, .. } = &observed.answer else {
        panic!("{:?}", observed.answer);
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(fields["field"], "tables");
}

/// E52's index-check lifetime on the SQL provider, with P3A-5's fresh data
/// facts: one materializer's three calls on `base.regression`, each handed
/// the preceding call's sampler state, read time bounds on every run
/// (6 statements, then 5), warn of missing indexes once, and answer the
/// same request each time. Host providers without source refresh retain
/// E52's cross-run data memo; this test uses DuckDB's SQL source.
#[test]
fn a_materializer_s_later_calls_skip_what_its_first_read() {
    let loaded = case::load(&[contract().join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    let calls = host::materialize_repeatedly(&loaded[0].case, &bases, 3).unwrap();
    // The reads plan B adds taken out (A-1).
    let kinds: Vec<Vec<String>> = calls
        .iter()
        .map(|call| {
            sdm_testkit::plan_b::requests_as_the_old_client_made(&call.fetches)
                .iter()
                .map(|f| f["request"]["request"].as_str().unwrap().to_owned())
                .collect()
        })
        .collect();
    // Each call counts the rows the route's link leaves unlinked: three
    // counts, which no call keeps for the next.
    assert_eq!(
        kinds[0],
        [
            "describe",
            "time_bounds",
            "sample_entities",
            "neighbors",
            "lookup",
            "neighbors",
            "count_rows",
            "count_rows",
            "count_rows"
        ]
    );
    for later in &kinds[1..] {
        assert_eq!(
            later,
            &[
                "time_bounds",
                "sample_entities",
                "neighbors",
                "lookup",
                "neighbors",
                "count_rows",
                "count_rows",
                "count_rows"
            ]
        );
    }
    let warned: Vec<Vec<String>> = calls
        .iter()
        .map(|call| {
            call.warnings
                .iter()
                .map(|w| w["code"].as_str().unwrap().to_owned())
                .collect()
        })
        .collect();
    assert_eq!(
        warned,
        [
            vec![
                "MISSING_INDICES".to_owned(),
                "DATA_COVERAGE_UNKNOWN".to_owned()
            ],
            vec!["DATA_COVERAGE_UNKNOWN".to_owned()],
            vec!["DATA_COVERAGE_UNKNOWN".to_owned()],
        ]
    );
    let answered: Vec<&Option<Value>> = calls.iter().map(|call| &call.materialized).collect();
    assert!(answered[0].is_some());
    assert!(answered.iter().all(|a| *a == answered[0]));
}

/// This host also exercises the Python host's
/// `test_a_state_the_core_refuses_is_not_handed_back_again`: a sampler state
/// the core refuses at the start (of another version, or a memo that does
/// not read) is one the core says to drop, and the host follows it alone:
/// the next call starts afresh, reading what a materializer's first call
/// reads, rather than being refused the same way.
#[test]
fn a_sampler_state_the_core_refuses_is_dropped_on_its_word() {
    let loaded = case::load(&[contract().join("cases/s1/base.regression.json")]).unwrap();
    let bases = bases::load(&contract().join("bases.yaml")).unwrap();
    for (held, field) in [
        ((99, b"{}".to_vec()), "sampler_state.version"),
        ((1, b"not a memo".to_vec()), "sampler_state"),
    ] {
        let calls =
            host::materialize_repeatedly_holding(&loaded[0].case, &bases, 2, Some(held)).unwrap();
        let Answer::Error { fields, .. } = &calls[0].answer else {
            panic!("{field}: {:?}", calls[0].answer);
        };
        assert_eq!(fields["field"], field);
        assert!(calls[0].materialized.is_none(), "{field}");
        // The reads plan B adds taken out (A-1).
        let fetches = sdm_testkit::plan_b::requests_as_the_old_client_made(&calls[1].fetches);
        let reads: Vec<&str> = fetches
            .iter()
            .map(|f| f["request"]["request"].as_str().unwrap())
            .collect();
        assert_eq!(reads[..2], ["describe", "time_bounds"], "{field}");
        assert!(calls[1].materialized.is_some(), "{field}");
    }
}
