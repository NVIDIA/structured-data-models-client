// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A route written in the query, customers to their orders to the orders'
//! items, read over in-memory frames: its labels, and the rows its model
//! input holds, against the times of every table on the way. Also the
//! labels of a route through a link to a timestamp key, and of filters on
//! a column of another table read along its join's hops. Also the orders'
//! later time column, blank in the model input while after an anchor, and
//! the date `ON` names a window by: of the table, of a row it links to, or
//! of a row the route's turn links to, whose rows the window then counts.
//! Also routes over a link of several columns, written as column tuples.
//! Also `MIN` and `MAX` of an integer typed as an ID or a category, which
//! are predicted as numbers.
//! Also the report of the rows a followed link leaves unlinked, and its
//! words.
//! Also dates the run cannot use: a date past the times held leaves its row
//! out, a whole number naming no date stops the run, an empty one is
//! missing, and text that reads as no date is refused showing it.

#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema};
use pql_support::{NoZones, facts};
use sdm_contract::data::AttachmentId;
use sdm_contract::examples::{
    ExampleCall, ExampleKind, ExampleSource, MaterializeExamples, RelationalTask,
};
use sdm_contract::facts::{MemoryFact, MemoryReading};
use sdm_contract::frames::{DescribeFrameTables, FrameCall, MaterializeFrames, PrepareFrameGraph};
use sdm_contract::labels::{LabelsCall, LabelsFrames};
use sdm_contract::ops::{
    EditSchema, Given, GivenCandidate, Operation, OperationResult, SchemaEdit, SchemaEditContext,
    TimeColumns,
};
use sdm_contract::question::Question;
use sdm_contract::run::StartRun;
use sdm_contract::{CONTRACT_VERSION, CoreWarning, Scalar, Sentence, Step, Unit};
use sdm_core::{ArrowData, Attachment, Attachments, CompositionRoot, Run};
use serde_json::Value;

/// The anchor every example is read at: 2024-03-01, in microseconds.
const ANCHOR_US: i64 = 1_709_251_200_000_000;
const DAY_US: i64 = 86_400_000_000;

/// A customer's items in the 30 days after the anchor, along the route
/// written from the customer's key through orders.
const QUERY: &str = "PREDICT SUM(orders.customer_id -> orders.order_id -> items.order_id -> \
                     items.price, 0, 30, days) FOR EACH customers.customer_id";

fn start(operation: Operation, attached: Attachments) -> Run {
    sdm_core::start(
        &CompositionRoot::default(),
        StartRun {
            contract: CONTRACT_VERSION,
            facts: facts(),
            operation,
        },
        attached,
        Arc::new(NoZones),
    )
    .unwrap()
}

fn bytes(value: &impl serde::Serialize) -> Attachment {
    Attachment::Bytes(serde_json::to_vec(value).unwrap())
}

fn arrow(columns: Vec<(&str, ArrayRef)>) -> ArrowData {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        columns.into_iter().map(|(_, a)| a).collect(),
    )
    .unwrap();
    ArrowData::new(schema, vec![batch])
}

/// Times as microseconds after the anchor, in days.
fn days(after: &[i64]) -> ArrayRef {
    Arc::new(
        TimestampMicrosecondArray::from(
            after
                .iter()
                .map(|d| ANCHOR_US + d * DAY_US)
                .collect::<Vec<_>>(),
        )
        .with_timezone("UTC"),
    )
}

/// The shop's rows: three customers; orders, each of one customer, placed
/// on its day; items, each of one order, priced and dated on its day.
/// Orders shipped, `(order, day)`, give orders a later time column.
struct Shop {
    orders: Vec<(i64, i64, i64)>,
    items: Vec<(i64, i64, f64, i64)>,
    shipped: Vec<(i64, i64)>,
}

impl Shop {
    /// Order 13 is placed 60 days after the anchor, after the window ends,
    /// and its item 105 is dated inside the window. Orders 8 and 9, and
    /// their items, give the context a past to draw from.
    fn new() -> Shop {
        Shop {
            orders: vec![
                (8, 1, -150),
                (9, 2, -120),
                (10, 1, -10),
                (11, 1, -3),
                (12, 2, -1),
                (13, 3, 60),
            ],
            items: vec![
                (98, 8, 4.0, -140),
                (99, 9, 6.0, -110),
                (100, 10, 5.0, 1),
                (101, 10, 7.0, 40),
                (102, 11, 3.0, 2),
                (103, 11, 11.0, -5),
                (104, 12, 2.0, 29),
                (105, 13, 13.0, 10),
            ],
            shipped: vec![],
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let customers = arrow(vec![(
            "customer_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        )]);
        let mut orders = vec![
            (
                "order_id",
                Arc::new(Int64Array::from_iter_values(
                    self.orders.iter().map(|o| o.0),
                )) as ArrayRef,
            ),
            (
                "customer_id",
                Arc::new(Int64Array::from_iter_values(
                    self.orders.iter().map(|o| o.1),
                )),
            ),
            (
                "placed",
                days(&self.orders.iter().map(|o| o.2).collect::<Vec<_>>()),
            ),
        ];
        if !self.shipped.is_empty() {
            let shipped = self.orders.iter().map(|o| {
                let day = self.shipped.iter().find(|s| s.0 == o.0);
                day.map(|s| ANCHOR_US + s.1 * DAY_US)
            });
            let shipped = TimestampMicrosecondArray::from_iter(shipped).with_timezone("UTC");
            orders.push(("shipped", Arc::new(shipped)));
        }
        let orders = arrow(orders);
        let items = arrow(vec![
            (
                "item_id",
                Arc::new(Int64Array::from_iter_values(self.items.iter().map(|i| i.0))),
            ),
            (
                "order_id",
                Arc::new(Int64Array::from_iter_values(self.items.iter().map(|i| i.1))),
            ),
            (
                "price",
                Arc::new(Float64Array::from_iter_values(
                    self.items.iter().map(|i| i.2),
                )),
            ),
            (
                "at",
                days(&self.items.iter().map(|i| i.3).collect::<Vec<_>>()),
            ),
        ]);
        vec![
            ("customers", customers),
            ("orders", orders),
            ("items", items),
        ]
    }

    /// The schema the frames are described with, the orders' `placed`
    /// their time column where `orders_dated`, a plain column otherwise;
    /// `shipped`, where held, their later time column.
    fn schema(&self, orders_dated: bool) -> Value {
        let mut schema = described(self.tables());
        let orders = schema["tables"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|t| t["name"] == "orders")
            .unwrap();
        orders["time_column"] = if orders_dated {
            "placed".into()
        } else {
            Value::Null
        };
        if !self.shipped.is_empty() {
            orders["later_time_columns"] = serde_json::json!(["shipped"]);
        }
        schema
    }

    /// The frame graph of these rows under `schema`.
    fn graph(&self, schema: &Value) -> Attachment {
        prepared(self.tables(), schema)
    }
}

/// The schema the frames `tables` are described with.
fn described(tables: Vec<(&'static str, ArrowData)>) -> Value {
    let names: Vec<&str> = tables.iter().map(|(name, _)| *name).collect();
    let count = tables.len() as u32;
    let mut attached: Attachments = [(AttachmentId(1), bytes(&names))].into();
    for (at, (_, data)) in tables.into_iter().enumerate() {
        attached.insert(AttachmentId(2 + at as u32), Attachment::Arrow(data));
    }
    let mut run = start(
        Operation::DescribeFrameTables(DescribeFrameTables {
            names: AttachmentId(1),
            tables: (0..count).map(|at| AttachmentId(2 + at)).collect(),
        }),
        attached,
    );
    let Step::Done {
        result: OperationResult::DirectValue(value),
    } = run.next().unwrap()
    else {
        panic!("the frames were not described")
    };
    let Some(Attachment::Bytes(schema)) = run.take_attachment(value.value) else {
        panic!("no schema")
    };
    serde_json::from_slice(&schema).unwrap()
}

/// The frame graph of the frames `tables` under `schema`.
fn prepared(tables: Vec<(&'static str, ArrowData)>, schema: &Value) -> Attachment {
    prepared_warned(tables, schema).0
}

/// The frame graph [`prepared`] gives, and the warnings its preparation
/// gave.
fn prepared_warned(
    tables: Vec<(&'static str, ArrowData)>,
    schema: &Value,
) -> (Attachment, Vec<CoreWarning>) {
    let mut run = preparing(tables, schema);
    let Step::Done {
        result: OperationResult::PreparedFrameGraph(prepared),
    } = run.next().unwrap()
    else {
        panic!("the frame graph was not prepared")
    };
    let graph = run.take_attachment(prepared.graph).expect("a frame graph");
    (graph, run.take_warnings())
}

/// The preparation of the frame graph of the frames `tables` under
/// `schema`, started.
fn preparing(tables: Vec<(&'static str, ArrowData)>, schema: &Value) -> Run {
    let names: Vec<&str> = tables.iter().map(|(name, _)| *name).collect();
    let count = tables.len() as u32;
    let mut attached: Attachments = [
        (AttachmentId(1), bytes(schema)),
        (AttachmentId(2), bytes(&names)),
    ]
    .into();
    for (at, (_, data)) in tables.into_iter().enumerate() {
        attached.insert(AttachmentId(3 + at as u32), Attachment::Arrow(data));
    }
    start(
        Operation::PrepareFrameGraph(PrepareFrameGraph {
            schema: AttachmentId(1),
            names: AttachmentId(2),
            tables: (0..count).map(|at| AttachmentId(3 + at)).collect(),
        }),
        attached,
    )
}

/// The held schema `schema` answers with `edit` made, as frames hold it.
fn edited(schema: &Value, edit: &SchemaEdit) -> Value {
    let context = SchemaEditContext::Frames {
        key_counts: BTreeMap::new(),
    };
    let mut run = start(
        Operation::EditSchema(EditSchema {
            schema: AttachmentId(1),
            edit: AttachmentId(2),
            context: Some(AttachmentId(3)),
            frame: None,
        }),
        [
            (AttachmentId(1), bytes(schema)),
            (AttachmentId(2), bytes(edit)),
            (AttachmentId(3), bytes(&context)),
        ]
        .into(),
    );
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::EditSchema(edited),
    } = step
    else {
        panic!("not edited: {step:?}")
    };
    let Some(Attachment::Bytes(schema)) = run.take_attachment(edited.schema) else {
        panic!("no schema")
    };
    serde_json::from_slice(&schema).unwrap()
}

/// Accounts; balances, one each day, keyed by their snapshot timestamp,
/// which is also their time, each of one account, as `(day, account)`;
/// and events pointing at a snapshot by its key, as `(event, day)`, with
/// no time of their own. Days are counted from the anchor.
struct Snapshots {
    balances: Vec<(i64, i64)>,
    events: Vec<(i64, i64)>,
}

impl Snapshots {
    /// Snapshots inside the 30 days after the anchor, and before and after
    /// them, of each account.
    fn new() -> Snapshots {
        Snapshots {
            balances: vec![(-5, 1), (2, 1), (10, 2), (20, 3), (25, 1), (31, 2), (40, 3)],
            events: vec![
                (1, 2),
                (2, 2),
                (3, 10),
                (4, 20),
                (5, 25),
                (6, -5),
                (7, 31),
                (8, 40),
                (9, 25),
            ],
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let accounts = arrow(vec![(
            "account_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        )]);
        let balances = arrow(vec![
            (
                "snapshot",
                days(&self.balances.iter().map(|b| b.0).collect::<Vec<_>>()),
            ),
            (
                "account_id",
                Arc::new(Int64Array::from_iter_values(
                    self.balances.iter().map(|b| b.1),
                )),
            ),
        ]);
        let events = arrow(vec![
            (
                "event_id",
                Arc::new(Int64Array::from_iter_values(
                    self.events.iter().map(|e| e.0),
                )),
            ),
            (
                "snapshot",
                days(&self.events.iter().map(|e| e.1).collect::<Vec<_>>()),
            ),
        ]);
        vec![
            ("accounts", accounts),
            ("balances", balances),
            ("events", events),
        ]
    }

    /// The frame graph with balances keyed by their snapshot, the events
    /// linked to it, and no time on the events.
    fn graph(&self) -> Attachment {
        let mut schema = described(self.tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            match table["name"].as_str() {
                Some("balances") => table["primary_key"] = serde_json::json!(["snapshot"]),
                Some("events") => table["time_column"] = Value::Null,
                _ => {}
            }
        }
        schema["links"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!([
                {"table": "events", "column": "snapshot"},
                {"table": "balances", "column": "snapshot"}
            ]));
        prepared(self.tables(), &schema)
    }
}

fn anchor() -> Scalar {
    Scalar::Timestamp {
        unit: Unit::Us,
        zone: Some("UTC".into()),
        value: ANCHOR_US,
    }
}

/// Customers, each with one row of details keyed by them; addresses;
/// orders of a customer, shipped to and billed to an address, sold on a
/// channel and placed on their day; items of an order, priced and dated on
/// their day. Days are counted from the anchor.
struct Deliveries;

impl Deliveries {
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        let texts = |values: &[&str]| Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
        vec![
            ("customers", arrow(vec![("customer_id", ints(&[1, 2, 3]))])),
            (
                "details",
                arrow(vec![
                    ("customer_id", ints(&[1, 2, 3])),
                    ("tier", texts(&["gold", "silver", "gold"])),
                ]),
            ),
            (
                "addresses",
                arrow(vec![
                    ("address_id", ints(&[10, 11, 12])),
                    ("region", texts(&["north", "south", "north"])),
                ]),
            ),
            (
                "orders",
                arrow(vec![
                    ("order_id", ints(&[100, 101, 102, 103, 104])),
                    ("customer_id", ints(&[1, 1, 2, 3, 2])),
                    ("ship_to", ints(&[10, 11, 12, 11, 11])),
                    ("bill_to", ints(&[11, 10, 11, 12, 11])),
                    ("channel", texts(&["web", "store", "web", "web", "store"])),
                    ("placed", days(&[2, 5, 7, 40, -3])),
                ]),
            ),
            (
                "items",
                arrow(vec![
                    (
                        "item_id",
                        ints(&[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]),
                    ),
                    ("order_id", ints(&[100, 100, 101, 102, 103, 104, 102, 103])),
                    (
                        "price",
                        Arc::new(Float64Array::from(vec![
                            5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0,
                        ])) as ArrayRef,
                    ),
                    ("at", days(&[3, 35, 6, 8, 41, -2, 29, 12])),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the times of orders and items,
    /// and every link, `orders` linked twice to `addresses`.
    fn graph() -> Attachment {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" | "details" => ("customer_id", None),
                "addresses" => ("address_id", None),
                "orders" => ("order_id", Some("placed")),
                _ => ("item_id", Some("at")),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let link = |child: &str, column: &str, parent: &str, key: &str| {
            serde_json::json!([
                {"table": child, "column": column},
                {"table": parent, "column": key}
            ])
        };
        schema["links"] = serde_json::json!([
            link("details", "customer_id", "customers", "customer_id"),
            link("orders", "customer_id", "customers", "customer_id"),
            link("orders", "ship_to", "addresses", "address_id"),
            link("orders", "bill_to", "addresses", "address_id"),
            link("items", "order_id", "orders", "order_id"),
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(Self::tables(), &schema)
    }
}

/// Each entity's label at the anchor, by entity, as the labels operation
/// reads `query` over `graph`.
fn labels(graph: Attachment, query: &str) -> Vec<(i64, f64)> {
    labels_of(&mut labels_run(graph, query))
}

/// Each entity's label at the anchor, by entity, as `run`, a labels
/// operation started, answers them.
fn labels_of(run: &mut Run) -> Vec<(i64, f64)> {
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::Labels(rows),
    } = step
    else {
        panic!("no labels: {step:?}")
    };
    let Some(Attachment::Arrow(data)) = run.take_attachment(rows.data) else {
        panic!("no label rows")
    };
    let batch = &data.batches[0];
    let cast = |at: usize, to: &DataType| arrow_cast::cast(batch.column(at), to).unwrap();
    let entity = cast(0, &DataType::Int64);
    let entity = entity.as_primitive::<Int64Type>();
    let anchors = cast(1, &DataType::Int64);
    let anchors = anchors.as_primitive::<Int64Type>();
    let target = cast(2, &DataType::Float64);
    let target = target.as_primitive::<Float64Type>();
    let mut out: Vec<(i64, f64)> = (0..batch.num_rows())
        .map(|row| {
            assert_eq!(anchors.value(row), ANCHOR_US * 1000);
            (entity.value(row), target.value(row))
        })
        .collect();
    out.sort_by_key(|(entity, _)| *entity);
    out
}

/// The labels operation reading `query` over `graph` at the anchor, started.
fn labels_run(graph: Attachment, query: &str) -> Run {
    labels_run_at(graph, query, Some(anchor()))
}

/// The labels operation reading `query` over `graph` at `anchor`, the
/// default anchor where none, started.
fn labels_run_at(graph: Attachment, query: &str, anchor: Option<Scalar>) -> Run {
    let call = LabelsCall {
        query: Question::text(query),
        size: 10,
        max_iterations: 1,
        anchor_time: anchor,
        accuracy_coverage: None,
        anchor_entity: false,
        seed: Some(7u128.into()),
        unseeded: false,
    };
    start(
        Operation::LabelsFrames(LabelsFrames {
            graph: AttachmentId(1),
            input: AttachmentId(2),
        }),
        [(AttachmentId(1), graph), (AttachmentId(2), bytes(&call))].into(),
    )
}

/// The refusal of the labels operation reading `query` over `graph`.
fn refusal(graph: Attachment, query: &str) -> sdm_contract::CoreError {
    labels_run(graph, query).next().unwrap_err()
}

/// The labels operation reading `query` over `graph` run to its end, and
/// the links it reports rows of, as `(source, target, missing, unmatched)`.
fn unlinked(graph: Attachment, query: &str) -> Vec<(String, String, u64, u64)> {
    reported(graph, query).unlinked()
}

/// The warnings of the labels operation reading `query` over `graph`, run
/// to its end.
fn reported(graph: Attachment, query: &str) -> Reports {
    let mut run = labels_run(graph, query);
    let step = run.next().unwrap();
    assert!(matches!(step, Step::Done { .. }), "{step:?}");
    Reports(run.take_warnings())
}

/// The warnings a run gave, read for its report of unlinked rows.
struct Reports(Vec<CoreWarning>);

impl Reports {
    fn text(detail: &sdm_contract::Detail) -> String {
        match detail {
            sdm_contract::Detail::Scalar(Scalar::Utf8(text)) => text.clone(),
            other => panic!("not a text: {other:?}"),
        }
    }

    fn number(detail: &sdm_contract::Detail) -> u64 {
        match detail {
            sdm_contract::Detail::Scalar(Scalar::UInt64(n)) => *n,
            other => panic!("not a count: {other:?}"),
        }
    }

    /// The links reported with their rows' counts, as `(source, target,
    /// missing, unmatched)`.
    fn unlinked(&self) -> Vec<(String, String, u64, u64)> {
        self.0
            .iter()
            .filter(|w| w.code == "UNLINKED_ROWS" && w.fields.contains_key("missing"))
            .map(|w| {
                (
                    Self::text(&w.fields["source"]),
                    Self::text(&w.fields["target"]),
                    Self::number(&w.fields["missing"]),
                    Self::number(&w.fields["unmatched"]),
                )
            })
            .collect()
    }

    /// The links said uncounted, as `(source, target, limit, most)`.
    fn uncounted(&self) -> Vec<(String, String, String, u64)> {
        self.0
            .iter()
            .filter(|w| w.sentence == Sentence::UnlinkedRowsUncounted)
            .map(|w| {
                (
                    Self::text(&w.fields["source"]),
                    Self::text(&w.fields["target"]),
                    Self::text(&w.fields["limit"]),
                    Self::number(&w.fields["most"]),
                )
            })
            .collect()
    }

    /// Each report of unlinked rows, counted or not, as a host shows it:
    /// `[CODE]` and its sentence's template, each field filled as a host
    /// fills it, text as it is and a count with its thousands grouped.
    fn said(&self) -> Vec<String> {
        self.0
            .iter()
            .filter(|w| w.code == "UNLINKED_ROWS")
            .map(|w| {
                let mut text = sdm_contract::wording::template(w.sentence).text.to_owned();
                for (name, value) in &w.fields {
                    let (plain, grouped) = match value {
                        sdm_contract::Detail::Scalar(Scalar::Utf8(text)) => {
                            (text.clone(), text.clone())
                        }
                        sdm_contract::Detail::Scalar(Scalar::UInt64(n)) => {
                            let digits = n.to_string();
                            let mut grouped = String::new();
                            for (at, digit) in digits.chars().enumerate() {
                                if at > 0 && (digits.len() - at).is_multiple_of(3) {
                                    grouped.push(',');
                                }
                                grouped.push(digit);
                            }
                            (digits, grouped)
                        }
                        other => panic!("not a text or a count: {other:?}"),
                    };
                    text = text
                        .replace(&format!("{{{name}:,}}"), &grouped)
                        .replace(&format!("{{{name}}}"), &plain);
                }
                format!("[{}] {text}", w.code)
            })
            .collect()
    }
}

/// The payload of the request asked for customers 1 to 3 at the anchor
/// over `graph`.
fn payload(graph: Attachment) -> Value {
    payload_of(graph, QUERY, "customer_id", &[1, 2, 3])
}

/// The payload of `query` asked at the anchor over `graph` for the
/// entities whose `key` is in `keys`.
fn payload_of(graph: Attachment, query: &str, key: &str, keys: &[i64]) -> Value {
    materialized_of(graph, query, key, keys).0
}

/// The payload [`payload_of`] reads, and the warnings its run gave.
fn materialized_of(
    graph: Attachment,
    query: &str,
    key: &str,
    keys: &[i64],
) -> (Value, Vec<CoreWarning>) {
    let call = FrameCall {
        candidate_prediction: None,
        query: Question::text(query),
        candidates: None,
        anchor_time: Some(anchor()),
        seed: Some(7u128.into()),
        unseeded: false,
        anchor_entity: false,
        options: vec![],
        most_parts: None,
    };
    let indices = arrow(vec![(
        key,
        Arc::new(Int64Array::from(keys.to_vec())) as ArrayRef,
    )]);
    let mut run = start(
        Operation::MaterializeFrames(MaterializeFrames {
            graph: AttachmentId(1),
            input: AttachmentId(2),
            indices: Some(AttachmentId(3)),
            context_indices: None,
            values: None,
        }),
        [
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), Attachment::Arrow(indices)),
        ]
        .into(),
    );
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::Materialize(materialized),
    } = step
    else {
        panic!("not materialized: {step:?}")
    };
    let Some(Attachment::Bytes(payload)) = run.take_attachment(materialized.state.payload) else {
        panic!("no payload")
    };
    (
        serde_json::from_slice(&payload).unwrap(),
        run.take_warnings(),
    )
}

/// A time the payload writes as text, in microseconds.
fn micros(text: &Value) -> i64 {
    let text = text.as_str().expect("a time written as text");
    text.parse::<jiff::Timestamp>().unwrap().as_microsecond()
}

/// The position of the column `name` among the columns of `rows`.
fn at(rows: &Value, name: &str) -> usize {
    let columns = rows["columns"].as_array().unwrap();
    columns
        .iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("no {name}: {columns:?}"))
}

/// The label of `customer`'s context example anchored `days` after the
/// prediction anchor.
fn context_label(payload: &Value, customer: i64, days: i64) -> f64 {
    let examples = &payload["context"]["instance_table"];
    let entity = at(examples, "__kumo_entity_ref_0");
    let anchor = at(examples, "__kumo_anchor_time");
    let target = at(examples, "TARGET");
    examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row[entity] == customer && micros(&row[anchor]) == ANCHOR_US + days * DAY_US)
        .and_then(|row| row[target].as_f64())
        .unwrap_or_else(|| panic!("no context example of customer {customer} at day {days}"))
}

/// Each example's anchor in the payload's `half` (`context` or `predict`),
/// by its instance id, in microseconds.
fn anchors(payload: &Value, half: &str) -> BTreeMap<i64, i64> {
    let examples = &payload[half]["instance_table"];
    let (id, anchor) = (
        at(examples, "instance_id"),
        at(examples, "__kumo_anchor_time"),
    );
    examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row[id].as_i64().unwrap(), micros(&row[anchor])))
        .collect()
}

/// Each row of `table` in the payload's `half` (`context` or `predict`):
/// its time read from `column`, and its example's anchor, in microseconds.
fn dated(payload: &Value, half: &str, table: &str, column: &str) -> Vec<(i64, i64)> {
    let anchors = anchors(payload, half);
    let rows = &payload[half]["related_tables"][table];
    let (example, time) = (at(rows, "instance_id"), at(rows, column));
    rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (micros(&row[time]), anchors[&row[example].as_i64().unwrap()]))
        .collect()
}

/// The day, counted from the prediction anchor, of a time the payload
/// writes as text; none for a blank one.
fn day(time: &Value) -> Option<i64> {
    (!time.is_null()).then(|| (micros(time) - ANCHOR_US) / DAY_US)
}

/// Each row of `order` in the payload's `half`: its example's anchor and
/// its ship date, as days counted from the prediction anchor, by anchor.
fn ship_days(payload: &Value, half: &str, order: i64) -> Vec<(i64, Option<i64>)> {
    let anchors = anchors(payload, half);
    let rows = &payload[half]["related_tables"]["orders"];
    let (example, id, shipped) = (
        at(rows, "instance_id"),
        at(rows, "order_id"),
        at(rows, "shipped"),
    );
    let mut days: Vec<(i64, Option<i64>)> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row[id] == order)
        .map(|row| {
            let anchor = anchors[&row[example].as_i64().unwrap()];
            ((anchor - ANCHOR_US) / DAY_US, day(&row[shipped]))
        })
        .collect();
    days.sort_unstable();
    days
}

/// The ship date of each predicted order's own row, as a day counted from
/// the prediction anchor, by order.
fn own_ship_days(payload: &Value) -> BTreeMap<i64, Option<i64>> {
    let examples = &payload["predict"]["instance_table"];
    let (id, entity) = (
        at(examples, "instance_id"),
        at(examples, "__kumo_entity_ref_0"),
    );
    let rows = &payload["predict"]["related_tables"]["orders"];
    let (example, order, shipped) = (
        at(rows, "instance_id"),
        at(rows, "order_id"),
        at(rows, "shipped"),
    );
    examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|instance| {
            let own = rows["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row[example] == instance[id] && row[order] == instance[entity])
                .expect("each predicted order's own row");
            (instance[entity].as_i64().unwrap(), day(&own[shipped]))
        })
        .collect()
}

/// A time column on the middle table of a written route changes no label:
/// only the counted table's time decides which rows a window counts, so an
/// order placed after the window still brings its item dated inside it.
///
/// Assumptions:
/// - Items have their own time, which the window counts by, so no `ON` is
///   written; orders are dated only in the second reading.
/// - Order 13 is placed 60 days after the anchor; its item 105 is dated 10
///   days after it, inside the window.
#[test]
fn a_middle_table_s_time_changes_no_label() {
    let shop = Shop::new();
    let undated = labels(shop.graph(&shop.schema(false)), QUERY);
    let dated = labels(shop.graph(&shop.schema(true)), QUERY);
    assert_eq!(dated, undated);
    assert_eq!(dated[2], (3, 13.0));
}

/// A written two-hop route's labels are each customer's items dated in the
/// 30 days after the anchor, summed along the route.
///
/// Assumptions:
/// - The expected values were worked out by hand from the rows in
///   [`Shop::new`]: customer 1's orders 8, 10 and 11 hold items 100 (5.0,
///   day 1) and 102 (3.0, day 2) in the window, 8.0, while 98 (day -140),
///   101 (day 40) and 103 (day -5) fall outside; customer 2's orders 9 and
///   12 hold item 104 (2.0, day 29) in it and 99 (day -110) outside;
///   customer 3's order 13 holds item 105 (13.0, day 10).
#[test]
fn a_written_route_labels_each_entity_along_it() {
    let shop = Shop::new();
    assert_eq!(
        labels(shop.graph(&shop.schema(true)), QUERY),
        [(1, 8.0), (2, 2.0), (3, 13.0)]
    );
}

/// No table a written route passes holds a row dated after its example's
/// anchor in the model input, though every one of them holds such rows.
///
/// Assumptions:
/// - Each example's anchor is read from the payload's instance table.
/// - Orders 10 to 12 and item 103 fall in the 30 days before the anchor,
///   after every context example's anchor; order 13 and items 100 to 102,
///   104 and 105 fall after the anchor.
#[test]
fn no_row_dated_after_the_anchor_enters_the_model_input() {
    let shop = Shop::new();
    let payload = payload(shop.graph(&shop.schema(true)));
    for half in ["context", "predict"] {
        for (table, column) in [("orders", "placed"), ("items", "at")] {
            let rows = dated(&payload, half, table, column);
            assert!(!rows.is_empty(), "the {half} holds no {table}");
            for (time, anchor) in rows {
                assert!(time <= anchor, "{half} {table}: {time} after {anchor}");
            }
        }
    }
}

/// Rows dated after the anchor, added or changed on every dated table of a
/// written route, leave the model input as it was.
///
/// Assumptions:
/// - The new order 14 is placed after the anchor and its item 106 dated
///   after it; item 101 (day 40) and order 13 (day 60) are changed in their
///   own columns only, so no link moves.
#[test]
fn rows_after_the_anchor_leave_the_model_input_unchanged() {
    let shop = Shop::new();
    let before = payload(shop.graph(&shop.schema(true)));
    let mut later = Shop::new();
    later.orders.push((14, 2, 5));
    later.items.push((106, 14, 17.0, 6));
    later.items.iter_mut().find(|i| i.0 == 101).unwrap().2 = 70.0;
    later.orders.iter_mut().find(|o| o.0 == 13).unwrap().2 = 90;
    let after = payload(later.graph(&later.schema(true)));
    for half in ["context", "predict"] {
        assert_eq!(after[half], before[half], "{half}");
    }
}

/// A context label counts an item reached through an order placed after
/// the prediction anchor. This is the chosen behaviour: a middle table's
/// time plays no part, so a middle row dated after the anchor is still
/// followed. It is the one case where a row dated after the anchor changes
/// the model input. The order itself enters no table of that input.
///
/// Assumptions:
/// - Customer 2's context example anchored 30 days before the prediction
///   anchor is labelled by its items dated in the 30 days after its own
///   anchor. The shop gives it none, so its label is 0.0.
/// - The new order 14 of customer 2 is placed 5 days after the prediction
///   anchor. Its item 106, priced 17.0, is dated 20 days before the
///   prediction anchor, inside that window.
#[test]
fn a_middle_row_after_the_anchor_is_still_followed_into_an_earlier_label() {
    let shop = Shop::new();
    let before = payload(shop.graph(&shop.schema(true)));
    let mut later = Shop::new();
    later.orders.push((14, 2, 5));
    later.items.push((106, 14, 17.0, -20));
    let after = payload(later.graph(&later.schema(true)));
    assert_eq!(context_label(&before, 2, -30), 0.0);
    assert_eq!(context_label(&after, 2, -30), 17.0);
    assert_eq!(
        after["context"]["related_tables"],
        before["context"]["related_tables"]
    );
    assert_eq!(after["predict"], before["predict"]);
}

/// A path written through a link to a timestamp key labels each account by
/// its events whose snapshot falls in the 30 days after the anchor.
///
/// Assumptions:
/// - Balances are keyed by their snapshot timestamp, which is also their
///   time; events have no time, so `ON` names their snapshot's.
/// - The expected values were counted by hand from the rows in
///   [`Snapshots::new`]: account 1's snapshots on days 2 and 25 hold events
///   1, 2, 5 and 9, while its day -5 (event 6) is before the window, so 4;
///   account 2's day 10 holds event 3 and its day 31 (event 7) is after,
///   so 1; account 3's day 20 holds event 4 and its day 40 (event 8) is
///   after, so 1.
#[test]
fn a_written_path_through_a_timestamp_key_labels_each_account() {
    let query = "PREDICT COUNT(balances.account_id -> balances.snapshot -> \
                 events.snapshot -> events.*, 0, 30, days ON balances.snapshot) FOR EACH \
                 accounts.account_id";
    assert_eq!(
        labels(Snapshots::new().graph(), query),
        [(1, 4.0), (2, 1.0), (3, 1.0)]
    );
}

/// A filter on a column of another table reads it the same with its path
/// written as by the one link that reaches it, as the route the planner
/// chose before did: each customer's items in the 30 days after the anchor
/// whose order was sold on the web.
///
/// Assumptions:
/// - Items reach orders by one link, so the path need not be written.
/// - The expected values were counted by hand from [`Deliveries::tables`]:
///   customer 1's item 1000 (5.0, order 100, web) is in the window, while
///   1002 (order 101, store) and 1001 (day 35) are not, 5.0; customer 2's
///   items 1003 and 1006 (order 102, web, 13.0 and 23.0), 36.0, while 1005
///   (day -2) is not; customer 3's item 1007 (order 103, web), 29.0, while
///   1004 (day 41) is not.
/// - The committed code, whose planner chose the route itself, gave these
///   labels for the query with no path (a run recorded with this change).
#[test]
fn a_filter_through_a_written_path_labels_as_its_one_link_did() {
    let chosen = "PREDICT SUM(orders.customer_id -> orders.order_id -> items.order_id -> \
                  items.price WHERE orders.channel = 'web', 0, 30, days) \
                  FOR EACH customers.customer_id";
    let written = "PREDICT SUM(orders.customer_id -> orders.order_id -> items.order_id -> \
                   items.price WHERE items.order_id -> orders.order_id -> \
                   orders.channel = 'web', 0, 30, days) FOR EACH customers.customer_id";
    let expected = [(1, 5.0), (2, 36.0), (3, 29.0)];
    assert_eq!(labels(Deliveries::graph(), chosen), expected);
    assert_eq!(labels(Deliveries::graph(), written), expected);
}

/// With two links from orders to addresses, each written path reads the
/// region its own link names: each customer's orders in the 30 days after
/// the anchor shipped, or billed, to the north.
///
/// Assumptions:
/// - Orders link to addresses by `ship_to` and by `bill_to`, so the path is
///   written.
/// - The expected values were counted by hand from [`Deliveries::tables`]:
///   in the window are orders 100 (customer 1, shipped to 10, north,
///   billed to 11, south), 101 (customer 1, shipped to 11, south, billed
///   to 10, north) and 102 (customer 2, shipped to 12, north, billed to 11,
///   south); 103 (day 40) and 104 (day -3) are not.
#[test]
fn each_written_path_between_two_linked_tables_labels_its_own_way() {
    let query = |link: &str| {
        format!(
            "PREDICT COUNT(orders.* WHERE orders.{link} -> addresses.address_id -> \
             addresses.region = 'north', 0, 30, days) FOR EACH customers.customer_id"
        )
    };
    assert_eq!(
        labels(Deliveries::graph(), &query("ship_to")),
        [(1, 1.0), (2, 1.0), (3, 0.0)]
    );
    assert_eq!(
        labels(Deliveries::graph(), &query("bill_to")),
        [(1, 1.0), (2, 0.0), (3, 0.0)]
    );
}

/// A column read up foreign keys and then down a one-to-one link filters
/// each customer's items by the tier of the customer each item reaches:
/// items to orders, orders to customers, customers to their details.
///
/// Assumptions:
/// - Details are keyed by their link to customers, one row each.
/// - The expected values were counted by hand from [`Deliveries::tables`]:
///   customer 1 (gold) has items 1000 (5.0) and 1002 (11.0) in the window,
///   16.0; customer 2 (silver), 0.0; customer 3 (gold) has item 1007
///   (29.0), 29.0.
#[test]
fn a_value_read_through_key_and_one_to_one_hops_filters_the_rows() {
    let query = "PREDICT SUM(orders.customer_id -> orders.order_id -> items.order_id -> \
                 items.price WHERE items.order_id -> orders.order_id -> \
                 orders.customer_id -> customers.customer_id -> details.customer_id -> \
                 details.tier = 'gold', 0, 30, days) FOR EACH customers.customer_id";
    assert_eq!(
        labels(Deliveries::graph(), query),
        [(1, 16.0), (2, 0.0), (3, 29.0)]
    );
}

/// Two time columns set on orders by an edit are held and read back, the
/// first as their time and the second as a later time column.
///
/// Assumptions:
/// - Orders are described from frames that hold `placed` and `shipped`,
///   both timestamps.
/// - A check edit reads the held schema and holds it again.
#[test]
fn two_time_columns_are_held_and_read_back_with_the_first_as_the_time() {
    let mut shop = Shop::new();
    shop.shipped.push((8, -60));
    let timed = edited(
        &described(shop.tables()),
        &SchemaEdit::TimeColumn {
            table: "orders".into(),
            column: Given::Value(Some(TimeColumns::Several(vec![
                "placed".into(),
                "shipped".into(),
            ]))),
        },
    );
    let read_back = edited(&timed, &SchemaEdit::Check {});
    for held in [&timed, &read_back] {
        let orders = held["tables"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "orders")
            .unwrap();
        assert_eq!(orders["time_column"], "placed");
        assert_eq!(orders["later_time_columns"], serde_json::json!(["shipped"]));
    }
}

/// An order placed before an example's anchor and shipped after it enters
/// that example's model input with a blank ship date; an example anchored
/// at or after the shipping sees the date.
///
/// Assumptions:
/// - Order 8, customer 1's, is placed 150 days before the prediction anchor
///   and shipped 60 days before it.
/// - Customer 1's context examples are anchored 120, 90, 60 and 30 days
///   before the prediction anchor, and its prediction example at it. Each
///   holds order 8, placed before all of them.
#[test]
fn a_ship_date_after_an_example_s_anchor_is_blank_in_its_model_input() {
    let mut shop = Shop::new();
    shop.shipped.push((8, -60));
    let payload = payload(shop.graph(&shop.schema(true)));
    assert_eq!(
        ship_days(&payload, "context", 8),
        [
            (-120, None),
            (-90, None),
            (-60, Some(-60)),
            (-30, Some(-60))
        ]
    );
    assert_eq!(ship_days(&payload, "predict", 8), [(0, Some(-60))]);
}

/// A predicted order's own row is blanked as any other row: shipped after
/// the anchor, it is predicted with a blank ship date.
///
/// Assumptions:
/// - Orders 10, 11 and 12 are predicted at the anchor, each placed before
///   it.
/// - Order 10 is shipped 5 days before the anchor and order 11 five days
///   after it; order 12 is not shipped.
#[test]
fn a_predicted_order_s_own_ship_date_after_the_anchor_is_blank() {
    let mut shop = Shop::new();
    shop.shipped.extend([(10, -5), (11, 5)]);
    let query = "PREDICT SUM(items.price, 0, 30, days) FOR EACH orders.order_id";
    let payload = payload_of(
        shop.graph(&shop.schema(true)),
        query,
        "order_id",
        &[10, 11, 12],
    );
    assert_eq!(
        own_ship_days(&payload),
        BTreeMap::from([(10, Some(-5)), (11, None), (12, None)])
    );
}

/// Ship dates after every anchor that sees their order, moved to other
/// dates after it, leave the model input as it was.
///
/// Assumptions:
/// - Order 9 is placed 120 days before the prediction anchor, so examples
///   anchored from then up to the prediction anchor hold it; orders 10, 11
///   and 12 are held only at the prediction anchor, the latest one.
/// - Every ship date, before and after the move, is after the prediction
///   anchor.
#[test]
fn ship_dates_after_the_anchor_leave_the_model_input_unchanged() {
    let shipped = |days: [i64; 4]| {
        let mut shop = Shop::new();
        shop.shipped = [9, 10, 11, 12].into_iter().zip(days).collect();
        payload(shop.graph(&shop.schema(true)))
    };
    assert_eq!(shipped([45, 50, 3, 90]), shipped([15, 5, 2, 20]));
}

/// With one time column on each table, the request sends the payload the
/// code sent before tables could declare later time columns.
///
/// Assumptions:
/// - The digest (FNV-1a, 64 bits) and length of the payload's JSON text
///   were recorded by this request on the code before that change.
#[test]
fn one_time_column_sends_the_payload_sent_before() {
    let shop = Shop::new();
    let text = serde_json::to_string(&payload(shop.graph(&shop.schema(true)))).unwrap();
    let digest = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    assert_eq!((digest, text.len()), (0x315a_06ad_38f5_11e2, 4606));
}

/// Customers; products, with no time, each of a category; purchases of a
/// product by a customer, dated on their day.
struct Purchases;

impl Purchases {
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        let texts = |values: &[&str]| Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
        vec![
            ("customers", arrow(vec![("customer_id", ints(&[1, 2, 3]))])),
            (
                "products",
                arrow(vec![
                    ("product_id", ints(&[1, 2, 3])),
                    ("category", texts(&["toys", "books", "toys"])),
                ]),
            ),
            (
                "purchases",
                arrow(vec![
                    ("purchase_id", ints(&[10, 11, 12, 13, 14, 15])),
                    ("customer_id", ints(&[1, 1, 2, 3, 2, 3])),
                    ("product_id", ints(&[1, 2, 2, 3, 1, 2])),
                    ("at", days(&[-20, -50, -10, -40, 5, -70])),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the purchases' time, and their
    /// links to customers and products.
    fn graph() -> Attachment {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("customer_id", None),
                "products" => ("product_id", None),
                _ => ("purchase_id", Some("at")),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let link = |child: &str, column: &str, parent: &str| {
            serde_json::json!([
                {"table": child, "column": column},
                {"table": parent, "column": column}
            ])
        };
        schema["links"] = serde_json::json!([
            link("purchases", "customer_id", "customers"),
            link("purchases", "product_id", "products"),
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(Self::tables(), &schema)
    }
}

/// Products, with no time; orders, placed and later shipped on their days;
/// items, with no time, each of an order and a product. An item may name
/// an order there is none of.
struct Catalog {
    orders: Vec<(i64, i64, i64)>,
    items: Vec<(i64, i64, i64)>,
}

impl Catalog {
    /// Order 22 is placed 10 days after the anchor, and order 21 shipped 3
    /// days after it; the others are placed and shipped before it.
    fn new() -> Catalog {
        Catalog {
            orders: vec![(20, -10, -5), (21, -5, 3), (22, 10, 15), (23, -40, -35)],
            items: vec![(200, 20, 1), (201, 21, 1), (202, 22, 1), (203, 23, 2)],
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let dated =
            |at: fn(&(i64, i64, i64)) -> i64| days(&self.orders.iter().map(at).collect::<Vec<_>>());
        vec![
            ("products", arrow(vec![("product_id", ints(vec![1, 2]))])),
            (
                "orders",
                arrow(vec![
                    ("order_id", ints(self.orders.iter().map(|o| o.0).collect())),
                    ("placed", dated(|o| o.1)),
                    ("shipped", dated(|o| o.2)),
                ]),
            ),
            (
                "items",
                arrow(vec![
                    ("item_id", ints(self.items.iter().map(|i| i.0).collect())),
                    ("order_id", ints(self.items.iter().map(|i| i.1).collect())),
                    ("product_id", ints(self.items.iter().map(|i| i.2).collect())),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the orders placed and later
    /// shipped, and the items' links to their order and product.
    fn graph(&self) -> Attachment {
        let mut schema = described(self.tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "products" => ("product_id", None),
                "orders" => ("order_id", Some("placed")),
                _ => ("item_id", None),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
            if time.is_some() {
                table["later_time_columns"] = serde_json::json!(["shipped"]);
            }
        }
        let link = |column: &str, parent: &str| {
            serde_json::json!([
                {"table": "items", "column": column},
                {"table": parent, "column": column}
            ])
        };
        schema["links"] =
            serde_json::json!([link("order_id", "orders"), link("product_id", "products")]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(self.tables(), &schema)
    }

    /// The payload of `query` asked for products 1 and 2 at the anchor.
    fn payload(&self, query: &str) -> Value {
        payload_of(self.graph(), query, "product_id", &[1, 2])
    }
}

/// Each items row of the payload's `half`: its example's anchor, as a day
/// counted from the prediction anchor, and its item, in that order.
fn item_ids(payload: &Value, half: &str) -> Vec<(i64, i64)> {
    let anchors = anchors(payload, half);
    let rows = &payload[half]["related_tables"]["items"];
    let (example, item) = (at(rows, "instance_id"), at(rows, "item_id"));
    let mut ids: Vec<(i64, i64)> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let anchor = anchors[&row[example].as_i64().unwrap()];
            ((anchor - ANCHOR_US) / DAY_US, row[item].as_i64().unwrap())
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// Context examples, each its entity, its anchor as a day counted from
/// the prediction anchor, and its label, in that order.
type Labelled = Vec<(i64, i64, f64)>;

/// Each context example of `payload`, in order ([`Labelled`]).
fn context_labels(payload: &Value) -> Labelled {
    let examples = &payload["context"]["instance_table"];
    let (entity, anchor, target) = (
        at(examples, "__kumo_entity_ref_0"),
        at(examples, "__kumo_anchor_time"),
        at(examples, "TARGET"),
    );
    let mut labels: Labelled = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let label = &row[target];
            (
                row[entity].as_i64().unwrap(),
                (micros(&row[anchor]) - ANCHOR_US) / DAY_US,
                label
                    .as_f64()
                    .or_else(|| label.as_bool().map(f64::from))
                    .expect("a label"),
            )
        })
        .collect();
    labels.sort_by(|a, b| a.partial_cmp(b).unwrap());
    labels
}

/// Each candidate's part of the ranking `query` asks over `graph` for
/// customers 1 to 3 at the anchor, in order: its value, as the ranking
/// names it, and its context labels ([`context_labels`]).
fn ranked(graph: Attachment, query: &str, candidates: &[&str]) -> Vec<(String, Labelled)> {
    let call = FrameCall {
        candidate_prediction: None,
        query: Question::text(query),
        candidates: Some(
            candidates
                .iter()
                .map(|c| GivenCandidate::Value(Scalar::Utf8((*c).into())))
                .collect(),
        ),
        anchor_time: Some(anchor()),
        seed: Some(7u128.into()),
        unseeded: false,
        anchor_entity: false,
        options: vec![],
        most_parts: None,
    };
    let indices = arrow(vec![(
        "customer_id",
        Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
    )]);
    let mut run = start(
        Operation::MaterializeFrames(MaterializeFrames {
            graph: AttachmentId(1),
            input: AttachmentId(2),
            indices: Some(AttachmentId(3)),
            context_indices: None,
            values: None,
        }),
        [
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), Attachment::Arrow(indices)),
        ]
        .into(),
    );
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::Materialize(materialized),
    } = step
    else {
        panic!("not materialized: {step:?}")
    };
    let ranking = materialized.state.ranking.expect("a ranking");
    let mut parts = vec![(ranking.value.clone(), materialized.state.payload)];
    parts.extend(ranking.parts.iter().map(|p| (p.value.clone(), p.payload)));
    parts
        .into_iter()
        .map(|(value, payload)| {
            let Some(Attachment::Bytes(payload)) = run.take_attachment(payload) else {
                panic!("no payload")
            };
            (
                value,
                context_labels(&serde_json::from_slice(&payload).unwrap()),
            )
        })
        .collect()
}

/// `ON` picks which of a table's two dates a window counts by, each giving
/// its own labels.
///
/// Assumptions:
/// - Orders are placed on their day and shipped later, `shipped` their
///   later time column; order 14, customer 2's, is placed on day 10.
/// - Hand count, the 30 days after the anchor: placed in them is order 14
///   only; shipped in them are orders 10 (day 5) and 11 (day 2), both
///   customer 1's; 12, 13 and 14 ship on days 40, 65 and 35.
#[test]
fn on_picks_which_of_a_table_s_dates_a_window_counts_by() {
    let mut shop = Shop::new();
    shop.orders.push((14, 2, 10));
    shop.shipped = vec![
        (8, -140),
        (9, -110),
        (10, 5),
        (11, 2),
        (12, 40),
        (13, 65),
        (14, 35),
    ];
    let by = |date: &str| {
        let query = format!(
            "PREDICT COUNT(orders.*, 0, 30, days ON orders.{date}) FOR EACH customers.customer_id"
        );
        labels(shop.graph(&shop.schema(true)), &query)
    };
    assert_eq!(by("placed"), [(1, 0.0), (2, 1.0), (3, 0.0)]);
    assert_eq!(by("shipped"), [(1, 2.0), (2, 0.0), (3, 0.0)]);
}

/// A window over a table with no date counts by the date of the one row
/// each of its rows links to, named with its path written or not: the
/// labels of a hand count, which the removed settings also gave.
///
/// Assumptions:
/// - Items have no time; orders are placed on their day; order 14,
///   customer 2's, is placed on day 10 and holds items 106 and 107.
/// - Hand count, the 90 days after the anchor: orders 13 (customer 3, day
///   60) and 14 (day 10) are placed in them, so customer 1 has no item,
///   customer 2 two (106, 107) and customer 3 one (105).
/// - The committed code gave these labels for the query with no `ON`, its
///   clock picked from the orders, and with items timed by the path
///   `order_id.placed` (a run recorded with this change).
#[test]
fn a_parent_row_s_date_labels_as_the_removed_settings_did() {
    let mut shop = Shop::new();
    shop.orders.push((14, 2, 10));
    shop.items.extend([(106, 14, 4.0, 11), (107, 14, 6.0, 12)]);
    let mut schema = shop.schema(true);
    for table in schema["tables"].as_array_mut().unwrap() {
        if table["name"] == "items" {
            table["time_column"] = Value::Null;
        }
    }
    for on in [
        "orders.placed",
        "items.order_id -> orders.order_id -> orders.placed",
    ] {
        let query = format!(
            "PREDICT COUNT(orders.customer_id -> orders.order_id -> items.order_id -> items.*, \
             0, 90, days ON {on}) FOR EACH customers.customer_id"
        );
        assert_eq!(
            labels(shop.graph(&schema), &query),
            [(1, 0.0), (2, 2.0), (3, 1.0)],
            "{on}"
        );
    }
}

/// A ranking whose window counts the rows of a table on its route, that
/// table's date named with `ON`, asks the parts with the labels the clock
/// picked for it gave.
///
/// Assumptions:
/// - Products have no time; purchases are dated on their day.
/// - The context holds each customer at 30 and 60 days before the
///   prediction anchor.
/// - Hand count, each window the 30 days after its example's anchor: toys
///   for customer 1 at -30 (purchase 10, day -20) and customer 3 at -60
///   (13, day -40); books for customer 1 at -60 (11, day -50) and customer
///   2 at -30 (12, day -10); every other example no.
/// - The committed code gave these parts and labels for the query with no
///   `ON`, its clock picked from the purchases (a run recorded with this
///   change).
#[test]
fn a_ranking_by_a_route_table_s_date_asks_the_parts_the_picked_clock_did() {
    let query = "PREDICT LIST_DISTINCT(purchases.customer_id -> purchases.product_id -> \
                 products.product_id -> products.category, 0, 30, days ON purchases.at) RANK TOP \
                 1 FOR EACH customers.customer_id";
    let toys = vec![
        (1, -60, 0.0),
        (1, -30, 1.0),
        (2, -60, 0.0),
        (2, -30, 0.0),
        (3, -60, 1.0),
        (3, -30, 0.0),
    ];
    let books = vec![
        (1, -60, 1.0),
        (1, -30, 0.0),
        (2, -60, 0.0),
        (2, -30, 1.0),
        (3, -60, 0.0),
        (3, -30, 0.0),
    ];
    assert_eq!(
        ranked(Purchases::graph(), query, &["toys", "books"]),
        [
            ("\"toys\"".to_owned(), toys),
            ("\"books\"".to_owned(), books)
        ]
    );
}

/// A table with no date takes the date `ON` reads through its link as its
/// time: an item whose order is placed after an example's anchor is not in
/// that example's model input, though its product reaches it directly.
///
/// Assumptions:
/// - Items have no time and are reached from their product, not through
///   their order.
/// - Hand count, at the prediction anchor: items 200 and 201 (product 1)
///   and 203 (product 2) have orders placed before it; item 202's order 22
///   is placed on day 10.
#[test]
fn a_row_whose_linked_date_is_after_the_anchor_is_not_in_the_model_input() {
    let payload = Catalog::new().payload(
        "PREDICT COUNT(items.*, 0, 30, days ON orders.placed) FOR EACH products.product_id",
    );
    assert_eq!(
        item_ids(&payload, "predict"),
        [(0, 200), (0, 201), (0, 203)]
    );
}

/// `ON` dates after the anchor, moved to other dates after it, leave the
/// model input as it was: a later date of the aggregated table, and the
/// date of the row a table with no date links to.
///
/// Assumptions:
/// - Order 21 ships on day 3 and order 22 is placed on day 10, both after
///   the prediction anchor, the latest; order 22 ships on day 15.
/// - The context's windows end at or before the prediction anchor.
#[test]
fn on_dates_after_the_anchor_leave_the_model_input_unchanged() {
    let moved = |placed: i64, shipped: i64| {
        let mut catalog = Catalog::new();
        catalog.orders[1].2 = shipped;
        catalog.orders[2].1 = placed;
        catalog
    };
    let linked =
        "PREDICT COUNT(items.*, 0, 30, days ON orders.placed) FOR EACH products.product_id";
    let own = "PREDICT COUNT(items.product_id -> items.order_id -> orders.order_id -> orders.*, 0, \
               30, days ON orders.shipped) FOR EACH products.product_id";
    for query in [linked, own] {
        assert_eq!(
            moved(20, 9).payload(query),
            moved(10, 3).payload(query),
            "{query}"
        );
    }
}

/// A row whose linked date is missing is in no label and no model input,
/// and the run reports it, counted.
///
/// Assumptions:
/// - Item 204 (product 2) names order 99, which there is none of.
/// - The context holds each product at 30 days before the prediction
///   anchor.
/// - Hand count, the 30 days after that anchor: product 1 counts items 200
///   (day -10) and 201 (day -5); product 2 none, item 203 dated day -40
///   and item 204 undated.
#[test]
fn a_row_whose_linked_date_is_missing_is_left_out_and_reported() {
    let mut catalog = Catalog::new();
    catalog.items.push((204, 99, 2));
    let query = "PREDICT COUNT(items.*, 0, 30, days ON orders.placed) FOR EACH products.product_id";
    let mut run = start(
        Operation::MaterializeFrames(MaterializeFrames {
            graph: AttachmentId(1),
            input: AttachmentId(2),
            indices: Some(AttachmentId(3)),
            context_indices: None,
            values: None,
        }),
        [
            (AttachmentId(1), catalog.graph()),
            (
                AttachmentId(2),
                bytes(&FrameCall {
                    candidate_prediction: None,
                    query: Question::text(query),
                    candidates: None,
                    anchor_time: Some(anchor()),
                    seed: Some(7u128.into()),
                    unseeded: false,
                    anchor_entity: false,
                    options: vec![],
                    most_parts: None,
                }),
            ),
            (
                AttachmentId(3),
                Attachment::Arrow(arrow(vec![(
                    "product_id",
                    Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                )])),
            ),
        ]
        .into(),
    );
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::Materialize(materialized),
    } = step
    else {
        panic!("not materialized: {step:?}")
    };
    let Some(Attachment::Bytes(payload)) = run.take_attachment(materialized.state.payload) else {
        panic!("no payload")
    };
    let payload: Value = serde_json::from_slice(&payload).unwrap();
    assert_eq!(context_labels(&payload), [(1, -30, 2.0), (2, -30, 0.0)]);
    for half in ["context", "predict"] {
        assert!(
            item_ids(&payload, half)
                .iter()
                .all(|(_, item)| *item != 204),
            "{half}"
        );
    }
    let reported: Vec<_> = run
        .take_warnings()
        .into_iter()
        .filter(|w| w.sentence == Sentence::LinkedTimeValuesMissing)
        .map(|w| (w.fields["table"].clone(), w.fields["unread"].clone()))
        .collect();
    assert_eq!(
        reported,
        [(
            sdm_contract::Detail::text("items"),
            sdm_contract::Detail::Scalar(Scalar::UInt64(1))
        )]
    );
}

/// Customers 0 to 3; orders of a customer, each paid or open and placed on
/// its day; items, with no time, each of an order and a product; products,
/// with no time.
struct Basket {
    orders: Vec<(i64, i64, &'static str, i64)>,
    items: Vec<(i64, i64, i64)>,
}

impl Basket {
    /// Orders 1 and 3 are open, the others paid; orders 0 to 4 are placed
    /// after the anchor, 5 to 7 before it.
    fn new() -> Basket {
        Basket {
            orders: vec![
                (0, 0, "paid", 5),
                (1, 1, "open", 10),
                (2, 2, "paid", 15),
                (3, 3, "open", 20),
                (4, 0, "paid", 40),
                (5, 1, "paid", -10),
                (6, 2, "paid", -70),
                (7, 3, "paid", -45),
            ],
            items: vec![
                (100, 0, 0),
                (101, 0, 1),
                (102, 1, 1),
                (103, 2, 2),
                (104, 3, 0),
                (105, 4, 2),
                (106, 5, 3),
                (107, 0, 1),
                (108, 6, 3),
                (109, 7, 1),
            ],
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let status: Vec<&str> = self.orders.iter().map(|o| o.2).collect();
        let placed: Vec<i64> = self.orders.iter().map(|o| o.3).collect();
        vec![
            ("customers", arrow(vec![("cid", ints(vec![0, 1, 2, 3]))])),
            (
                "orders",
                arrow(vec![
                    ("oid", ints(self.orders.iter().map(|o| o.0).collect())),
                    ("cid", ints(self.orders.iter().map(|o| o.1).collect())),
                    ("status", Arc::new(StringArray::from(status)) as ArrayRef),
                    ("placed", days(&placed)),
                ]),
            ),
            (
                "items",
                arrow(vec![
                    ("iid", ints(self.items.iter().map(|i| i.0).collect())),
                    ("oid", ints(self.items.iter().map(|i| i.1).collect())),
                    ("pid", ints(self.items.iter().map(|i| i.2).collect())),
                ]),
            ),
            ("products", arrow(vec![("pid", ints(vec![0, 1, 2, 3]))])),
        ]
    }

    /// The frame graph: each table's key, the orders' time, and the links
    /// of orders to customers and of items to orders and products.
    fn graph(&self) -> Attachment {
        let mut schema = described(self.tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("cid", None),
                "orders" => ("oid", Some("placed")),
                "items" => ("iid", None),
                _ => ("pid", None),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let link = |child: &str, column: &str, parent: &str| {
            serde_json::json!([
                {"table": child, "column": column},
                {"table": parent, "column": column}
            ])
        };
        schema["links"] = serde_json::json!([
            link("orders", "cid", "customers"),
            link("items", "oid", "orders"),
            link("items", "pid", "products"),
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(self.tables(), &schema)
    }
}

/// Each customer's products, counted once, through the items of orders
/// placed in the 30 days after the anchor.
const BASKET: &str = "PREDICT COUNT(orders.cid -> orders.oid -> items.oid -> items.pid -> \
                      products.pid -> products.*, 0, 30, days ON orders.placed) FOR EACH \
                      customers.cid";

/// Customers 1 to 3; orders of a customer, dated; order items, with no
/// time, each of an order and a product; products, with no time, each of a
/// category.
struct OrderItems;

impl OrderItems {
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        let texts = |values: &[&str]| Arc::new(StringArray::from(values.to_vec())) as ArrayRef;
        vec![
            ("customers", arrow(vec![("customer_id", ints(&[1, 2, 3]))])),
            (
                "orders",
                arrow(vec![
                    ("order_id", ints(&[10, 11, 12, 13, 14, 15])),
                    ("customer_id", ints(&[1, 1, 2, 3, 2, 3])),
                    ("order_date", days(&[-20, -50, -10, -40, 5, -70])),
                ]),
            ),
            (
                "order_items",
                arrow(vec![
                    ("item_id", ints(&[100, 101, 102, 103, 104, 105, 106])),
                    ("order_id", ints(&[10, 10, 11, 12, 13, 14, 15])),
                    ("product_id", ints(&[1, 2, 2, 2, 3, 1, 2])),
                ]),
            ),
            (
                "products",
                arrow(vec![
                    ("product_id", ints(&[1, 2, 3])),
                    ("category", texts(&["toys", "books", "toys"])),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the orders' time, and the links
    /// of orders to customers and of order items to orders and products.
    fn graph() -> Attachment {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("customer_id", None),
                "orders" => ("order_id", Some("order_date")),
                "order_items" => ("item_id", None),
                _ => ("product_id", None),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let link = |child: &str, column: &str, parent: &str| {
            serde_json::json!([
                {"table": child, "column": column},
                {"table": parent, "column": column}
            ])
        };
        schema["links"] = serde_json::json!([
            link("orders", "customer_id", "customers"),
            link("order_items", "order_id", "orders"),
            link("order_items", "product_id", "products"),
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(Self::tables(), &schema)
    }
}

/// Customers 1 to 3; products, with no time; dates, keyed by `DateKey`;
/// sales, with no time, each of a customer and a product, naming its order
/// date's row by `OrderDateKey`.
struct SalesDates;

impl SalesDates {
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        vec![
            ("Customers", arrow(vec![("CustomerKey", ints(&[1, 2, 3]))])),
            ("Products", arrow(vec![("ProductKey", ints(&[1, 2, 3]))])),
            (
                "Dates",
                arrow(vec![
                    ("DateKey", ints(&[1, 2, 3, 4, 5, 6])),
                    ("Date", days(&[2, 5, 20, 40, -5, 25])),
                ]),
            ),
            (
                "Sales",
                arrow(vec![
                    ("SalesKey", ints(&[1, 2, 3, 4, 5, 6, 7])),
                    ("CustomerKey", ints(&[1, 1, 1, 2, 2, 3, 3])),
                    ("ProductKey", ints(&[1, 2, 1, 3, 1, 2, 2])),
                    ("OrderDateKey", ints(&[1, 2, 3, 4, 5, 6, 1])),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the dates' time, and the links of
    /// sales to customers, products and dates.
    fn graph() -> Attachment {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "Customers" => ("CustomerKey", None),
                "Products" => ("ProductKey", None),
                "Dates" => ("DateKey", Some("Date")),
                _ => ("SalesKey", None),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let link = |column: &str, parent: &str, key: &str| {
            serde_json::json!([
                {"table": "Sales", "column": column},
                {"table": parent, "column": key}
            ])
        };
        schema["links"] = serde_json::json!([
            link("CustomerKey", "Customers", "CustomerKey"),
            link("ProductKey", "Products", "ProductKey"),
            link("OrderDateKey", "Dates", "DateKey"),
        ]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(Self::tables(), &schema)
    }
}

/// The dates of [`SalesDates`] held as text written `%d|%m|%Y`, the
/// format configured on the column, which stays `Dates`' time.
fn formatted_sales_dates() -> Attachment {
    let mut tables = SalesDates::tables();
    let texts = [
        "03|03|2024",
        "06|03|2024",
        "21|03|2024",
        "10|04|2024",
        "25|02|2024",
        "26|03|2024",
    ];
    for (name, data) in tables.iter_mut() {
        if *name == "Dates" {
            *data = arrow(vec![
                (
                    "DateKey",
                    Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
                ),
                (
                    "Date",
                    Arc::new(StringArray::from(texts.to_vec())) as ArrayRef,
                ),
            ]);
        }
    }
    let mut schema = described(tables.clone());
    for table in schema["tables"].as_array_mut().unwrap() {
        let (key, time) = match table["name"].as_str().unwrap() {
            "Customers" => ("CustomerKey", None),
            "Products" => ("ProductKey", None),
            "Dates" => ("DateKey", Some("Date")),
            _ => ("SalesKey", None),
        };
        table["primary_key"] = serde_json::json!([key]);
        table["time_column"] = time.map_or(Value::Null, Value::from);
        let dates = table["name"] == "Dates";
        for column in table["columns"].as_array_mut().unwrap() {
            if dates && column["name"] == "Date" {
                column["timestamp_format"] = Value::from("%d|%m|%Y");
                column["stype"] = Value::from("timestamp");
            }
        }
    }
    let link = |column: &str, parent: &str, key: &str| serde_json::json!([{"table": "Sales", "column": column}, {"table": parent, "column": key}]);
    schema["links"] = serde_json::json!([
        link("CustomerKey", "Customers", "CustomerKey"),
        link("ProductKey", "Products", "ProductKey"),
        link("OrderDateKey", "Dates", "DateKey"),
    ]);
    if let Some(inference) = schema.get_mut("inference") {
        inference["links"] = serde_json::json!([]);
    }
    prepared(tables, &schema)
}

/// A window dated by a route table above the route's turn counts the
/// turn's rows, each dated by the one order it reaches: each customer's
/// products, each counted once.
///
/// Assumptions:
/// - Items have no time; orders are placed on their day.
/// - Hand count, the 30 days after the anchor: orders 0 (customer 0, day
///   5), 1 (customer 1, day 10), 2 (customer 2, day 15) and 3 (customer 3,
///   day 20) are placed in them; 4 (day 40) and 5 to 7 are not. Order 0
///   holds items 100 (product 0), 101 and 107 (both product 1), so 2;
///   orders 1, 2 and 3 hold one product each, so 1.
/// - The removed clock gave these labels at the commit before `ON`, for
///   the query with no `ON` (a run recorded with this change).
#[test]
fn a_route_table_s_date_counts_the_rows_of_the_route_s_turn() {
    assert_eq!(
        labels(Basket::new().graph(), BASKET),
        [(0, 2.0), (1, 1.0), (2, 1.0), (3, 1.0)]
    );
}

/// A filter on a column of the dated table is read on the one order each
/// counted item reaches: only paid orders' products count.
///
/// Assumptions:
/// - Orders 1 and 3 are open, every other paid.
/// - Hand count, the 30 days after the anchor: customer 0's paid order 0
///   gives products 0 and 1, so 2; customer 2's paid order 2 gives product
///   2, so 1; customers 1 and 3 have only open orders in them, so 0.
/// - The removed clock gave these labels at the commit before `ON`, for
///   the query with no `ON` (a run recorded with this change).
#[test]
fn a_filter_on_the_dated_table_is_read_on_each_counted_row_s_date_row() {
    let query = BASKET.replace("products.*,", "products.* WHERE orders.status = 'paid',");
    assert_eq!(
        labels(Basket::new().graph(), &query),
        [(0, 2.0), (1, 0.0), (2, 1.0), (3, 0.0)]
    );
}

/// A ranking whose window is dated by a route table above the route's
/// turn asks each candidate's part with the labels of a hand count: each
/// order item counted by its order's date and read for its product's
/// category.
///
/// Assumptions:
/// - Order items and products have no time; orders are dated on their day.
/// - The context holds each customer at 30 and 60 days before the
///   prediction anchor.
/// - Hand count, each window the 30 days after its example's anchor: at
///   -30, customer 1's order 10 (day -20) holds a toy and a book, and
///   customer 2's order 12 (day -10) a book; at -60, customer 1's order 11
///   (day -50) holds a book, and customer 3's order 13 (day -40) a toy.
/// - The removed clock gave these parts and labels at the commit before
///   `ON`, for the query with no `ON` (a run recorded with this change).
#[test]
fn a_ranking_by_a_date_above_the_turn_asks_each_candidate_s_part() {
    let query = "PREDICT LIST_DISTINCT(orders.customer_id -> orders.order_id -> \
                 order_items.order_id -> order_items.product_id -> products.product_id -> \
                 products.category, 0, 30, days ON orders.order_date) RANK TOP 1 FOR EACH \
                 customers.customer_id";
    let toys = vec![
        (1, -60, 0.0),
        (1, -30, 1.0),
        (2, -60, 0.0),
        (2, -30, 0.0),
        (3, -60, 1.0),
        (3, -30, 0.0),
    ];
    let books = vec![
        (1, -60, 1.0),
        (1, -30, 1.0),
        (2, -60, 0.0),
        (2, -30, 1.0),
        (3, -60, 0.0),
        (3, -30, 0.0),
    ];
    assert_eq!(
        ranked(OrderItems::graph(), query, &["toys", "books"]),
        [
            ("\"toys\"".to_owned(), toys),
            ("\"books\"".to_owned(), books)
        ]
    );
}

/// A date on a parent of the route's turn, named with its path written or
/// not, dates each sale by its own order date: each customer's products,
/// each counted once.
///
/// Assumptions:
/// - Sales have no time; each names one row of `Dates`, dated on its day.
/// - Hand count, the 30 days after the anchor: sales 1 (day 2), 2 (day 5),
///   3 (day 20), 6 (day 25) and 7 (day 2) fall in them, 4 (day 40) and 5
///   (day -5) do not. Customer 1 buys products 1, 2 and 1, so 2; customer
///   2 none, so 0; customer 3 product 2 twice, so 1.
/// - The removed clock gave these labels at the commit before `ON`, for
///   the query with no `ON` and sales timed by the path
///   `OrderDateKey.Date` (a run recorded with this change).
#[test]
fn a_date_on_a_parent_of_the_turn_dates_each_counted_row() {
    for on in [
        "Sales.OrderDateKey -> Dates.DateKey -> Dates.Date",
        "Dates.Date",
    ] {
        let query = format!(
            "PREDICT COUNT(Sales.CustomerKey -> Sales.ProductKey -> Products.ProductKey -> \
             Products.*, 0, 30, days ON {on}) FOR EACH Customers.CustomerKey"
        );
        assert_eq!(
            labels(SalesDates::graph(), &query),
            [(1, 2.0), (2, 0.0), (3, 1.0)],
            "{on}"
        );
    }
}

/// Rows dated after the anchor, on the dated table and on the counted
/// table, leave the model input as it was.
///
/// Assumptions:
/// - Order 4 moves from day 40 to day 50, and the new item 110 names order
///   3 (day 20): both after the prediction anchor, the latest.
/// - The context's windows end at or before the prediction anchor.
/// - The removed clock left the model input unchanged too, at the commit
///   before `ON`, for the query with no `ON` (a run recorded with this
///   change).
#[test]
fn rows_after_the_anchor_on_the_dated_and_counted_tables_leave_the_model_input() {
    let mut moved = Basket::new();
    moved.orders[4].3 = 50;
    moved.items.push((110, 3, 2));
    let payload = |basket: &Basket| payload_of(basket.graph(), BASKET, "cid", &[0, 1, 2, 3]);
    assert_eq!(payload(&moved), payload(&Basket::new()));
}

/// A date read through a path whose parent key repeats is refused, the
/// path named as a query writes it, from the counted table to the date.
///
/// Assumptions:
/// - Order 0 is there twice, the second placed on day 6, so the key of the
///   orders the items' date is read through repeats once.
#[test]
fn a_repeated_key_on_a_date_s_path_is_refused_naming_the_written_path() {
    let mut basket = Basket::new();
    basket.orders.push((0, 0, "paid", 6));
    let refused = refusal(basket.graph(), BASKET);
    assert_eq!(
        refused.fields["reason"],
        sdm_contract::Detail::text(
            "Linked time 'items.oid -> orders.oid -> orders.placed' requires unique parent key \
             'orders.oid': 1 repeated values"
        ),
        "{refused:?}"
    );
}

/// A counted row whose linked date is missing is reported by the path as a
/// query writes it, from the counted table to the date.
///
/// Assumptions:
/// - Item 111 names order 99, which there is none of; every other item's
///   order is there.
/// - The sentence writes the path as `{table}.{column}`.
#[test]
fn a_missing_linked_date_is_reported_by_its_written_path() {
    let mut basket = Basket::new();
    basket.items.push((111, 99, 0));
    let (_, warnings) = materialized_of(basket.graph(), BASKET, "cid", &[0, 1, 2, 3]);
    let reported: Vec<_> = warnings
        .into_iter()
        .filter(|w| w.sentence == Sentence::LinkedTimeValuesMissing)
        .map(|w| {
            (
                w.fields["table"].clone(),
                w.fields["column"].clone(),
                w.fields["unread"].clone(),
            )
        })
        .collect();
    assert_eq!(
        reported,
        [(
            sdm_contract::Detail::text("items"),
            sdm_contract::Detail::text("oid -> orders.oid -> orders.placed"),
            sdm_contract::Detail::Scalar(Scalar::UInt64(1))
        )]
    );
}

/// A sale: its key, its code, its customer, the product code it names (none
/// for an empty one), the product key it names, its amount, and its day.
type Sale = (i64, i64, i64, Option<i64>, i64, f64, i64);

/// Customers 1 to 3; products keyed by `product_key`, each with a unique
/// `product_code` and a price; sales, each of a customer, dated on its day,
/// with a unique `sale_code`, naming a product by its code and, where
/// `by_key`, a product by its key too, not always the same one; sale lines,
/// with no time, each of a sale by its code and of a product by its key.
struct Codes {
    products: Vec<(i64, i64, f64)>,
    sales: Vec<Sale>,
    lines: Vec<(i64, i64, i64)>,
    by_key: bool,
}

impl Codes {
    fn new() -> Codes {
        Codes {
            products: vec![(1, 101, 3.0), (2, 102, 7.0), (3, 103, 9.0), (4, 104, 2.0)],
            sales: vec![
                (10, 900, 1, Some(101), 1, 5.0, 2),
                (11, 901, 1, Some(102), 3, 4.0, 10),
                (12, 902, 2, Some(101), 1, 6.0, 20),
                (13, 903, 2, Some(103), 3, 8.0, 40),
                (14, 904, 3, Some(104), 2, 1.0, -5),
                (15, 905, 3, Some(102), 4, 2.0, 25),
                (16, 906, 1, Some(103), 3, 3.0, -50),
                (17, 907, 2, Some(104), 4, 9.0, -70),
            ],
            lines: vec![
                (1000, 900, 1),
                (1001, 900, 2),
                (1002, 901, 2),
                (1003, 903, 3),
                (1004, 905, 4),
                (1005, 906, 1),
            ],
            by_key: false,
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let sales = &self.sales;
        let mut sold = vec![
            ("sale_key", ints(sales.iter().map(|s| s.0).collect())),
            ("sale_code", ints(sales.iter().map(|s| s.1).collect())),
            ("customer_key", ints(sales.iter().map(|s| s.2).collect())),
            (
                "product_code",
                Arc::new(Int64Array::from(
                    sales.iter().map(|s| s.3).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                "amount",
                Arc::new(Float64Array::from(
                    sales.iter().map(|s| s.5).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
            (
                "sold_at",
                days(&sales.iter().map(|s| s.6).collect::<Vec<_>>()),
            ),
        ];
        if self.by_key {
            sold.push(("product_key", ints(sales.iter().map(|s| s.4).collect())));
        }
        vec![
            (
                "customers",
                arrow(vec![("customer_key", ints(vec![1, 2, 3]))]),
            ),
            (
                "products",
                arrow(vec![
                    (
                        "product_key",
                        ints(self.products.iter().map(|p| p.0).collect()),
                    ),
                    (
                        "product_code",
                        ints(self.products.iter().map(|p| p.1).collect()),
                    ),
                    (
                        "price",
                        Arc::new(Float64Array::from(
                            self.products.iter().map(|p| p.2).collect::<Vec<_>>(),
                        )) as ArrayRef,
                    ),
                ]),
            ),
            ("sales", arrow(sold)),
            (
                "sale_lines",
                arrow(vec![
                    ("line_key", ints(self.lines.iter().map(|l| l.0).collect())),
                    ("sale_code", ints(self.lines.iter().map(|l| l.1).collect())),
                    (
                        "product_key",
                        ints(self.lines.iter().map(|l| l.2).collect()),
                    ),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the sales' time, each code
    /// declared unique, and the links: sales to customers, to products by
    /// code and, where `by_key`, by key; lines to sales by code and to
    /// products by key.
    fn graph(&self) -> Attachment {
        let mut schema = described(self.tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time, unique) = match table["name"].as_str().unwrap() {
                "customers" => ("customer_key", None, None),
                "products" => ("product_key", None, Some("product_code")),
                "sales" => ("sale_key", Some("sold_at"), Some("sale_code")),
                _ => ("line_key", None, None),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
            if let Some(unique) = unique {
                table["unique_columns"] = serde_json::json!([unique]);
            }
        }
        let link = |child: &str, column: &str, parent: &str| {
            serde_json::json!([
                {"table": child, "column": column},
                {"table": parent, "column": column}
            ])
        };
        let mut links = vec![
            link("sales", "customer_key", "customers"),
            link("sales", "product_code", "products"),
            link("sale_lines", "sale_code", "sales"),
            link("sale_lines", "product_key", "products"),
        ];
        if self.by_key {
            links.push(link("sales", "product_key", "products"));
        }
        schema["links"] = Value::from(links);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(self.tables(), &schema)
    }
}

/// Each product's sales in the 30 days after the anchor, through the link
/// of sales to the product's unique code.
const SOLD: &str = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH products.product_key";

/// A link to a column declared unique labels each entity by the rows whose
/// link holds its value of that column, with no path or the path written.
///
/// Assumptions:
/// - Sales name products only by code.
/// - Hand count, the 30 days after the anchor: sales 10 (day 2, 5.0) and
///   12 (day 20, 6.0) name code 101, so product 1 has 11.0; sales 11 (day
///   10, 4.0) and 15 (day 25, 2.0) name 102, so product 2 has 6.0; sale 13
///   (code 103) falls on day 40 and 14 (code 104) on day -5, so products 3
///   and 4 have 0.0.
#[test]
fn a_link_to_a_unique_column_labels_by_its_values() {
    for query in [
        SOLD,
        "PREDICT SUM(products.product_code -> sales.product_code -> sales.amount, 0, 30, \
         days) FOR EACH products.product_key",
    ] {
        assert_eq!(
            labels(Codes::new().graph(), query),
            [(1, 11.0), (2, 6.0), (3, 0.0), (4, 0.0)],
            "{query}"
        );
    }
}

/// A column of the table a link to a unique column reaches is read on the
/// one row it names, in an aggregation's filter, with no path or the path
/// written.
///
/// Assumptions:
/// - Sales name products only by code; products 2 and 3 cost more than 5.
/// - Hand count, the 30 days after the anchor: customer 1's sales 10 (code
///   101, price 3) and 11 (code 102, price 7) give 4.0; customer 2's sale
///   12 (code 101) gives none, 13 falling on day 40; customer 3's sale 15
///   (code 102) gives 2.0.
#[test]
fn a_column_up_a_unique_link_is_read_on_the_row_it_names() {
    for filter in [
        "products.price > 5",
        "sales.product_code -> products.product_code -> products.price > 5",
    ] {
        let query = format!(
            "PREDICT SUM(sales.amount WHERE {filter}, 0, 30, days) FOR EACH \
             customers.customer_key"
        );
        assert_eq!(
            labels(Codes::new().graph(), &query),
            [(1, 4.0), (2, 0.0), (3, 2.0)],
            "{filter}"
        );
    }
}

/// A window over a table with no date counts its rows by the date of the
/// row a link to a unique column reaches, with no path or the path written.
///
/// Assumptions:
/// - Sale lines have no time; each names one sale by its unique code, and
///   one product by its key.
/// - Hand count, the 30 days after the anchor: lines 1000 (sale 10, day 2,
///   product 1), 1001 (sale 10, product 2), 1002 (sale 11, day 10, product
///   2) and 1004 (sale 15, day 25, product 4) fall in them; 1003 (sale 13,
///   day 40) and 1005 (sale 16, day -50) do not.
#[test]
fn an_on_date_up_a_unique_link_dates_each_row() {
    for on in [
        "sales.sold_at",
        "sale_lines.sale_code -> sales.sale_code -> sales.sold_at",
    ] {
        let query = format!(
            "PREDICT COUNT(sale_lines.*, 0, 30, days ON {on}) FOR EACH products.product_key"
        );
        assert_eq!(
            labels(Codes::new().graph(), &query),
            [(1, 1.0), (2, 2.0), (3, 0.0), (4, 1.0)],
            "{on}"
        );
    }
}

/// A key link and a link to a unique column between the same two tables
/// need a path: with none the query is refused, and each written path
/// labels by its own link.
///
/// Assumptions:
/// - Sales name a product by code and a product by key, not always the
///   same one.
/// - Hand count, the 30 days after the anchor, sales 10 (5.0), 11 (4.0),
///   12 (6.0) and 15 (2.0): by code 101, 102, 101 and 102, so product 1 has
///   11.0 and product 2 6.0; by key 1, 3, 1 and 4, so product 1 has 11.0,
///   product 3 4.0 and product 4 2.0.
#[test]
fn a_key_link_and_a_unique_link_are_each_followed_by_their_path() {
    let codes = Codes {
        by_key: true,
        ..Codes::new()
    };
    let refused = refusal(codes.graph(), SOLD);
    assert_eq!(
        refused.fields.get("reason"),
        Some(&sdm_contract::Detail::text(
            "PQL_JOIN_AMBIGUOUS_FOREIGN_KEY"
        )),
        "{refused:?}"
    );
    for (path, expected) in [
        (
            "products.product_code -> sales.product_code -> sales.amount",
            [(1, 11.0), (2, 6.0), (3, 0.0), (4, 0.0)],
        ),
        (
            "sales.product_key -> sales.amount",
            [(1, 11.0), (2, 0.0), (3, 4.0), (4, 2.0)],
        ),
    ] {
        let query = format!("PREDICT SUM({path}, 0, 30, days) FOR EACH products.product_key");
        assert_eq!(labels(codes.graph(), &query), expected, "{path}");
    }
}

/// On frames, the model input names a link to a unique column by that
/// column: the relationship points at it, it is an ID, and each linked row
/// keeps the code it names.
///
/// Assumptions:
/// - Sales name products only by code; products 3 and 4 are predicted.
/// - By hand: the sales dated before the anchor of codes 103 and 104 are
///   14 (104, day -5), 16 (103, day -50) and 17 (104, day -70).
#[test]
fn the_model_input_names_the_unique_column_on_frames() {
    let payload = payload_of(Codes::new().graph(), SOLD, "product_key", &[3, 4]);
    let schema = &payload["schema"];
    assert!(
        schema["relationships"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!({
                "source_table": "sales", "source_columns": ["product_code"],
                "target_table": "products", "target_columns": ["product_code"]
            })),
        "{}",
        schema["relationships"]
    );
    assert_eq!(
        schema["related_tables"]["products"]["columns"]["product_code"]["stype"],
        "ID"
    );
    let sales = &payload["predict"]["related_tables"]["sales"];
    let code = at(sales, "product_code");
    let mut codes: Vec<i64> = sales["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row[code].as_i64().unwrap())
        .collect();
    codes.sort_unstable();
    assert_eq!(codes, [103, 104, 104]);
}

/// A value a link to a unique column points at, held by more than one row,
/// stops the run, which names the column and how many rows repeat.
///
/// Assumptions:
/// - Product 4 holds code 102, as product 2 does: one extra row.
#[test]
fn a_repeated_unique_value_stops_the_run() {
    let mut codes = Codes::new();
    codes.products[3].1 = 102;
    let refused = refusal(codes.graph(), SOLD);
    assert_eq!(refused.sentence, Sentence::RelationshipTargetRepeated);
    assert_eq!(
        (
            refused.fields.get("target"),
            refused.fields.get("duplicates")
        ),
        (
            Some(&sdm_contract::Detail::text("products.product_code")),
            Some(&sdm_contract::Detail::Scalar(Scalar::UInt64(1)))
        )
    );
}

/// `ON` names a date held as text in a configured format, with its path
/// written or not: each sale counts by that date, and a filter reads it as
/// a date. The run reads the date on a parsed copy, which a timed frame
/// graph derives once.
///
/// Assumptions:
/// - `Dates.Date` is text written `%d|%m|%Y`, its format configured, and
///   `Dates`' time; sales have no time.
/// - Hand count, the 30 days after the anchor (2024-03-01): customer 1's
///   sales 1 (03-03), 2 (03-06) and 3 (03-21), so 3; customer 2's fall on
///   04-10 and 02-25, so 0; customer 3's sales 6 (03-26) and 7 (03-03), so
///   2. Of those dated after 03-04: 2, 0 and 1.
#[test]
fn an_on_path_to_a_formatted_date_counts_by_it() {
    for on in [
        "Sales.OrderDateKey -> Dates.DateKey -> Dates.Date",
        "Dates.Date",
    ] {
        for (filter, expected) in [
            ("", [(1, 3.0), (2, 0.0), (3, 2.0)]),
            (
                " WHERE Dates.Date > 2024-03-04",
                [(1, 2.0), (2, 0.0), (3, 1.0)],
            ),
        ] {
            let query = format!(
                "PREDICT COUNT(Sales.*{filter}, 0, 30, days ON {on}) FOR EACH \
                 Customers.CustomerKey"
            );
            assert_eq!(labels(formatted_sales_dates(), &query), expected, "{query}");
        }
    }
}

/// A link's empty and unmatched values are reported, counted, for the link
/// the route follows, and the rows holding them count for no entity.
///
/// Assumptions:
/// - Sale 21 (day 3, 50.0) names no code; sale 22 (day 4, 60.0) names code
///   999, which no product holds.
/// - Hand count as in `a_link_to_a_unique_column_labels_by_its_values`:
///   neither sale adds to any product.
#[test]
fn empty_and_unmatched_link_values_are_reported_and_count_for_nobody() {
    let mut codes = Codes::new();
    codes.sales.push((21, 908, 1, None, 1, 50.0, 3));
    codes.sales.push((22, 909, 2, Some(999), 2, 60.0, 4));
    assert_eq!(
        unlinked(codes.graph(), SOLD),
        [(
            "sales.product_code".into(),
            "products.product_code".into(),
            1,
            1
        )]
    );
    assert_eq!(
        labels(codes.graph(), SOLD),
        [(1, 11.0), (2, 6.0), (3, 0.0), (4, 0.0)]
    );
}

/// A link's report says each count in its own number, leaves out a count
/// of none, and closes on one row or on several, under its own code.
///
/// Assumptions:
/// - Each case adds only the sales listed: one naming no code is a row with
///   no value; one naming 998 or 999, which no product holds, matches no
///   row of `products.product_code`.
/// - Every other sale names a product's code, so this link alone is
///   reported, once.
#[test]
fn the_report_of_unlinked_rows_says_each_count_in_its_number() {
    for (codes, said) in [
        (
            vec![None, Some(999)],
            "1 row has no value and 1 row matches no row of products.product_code. These \
             rows count for no entity.",
        ),
        (
            vec![None, None],
            "2 rows have no value. These rows count for no entity.",
        ),
        (
            vec![Some(998), Some(999)],
            "2 rows match no row of products.product_code. These rows count for no entity.",
        ),
        (
            vec![None],
            "1 row has no value. This row counts for no entity.",
        ),
    ] {
        let mut catalogue = Codes::new();
        for (at, code) in (0_i64..).zip(&codes) {
            catalogue
                .sales
                .push((21 + at, 908 + at, 1, *code, 1, 50.0, 3));
        }
        assert_eq!(
            reported(catalogue.graph(), SOLD).said(),
            [format!("[UNLINKED_ROWS] sales.product_code: {said}")],
            "{codes:?}"
        );
    }
}

/// An item naming an order that no row holds no longer stops the run: the
/// link the route follows from items to orders reports it, and the item
/// counts for no customer.
///
/// Assumptions:
/// - Item 106 (9.0, day 5) names order 77, which no order holds. It is
///   dated inside the window, so the run used to stop on it.
/// - Every other link value matches, so only that link is reported.
/// - The labels are those of `a_written_route_labels_each_entity_along_it`:
///   item 106 adds to no customer.
#[test]
fn an_item_of_no_order_is_reported_and_counts_for_nobody() {
    let mut shop = Shop::new();
    shop.items.push((106, 77, 9.0, 5));
    let schema = shop.schema(true);
    assert_eq!(
        unlinked(shop.graph(&schema), QUERY),
        [("items.order_id".into(), "orders.order_id".into(), 0, 1)]
    );
    assert_eq!(
        labels(shop.graph(&schema), QUERY),
        [(1, 8.0), (2, 2.0), (3, 13.0)]
    );
}

/// An order key held by two rows stops a route that climbs from items
/// through orders, naming the column and how many rows repeat, whether or
/// not an item names that order.
///
/// Assumptions:
/// - The schema is described before the repeat, so `order_id` stays the
///   orders' key and items stay linked to it.
/// - Order 10, which items 100 and 101 name, is held twice in one run;
///   order 99, which no item names, is held twice in the other.
#[test]
fn a_repeated_order_key_stops_a_route_through_orders() {
    let schema = Shop::new().schema(true);
    for repeated in [vec![(10, 2, -10)], vec![(99, 2, -10), (99, 3, -10)]] {
        let mut shop = Shop::new();
        shop.orders.extend(repeated);
        let refused = refusal(shop.graph(&schema), QUERY);
        assert_eq!(
            (
                refused.sentence,
                refused.fields.get("target"),
                refused.fields.get("duplicates")
            ),
            (
                Sentence::RelationshipTargetRepeated,
                Some(&sdm_contract::Detail::text("orders.order_id")),
                Some(&sdm_contract::Detail::Scalar(Scalar::UInt64(1)))
            ),
            "{refused:?}"
        );
    }
}

/// The labels of the shop's route, its items' report of unlinked rows and
/// of rows not counted, the run held to `memory` bytes: 2,000 more items
/// name order 77, which no order holds.
fn held_to_memory(memory: u64) -> (Vec<(i64, f64)>, Reports) {
    let mut shop = Shop::new();
    shop.items
        .extend((0..2000).map(|item| (1000 + item, 77, 1.0, 5)));
    let schema = shop.schema(true);
    let mut run = labels_run(shop.graph(&schema), QUERY).held_to(Some(MemoryFact {
        available: memory,
        read_from: MemoryReading::Cgroup,
    }));
    let labels = labels_of(&mut run);
    (labels, Reports(run.take_warnings()))
}

/// Where reading a link's columns whole fits the memory the run may take,
/// its unlinked rows are counted.
///
/// Assumptions:
/// - Ten million bytes hold the items' and the orders' `order_id` whole.
/// - The labels are those of `a_written_route_labels_each_entity_along_it`:
///   the 2,000 items name no order of a customer.
#[test]
fn a_link_s_rows_are_counted_within_the_memory_left() {
    let (labels, reports) = held_to_memory(10_000_000);
    assert_eq!(labels, [(1, 8.0), (2, 2.0), (3, 13.0)]);
    assert_eq!(
        reports.unlinked(),
        [("items.order_id".into(), "orders.order_id".into(), 0, 2000)]
    );
    assert!(reports.uncounted().is_empty());
}

/// Where reading a link's columns whole would pass the memory the run may
/// take, its rows are said uncounted, naming the limit, and the run
/// answers with the same labels.
///
/// Assumptions:
/// - 100,000 bytes do not hold the 2,008 items' `order_id` as the report
///   reads it, and hold everything else the run reads.
#[test]
fn a_link_s_rows_past_the_memory_left_are_said_uncounted() {
    let (labels, reports) = held_to_memory(100_000);
    assert_eq!(labels, [(1, 8.0), (2, 2.0), (3, 13.0)]);
    assert!(reports.unlinked().is_empty());
    assert_eq!(
        reports.uncounted(),
        [(
            "items.order_id".into(),
            "orders.order_id".into(),
            "max_bytes".into(),
            100_000
        )]
    );
}

/// The examples route, given each product's label, started over `graph`:
/// products 1 and 2 as context, product 3 to predict, at the anchor.
fn examples_run(graph: Attachment) -> Run {
    let call = ExampleCall {
        rows_per_call: None,
        task: RelationalTask {
            kind: ExampleKind::Regression,
            entity_table: "products".into(),
            link_target_table: None,
            step_size_ns: None,
            num_forecasts: None,
        },
        num_neighbors: None,
        random_seed: 7u128.into(),
    };
    let at = |n: usize| Arc::new(TimestampMicrosecondArray::from(vec![ANCHOR_US; n])) as ArrayRef;
    let context = arrow(vec![
        ("ENTITY", Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef),
        ("TARGET", Arc::new(Float64Array::from(vec![4.0, 6.0]))),
        ("ANCHOR_TIMESTAMP", at(2)),
    ]);
    let predict = arrow(vec![
        ("ENTITY", Arc::new(Int64Array::from(vec![3])) as ArrayRef),
        ("ANCHOR_TIMESTAMP", at(1)),
    ]);
    start(
        Operation::MaterializeExamples(MaterializeExamples {
            source: ExampleSource::Frames {
                graph: AttachmentId(1),
            },
            input: AttachmentId(2),
            context: AttachmentId(3),
            predict: AttachmentId(4),
            inference: None,
        }),
        [
            (AttachmentId(1), graph),
            (AttachmentId(2), bytes(&call)),
            (AttachmentId(3), Attachment::Arrow(context)),
            (AttachmentId(4), Attachment::Arrow(predict)),
        ]
        .into(),
    )
}

/// The examples route stops on a value a link to a unique column points
/// at that more than one row holds, as `materialize` does: the walk
/// follows that link.
///
/// Assumptions:
/// - Sales name products by their unique code; the walk from products
///   reaches sales through it.
/// - With each code held once, the route answers.
/// - Product 4 holds code 102, as product 2 does: one extra row.
#[test]
fn a_repeated_unique_value_stops_the_examples_route() {
    let step = examples_run(Codes::new().graph()).next();
    assert!(matches!(step, Ok(Step::Done { .. })), "{step:?}");
    let mut codes = Codes::new();
    codes.products[3].1 = 102;
    let refused = examples_run(codes.graph()).next().unwrap_err();
    assert_eq!(
        (
            refused.sentence,
            refused.fields.get("target"),
            refused.fields.get("duplicates")
        ),
        (
            Sentence::RelationshipTargetRepeated,
            Some(&sdm_contract::Detail::text("products.product_code")),
            Some(&sdm_contract::Detail::Scalar(Scalar::UInt64(1)))
        )
    );
}

/// Stores; their budgets, keyed by store and month, each opened on its day,
/// as `(store, month, day)`; and sales, each naming a budget by store and
/// month, as `(sale, store, month, amount, day)`, dated on their own day
/// where `sales_dated`, else undated and the budgets dated instead. Days
/// are counted from the anchor.
struct Budgets {
    opened: Vec<(i64, i64, i64)>,
    sales: Vec<(i64, i64, Option<i64>, f64, i64)>,
    sales_dated: bool,
}

impl Budgets {
    /// Sale 16 names no month and sale 17 a month no budget holds; sale 13
    /// falls after the window, sale 14 before the anchor, and sales 8 and 9
    /// long before it, giving the context a past to draw from.
    fn new() -> Budgets {
        Budgets {
            opened: vec![(1, 1, 5), (1, 2, 40), (2, 1, 10), (2, 2, -30)],
            sales: vec![
                (8, 1, Some(2), 4.0, -100),
                (9, 2, Some(2), 6.0, -60),
                (10, 1, Some(1), 5.0, 2),
                (11, 1, Some(2), 7.0, 10),
                (12, 2, Some(1), 3.0, 5),
                (13, 2, Some(2), 4.0, 40),
                (14, 1, Some(2), 1.0, -5),
                (15, 2, Some(1), 2.0, 20),
                (16, 1, None, 9.0, 3),
                (17, 2, Some(9), 6.0, 4),
            ],
            sales_dated: true,
        }
    }

    fn tables(&self) -> Vec<(&'static str, ArrowData)> {
        let ints = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let (opened, sales) = (&self.opened, &self.sales);
        vec![
            ("stores", arrow(vec![("store_key", ints(vec![1, 2]))])),
            (
                "budget",
                arrow(vec![
                    ("store_key", ints(opened.iter().map(|b| b.0).collect())),
                    ("month", ints(opened.iter().map(|b| b.1).collect())),
                    (
                        "opened",
                        days(&opened.iter().map(|b| b.2).collect::<Vec<_>>()),
                    ),
                ]),
            ),
            (
                "sales",
                arrow(vec![
                    ("sale_key", ints(sales.iter().map(|s| s.0).collect())),
                    ("store_key", ints(sales.iter().map(|s| s.1).collect())),
                    (
                        "month",
                        Arc::new(Int64Array::from(
                            sales.iter().map(|s| s.2).collect::<Vec<_>>(),
                        )),
                    ),
                    (
                        "amount",
                        Arc::new(Float64Array::from(
                            sales.iter().map(|s| s.3).collect::<Vec<_>>(),
                        )),
                    ),
                    (
                        "sold_at",
                        days(&sales.iter().map(|s| s.4).collect::<Vec<_>>()),
                    ),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, budgets keyed by store and month;
    /// the time of sales or of budgets; budgets linked to their store, and
    /// sales to their budget by both columns.
    fn graph(&self) -> Attachment {
        let mut schema = described(self.tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "stores" => (vec!["store_key"], None),
                "budget" => (
                    vec!["store_key", "month"],
                    (!self.sales_dated).then_some("opened"),
                ),
                _ => (vec!["sale_key"], self.sales_dated.then_some("sold_at")),
            };
            table["primary_key"] = serde_json::json!(key);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        let at = |table: &str, column: &str| serde_json::json!({"table": table, "column": column});
        schema["links"] =
            serde_json::json!([[at("budget", "store_key"), at("stores", "store_key")]]);
        let inference = schema
            .get_mut("inference")
            .expect("a described schema's inference");
        inference["links"] = serde_json::json!([]);
        inference["composite_links"] = serde_json::json!([[
            at("sales", "store_key"),
            at("sales", "month"),
            at("budget", "store_key"),
            at("budget", "month")
        ]]);
        prepared(self.tables(), &schema)
    }
}

/// Each budget's sales in the 30 days after the anchor.
const BY_BUDGET: &str = "PREDICT SUM(sales.amount, 0, 30, days) FOR EACH budget.(store_key, month)";

/// Each store's sales in the 30 days after the anchor, through its budgets.
const BY_STORE: &str = "PREDICT SUM(budget.store_key -> budget.(store_key, month) -> \
                        sales.(store_key, month) -> sales.amount, 0, 30, days) FOR EACH \
                        stores.store_key";

/// Each entity's label by its key's two values.
type PairLabels = Vec<((i64, i64), f64)>;

/// Each entity's label at the anchor, its key's columns as the labels name
/// them and each entity as its two values.
fn pair_labels(graph: Attachment, query: &str) -> (Vec<String>, PairLabels) {
    let mut run = labels_run(graph, query);
    let step = run.next().unwrap();
    let Step::Done {
        result: OperationResult::Labels(rows),
    } = step
    else {
        panic!("no labels: {step:?}")
    };
    let Some(Attachment::Arrow(data)) = run.take_attachment(rows.data) else {
        panic!("no label rows")
    };
    let batch = &data.batches[0];
    let entity = batch.column(0).as_struct();
    let names = entity
        .column_names()
        .iter()
        .map(|n| (*n).to_owned())
        .collect();
    let part = |at: usize| entity.column(at).as_primitive::<Int64Type>().clone();
    let (first, second) = (part(0), part(1));
    let target = arrow_cast::cast(batch.column(2), &DataType::Float64).unwrap();
    let target = target.as_primitive::<Float64Type>();
    let mut out: PairLabels = (0..batch.num_rows())
        .map(|row| ((first.value(row), second.value(row)), target.value(row)))
        .collect();
    out.sort_by_key(|(entity, _)| *entity);
    (names, out)
}

/// A hop of several columns labels each budget alike, the route written or
/// not.
///
/// Assumptions:
/// - By hand, sales in the 30 days after the anchor: budget (1, 1) holds
///   sale 10 (5.0); (1, 2) sale 11 (7.0), sale 14 being before the anchor;
///   (2, 1) sales 12 and 15 (5.0); (2, 2) none, sale 13 being after the
///   window.
/// - Sales 16 and 17 name no budget.
#[test]
fn a_hop_of_several_columns_labels_alike_written_or_not() {
    let expected = vec![((1, 1), 5.0), ((1, 2), 7.0), ((2, 1), 5.0), ((2, 2), 0.0)];
    let written = "PREDICT SUM(sales.(store_key, month) -> sales.amount, 0, 30, days) FOR \
                   EACH budget.(store_key, month)";
    for query in [BY_BUDGET, written] {
        assert_eq!(
            pair_labels(Budgets::new().graph(), query).1,
            expected,
            "{query}"
        );
    }
}

/// The columns of a key written in another order inside `(...)`, in the
/// entity and in the path, label alike, and each entity's values come back
/// in the key's declared order.
///
/// Assumptions:
/// - The budget's key is declared `(store_key, month)`.
/// - The labels are those of `a_hop_of_several_columns_labels_alike_written_or_not`.
#[test]
fn a_key_written_in_any_order_labels_alike_in_declared_order() {
    let shuffled = "PREDICT SUM(sales.(month, store_key) -> sales.amount, 0, 30, days) FOR \
                    EACH budget.(month, store_key)";
    let (names, labels) = pair_labels(Budgets::new().graph(), shuffled);
    assert_eq!(names, ["store_key", "month"]);
    assert_eq!(labels, pair_labels(Budgets::new().graph(), BY_BUDGET).1);
}

/// A hop of several columns in the middle of a route labels each store by
/// the sales of its budgets.
///
/// Assumptions:
/// - By hand: store 1 holds sales 10 (5.0) and 11 (7.0) in the window,
///   12.0; store 2 sales 12 (3.0) and 15 (2.0), 5.0.
/// - Sale 16 (store 1, no month, 9.0, day 3) names no budget, so it counts
///   for no store.
#[test]
fn a_hop_of_several_columns_in_the_middle_of_a_route_labels_each_store() {
    assert_eq!(
        labels(Budgets::new().graph(), BY_STORE),
        [(1, 12.0), (2, 5.0)]
    );
}

/// A sale with an empty part of the key it names counts for no store, and
/// the link's report counts it, with the sale naming no budget.
///
/// Assumptions:
/// - Sale 16 names no month; sale 17 names month 9, which no budget holds.
#[test]
fn a_sale_with_an_empty_key_part_counts_for_nobody_and_is_reported() {
    assert_eq!(
        unlinked(Budgets::new().graph(), BY_STORE),
        [(
            "sales.(store_key, month)".into(),
            "budget.(store_key, month)".into(),
            1,
            1
        )]
    );
}

/// The report of a link of several columns names each end by its table
/// and its columns, `table.(a, b)`, in the same words as a link of one.
///
/// Assumptions:
/// - Sale 16 names no month; sale 17 names month 9, which no budget holds,
///   as in `a_sale_with_an_empty_key_part_counts_for_nobody_and_is_reported`.
#[test]
fn the_report_of_a_link_of_several_columns_names_its_columns() {
    assert_eq!(
        reported(Budgets::new().graph(), BY_STORE).said(),
        [
            "[UNLINKED_ROWS] sales.(store_key, month): 1 row has no value and 1 row matches no \
             row of budget.(store_key, month). These rows count for no entity."
        ]
    );
}

/// The labels of the stores' route and the run's reports, the run held to
/// `memory` bytes: 2,000 more sales of store 1 name month 77, which no
/// budget holds.
fn budgets_held_to_memory(memory: u64) -> (Vec<(i64, f64)>, Reports) {
    let mut budgets = Budgets::new();
    budgets
        .sales
        .extend((0..2000).map(|sale| (1000 + sale, 1, Some(77), 1.0, 5)));
    let mut run = labels_run(budgets.graph(), BY_STORE).held_to(Some(MemoryFact {
        available: memory,
        read_from: MemoryReading::Cgroup,
    }));
    let labels = labels_of(&mut run);
    (labels, Reports(run.take_warnings()))
}

/// Rows not counted within a read limit are said so, naming the limit and
/// its size, under the same code, for a link of one column and of several.
///
/// Assumptions:
/// - As in `a_link_s_rows_past_the_memory_left_are_said_uncounted` and
///   `a_link_of_several_columns_past_the_memory_left_is_said_uncounted`,
///   100,000 bytes do not hold the link's columns read whole.
#[test]
fn rows_not_counted_are_said_with_the_limit_they_would_pass() {
    assert_eq!(
        held_to_memory(100_000).1.said(),
        [
            "[UNLINKED_ROWS] items.order_id: the rows that match no row of orders.order_id were \
             not counted, because reading them would pass max_bytes (100,000). Such rows count \
             for no entity."
        ]
    );
    assert_eq!(
        budgets_held_to_memory(100_000).1.said(),
        [
            "[UNLINKED_ROWS] sales.(store_key, month): the rows that match no row of \
             budget.(store_key, month) were not counted, because reading them would pass \
             max_bytes (100,000). Such rows count for no entity."
        ]
    );
}

/// Where reading a link of several columns whole would pass the memory the
/// run may take, its rows are said uncounted, naming the limit, and the run
/// answers with the same labels.
///
/// Assumptions:
/// - 2,000 more sales of store 1 name month 77, which no budget holds, so
///   they count for no store: the labels are those of
///   `a_hop_of_several_columns_in_the_middle_of_a_route_labels_each_store`.
/// - 100,000 bytes do not hold the sales' two key columns as the report
///   reads them, and hold everything else the run reads.
#[test]
fn a_link_of_several_columns_past_the_memory_left_is_said_uncounted() {
    let (labels, reports) = budgets_held_to_memory(100_000);
    assert_eq!(labels, [(1, 12.0), (2, 5.0)]);
    assert!(reports.unlinked().is_empty());
    assert_eq!(
        reports.uncounted(),
        [(
            "sales.(store_key, month)".into(),
            "budget.(store_key, month)".into(),
            "max_bytes".into(),
            100_000
        )]
    );
}

/// A date read through a link of several columns dates each counted row by
/// the one row it names.
///
/// Assumptions:
/// - Sales have no date of their own; each is dated by its budget's
///   `opened`: (1, 1) day 5 and (2, 1) day 10 in the window, (1, 2) day 40
///   and (2, 2) day -30 out of it.
/// - By hand: store 1 counts sale 10; store 2 sales 12 and 15. Sales 16 and
///   17 have no date and count for no store.
#[test]
fn a_date_through_a_link_of_several_columns_dates_the_counted_rows() {
    let budgets = Budgets {
        sales_dated: false,
        ..Budgets::new()
    };
    let query = "PREDICT COUNT(budget.store_key -> budget.(store_key, month) -> \
                 sales.(store_key, month) -> sales.*, 0, 30, days ON sales.(store_key, \
                 month) -> budget.(store_key, month) -> budget.opened) FOR EACH \
                 stores.store_key";
    assert_eq!(labels(budgets.graph(), query), [(1, 1.0), (2, 2.0)]);
}

/// No sale dated after an example's anchor enters the model input across
/// a hop of several columns, and adding or changing such sales leaves the
/// input as it was.
///
/// Assumptions:
/// - Stores 1 and 2 are predicted; each example's anchor is read from the
///   payload's instance table.
/// - The new sale 18 (store 1, month 1) is dated 6 days after the anchor;
///   sale 13 (day 40) is changed in its amount only.
#[test]
fn no_sale_after_the_anchor_enters_the_model_input_across_the_hop() {
    let before = payload_of(Budgets::new().graph(), BY_STORE, "store_key", &[1, 2]);
    for half in ["context", "predict"] {
        let rows = dated(&before, half, "sales", "sold_at");
        assert!(!rows.is_empty(), "the {half} holds no sales");
        for (time, anchor) in rows {
            assert!(time <= anchor, "{half}: {time} after {anchor}");
        }
    }
    let mut later = Budgets::new();
    later.sales.push((18, 1, Some(1), 8.0, 6));
    later.sales.iter_mut().find(|s| s.0 == 13).unwrap().3 = 40.0;
    let after = payload_of(later.graph(), BY_STORE, "store_key", &[1, 2]);
    for half in ["context", "predict"] {
        assert_eq!(after[half], before[half], "{half}");
    }
}

/// A budget key two rows hold is read as a key of one column is on frames:
/// the first row keeps it and the labels are those of the key held once.
///
/// Assumptions:
/// - Budget (1, 1) is held twice, the second opened on day 20; the frame
///   graph keeps the first row of a repeated key.
/// - The labels are those of `a_hop_of_several_columns_labels_alike_written_or_not`.
#[test]
fn a_repeated_budget_key_is_read_as_a_key_of_one_column() {
    let mut budgets = Budgets::new();
    budgets.opened.push((1, 1, 20));
    assert_eq!(
        pair_labels(budgets.graph(), BY_BUDGET).1,
        pair_labels(Budgets::new().graph(), BY_BUDGET).1
    );
}

/// Customers; orders of a customer, each with a code, an integer that is
/// no key, placed on its day.
struct Coded;

impl Coded {
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        vec![
            ("customers", arrow(vec![("customer_id", ints(&[1, 2]))])),
            (
                "orders",
                arrow(vec![
                    ("order_id", ints(&[10, 11, 12, 13])),
                    ("customer_id", ints(&[1, 1, 1, 2])),
                    ("code", ints(&[7, 3, 5, 9])),
                    ("placed", days(&[-20, -10, -40, -5])),
                ]),
            ),
        ]
    }

    /// The frame graph: each table's key, the orders' time and link, and
    /// the code typed as `stype`.
    fn graph(stype: &str) -> Attachment {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let orders = table["name"] == "orders";
            let (key, time) = if orders {
                ("order_id", Some("placed"))
            } else {
                ("customer_id", None)
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
            for column in table["columns"].as_array_mut().unwrap() {
                if column["name"] == "code" {
                    column["stype"] = stype.into();
                }
            }
        }
        schema["links"] = serde_json::json!([[
            {"table": "orders", "column": "customer_id"},
            {"table": "customers", "column": "customer_id"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared(Self::tables(), &schema)
    }
}

/// `MAX` and `MIN` of an integer typed as an ID that is no key, or as a
/// category, are predicted as numbers: a regression whose labels are the
/// greatest and least code of each window.
///
/// Assumptions:
/// - The context example of each customer 30 days before the anchor
///   counts the orders of the 30 days after it: customer 1's orders 10
///   (code 7, day -20) and 11 (code 3, day -10); customer 2's order 13
///   (code 9, day -5).
/// - `MAX`: 7 and 9. `MIN`: 3 and 9.
#[test]
fn min_and_max_of_an_integer_typed_id_or_category_are_numbers() {
    for stype in ["ID", "categorical"] {
        for (aggregation, labels) in [("MAX", [7.0, 9.0]), ("MIN", [3.0, 9.0])] {
            let query = format!(
                "PREDICT {aggregation}(orders.code, 0, 30, days) FOR EACH customers.customer_id"
            );
            let payload = payload_of(Coded::graph(stype), &query, "customer_id", &[1, 2]);
            assert_eq!(
                payload["task"]["kind"], "regression",
                "{stype} {aggregation}"
            );
            assert_eq!(
                payload["task"]["target"],
                serde_json::json!({"column_name": "TARGET", "dtype": "float32"}),
                "{stype} {aggregation}"
            );
            assert_eq!(
                [
                    context_label(&payload, 1, -30),
                    context_label(&payload, 2, -30)
                ],
                labels,
                "{stype} {aggregation}"
            );
        }
    }
}

// --- Dates past the times held, and numbers that name no date --------------------

/// The tables of [`SalesDates`], `Dates.Date` held as whole numbers written
/// `YYYYMMDD`, the date of `DateKey` 6 (2024-03-26) replaced by `sixth`;
/// and the schema they are described with, `Dates.Date` `Dates`' time.
fn number_dates(sixth: Option<i64>) -> (Vec<(&'static str, ArrowData)>, Value) {
    let mut tables = SalesDates::tables();
    let numbers = vec![
        Some(20_240_303),
        Some(20_240_306),
        Some(20_240_321),
        Some(20_240_410),
        Some(20_240_225),
        sixth,
    ];
    for (name, data) in tables.iter_mut() {
        if *name == "Dates" {
            *data = arrow(vec![
                (
                    "DateKey",
                    Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
                ),
                ("Date", Arc::new(Int64Array::from(numbers.clone()))),
            ]);
        }
    }
    let mut schema = described(tables.clone());
    for table in schema["tables"].as_array_mut().unwrap() {
        let (key, time) = match table["name"].as_str().unwrap() {
            "Customers" => ("CustomerKey", None),
            "Products" => ("ProductKey", None),
            "Dates" => ("DateKey", Some("Date")),
            _ => ("SalesKey", None),
        };
        table["primary_key"] = serde_json::json!([key]);
        table["time_column"] = time.map_or(Value::Null, Value::from);
    }
    let link = |column: &str, parent: &str, key: &str| serde_json::json!([{"table": "Sales", "column": column}, {"table": parent, "column": key}]);
    schema["links"] = serde_json::json!([
        link("CustomerKey", "Customers", "CustomerKey"),
        link("ProductKey", "Products", "ProductKey"),
        link("OrderDateKey", "Dates", "DateKey"),
    ]);
    if let Some(inference) = schema.get_mut("inference") {
        inference["links"] = serde_json::json!([]);
    }
    (tables, schema)
}

/// Sales counted by their order date's row, which `ON` reads through
/// links.
const SALES_ON_DATES: &str =
    "PREDICT COUNT(Sales.*, 0, 30, days ON Dates.Date) FOR EACH Customers.CustomerKey";

/// A whole number of a time column read as `YYYYMMDD` that names no date
/// stops the run, naming the column, the format and the number. A window
/// counting sales by that date through `ON` meets it first in the date
/// table's own time, which every `ON` date is, read as the frame graph is
/// prepared.
///
/// Assumptions:
/// - `Dates.Date` holds whole numbers, `Dates`' time; DateKey 6 holds
///   20241399, month 13.
#[test]
fn a_number_naming_no_date_stops_the_run_naming_it() {
    let (tables, schema) = number_dates(Some(20_241_399));
    let refused = preparing(tables, &schema).next().unwrap_err();
    assert_eq!(refused.sentence, Sentence::TimeNumberNoDate);
    let field = |name: &str| refused.fields[name].clone();
    assert_eq!(field("column"), sdm_contract::Detail::text("Dates.Date"));
    assert_eq!(field("format"), sdm_contract::Detail::text("YYYYMMDD"));
    assert_eq!(field("example"), sdm_contract::Detail::text("20241399"));
}

/// An empty date is a missing one: its row has no date, and a sale that
/// `ON` dates by it is left out of the labels and reported, counted, as a
/// sale whose date row is missing is.
///
/// Assumptions:
/// - `Dates.Date` holds whole numbers; DateKey 6 holds none. Sale 6
///   (customer 3) names DateKey 6.
/// - Hand count, the 30 days after the anchor (2024-03-01): customer 1's
///   sales 1 (03-03), 2 (03-06) and 3 (03-21), so 3; customer 2's fall on
///   04-10 and 02-25, so 0; customer 3's sale 7 (03-03), so 1, sale 6
///   holding no date.
#[test]
fn an_empty_number_date_is_missing_and_its_sales_are_left_out() {
    let (tables, schema) = number_dates(None);
    let mut run = labels_run(prepared(tables, &schema), SALES_ON_DATES);
    assert_eq!(labels_of(&mut run), [(1, 3.0), (2, 0.0), (3, 1.0)]);
    let reported: Vec<_> = run
        .take_warnings()
        .into_iter()
        .filter(|w| w.sentence == Sentence::LinkedTimeValuesMissing)
        .map(|w| (w.fields["table"].clone(), w.fields["unread"].clone()))
        .collect();
    assert_eq!(
        reported,
        [(
            sdm_contract::Detail::text("Sales"),
            sdm_contract::Detail::Scalar(Scalar::UInt64(1))
        )]
    );
}

/// Customers 1 to 3 and their orders, each priced and placed on its day
/// after the anchor, or on a date past the times held.
struct FarOrders;

impl FarOrders {
    /// Order 2 is placed 30 days after the anchor, the latest date held;
    /// order 5 on 3000-01-01 and order 6 on 1500-01-01, past them.
    fn tables() -> Vec<(&'static str, ArrowData)> {
        let ints = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        let on = |text: &str| text.parse::<jiff::Timestamp>().unwrap().as_microsecond();
        let placed = TimestampMicrosecondArray::from(vec![
            ANCHOR_US + 5 * DAY_US,
            ANCHOR_US + 30 * DAY_US,
            ANCHOR_US + 12 * DAY_US,
            ANCHOR_US - 10 * DAY_US,
            on("3000-01-01T00:00:00Z"),
            on("1500-01-01T00:00:00Z"),
        ])
        .with_timezone("UTC");
        vec![
            ("customers", arrow(vec![("customer_id", ints(&[1, 2, 3]))])),
            (
                "orders",
                arrow(vec![
                    ("order_id", ints(&[1, 2, 3, 4, 5, 6])),
                    ("customer_id", ints(&[1, 1, 2, 3, 2, 3])),
                    (
                        "price",
                        Arc::new(Float64Array::from(vec![10.0, 5.0, 7.0, 2.0, 100.0, 200.0])),
                    ),
                    ("placed", Arc::new(placed)),
                ]),
            ),
        ]
    }

    /// The frame graph, `placed` the orders' time, and the warnings its
    /// preparation gave.
    fn graph() -> (Attachment, Vec<CoreWarning>) {
        let mut schema = described(Self::tables());
        for table in schema["tables"].as_array_mut().unwrap() {
            let (key, time) = match table["name"].as_str().unwrap() {
                "customers" => ("customer_id", None),
                _ => ("order_id", Some("placed")),
            };
            table["primary_key"] = serde_json::json!([key]);
            table["time_column"] = time.map_or(Value::Null, Value::from);
        }
        schema["links"] = serde_json::json!([[
            {"table": "orders", "column": "customer_id"},
            {"table": "customers", "column": "customer_id"}
        ]]);
        if let Some(inference) = schema.get_mut("inference") {
            inference["links"] = serde_json::json!([]);
        }
        prepared_warned(Self::tables(), &schema)
    }
}

/// A date past the times held (the years 1677 to 2262) leaves its row out:
/// the run goes on, says how many rows it left out, labels every other row
/// as before, and takes its default anchor from the dates held.
///
/// Assumptions:
/// - Orders 5 (customer 2, 100.0) and 6 (customer 3, 200.0) are placed on
///   3000-01-01 and 1500-01-01.
/// - The latest date held is order 2's, 30 days after 2024-03-01, so the
///   default anchor of a 30-day window is 2024-03-01 ([`labels_of`] holds
///   every label to it).
/// - Hand count, the 30 days after it: customer 1's orders 1 (day 5, 10.0)
///   and 2 (day 30, 5.0), so 15.0; customer 2's order 3 (day 12, 7.0), so
///   7.0; customer 3's order 4 is on day -10, so 0.0.
#[test]
fn a_date_past_the_times_held_leaves_its_row_out_and_is_reported() {
    let (graph, warnings) = FarOrders::graph();
    let far: Vec<_> = warnings
        .iter()
        .filter(|w| w.sentence == Sentence::TimeValuesFar)
        .map(|w| {
            (
                w.fields["table"].clone(),
                w.fields["column"].clone(),
                w.fields["rows"].clone(),
            )
        })
        .collect();
    assert_eq!(
        far,
        [(
            sdm_contract::Detail::text("orders"),
            sdm_contract::Detail::text("orders.placed"),
            sdm_contract::Detail::Scalar(Scalar::UInt64(2))
        )]
    );
    let query = "PREDICT SUM(orders.price, 0, 30, days) FOR EACH customers.customer_id";
    assert_eq!(
        labels_of(&mut labels_run_at(graph, query, None)),
        [(1, 15.0), (2, 7.0), (3, 0.0)]
    );
}

/// A frame time column's text that reads as no date is refused naming the
/// column and showing the value.
///
/// Assumptions:
/// - Orders' `placed` is text, their time; order 3's is `not a date`, the
///   others read as dates, so the column holds dates.
#[test]
fn a_frame_date_that_does_not_read_is_refused_showing_the_value() {
    let orders = |third: &str| {
        vec![(
            "orders",
            arrow(vec![
                (
                    "order_id",
                    Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                ),
                (
                    "placed",
                    Arc::new(StringArray::from(vec!["2024-02-20", "2024-02-27", third])),
                ),
            ]),
        )]
    };
    let mut schema = described(orders("2024-02-29"));
    for table in schema["tables"].as_array_mut().unwrap() {
        table["primary_key"] = serde_json::json!(["order_id"]);
        table["time_column"] = Value::from("placed");
        for column in table["columns"].as_array_mut().unwrap() {
            if column["name"] == "placed" {
                column["stype"] = Value::from("timestamp");
            }
        }
    }
    let refused = preparing(orders("not a date"), &schema).next().unwrap_err();
    assert_eq!(refused.sentence, Sentence::FrameTimeUnread);
    assert_eq!(
        refused.fields["column"],
        sdm_contract::Detail::text("orders.placed")
    );
    assert_eq!(
        refused.fields["example"],
        sdm_contract::Detail::text("not a date")
    );
}
