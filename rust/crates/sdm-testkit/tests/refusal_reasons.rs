// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The reason of a refusal the data decides: an ID or a value not in the
//! data gives `unknown_value`, naming the column it was looked for in; no
//! entity at the anchor, and an anchor that leaves the window no room,
//! give `not_enough_history`; no entity passing the filter with room left
//! gives none. On DuckDB, and on frames where their own lookup refuses;
//! the labels of such an anchor are refused for the same reason. Each
//! refusal keeps its internal tag, `fields.reason`.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::AttachmentId;
use sdm_contract::ops::OperationResult;
use sdm_contract::{CoreError, Detail, RefusalReason, Sentence};
use sdm_host::Attachment;
use sdm_testkit::case::Case;
use sdm_testkit::host::{self, Answer};
use serde_json::{Value, json};

#[path = "support/frames.rs"]
mod frames;
#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::asked;

/// `base.binary`'s question.
const QUERY: &str = "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id";

/// 2024-03-01 and 2030-01-01, nanoseconds since the epoch.
const MARCH_2024: &str = "1709251200000000000";
const JANUARY_2030: &str = "1893456000000000000";

fn id(value: i64) -> Value {
    json!({"t": "i64", "v": value.to_string()})
}

/// The refusal `given` ends in on DuckDB: its code, its reason and its
/// text fields.
fn refused_on_duckdb(given: &Case) -> (String, Option<String>, BTreeMap<String, String>) {
    let observed = host::run(given, &shop_case::shop()).unwrap();
    let Answer::Error {
        code,
        refusal_reason,
        fields,
        ..
    } = observed.answer
    else {
        panic!("not refused: {:?}", observed.answer)
    };
    (code, refusal_reason, fields)
}

/// The shop's tables as frames.
fn shop_frames() -> Vec<frames::Frame<'static>> {
    let batch = |fields: Vec<Field>, columns: Vec<ArrayRef>| {
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    };
    let users = batch(
        vec![
            Field::new("user_id", DataType::Int64, true),
            Field::new("age", DataType::Int64, true),
            Field::new("country", DataType::Utf8, true),
        ],
        vec![
            Arc::new(Int64Array::from((0..8).collect::<Vec<i64>>())),
            Arc::new(Int64Array::from((20..28).collect::<Vec<i64>>())),
            Arc::new(StringArray::from(
                (0..8)
                    .map(|i| ["US", "DE", "IN"][i % 3])
                    .collect::<Vec<_>>(),
            )),
        ],
    );
    let day: i64 = 86_400_000_000_000;
    let first: i64 = 1_672_531_200_000_000_000;
    let orders = batch(
        vec![
            Field::new("order_id", DataType::Int64, true),
            Field::new("user_id", DataType::Int64, true),
            Field::new("price", DataType::Float64, true),
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        ],
        vec![
            Arc::new(Int64Array::from((0..80).collect::<Vec<i64>>())),
            Arc::new(Int64Array::from(
                (0..80).map(|i| i % 8).collect::<Vec<i64>>(),
            )),
            Arc::new(Float64Array::from(
                (0..80)
                    .map(|i| 10.0 + f64::from(i) * 1.5)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(TimestampNanosecondArray::from(
                (0..80).map(|i| first + 7 * i * day).collect::<Vec<i64>>(),
            )),
        ],
    );
    vec![
        frames::Frame {
            name: "users",
            rows: users,
            key: "user_id",
            time: None,
        },
        frames::Frame {
            name: "orders",
            rows: orders,
            key: "order_id",
            time: Some("ts"),
        },
    ]
}

/// The shop's link: each order to its user.
fn shop_links() -> Value {
    json!([[
        {"table": "orders", "column": "user_id"},
        {"table": "users", "column": "user_id"}
    ]])
}

/// The shop's frames, every user dated by `joined`, 2030-01-01.
fn joined_in_2030() -> Vec<frames::Frame<'static>> {
    let mut tables = shop_frames();
    let users = &tables[0].rows;
    let mut fields: Vec<Field> = users
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields.push(Field::new(
        "joined",
        DataType::Timestamp(TimeUnit::Nanosecond, None),
        true,
    ));
    let mut columns = users.columns().to_vec();
    let joined: i64 = JANUARY_2030.parse().unwrap();
    columns.push(Arc::new(TimestampNanosecondArray::from(vec![joined; 8])));
    tables[0].rows = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
    tables[0].time = Some("joined");
    tables
}

/// The labels `labels_frames` gives of `query` over `tables`, linked as
/// the shop is, ten of them at `anchor`, or the core's error.
fn labelled_on_frames(
    tables: &[frames::Frame<'_>],
    query: &str,
    anchor: &str,
) -> Result<OperationResult, CoreError> {
    let call = json!({"query": query, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": anchor, "unit": "ns", "zone": null}, "seed": null});
    let (_, outcome) = frames::run(
        json!({"op": "labels_frames", "graph": 1, "input": 2}),
        BTreeMap::from([
            (AttachmentId(1), frames::graph(tables, shop_links())),
            (
                AttachmentId(2),
                Attachment::Bytes(serde_json::to_vec(&call).unwrap()),
            ),
        ]),
        &mut Vec::new(),
    );
    outcome
}

/// IDs not in the entity table are refused with the reason
/// `unknown_value`, naming the key column; the internal tag stays
/// `not_in_table`.
///
/// Assumptions:
/// - The shop's users are keyed 0 to 7, so 99 names none.
#[test]
fn ids_not_in_the_table_are_refused_as_unknown_values() {
    let given = asked(QUERY, vec![id(0), id(99)], MARCH_2024);

    let (code, reason, fields) = refused_on_duckdb(&given);

    assert_eq!(code, "INVALID_REQUEST", "{fields:?}");
    assert_eq!(reason.as_deref(), Some("unknown_value"), "{fields:?}");
    assert_eq!(fields["reason"], "not_in_table");
    assert_eq!(fields["table"], "users");
    assert_eq!(fields["column"], "users.user_id");
}

/// The same IDs held as frames are refused alike by the frames' own
/// lookup.
///
/// Assumptions:
/// - The frames hold the shop's rows; users are keyed 0 to 7.
#[test]
fn ids_not_in_the_frames_are_refused_as_unknown_values() {
    let indices = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "user_id",
            DataType::Int64,
            true,
        )])),
        vec![Arc::new(Int64Array::from(vec![0, 99])) as ArrayRef],
    )
    .unwrap();
    let anchor = json!({"t": "ts", "v": MARCH_2024, "unit": "ns", "zone": null});

    let (_, outcome) = frames::materialize(&shop_frames(), shop_links(), QUERY, &indices, anchor);

    let error = outcome.unwrap_err();
    assert_eq!(error.sentence, Sentence::NotInTable, "{error:?}");
    assert_eq!(error.refusal_reason, Some(RefusalReason::UnknownValue));
    assert_eq!(error.fields["reason"], Detail::text("not_in_table"));
    assert_eq!(error.fields["column"], Detail::text("users.user_id"));
}

/// A value asked for that no row of the grouped column holds is refused
/// with the reason `unknown_value`, naming the column; the internal tag
/// stays `not_in_table`.
///
/// Assumptions:
/// - The shop's users come from the US, DE and IN, so no row holds FR.
#[test]
fn values_not_in_the_column_are_refused_as_unknown_values() {
    let given = asked(
        "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.country",
        vec![
            json!({"t": "utf8", "v": "US"}),
            json!({"t": "utf8", "v": "FR"}),
        ],
        MARCH_2024,
    );

    let (code, reason, fields) = refused_on_duckdb(&given);

    assert_eq!(code, "INVALID_REQUEST", "{fields:?}");
    assert_eq!(reason.as_deref(), Some("unknown_value"), "{fields:?}");
    assert_eq!(fields["reason"], "not_in_table");
    assert_eq!(fields["column"], "users.country");
}

/// No entity at the anchor is refused with the reason
/// `not_enough_history`; the internal tag stays `no_entity_at_anchor`.
///
/// Assumptions:
/// - Every user joined on 2030-01-01, after the anchor (2024-03-01), and
///   `joined` is the users' time column.
#[test]
fn no_entity_at_the_anchor_is_refused_for_lack_of_history() {
    let mut given = asked(QUERY, vec![id(0), id(1)], MARCH_2024);
    given.input.setup = Some(vec![
        "ALTER TABLE users ADD COLUMN joined TIMESTAMP DEFAULT TIMESTAMP '2030-01-01'".into(),
    ]);
    let core = given.core.as_mut().unwrap();
    core.describe_source.as_mut().unwrap().source = json!({
        "tables": [],
        "primary_keys": {},
        "time_columns": {"users": {"value": "joined"}, "orders": {"value": "ts"}}
    });

    let (code, reason, fields) = refused_on_duckdb(&given);

    assert_eq!(code, "INVALID_REQUEST", "{fields:?}");
    assert_eq!(reason.as_deref(), Some("not_enough_history"), "{fields:?}");
    assert_eq!(fields["reason"], "no_entity_at_anchor");
    assert_eq!(fields["entity_table"], "users");
}

/// The labels of an anchor at which no entity exists yet are refused with
/// the reason `not_enough_history`, as `materialize` refuses it
/// ([`no_entity_at_the_anchor_is_refused_for_lack_of_history`]); their
/// sentence and words stay the labels' own.
///
/// Assumptions:
/// - Held as frames, every user joined on 2030-01-01, after the anchor
///   (2024-03-01), and `joined` is the users' time column.
#[test]
fn labels_with_no_entity_at_the_anchor_are_refused_for_lack_of_history() {
    let outcome = labelled_on_frames(&joined_in_2030(), QUERY, MARCH_2024);

    let error = outcome.unwrap_err();
    assert_eq!(error.sentence, Sentence::LabelsInvalid, "{error:?}");
    assert_eq!(error.refusal_reason, Some(RefusalReason::NotEnoughHistory));
    assert_eq!(
        error.fields["reason"],
        Detail::text("no entity is eligible at the anchor")
    );
}

/// An anchor that leaves the window no room in the data, where no entity
/// passes the filter, is refused with the reason `not_enough_history`; the
/// internal tag stays `anchor_too_late`.
///
/// Assumptions:
/// - No user is older than 100, so the filter passes none.
/// - The anchor is 2030-01-01; the context's anchor, 30 days before it,
///   plus the 30-day window ends after the last order (2024-07-07).
#[test]
fn an_anchor_too_late_for_the_window_is_refused_for_lack_of_history() {
    let given = asked(
        "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id WHERE users.age > 100",
        vec![id(0), id(1)],
        JANUARY_2030,
    );

    let (code, reason, fields) = refused_on_duckdb(&given);

    assert_eq!(code, "INVALID_REQUEST", "{fields:?}");
    assert_eq!(reason.as_deref(), Some("not_enough_history"), "{fields:?}");
    assert_eq!(fields["reason"], "anchor_too_late");
}

/// No entity passing the filter, with room for the window, gives no
/// reason: the data is not short; the internal tag stays
/// `no_entity_passed`.
///
/// Assumptions:
/// - No user is older than 100, so the filter passes none.
/// - The anchor is 2024-03-01; the context's anchor, 30 days before it,
///   plus the window ends on the anchor, before the last order.
#[test]
fn no_entity_passing_the_filter_with_room_gives_no_reason() {
    let given = asked(
        "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id WHERE users.age > 100",
        vec![id(0), id(1)],
        MARCH_2024,
    );

    let (code, reason, fields) = refused_on_duckdb(&given);

    assert_eq!(code, "INVALID_REQUEST", "{fields:?}");
    assert_eq!(reason, None, "{fields:?}");
    assert_eq!(fields["reason"], "no_entity_passed");
}
