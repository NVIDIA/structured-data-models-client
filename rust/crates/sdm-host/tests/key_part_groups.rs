// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A part of a key of several columns reads as the identifier the schema
//! shows it as, on the source route and on frames alike, whatever it meant
//! before it was made part of the key: `FOR EACH` one part labels alike on
//! both routes, a sum and an average of a part stored as numbers are
//! answered alike, the largest of a part is a number alike, and the model
//! is given the parts as identifiers on both. A column no key holds keeps
//! its own meaning on both.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use serde_json::{Value, json};

#[path = "support/routes.rs"]
mod routes;
use routes::{Routes, ns, ts};

/// Lanes, keyed by `(shop, name)`: lane `i`, from 1 to 65, of shop `i`,
/// named [`lane`]`(i)`, of size `100 + i`.
const LANES: i64 = 65;

/// Each visit's shop, by its `vid` from 0: visit `i` is to its shop's lane
/// on `DAYS[i]`.
const SHOPS: [i64; 6] = [1, 2, 1, 2, 2, 3];
const DAYS: [&str; 6] = [
    "2024-01-10",
    "2024-02-10",
    "2024-03-05",
    "2024-03-10",
    "2024-03-25",
    "2024-03-28",
];

/// The anchor of the predictions.
const ANCHOR: &str = "2024-04-01";

fn lane(shop: i64) -> String {
    format!("lane {shop:02}")
}

fn batch(fields: Vec<Field>, columns: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

fn ints(values: Vec<i64>) -> ArrayRef {
    Arc::new(Int64Array::from(values))
}

fn texts(values: Vec<String>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn int(name: &str) -> Field {
    Field::new(name, DataType::Int64, true)
}

fn text(name: &str) -> Field {
    Field::new(name, DataType::Utf8, true)
}

/// Lanes, keyed by `(shop, name)`, and their visits, each of a lane by
/// `(shop, lane)` and dated by `at`.
///
/// Both routes read `shop` as a number (65 values, each held once) and
/// `name` as text (65 values, each held once) before they are key parts,
/// and `size` as a number.
fn lanes() -> Routes {
    let shops: Vec<i64> = (1..=LANES).collect();
    let lanes = batch(
        vec![int("shop"), text("name"), int("size")],
        vec![
            ints(shops.clone()),
            texts(shops.iter().map(|s| lane(*s)).collect()),
            ints(shops.iter().map(|s| 100 + s).collect()),
        ],
    );
    let visits = batch(
        vec![
            int("vid"),
            int("shop"),
            text("lane"),
            Field::new("at", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        ],
        vec![
            ints((0..SHOPS.len() as i64).collect()),
            ints(SHOPS.to_vec()),
            texts(SHOPS.iter().map(|s| lane(*s)).collect()),
            Arc::new(TimestampNanosecondArray::from(
                DAYS.iter().map(|d| ns(d)).collect::<Vec<_>>(),
            )),
        ],
    );
    let pairs = json!({"value": [
        {"table": "visits", "column": "shop"},
        {"table": "visits", "column": "lane"},
        {"table": "lanes", "column": "shop"},
        {"table": "lanes", "column": "name"}
    ]});
    Routes {
        tables: vec![("lanes", lanes), ("visits", visits)],
        edits: vec![
            json!({"edit": "primary_key", "table": "lanes", "key": {"value": ["shop", "name"]}}),
            json!({"edit": "primary_key", "table": "visits", "key": {"value": ["vid"]}}),
            json!({"edit": "time_column", "table": "lanes", "column": {"value": null}}),
            json!({"edit": "time_column", "table": "visits", "column": {"value": "at"}}),
            json!({"edit": "relationships", "links": [pairs]}),
        ],
    }
}

/// `indices`, as a call's one column of them.
fn indices(values: ArrayRef) -> RecordBatch {
    batch(
        vec![Field::new("indices", values.data_type().clone(), true)],
        vec![values],
    )
}

/// The call's options: the context anchored at 2024-03-01.
fn options() -> Value {
    json!({"num_context_samples": null, "context_anchor_time": ts("2024-03-01")})
}

/// Each context example of `payload`, as `(entity, anchor, label)`, the
/// entity as its text, sorted.
fn examples(payload: &Value) -> Vec<(String, i64, i64)> {
    let examples = &payload["context"]["instance_table"];
    let at = |name: &str| {
        examples["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == name)
            .unwrap()
    };
    let (entity, anchor, target) = (
        at("__kumo_entity_ref_0"),
        at("__kumo_anchor_time"),
        at("TARGET"),
    );
    let mut found: Vec<(String, i64, i64)> = examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let named = match &row[entity] {
                Value::String(name) => name.clone(),
                other => other.as_f64().unwrap().to_string(),
            };
            let day = row[anchor].as_str().unwrap();
            (named, ns(&day[..10]), row[target].as_f64().unwrap() as i64)
        })
        .collect();
    found.sort_unstable();
    found
}

/// The count of `shop`'s visits dated after `anchor` and at most 30 days
/// after it, from [`DAYS`] and [`SHOPS`].
fn counted(shop: i64, anchor: i64) -> i64 {
    let day = 86_400_000_000_000;
    SHOPS
        .iter()
        .zip(DAYS)
        .filter(|(of, at)| **of == shop && ns(at) > anchor && ns(at) <= anchor + 30 * day)
        .count() as i64
}

/// The meaning `table.column` has, and had before it was a key part, in a
/// schema as a host holds it.
fn meanings(schema: &Value, table: &str, column: &str) -> (Value, Value) {
    let held = schema["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == table)
        .unwrap()["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == column)
        .unwrap()
        .clone();
    (held["stype"].clone(), held["stype_before_key"].clone())
}

/// Each group's examples on both routes, checked against the hand count:
/// the examples, the same on both.
fn labelled_alike(
    query: &str,
    asked: ArrayRef,
    shop_of: impl Fn(&str) -> i64,
) -> Vec<(String, i64, i64)> {
    let routes = lanes();
    let asked = indices(asked);
    let source = routes
        .on_the_source(query, &asked, &options(), ANCHOR)
        .unwrap_or_else(|error| panic!("source route: {error:?}"));
    let frames = routes
        .on_frames(query, &asked, &options(), ANCHOR)
        .unwrap_or_else(|error| panic!("frames route: {error:?}"));
    let on_the_source = examples(&source);
    assert_eq!(on_the_source, examples(&frames));
    for (entity, anchor, label) in &on_the_source {
        assert_eq!(
            *label,
            counted(shop_of(entity), *anchor),
            "{entity} at {anchor}"
        );
    }
    on_the_source
}

/// `FOR EACH` the number part of a key labels each group alike on the
/// source route and on frames.
///
/// Assumptions:
/// - `lanes.shop` meant a number before it was made part of `lanes`' key,
///   on both routes; both show it as an identifier.
/// - The context is anchored at 2024-03-01, then 2024-01-31 (30 days back,
///   not before the first visit, 2024-01-10); every shop is an example at
///   each. By hand, after 03-01: shop 1 has the visit of 03-05, shop 2 those
///   of 03-10 and 03-25, shop 3 that of 03-28, so 1, 2 and 1; after 01-31:
///   shop 2 that of 02-10, so 1; every other example 0.
#[test]
fn the_number_part_of_a_key_groups_alike_on_a_source_and_on_frames() {
    let routes = lanes();
    for schema in [routes.source_schema(), routes.frames_schema()] {
        assert_eq!(
            meanings(&schema, "lanes", "shop"),
            (json!("ID"), json!("numerical"))
        );
    }

    let found = labelled_alike(
        "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH lanes.shop",
        ints(vec![1, 2]),
        |entity| entity.parse::<f64>().unwrap() as i64,
    );

    let label = |shop: &str, day: &str| {
        found
            .iter()
            .find(|(e, a, _)| e == shop && *a == ns(day))
            .map(|(_, _, l)| *l)
    };
    assert_eq!(label("1", "2024-03-01"), Some(1));
    assert_eq!(label("2", "2024-03-01"), Some(2));
    assert_eq!(label("3", "2024-03-01"), Some(1));
    assert_eq!(label("2", "2024-01-31"), Some(1));
    assert_eq!(found.iter().map(|(_, _, l)| l).sum::<i64>(), 5);
}

/// `FOR EACH` the text part of a key labels each group alike on the source
/// route and on frames.
///
/// Assumptions:
/// - `lanes.name` meant text before it was made part of `lanes`' key, on
///   both routes; both show it as an identifier.
/// - The labels are those of the number part, each lane counting its
///   shop's visits: 1, 2 and 1 for lanes 01 to 03 after 2024-03-01, 1 for
///   lane 02 after 2024-01-31, so 5 in all.
#[test]
fn the_text_part_of_a_key_groups_alike_on_a_source_and_on_frames() {
    let routes = lanes();
    for (route, schema) in [
        ("the source route", routes.source_schema()),
        ("frames", routes.frames_schema()),
    ] {
        assert_eq!(
            meanings(&schema, "lanes", "name"),
            (json!("ID"), json!("text")),
            "{route}: {}",
            schema["tables"]
        );
    }

    let found = labelled_alike(
        "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH lanes.name",
        texts(vec![lane(1), lane(2)]),
        |entity| entity.trim_start_matches("lane ").parse().unwrap(),
    );

    assert!(found.contains(&(lane(2), ns("2024-03-01"), 2)), "{found:?}");
    assert_eq!(found.iter().map(|(_, _, l)| l).sum::<i64>(), 5);
}

/// The model is given the key's parts as identifiers, and the column no key
/// holds as a number, alike on both routes.
///
/// Assumptions:
/// - The request groups by `visits.lane`, which both routes read as
///   categories, so both answer it; `lanes` is in the model's input as the
///   table the visits link to.
#[test]
fn the_model_is_given_the_parts_as_identifiers_on_both_routes() {
    let routes = lanes();
    let asked = indices(texts(vec![lane(1), lane(2)]));
    let query = "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH visits.lane";

    for (route, payload) in [
        (
            "the source route",
            routes.on_the_source(query, &asked, &options(), ANCHOR),
        ),
        (
            "frames",
            routes.on_frames(query, &asked, &options(), ANCHOR),
        ),
    ] {
        let payload = payload.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(
            sent(&payload, "lanes", &["shop", "name", "size"]),
            [json!("ID"), json!("ID"), json!("numerical")],
            "{route}: {}",
            payload["schema"]
        );
    }
}

/// The meaning the model is given for each of `columns` of `table`.
fn sent(payload: &Value, table: &str, columns: &[&str]) -> Vec<Value> {
    let held = &payload["schema"]["related_tables"][table]["columns"];
    columns.iter().map(|c| held[*c]["stype"].clone()).collect()
}

/// The refusal `query` gives for `asked` on each route, as its query codes.
fn refused(routes: &Routes, query: &str, asked: &RecordBatch) -> [Vec<Scalar>; 2] {
    let codes = |route: &str, result: Result<Value, CoreError>| {
        let Err(error) = result else {
            panic!("{route} answered")
        };
        assert_eq!(error.sentence, Sentence::Unresolved, "{route}: {error:?}");
        match &error.fields["codes"] {
            Detail::List(codes) => codes.clone(),
            other => panic!("{route}: {other:?}"),
        }
    };
    [
        codes(
            "the source route",
            routes.on_the_source(query, asked, &options(), ANCHOR),
        ),
        codes("frames", routes.on_frames(query, asked, &options(), ANCHOR)),
    ]
}

/// `FOR EACH` a column no key holds, meaning a number, is refused on both
/// routes.
///
/// Assumptions:
/// - `lanes.size` means a number on both routes, and no key holds it.
#[test]
fn a_number_no_key_holds_names_no_groups_on_either_route() {
    let found = refused(
        &lanes(),
        "PREDICT COUNT(visits.*, 0, 30, days) FOR EACH lanes.size",
        &indices(ints(vec![101, 102])),
    );

    let group_type = vec![Scalar::Utf8("PQL_SCHEMA_GROUP_COLUMN_TYPE".into())];
    assert_eq!(found, [group_type.clone(), group_type]);
}

/// Shops, keyed by `shop`, and their stock, keyed by `(shop, day)` and
/// dated by `at`, from 2024-01-05: the context's anchor, 2024-03-01, is
/// within the data. No link holds `day`.
fn stock() -> Routes {
    let stock = batch(
        vec![
            int("shop"),
            int("day"),
            int("units"),
            Field::new("at", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        ],
        vec![
            ints(vec![1, 1, 2]),
            ints(vec![1, 2, 1]),
            ints(vec![5, 7, 9]),
            Arc::new(TimestampNanosecondArray::from(vec![
                ns("2024-01-05"),
                ns("2024-02-02"),
                ns("2024-03-02"),
            ])),
        ],
    );
    let shops = batch(vec![int("shop")], vec![ints(vec![1, 2])]);
    Routes {
        tables: vec![("shops", shops), ("stock", stock)],
        edits: vec![
            json!({"edit": "primary_key", "table": "shops", "key": {"value": ["shop"]}}),
            json!({"edit": "relationships", "links": [{"value": [
                {"table": "stock", "column": "shop"},
                {"table": "shops", "column": "shop"}
            ]}]}),
            json!({"edit": "primary_key", "table": "stock", "key": {"value": ["shop", "day"]}}),
            json!({"edit": "time_column", "table": "shops", "column": {"value": null}}),
            json!({"edit": "time_column", "table": "stock", "column": {"value": "at"}}),
        ],
    }
}

/// Both routes show `stock.day` as an identifier; frames held it as a
/// number before it was a key part.
fn day_is_an_identifier(routes: &Routes) {
    assert_eq!(
        meanings(&routes.source_schema(), "stock", "day").0,
        json!("ID")
    );
    assert_eq!(
        meanings(&routes.frames_schema(), "stock", "day"),
        (json!("ID"), json!("numerical"))
    );
}

/// A sum and an average of a key part stored as numbers are answered alike
/// on both routes, adding up the numbers the part holds.
///
/// Assumptions:
/// - Both routes show `stock.day` as an identifier, stored as whole numbers;
///   it is part of `stock`'s key and ends no link of one column.
/// - The context is anchored at 2024-03-01, then 2024-01-31 (30 days back,
///   not before the first row, 2024-01-05). By hand, after 03-01 shop 2 has
///   the row of 03-02, day 1, and shop 1 none; after 01-31 shop 1 has the
///   row of 02-02, day 2, and shop 2 none. So the sums are 0 for shop 1 and
///   1 for shop 2 at 03-01, 2 and 0 at 01-31; the averages are 1 for shop 2
///   at 03-01 and 2 for shop 1 at 01-31, a shop with no row being no
///   example of an average.
#[test]
fn a_sum_and_an_average_of_a_number_key_part_are_answered_alike_on_both_routes() {
    let routes = stock();
    day_is_an_identifier(&routes);
    let asked = indices(ints(vec![1, 2]));
    for (aggr, by_hand) in [
        (
            "SUM",
            vec![
                ("1", "2024-01-31", 2),
                ("1", "2024-03-01", 0),
                ("2", "2024-01-31", 0),
                ("2", "2024-03-01", 1),
            ],
        ),
        ("AVG", vec![("1", "2024-01-31", 2), ("2", "2024-03-01", 1)]),
    ] {
        let query = format!("PREDICT {aggr}(stock.day, 0, 30, days) FOR EACH shops.shop");
        let source = routes
            .on_the_source(&query, &asked, &options(), ANCHOR)
            .unwrap_or_else(|error| panic!("{aggr} on the source route: {error:?}"));
        let frames = routes
            .on_frames(&query, &asked, &options(), ANCHOR)
            .unwrap_or_else(|error| panic!("{aggr} on frames: {error:?}"));
        let found = examples(&source);
        assert_eq!(found, examples(&frames), "{aggr}");
        let by_hand: Vec<(String, i64, i64)> = by_hand
            .into_iter()
            .map(|(shop, day, label)| (shop.to_owned(), ns(day), label))
            .collect();
        assert_eq!(found, by_hand, "{aggr}");
    }
}

/// The largest of a key part is predicted as a number, a regression, alike
/// on both routes.
///
/// Assumptions:
/// - Both routes show `stock.day` as an identifier, stored as whole numbers.
/// - `MAX` of an identifier stored as numbers is a number, as on main.
#[test]
fn the_largest_key_part_is_predicted_as_a_number_on_both_routes() {
    let routes = stock();
    day_is_an_identifier(&routes);
    let asked = indices(ints(vec![1, 2]));
    let query = "PREDICT MAX(stock.day, 0, 30, days) FOR EACH shops.shop";

    for (route, payload) in [
        (
            "the source route",
            routes.on_the_source(query, &asked, &options(), ANCHOR),
        ),
        (
            "frames",
            routes.on_frames(query, &asked, &options(), ANCHOR),
        ),
    ] {
        let payload = payload.unwrap_or_else(|error| panic!("{route}: {error:?}"));
        assert_eq!(payload["task"]["kind"], json!("regression"), "{route}");
    }
}
