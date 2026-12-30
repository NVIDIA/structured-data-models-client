// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a result says of the query that produced it (`result_query`, a
//! result's `metadata['query']` in every host), as `validate_query` hands
//! it over: the query as the engine read it, its entity, its filters, and
//! each aggregation's window and date. The anchor is `materialize`'s
//! (`sdm-testkit`'s `result_query.rs`).

mod pql_support;

use pql_support::{NoZones, facts, link, profile, schema, table};
use sdm_contract::graph::SchemaGraph;
use sdm_contract::ops::{Dtype, Stype};
use sdm_core::pql::resolve;
use serde_json::{Value, json};

/// The answer `validate_query` gives of `query` over `schema`, as JSON.
fn validated(query: &str, schema: &SchemaGraph) -> Value {
    let validation = resolve(query, schema, &profile("RELATIONAL"), &facts(), &NoZones).unwrap();
    let answer = serde_json::to_value(validation.to_result(schema)).unwrap();
    assert_eq!(answer["accepted"], true, "{answer}");
    answer
}

/// What a result of `query` over `schema` says of it.
fn result_query(query: &str, schema: &SchemaGraph) -> Value {
    validated(query, schema)["query"]["result_query"].clone()
}

/// Customers and their sales, each sale dated by `OrderDate`, and by
/// `ShipDate` too where `two_dates`.
fn shop(two_dates: bool) -> SchemaGraph {
    let mut sales = table(
        "Sales",
        "SaleKey",
        Some("OrderDate"),
        &[
            ("SaleKey", Dtype::Int, Stype::Id),
            ("CustomerKey", Dtype::Int, Stype::Id),
            ("Amount", Dtype::Float, Stype::Numerical),
            ("OrderDate", Dtype::Time, Stype::Timestamp),
            ("ShipDate", Dtype::Time, Stype::Timestamp),
        ],
    );
    if two_dates {
        sales.later_time_columns = vec!["ShipDate".into()];
    }
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "Customers",
                "CustomerKey",
                None,
                &[
                    ("CustomerKey", Dtype::Int, Stype::Id),
                    ("Segment", Dtype::String, Stype::Categorical),
                ],
            ),
            sales,
        ],
        links: vec![link(("Sales", "CustomerKey"), ("Customers", "CustomerKey"))],
        ..SchemaGraph::default()
    })
}

/// A window and the date named with `ON` among two dates, and the
/// entity's filter: each is said apart, the date as `Table.Column`.
///
/// Assumptions:
/// - Sales has two dates, so the window names one with `ON`.
/// - `validate_query` knows no anchor.
#[test]
fn a_window_with_a_filter_and_on_says_each_part() {
    let query = "PREDICT SUM(Sales.Amount, 0, 30, days ON Sales.OrderDate) FOR EACH \
                 Customers.CustomerKey WHERE Customers.Segment = 'Gold'";
    assert_eq!(
        result_query(query, &shop(true)),
        json!({
            "text": query,
            "entity": "Customers.CustomerKey",
            "filters": ["Customers.Segment = 'Gold'"],
            "window": [{"start": 0, "end": 30, "unit": "days"}],
            "on": ["Sales.OrderDate"],
            "anchor_time": null,
        })
    );
}

/// A window with no `ON` names the date it counts by: its table's own.
///
/// Assumptions:
/// - Sales has one date, `OrderDate`.
#[test]
fn a_window_with_no_on_names_its_table_s_date() {
    let query = "PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey WHERE \
                 Customers.Segment = 'Gold'";
    let said = result_query(query, &shop(false));
    assert_eq!(said["on"], json!(["Sales.OrderDate"]));
    assert_eq!(
        said["window"],
        json!([{"start": 0, "end": 30, "unit": "days"}])
    );
}

/// Two aggregations give two windows and two dates, in the order written;
/// the filters are the entity's, then each aggregation's.
///
/// Assumptions:
/// - Orders are dated by `ordered_at`, reviews by `created_at`.
/// - Only the first aggregation filters its rows.
#[test]
fn two_aggregations_say_two_windows_and_two_dates_in_order() {
    let said = result_query(
        "PREDICT COUNT(orders.* WHERE orders.status = 'paid', 0, 30, days) > 0 OR \
         COUNT(reviews.*, 0, 7, days) > 2 FOR EACH users.user_id WHERE users.age > 30",
        &schema("schema-1"),
    );
    assert_eq!(
        said,
        json!({
            "text": "PREDICT (COUNT(orders.* WHERE orders.status = 'paid', 0, 30, days) > 0) OR \
                     (COUNT(reviews.*, 0, 7, days) > 2) FOR EACH users.user_id WHERE \
                     users.age > 30",
            "entity": "users.user_id",
            "filters": ["users.age > 30", "orders.status = 'paid'"],
            "window": [
                {"start": 0, "end": 30, "unit": "days"},
                {"start": 0, "end": 7, "unit": "days"},
            ],
            "on": ["orders.ordered_at", "reviews.created_at"],
            "anchor_time": null,
        })
    );
}

/// A query with no window says no window and no date.
///
/// Assumptions:
/// - The target is a column of the entity's own table.
#[test]
fn a_query_with_no_window_says_empty_lists() {
    assert_eq!(
        result_query(
            "PREDICT users.age FOR EACH users.user_id",
            &schema("schema-1")
        ),
        json!({
            "text": "PREDICT users.age FOR EACH users.user_id",
            "entity": "users.user_id",
            "filters": [],
            "window": [],
            "on": [],
            "anchor_time": null,
        })
    );
}

/// The route an aggregation follows where none is written is written out
/// in the text; the text the core writes back otherwise stays as asked.
///
/// Assumptions:
/// - No key of items points at customers: the one route runs through
///   orders.
#[test]
fn an_aggregation_s_followed_route_is_written_in_the_text() {
    let query = "PREDICT SUM(items.price, 0, 30, days) FOR EACH customers.customer_id";
    let answer = validated(query, &schema("schema-5"));
    assert_eq!(answer["query"]["text"], query);
    let said = &answer["query"]["result_query"];
    assert_eq!(
        said["text"],
        "PREDICT SUM(orders.customer_id -> orders.order_id -> items.order_id -> items.price, 0, \
         30, days) FOR EACH customers.customer_id"
    );
    assert_eq!(said["on"], json!(["items.added_at"]));
}

/// The route a column of another table is read along where none is
/// written is written out in the text.
///
/// Assumptions:
/// - No key of items points at customers: each item reaches its customer
///   through its order.
#[test]
fn a_column_s_followed_route_is_written_in_the_text() {
    let said = result_query(
        "PREDICT customers.region FOR EACH items.item_id",
        &schema("schema-5"),
    );
    assert_eq!(
        said["text"],
        "PREDICT items.order_id -> orders.order_id -> orders.customer_id -> \
         customers.customer_id -> customers.region FOR EACH items.item_id"
    );
}

/// Sales dated through their day's week, with no date of their own.
fn weekly() -> SchemaGraph {
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            table(
                "customers",
                "customer_id",
                None,
                &[("customer_id", Dtype::Int, Stype::Id)],
            ),
            table(
                "sales",
                "sale_id",
                None,
                &[
                    ("sale_id", Dtype::Int, Stype::Id),
                    ("customer_id", Dtype::Int, Stype::Id),
                    ("day_id", Dtype::Int, Stype::Id),
                    ("amount", Dtype::Float, Stype::Numerical),
                ],
            ),
            table(
                "days",
                "day_id",
                None,
                &[
                    ("day_id", Dtype::Int, Stype::Id),
                    ("week_id", Dtype::Int, Stype::Id),
                ],
            ),
            table(
                "weeks",
                "week_id",
                Some("starts"),
                &[
                    ("week_id", Dtype::Int, Stype::Id),
                    ("starts", Dtype::Time, Stype::Timestamp),
                ],
            ),
        ],
        links: vec![
            link(("sales", "customer_id"), ("customers", "customer_id")),
            link(("sales", "day_id"), ("days", "day_id")),
            link(("days", "week_id"), ("weeks", "week_id")),
        ],
        ..SchemaGraph::default()
    })
}

/// The route to the date `ON` names where only the date is written is
/// written out in the text.
///
/// Assumptions:
/// - No key of sales points at weeks: each sale reaches its week through
///   its day.
#[test]
fn an_on_date_s_followed_route_is_written_in_the_text() {
    let said = result_query(
        "PREDICT SUM(sales.amount, 0, 30, days ON weeks.starts) FOR EACH customers.customer_id",
        &weekly(),
    );
    assert_eq!(
        said["text"],
        "PREDICT SUM(sales.amount, 0, 30, days ON sales.day_id -> days.day_id -> days.week_id \
         -> weeks.week_id -> weeks.starts) FOR EACH customers.customer_id"
    );
    assert_eq!(said["on"], json!(["weeks.starts"]));
}

/// A forecast says the query asked, its window the one written, not a
/// later step's.
///
/// Assumptions:
/// - The forecast asks three steps of seven days.
#[test]
fn a_forecast_says_the_window_it_was_asked_with() {
    assert_eq!(
        result_query(
            "PREDICT SUM(orders.amount, 0, 7, days) FORECAST 3 TIMEFRAMES FOR EACH users.user_id",
            &schema("schema-1"),
        ),
        json!({
            "text": "PREDICT SUM(orders.amount, 0, 7, days) FORECAST 3 TIMEFRAMES FOR EACH \
                     users.user_id",
            "entity": "users.user_id",
            "filters": [],
            "window": [{"start": 0, "end": 7, "unit": "days"}],
            "on": ["orders.ordered_at"],
            "anchor_time": null,
        })
    );
}

/// An entity of several columns is named as the key is written.
///
/// Assumptions:
/// - Budget is keyed by `(StoreKey, Month)`, in that order.
#[test]
fn an_entity_of_several_columns_is_written_as_its_key() {
    let mut budget = table(
        "Budget",
        "StoreKey",
        None,
        &[
            ("StoreKey", Dtype::Int, Stype::Id),
            ("Month", Dtype::Int, Stype::Id),
            ("Amount", Dtype::Float, Stype::Numerical),
        ],
    );
    budget.key = vec!["StoreKey".into(), "Month".into()];
    let schema = sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![budget],
        ..SchemaGraph::default()
    });
    let said = result_query(
        "PREDICT Budget.Amount FOR EACH Budget.(StoreKey, Month)",
        &schema,
    );
    assert_eq!(said["entity"], "Budget.(StoreKey, Month)");
    assert_eq!(
        said["text"],
        "PREDICT Budget.Amount FOR EACH Budget.(StoreKey, Month)"
    );
}

/// A query for each value of a column names that column as its entity.
///
/// Assumptions:
/// - `users.country` is a column of categories, not a key.
#[test]
fn an_entity_of_a_column_s_values_is_written_as_the_column() {
    let said = result_query(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.country",
        &schema("schema-1"),
    );
    assert_eq!(said["entity"], "users.country");
    assert_eq!(
        said["text"],
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.country"
    );
    assert_eq!(said["on"], json!(["orders.ordered_at"]));
}

#[test]
fn only_explicit_validation_includes_the_structured_predicate() {
    let schema = schema("schema-1");
    let query = "PREDICT COUNT(orders.* WHERE orders.status IN ('paid', 'open'), 0, 30, days) > 0 OR \
                 COUNT(reviews.*, 0, 7, days) > 2 FOR EACH users.user_id WHERE users.age > 30";
    let validate = |preview| {
        sdm_core::pql::validate_warned(
            query,
            &schema,
            &profile("RELATIONAL"),
            &facts(),
            &NoZones,
            preview,
        )
        .0
        .unwrap()
        .query
        .unwrap()
    };
    let mut described = validate(true);
    let preview = described.preview.take().unwrap();
    assert_eq!(described, validate(false));
    let nodes = &preview.expressions;
    let target = &nodes[preview.target];
    assert_eq!(target.operation, "OR");
    let first = &nodes[target.arguments[0]];
    assert_eq!(first.operation, ">");
    let count = &nodes[first.arguments[0]];
    assert_eq!(count.column.as_ref().unwrap().table, "orders");
    assert_eq!(count.window.unwrap().end, 30);
    let filter = &nodes[count.condition.unwrap()];
    assert_eq!(filter.operation, "IN");
    let values = &nodes[filter.arguments[1]];
    assert_eq!(values.operation, "ARRAY");
    assert_eq!(
        values
            .arguments
            .iter()
            .map(|&i| nodes[i].value.as_deref().unwrap())
            .collect::<Vec<_>>(),
        ["paid", "open"]
    );
    let other = &nodes[nodes[target.arguments[1]].arguments[0]];
    assert_eq!(other.column.as_ref().unwrap().table, "reviews");
    assert_eq!(other.window.unwrap().end, 7);
    let entity = &nodes[preview.entity_filter.unwrap()];
    assert_eq!(
        nodes[entity.arguments[0]].column.as_ref().unwrap().column,
        "age"
    );
}
