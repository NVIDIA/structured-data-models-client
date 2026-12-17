// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `FOR EACH` a column that is not a key: one entity for each of its values.
//! The column must be an ID, a category or a time, not declared unique, and
//! the target must aggregate the rows holding each value.

use sdm_pql::ValidatedQuery;

mod fixtures;
#[path = "fixtures/orders.rs"]
mod orders;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, key};
use paths::{Refusal, hop, join_of, with_values};

/// `text`, predicting for each value of `column`, resolved against the
/// orders' schema with the table of that column's values joined in.
fn resolved(text: &str, column: &str) -> sdm_pql::Resolved {
    let schema = orders::schema();
    let (joined, values) = with_values(&schema, column);
    paths::resolved(text, &schema, &joined, vec![values], &Stated::new())
}

/// `text`, predicting for each value of `column`, accepted.
fn accepted(text: &str, column: &str) -> ValidatedQuery {
    paths::accepted(resolved(text, column), text)
}

/// What `text`, predicting for each value of `column`, is refused with.
fn refused(text: &str, column: &str) -> Vec<Refusal> {
    paths::refusals(resolved(text, column), text)
}

/// A column whose semantic type is an ID, a category or a time is an entity
/// for each of its values, whatever its data type: the count of orders
/// joins by the step from its values to the column.
///
/// Assumptions:
/// - Orders hold a text category, a boolean category, an integer ID, a
///   float ID and a date.
#[test]
fn a_value_of_an_id_a_category_or_a_time_is_an_entity() {
    for column in [
        "orders.cat",
        "orders.flag",
        "orders.store",
        "orders.ref",
        "orders.ship",
    ] {
        let text = format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {column}");
        let validated = accepted(&text, column);
        let (_, values) = with_values(&orders::schema(), column);
        let values_key = format!("{}.{}", values.name, values.key);
        assert_eq!(
            join_of(&validated.query.target_ast),
            (
                key(&values_key),
                key(column),
                vec![hop(&values_key, column)]
            ),
            "{text}"
        );
    }
}

/// A column of any other semantic type is no entity for its values, as a
/// number, free text or a list names no group: refused where the entity is
/// written, naming the column and its type.
///
/// Assumptions:
/// - Orders hold a float and an integer that are numerical, free text and
///   a list of categories.
#[test]
fn a_value_of_any_other_type_is_refused() {
    for (column, stype) in [
        ("orders.amount", "numerical"),
        ("orders.qty", "numerical"),
        ("orders.note", "text"),
        ("orders.tags", "multicategorical"),
    ] {
        let text = format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {column}");
        let at = text.find(column).unwrap();
        assert_eq!(
            refused(&text, column),
            [(
                "PQL_SCHEMA_GROUP_COLUMN_TYPE",
                format!(
                    "row 1, column {at}: FOR EACH {column} predicts for each value of {column}, \
                     which needs a column of semantic type ID, categorical or timestamp, but \
                     {column} is {stype}. Declare its semantic type as one of these where its \
                     values name groups."
                ),
                Some((at, at)),
            )],
            "{text}"
        );
    }
}

/// For each value, a target reading a column, alone or compared, is
/// refused: many rows hold each value. A comparison of an aggregation is
/// accepted.
///
/// Assumptions:
/// - Orders, holding the values of `orders.cat`, are dated.
#[test]
fn a_target_must_aggregate_the_rows_of_each_value() {
    for (text, read) in [
        ("PREDICT orders.amount FOR EACH orders.cat", "orders.amount"),
        (
            "PREDICT orders.amount > 3 FOR EACH orders.cat",
            "orders.amount",
        ),
    ] {
        let at = text.find(read).unwrap();
        assert_eq!(
            refused(text, "orders.cat"),
            [(
                "PQL_TARGET_GROUP_NOT_AGGREGATED",
                format!(
                    "row 1, column {at}: '{read}' is a column, not an aggregation. FOR EACH \
                     orders.cat predicts for each of the values of orders.cat, which many rows \
                     hold, so the target must aggregate them, such as with COUNT, SUM or LAST \
                     over a window."
                ),
                Some((at, at)),
            )],
            "{text}"
        );
    }
    accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) > 5 FOR EACH orders.cat",
        "orders.cat",
    );
}

/// A column declared unique is no entity for its values: each value is one
/// row, and the refusal names the table's key to predict for each row.
///
/// Assumptions:
/// - `orders.serial` is a text ID declared unique; orders are keyed by
///   `order_id`.
#[test]
fn a_column_declared_unique_is_refused() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.serial";
    let at = text.find("orders.serial").unwrap();
    assert_eq!(
        refused(text, "orders.serial"),
        [(
            "PQL_SCHEMA_GROUP_UNIQUE_COLUMN",
            format!(
                "row 1, column {at}: orders.serial is declared unique, so each of its values \
                 is one row of orders and no group of rows. FOR EACH orders.order_id predicts \
                 for each row."
            ),
            Some((at, at)),
        )]
    );
}
