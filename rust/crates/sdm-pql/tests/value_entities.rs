// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `FOR EACH` a column that is not a key: one entity for each of its values;
//! `FOR EACH T.(a, b)`, one for each combination. Each column must be an ID,
//! a category or a time, not declared unique, and the target must aggregate
//! the rows holding each value. `WHERE` only picks values: a condition on
//! another column of the table is refused.

use sdm_pql::ast::{self, Kind};
use sdm_pql::{Mode, Unparsed, ValidatedQuery, parse};

mod fixtures;
#[path = "fixtures/orders.rs"]
mod orders;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, key};
use paths::{READER, Refusal, hop, join_of, with_values};

/// `text`, predicting for each value of `column`, resolved against the
/// orders' schema with the table of that column's values joined in, where
/// the caller lists the route down from those values to `column`.
fn resolved(text: &str, column: &str) -> sdm_pql::Resolved {
    let schema = orders::schema();
    let (joined, values) = with_values(&schema, column);
    let mut down = Stated::new();
    down.candidates
        .push(vec![hop(&values.hop_key().to_string(), column)]);
    paths::resolved(text, &schema, &joined, vec![values], &down)
}

/// The name of the table of `column`'s values.
fn values_of(column: &str) -> String {
    with_values(&orders::schema(), column).1.name
}

/// The one refusal of `text`, predicting for each value of `column`: its
/// code and message.
#[track_caller]
fn one_refusal(text: &str, column: &str) -> (&'static str, String) {
    let got = refused(text, column);
    let [(code, message, _)] = got.as_slice() else {
        panic!("{text}: {got:?}");
    };
    (code, message.clone())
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
        let values_key = values.hop_key().to_string();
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

/// A condition on the column itself picks values: it is read on the table
/// of values' key.
///
/// Assumptions:
/// - Orders hold the values of `orders.cat`.
#[test]
fn a_condition_on_the_column_is_read_on_its_values() {
    let validated = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.cat WHERE orders.cat = 'c'",
        "orders.cat",
    );
    let values = values_of("orders.cat");
    assert_eq!(
        ast::to_string(&validated.query.entity_ast),
        format!("{values}.cat WHERE {values}.cat = 'c'")
    );
}

/// A condition on an aggregation picks values.
///
/// Assumptions:
/// - Orders, holding the values of `orders.cat`, are dated.
#[test]
fn a_condition_on_an_aggregation_picks_values() {
    accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.cat \
         WHERE COUNT(orders.*, -30, 0, days) > 2",
        "orders.cat",
    );
}

/// A condition on another column of the table is refused, as for any
/// entity with many such rows, with a count to write in its place; the
/// query written that way is accepted.
///
/// Assumptions:
/// - Orders, holding the values of `orders.cat`, have one date.
/// - The caller lists the route down from the values to orders.
#[test]
fn a_condition_on_another_column_is_refused_with_a_count_to_write() {
    let condition = "orders.code = 'x'";
    let text =
        format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.cat WHERE {condition}");
    let (code, message) = one_refusal(&text, "orders.cat");
    assert_eq!(code, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    let count = "COUNT(orders.* WHERE orders.code = 'x', -INF, 0) > 0";
    assert!(
        message.ends_with(&format!(
            "To select entities that have matching events, use '{count}'."
        )),
        "{message}"
    );
    accepted(&text.replace(condition, count), "orders.cat");
}

/// A condition holding another column of the table beside the column
/// itself or an aggregation, under `AND`, `OR` or `NOT`, is refused: no
/// part of it is read as some row of the table.
///
/// Assumptions:
/// - Orders, holding the values of `orders.cat`, have one date.
/// - The caller lists the route down from the values to orders.
#[test]
fn a_condition_mixing_another_column_is_refused() {
    for condition in [
        "orders.cat = 'c' AND orders.code = 'x'",
        "orders.cat = 'c' OR orders.code = 'x'",
        "COUNT(orders.*, -30, 0, days) > 2 OR orders.code = 'x'",
        "NOT (orders.code = 'x')",
    ] {
        let text =
            format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.cat WHERE {condition}");
        let (code, message) = one_refusal(&text, "orders.cat");
        assert_eq!(
            code, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER",
            "{text}: {message}"
        );
    }
}

/// A condition on another column of a table with no date is refused with
/// no count to write: the count needs a date.
///
/// Assumptions:
/// - Customers, holding the values of `customers.region`, have no date.
/// - The caller lists the route down from the values to customers.
#[test]
fn a_condition_on_another_column_of_an_undated_table_has_no_count_to_write() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.region \
                WHERE customers.tier = 'gold'";
    let (code, message) = one_refusal(text, "customers.region");
    assert_eq!(code, "PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER");
    assert!(
        message.ends_with("Move this condition inside an aggregation."),
        "{message}"
    );
}

/// The filter inside the target's aggregation still picks the rows it
/// counts for each value.
///
/// Assumptions:
/// - Orders, holding the values of `orders.cat`, are dated.
#[test]
fn the_filter_inside_the_aggregation_still_picks_the_rows_it_counts() {
    let validated = accepted(
        "PREDICT COUNT(orders.* WHERE orders.code = 'x', 0, 30, days) FOR EACH orders.cat",
        "orders.cat",
    );
    let count = ast::target(&validated.query.target_ast).unwrap();
    let filter = ast::target(&count).unwrap();
    let Kind::Filter { condition, .. } = &filter.borrow().kind else {
        panic!("no filter in {}", ast::to_string(&count));
    };
    assert_eq!(ast::to_string(condition), "orders.code = 'x'");
}

/// Two columns of a table are an entity for each combination of their
/// values, keyed in the order the query writes them: the count of orders
/// joins by the step from the combinations to the two columns.
///
/// Assumptions:
/// - Orders hold a text category and an integer ID, declared in that order.
/// - The caller keys the table of combinations in the order written.
#[test]
fn two_columns_are_an_entity_for_each_combination_in_the_order_written() {
    for group in ["orders.(store, cat)", "orders.(cat, store)"] {
        let text = format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {group}");
        let validated = accepted(&text, group);
        let combinations = with_values(&orders::schema(), group).1.hop_key();
        assert_eq!(validated.query.entity_key, combinations, "{text}");
        assert_eq!(
            join_of(&validated.query.target_ast),
            (
                combinations.clone(),
                key(group),
                vec![hop(&combinations.to_string(), group)]
            ),
            "{text}"
        );
    }
}

/// A condition on one column of a group is read on the table of
/// combinations, on that column's part of its key.
///
/// Assumptions:
/// - Orders hold the combinations of `orders.(cat, store)`.
#[test]
fn a_condition_on_a_column_of_a_group_is_read_on_its_part() {
    let group = "orders.(cat, store)";
    let validated = accepted(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.(cat, store) \
         WHERE orders.store = 1",
        group,
    );
    let values = values_of(group);
    assert_eq!(
        ast::to_string(&validated.query.entity_ast),
        format!("{values}.cat WHERE {values}.store = 1")
    );
}

/// Each column of a group must be an ID, a category or a time: one of any
/// other type is refused, named with its type.
///
/// Assumptions:
/// - `orders.amount` is a numerical float; `orders.note` is free text.
#[test]
fn each_column_of_a_group_is_checked_for_its_type() {
    for (group, column, stype) in [
        ("orders.(cat, amount)", "orders.amount", "numerical"),
        ("orders.(note, store)", "orders.note", "text"),
    ] {
        let text = format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {group}");
        let (code, message) = one_refusal(&text, group);
        assert_eq!(code, "PQL_SCHEMA_GROUP_COLUMN_TYPE");
        assert!(
            message.ends_with(&format!(
                "FOR EACH {group} predicts for each combination of values of {group}, which \
                 needs columns of semantic type ID, categorical or timestamp, but {column} is \
                 {stype}. Declare its semantic type as one of these where its values name \
                 groups."
            )),
            "{message}"
        );
    }
}

/// A group holding a column declared unique is refused: each of that
/// column's values is one row.
///
/// Assumptions:
/// - `orders.serial` is declared unique; orders are keyed by `order_id`.
#[test]
fn a_group_holding_a_column_declared_unique_is_refused() {
    let group = "orders.(cat, serial)";
    let text = format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {group}");
    let (code, message) = one_refusal(&text, group);
    assert_eq!(code, "PQL_SCHEMA_GROUP_UNIQUE_COLUMN");
    assert!(
        message.ends_with(
            "orders.serial is declared unique, so each of its values is one row of orders and \
             no group of rows. FOR EACH orders.order_id predicts for each row."
        ),
        "{message}"
    );
}

/// For each combination, a target reading a column is refused: many rows
/// hold each combination.
///
/// Assumptions:
/// - Orders hold the combinations of `orders.(cat, store)`.
#[test]
fn a_target_must_aggregate_the_rows_of_each_combination() {
    let group = "orders.(cat, store)";
    let (code, message) = one_refusal("PREDICT orders.amount FOR EACH orders.(cat, store)", group);
    assert_eq!(code, "PQL_TARGET_GROUP_NOT_AGGREGATED");
    assert!(
        message.ends_with(
            "'orders.amount' is a column, not an aggregation. FOR EACH orders.(cat, store) \
             predicts for each of the combinations of values of orders.(cat, store), which \
             many rows hold, so the target must aggregate them, such as with COUNT, SUM or \
             LAST over a window."
        ),
        "{message}"
    );
}

/// A group naming a column twice is a syntax error, as any key written in
/// `(...)` is, before any schema is read.
///
/// Assumptions:
/// - The query is only parsed.
#[test]
fn a_group_naming_a_column_twice_is_a_syntax_error() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.(cat, store, cat)";
    let Err(Unparsed::Refused(response)) = parse(text, Mode::Training, READER).outcome else {
        panic!("{text} was parsed");
    };
    let refusal = &response.errors[0];
    assert_eq!(refusal.code, "PQL_PARSE_SYNTAX");
    assert!(
        refusal
            .message
            .starts_with("Expected a column the key does not already name"),
        "{}",
        refusal.message
    );
}

/// `FOR` with listed values takes one column: a group of several columns
/// after `FOR` is a syntax error, as a key of several columns is.
///
/// Assumptions:
/// - The query is only parsed.
#[test]
fn for_with_listed_values_takes_one_column() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR orders.(cat, store) = ('c', 1)";
    let Err(Unparsed::Refused(response)) = parse(text, Mode::Inference, READER).outcome else {
        panic!("{text} was parsed");
    };
    let refusal = &response.errors[0];
    assert_eq!(refusal.code, "PQL_PARSE_SYNTAX");
    assert!(
        refusal
            .message
            .starts_with("Expected a column such as table.column or table.*"),
        "{}",
        refusal.message
    );
}
