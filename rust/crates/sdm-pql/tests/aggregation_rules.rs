// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which columns an aggregation takes: `MIN` and `MAX` order no category or
//! ID held as text and no boolean, in training as for a pretrained model;
//! `COUNT` takes any column.

use sdm_pql::dates::Reader;
use sdm_pql::{Mode, Permits, Resolved, Resolving, parse, resolve};

mod fixtures;
#[path = "fixtures/orders.rs"]
mod orders;
use fixtures::Stated;

/// The columns `MIN` and `MAX` cannot order, each with a value to compare
/// it with: a text category, a text ID and a boolean, of orders.
const UNORDERED: [(&str, &str); 3] = [
    ("orders.cat", "'c'"),
    ("orders.code", "'c'"),
    ("orders.flag", "true"),
];

/// The same kinds of column, of the orders' lines.
const UNORDERED_LINES: [(&str, &str); 3] = [
    ("lines.kind", "'k'"),
    ("lines.sku", "'s'"),
    ("lines.gift", "true"),
];

/// What a query resolves to: its warnings' codes where accepted, else its
/// errors'.
type Outcome = Result<Vec<&'static str>, Vec<&'static str>>;

/// What `text` resolves to against the orders' schema for `mode`, with what
/// the model `permits`.
fn outcome(text: &str, mode: Mode, permits: Permits) -> Outcome {
    let schema = orders::schema();
    let reader = Reader {
        year: Some(2026),
        pads_year: false,
    };
    let parsed = parse(text, mode, reader).outcome.unwrap();
    let resolving = Resolving {
        schema: &schema,
        joined: &schema,
        tables: Vec::new(),
        routes: &Stated::new(),
    };
    match resolve(parsed, resolving, mode, permits) {
        Resolved::Accepted(validated) => Ok(validated
            .validation_response
            .warnings
            .iter()
            .map(|w| w.code)
            .collect()),
        Resolved::Refused(response) => Err(response.errors.iter().map(|e| e.code).collect()),
    }
}

/// [`outcome`] for a pretrained model, as the default permits.
fn pretrained(text: &str) -> Outcome {
    outcome(text, Mode::Inference, Permits::default())
}

/// Every permit `true`, as the core's fine-tuning profile sets them.
const PERMITTING: Permits = Permits {
    key_columns: true,
    timestamp_columns: true,
    static_multilabel: true,
    multilabel: true,
    static_link_prediction: true,
    text_order: true,
    any_column_in_filters: true,
    non_numeric_aggregation: true,
    list_distinct_anywhere: true,
    nested_aggregation: true,
    key_references: true,
};

/// [`outcome`] in training, with the permits the core gives it.
fn training(text: &str) -> Outcome {
    outcome(text, Mode::Training, PERMITTING)
}

/// Asserts that `text` resolves to `expected` for a pretrained model and in
/// training.
#[track_caller]
fn assert_in_either_mode(text: &str, expected: &Outcome) {
    assert_eq!(&pretrained(text), expected, "pretrained: {text}");
    assert_eq!(&training(text), expected, "training: {text}");
}

/// `MIN` or `MAX` of a text category, a text ID or a boolean as the target
/// is refused for a pretrained model, as on main, and in training.
///
/// Assumptions:
/// - Orders link to customers; each column is non-numeric.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_unordered_columns_are_refused_as_the_target() {
    for aggr in ["MIN", "MAX"] {
        for (column, _) in UNORDERED {
            let text = format!("PREDICT {aggr}({column}, 0, 30, days) FOR EACH customers.cid");
            assert_in_either_mode(
                &text,
                &Err(vec!["PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN"]),
            );
        }
    }
}

/// `MIN` or `MAX` of a text category, a text ID or a boolean in the entity
/// filter is refused for a pretrained model, as on main, and in training.
///
/// Assumptions:
/// - Orders link to customers; each column is non-numeric.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_unordered_columns_are_refused_in_the_entity_filter() {
    for aggr in ["MIN", "MAX"] {
        for (column, value) in UNORDERED {
            let text = format!(
                "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                 WHERE {aggr}({column}, -INF, 0, days) = {value}"
            );
            assert_in_either_mode(
                &text,
                &Err(vec!["PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN"]),
            );
        }
    }
}

/// `MIN` or `MAX` of a text category, a text ID or a boolean in `ASSUMING`
/// is refused for a pretrained model, as on main, and in training.
///
/// Assumptions:
/// - Orders link to customers; each column is non-numeric.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_unordered_columns_are_refused_in_assuming() {
    for aggr in ["MIN", "MAX"] {
        for (column, value) in UNORDERED {
            let text = format!(
                "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                 ASSUMING {aggr}({column}, 0, 7, days) = {value}"
            );
            assert_in_either_mode(
                &text,
                &Err(vec!["PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN"]),
            );
        }
    }
}

/// `MIN` or `MAX` of a text category, a text ID or a boolean nested in an
/// aggregation's filter is refused, in the target and in the entity
/// filter, by a model that takes nested aggregations and in training.
///
/// Assumptions:
/// - Lines link to orders, orders to customers.
/// - The model permits nested aggregations and nothing else beyond the
///   default; training has every permit, as the core gives it.
#[test]
fn min_and_max_of_unordered_columns_are_refused_in_a_nested_filter() {
    let nested = Permits {
        nested_aggregation: true,
        ..Permits::default()
    };
    for aggr in ["MIN", "MAX"] {
        for (column, value) in UNORDERED_LINES {
            let inner = format!("{aggr}({column}, -INF, 0, days) = {value}");
            for text in [
                format!(
                    "PREDICT COUNT(orders.* WHERE {inner}, 0, 30, days) FOR EACH customers.cid"
                ),
                format!(
                    "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                     WHERE COUNT(orders.* WHERE {inner}, -INF, 0, days) > 0"
                ),
            ] {
                let refused = Err(vec!["PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN"]);
                assert_eq!(outcome(&text, Mode::Inference, nested), refused, "{text}");
                assert_eq!(training(&text), refused, "training: {text}");
            }
        }
    }
}

/// `MIN` and `MAX` of a date are computed in the entity filter and in
/// `ASSUMING`, for a pretrained model and in training.
///
/// Assumptions:
/// - `orders.ship` is a date.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_a_date_are_computed_in_conditions() {
    for aggr in ["MIN", "MAX"] {
        for clause in [
            format!("WHERE {aggr}(orders.ship, -INF, 0, days) > 2024-01-01"),
            format!("ASSUMING {aggr}(orders.ship, 0, 7, days) > 2024-01-01"),
        ] {
            let text =
                format!("PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid {clause}");
            assert_in_either_mode(&text, &Ok(vec![]));
        }
    }
}

/// `MIN` and `MAX` of a date are refused as the target, for a pretrained
/// model and in training: a date is not predicted.
///
/// Assumptions:
/// - `orders.ship` is a date.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_a_date_are_refused_as_the_target() {
    for aggr in ["MIN", "MAX"] {
        let text = format!("PREDICT {aggr}(orders.ship, 0, 30, days) FOR EACH customers.cid");
        assert_in_either_mode(&text, &Err(vec!["PQL_TYPE_TARGET_STYPE_NOT_PREDICTABLE"]));
    }
}

/// `COUNT` takes a text, a boolean or a date column, as the target, in the
/// entity filter and in `ASSUMING`.
///
/// Assumptions:
/// - Orders link to customers.
#[test]
fn count_takes_any_column() {
    for column in ["orders.note", "orders.flag", "orders.ship"] {
        for text in [
            format!("PREDICT COUNT({column}, 0, 30, days) FOR EACH customers.cid"),
            format!(
                "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                 WHERE COUNT({column}, -INF, 0, days) > 1"
            ),
            format!(
                "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                 ASSUMING COUNT({column}, 0, 7, days) > 1"
            ),
        ] {
            assert_eq!(pretrained(&text), Ok(vec![]), "{text}");
        }
    }
}

/// `SUM`, `AVG`, `MIN` and `MAX` of a key and of a unique column a link
/// points at are refused for a pretrained model: `SUM` and `AVG` as
/// aggregations of a key, `MIN` and `MAX` as references to one.
///
/// Assumptions:
/// - `orders.cid` links to customers; returns link to the unique
///   `orders.number`.
#[test]
fn aggregations_of_a_key_or_a_linked_unique_column_are_refused() {
    for column in ["orders.cid", "orders.number"] {
        for (aggr, code) in [
            ("SUM", "PQL_TYPE_AGGREGATION_ON_KEY_COLUMN"),
            ("AVG", "PQL_TYPE_AGGREGATION_ON_KEY_COLUMN"),
            ("MIN", "PQL_MODEL_NO_KEY_COLUMN_REFERENCE"),
            ("MAX", "PQL_MODEL_NO_KEY_COLUMN_REFERENCE"),
        ] {
            let text = format!("PREDICT {aggr}({column}, 0, 30, days) FOR EACH customers.cid");
            assert_eq!(pretrained(&text), Err(vec![code]), "{text}");
        }
    }
}

/// `MIN` and `MAX` of a category or an ID held as numbers are answered,
/// with main's warning that they are meant for numbers, text and times, as
/// the target and in a filter, for a pretrained model and in training.
///
/// Assumptions:
/// - `orders.rating` is an integer category, `orders.store` an integer ID
///   that is no key.
/// - Training has every permit, as the core gives it.
#[test]
fn min_and_max_of_numbers_held_as_categories_or_ids_are_warned() {
    for aggr in ["MIN", "MAX"] {
        for column in ["orders.rating", "orders.store"] {
            let target = format!("PREDICT {aggr}({column}, 0, 30, days) FOR EACH customers.cid");
            assert_in_either_mode(
                &target,
                &Ok(vec!["PQL_TYPE_AGGREGATION_WANTS_NUMERIC_TEXT_OR_TIME"]),
            );
            let filter = format!(
                "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                 WHERE {aggr}({column}, -INF, 0, days) > 3"
            );
            assert_in_either_mode(
                &filter,
                &Ok(vec![
                    "PQL_TYPE_AGGREGATION_WANTS_NUMERIC_TEXT_OR_TIME",
                    "PQL_TYPE_COMPARED_BY_VALUE",
                ]),
            );
        }
    }
}
