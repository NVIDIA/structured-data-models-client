// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The reason a refused query gives: each query code and each rule not
//! held yet that refuses a well-formed part of a query the model does not
//! serve gives `unsupported_theme`; a syntax error, an unknown name and a
//! type mismatch give none.

mod pql_support;

use pql_support::{NoZones, facts, profile, schema};
use sdm_contract::RefusalReason;
use sdm_contract::ops::Severity;
use sdm_core::pql::resolve;

/// The code and reason of each error diagnostic PQL gives `query` over
/// `schema-1` for `model`, in order.
fn refused(query: &str, model: &str) -> Vec<(String, Option<RefusalReason>)> {
    resolve(
        query,
        &schema("schema-1"),
        &profile(model),
        &facts(),
        &NoZones,
    )
    .unwrap()
    .diagnostics
    .into_iter()
    .filter(|d| d.severity == Severity::Error)
    .map(|d| (d.code, d.refusal_reason))
    .collect()
}

/// A rule not held yet that names a well-formed part of a query gives
/// `unsupported_theme`, whether materialize or predict refuses it.
///
/// Assumptions:
/// - The decided rules: `aggregation`, `problem_type`, `open_window`,
///   `on_date_through_link`, `count_through_a_table_with_no_single_key`,
///   `link_prediction_lags`, `link_labels_only`, `ranking_labels`.
#[test]
fn a_rule_not_held_yet_of_a_query_part_gives_unsupported_theme() {
    for rule in [
        "aggregation",
        "problem_type",
        "open_window",
        "on_date_through_link",
        "count_through_a_table_with_no_single_key",
        "link_prediction_lags",
        "link_labels_only",
        "ranking_labels",
    ] {
        assert_eq!(
            sdm_engine::not_yet(rule).refusal_reason,
            Some(RefusalReason::UnsupportedTheme),
            "{rule}"
        );
    }
    assert_eq!(
        sdm_request::predict::not_yet("problem_type").refusal_reason,
        Some(RefusalReason::UnsupportedTheme)
    );
}

/// A rule not held yet of data, types or limits gives no reason.
///
/// Assumptions:
/// - These rules are raised today and are not of the decided list.
#[test]
fn a_rule_not_held_yet_of_data_or_types_gives_no_reason() {
    for rule in [
        "text_times",
        "key_type",
        "target_stype",
        "link_prediction_statistic",
        "entity_key",
    ] {
        assert_eq!(sdm_engine::not_yet(rule).refusal_reason, None, "{rule}");
    }
    assert_eq!(
        sdm_request::predict::not_yet("direct_numeric_storage").refusal_reason,
        None
    );
}

/// A query part the validator refuses for the model gives
/// `unsupported_theme` on its diagnostic.
///
/// Assumptions:
/// - The relational model compares text by `=` and `IN` only, so `<` on
///   `orders.status` is refused with `PQL_MODEL_NO_STRING_COMPARISON`.
#[test]
fn a_part_the_validator_refuses_for_the_model_gives_unsupported_theme() {
    let query = "PREDICT COUNT(orders.* WHERE orders.status < 'ship', 0, 30, days) FOR EACH \
                 users.user_id";

    assert_eq!(
        refused(query, "RELATIONAL"),
        [(
            "PQL_MODEL_NO_STRING_COMPARISON".to_owned(),
            Some(RefusalReason::UnsupportedTheme)
        )]
    );
}

/// A query part the model's capabilities refuse gives `unsupported_theme`
/// on its diagnostic.
///
/// Assumptions:
/// - The tabular model predicts a value as it stands, so a window is
///   refused with `PQL_MODEL_NO_TEMPORAL_TARGET` before resolution.
#[test]
fn a_part_the_model_s_capabilities_refuse_gives_unsupported_theme() {
    let query = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id";

    assert_eq!(
        refused(query, "TABULAR"),
        [(
            "PQL_MODEL_NO_TEMPORAL_TARGET".to_owned(),
            Some(RefusalReason::UnsupportedTheme)
        )]
    );
}

/// Each diagnostic of a query refused twice gives its own code's reason.
///
/// Assumptions:
/// - A text comparison on `LIST_DISTINCT` is refused with
///   `PQL_MODEL_UNSUPPORTED_COLUMN_OPERATION`, of the list, and
///   `LIST_DISTINCT` outside the target with
///   `PQL_MODEL_AGGREGATION_NEEDS_FOREIGN_KEY`, not of it.
#[test]
fn each_diagnostic_gives_its_own_code_s_reason() {
    let query = "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id WHERE \
                 LIST_DISTINCT(orders.product_id, -30, 0, days) = 'x'";

    assert_eq!(
        refused(query, "RELATIONAL"),
        [
            (
                "PQL_MODEL_UNSUPPORTED_COLUMN_OPERATION".to_owned(),
                Some(RefusalReason::UnsupportedTheme)
            ),
            ("PQL_MODEL_AGGREGATION_NEEDS_FOREIGN_KEY".to_owned(), None),
        ]
    );
}

/// A syntax error, an unknown column and a type mismatch give no reason.
///
/// Assumptions:
/// - `schema-1`'s users have no column `nope`, and `orders.status` is
///   text, which `SUM` does not take.
#[test]
fn a_syntax_error_an_unknown_column_and_a_type_mismatch_give_no_reason() {
    for (query, code) in [
        (" ", "PQL_PARSE_SYNTAX"),
        (
            "PREDICT users.nope FOR EACH users.user_id",
            "PQL_SCHEMA_UNKNOWN_COLUMN",
        ),
        (
            "PREDICT SUM(orders.status, 0, 30, days) FOR EACH users.user_id",
            "PQL_TYPE_AGGREGATION_NEEDS_NUMERIC",
        ),
    ] {
        assert_eq!(
            refused(query, "RELATIONAL"),
            [(code.to_owned(), None)],
            "{query}"
        );
    }
}
