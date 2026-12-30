// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nested counts have explicit row correlation and a narrow supported scope.
#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;

use pql_support::{NoZones, facts, profile, schema};
use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{Dtype, Severity, Stype};
use sdm_core::pql::resolve;

const TARGET: &str = "PREDICT SUM(orders.amount, 0, 30, days) FOR EACH users.user_id";
const NESTED: &str = "COUNT(orders.* WHERE orders.status = 'paid' AND \
    COUNT(items.* WHERE items.sku = 'X', -INF, 0) > 0, -INF, 0) > 0";

fn shop() -> SchemaGraph {
    let mut graph = schema("schema-1");
    graph
        .tables
        .retain(|t| matches!(t.name.as_str(), "users" | "orders"));
    graph
        .links
        .retain(|l| l.child == "orders" && l.parent == "users");
    graph.tables.push(GraphTable {
        name: "items".into(),
        key: vec!["item_id".into()],
        time_column: Some("created_at".into()),
        later_time_columns: Vec::new(),
        unique_columns: Vec::new(),
        end_time_column: None,
        columns: [
            ("item_id", Dtype::Int, Stype::Id),
            ("order_id", Dtype::Int, Stype::Id),
            ("sku", Dtype::String, Stype::Categorical),
            ("quantity", Dtype::Int, Stype::Numerical),
            ("created_at", Dtype::Time, Stype::Timestamp),
        ]
        .into_iter()
        .map(|(name, dtype, stype)| GraphColumn {
            name: name.into(),
            dtype,
            stype,
        })
        .collect(),
    });
    graph.links.push(GraphLink {
        child: "items".into(),
        child_columns: vec!["order_id".into()],
        parent: "orders".into(),
        parent_columns: vec!["order_id".into()],
    });
    graph
}

fn check(graph: &SchemaGraph, query: &str, refusal: Option<&str>) {
    let result = resolve(query, graph, &profile("RELATIONAL"), &facts(), &NoZones).unwrap();
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    if let Some(code) = refusal {
        assert!(result.query.is_none(), "unexpected acceptance: {query}");
        assert!(errors.iter().any(|d| d.code == code), "{query}: {errors:?}");
    } else {
        assert!(result.query.is_some(), "{query}: {errors:?}");
        assert!(errors.is_empty(), "{query}: {errors:?}");
    }
}

#[test]
fn counts_inside_entity_counts_accept_finite_and_open_windows() {
    for condition in [
        NESTED.to_owned(),
        NESTED.replace("-INF, 0", "-30, 0, days"),
        format!("NOT ({NESTED}) OR users.vip = True"),
    ] {
        check(&shop(), &format!("{TARGET} WHERE {condition}"), None);
    }
}

/// A count of orders with a count of their items in its filter, both over
/// one window, so the inner window covers the outer.
const COVERED: &str = "COUNT(orders.* WHERE COUNT(items.*, 0, 30, days) > 0, 0, 30, days)";

/// A count nested in the target's filter passes validation when its window
/// covers the outer window.
///
/// Assumptions:
/// - Items link to orders, orders to users; both are dated.
#[test]
fn a_nested_count_in_the_target_is_accepted_when_its_window_covers() {
    check(
        &shop(),
        &format!("PREDICT {COVERED} FOR EACH users.user_id"),
        None,
    );
}

/// A count nested in an aggregation's filter in `ASSUMING` stays refused,
/// with its code.
///
/// Assumptions:
/// - The profile is a pretrained model's, which refuses nesting there.
#[test]
fn a_nested_count_in_assuming_stays_refused() {
    check(
        &shop(),
        &format!("{TARGET} ASSUMING {COVERED} > 0"),
        Some("PQL_MODEL_NO_NESTED_AGGREGATION"),
    );
}

/// A `SUM` nested in a count of the entity filter passes validation.
///
/// Assumptions:
/// - Items hold a quantity and link to orders, orders to users.
#[test]
fn an_inner_sum_in_the_entity_filter_is_accepted() {
    let condition = NESTED.replace("COUNT(items.*", "SUM(items.quantity");
    check(&shop(), &format!("{TARGET} WHERE {condition}"), None);
}

/// A `SUM` holding a count in its filter, in the entity filter, passes
/// validation.
///
/// Assumptions:
/// - Orders hold an amount; items link to orders, orders to users.
#[test]
fn an_outer_sum_in_the_entity_filter_is_accepted() {
    let condition = NESTED.replace("COUNT(orders.*", "SUM(orders.amount");
    check(&shop(), &format!("{TARGET} WHERE {condition}"), None);
}

#[test]
fn nested_windows_require_both_tables_clocks() {
    for table in ["orders", "items"] {
        let mut graph = shop();
        graph
            .tables
            .iter_mut()
            .find(|t| t.name == table)
            .unwrap()
            .time_column = None;
        check(
            &graph,
            &format!("{TARGET} WHERE {NESTED}"),
            Some("PQL_TIME_TABLE_HAS_NO_TIME_COLUMN"),
        );
    }
}

#[test]
fn nested_count_requires_the_outer_rows_identity() {
    let mut graph = shop();
    graph
        .tables
        .iter_mut()
        .find(|t| t.name == "orders")
        .unwrap()
        .key
        .clear();
    check(
        &graph,
        &format!("{TARGET} WHERE {NESTED}"),
        Some("PQL_JOIN_AMBIGUOUS_TARGET_VALUE"),
    );
}

#[test]
fn implicit_ancestor_and_descendant_conjunction_is_ambiguous() {
    for condition in [
        "orders.status = 'paid' AND items.sku = 'X'",
        "items.sku = 'X' AND orders.status = 'paid'",
    ] {
        check(
            &shop(),
            &format!("{TARGET} WHERE {condition}"),
            Some("PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER"),
        );
    }
    // Both explicit readings of that conjunction are supported: the
    // nested count correlates rows; separate counts ask independent questions.
    check(&shop(), &format!("{TARGET} WHERE {NESTED}"), None);
    check(
        &shop(),
        &format!(
            "{TARGET} WHERE \
        COUNT(orders.* WHERE orders.status = 'paid', -INF, 0) > 0 AND \
        COUNT(orders.user_id -> orders.order_id -> items.order_id -> items.* \
        WHERE items.sku = 'X', -INF, 0) > 0"
        ),
        None,
    );
}

/// An entity filter on columns many rows hold for each entity, joined by
/// `OR`, is refused: no single value of them is read for an entity.
///
/// Assumptions:
/// - Users have many orders, and orders many items.
#[test]
fn an_entity_filter_joining_related_rows_by_or_is_refused() {
    check(
        &shop(),
        &format!("{TARGET} WHERE orders.status = 'paid' OR items.sku = 'X'"),
        Some("PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER"),
    );
}
