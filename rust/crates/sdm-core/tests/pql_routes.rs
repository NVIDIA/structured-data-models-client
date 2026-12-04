// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes an aggregation's table reaches the entity's by, in the order
//! the rules that need no data put them: fewest links, then fewest role
//! links, then by link columns; never the schema's order.
#[allow(
    dead_code,
    reason = "shared helpers include schemas used by other test binaries"
)]
mod pql_support;
use pql_support::{NoZones, facts, profile, schema as named_schema};
use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{Dtype, Stype};
use sdm_contract::pql::NodeKind;
use sdm_core::pql::{Validation, resolve};

fn column(name: &str, dtype: Dtype, stype: Stype) -> GraphColumn {
    GraphColumn {
        name: name.into(),
        dtype,
        stype,
    }
}

/// `events` holding `keys` foreign keys into `users`, named `k00`, `k01`,
/// and so on, and `user_id` where `plain`, each its own link: as many
/// routes of one link.
fn schema(keys: usize, plain: bool) -> SchemaGraph {
    let mut names: Vec<String> = (0..keys).map(|k| format!("k{k:02}")).collect();
    if plain {
        names.push("user_id".into());
    }
    let mut events = vec![
        column("event_id", Dtype::Int, Stype::Id),
        column("at", Dtype::Time, Stype::Timestamp),
        column("amount", Dtype::Float, Stype::Numerical),
    ];
    events.extend(names.iter().map(|n| column(n, Dtype::Int, Stype::Id)));
    sdm_schema::graph::with_hidden(SchemaGraph {
        tables: vec![
            GraphTable {
                name: "users".into(),
                key: vec!["user_id".into()],
                time_column: None,
                end_time_column: None,
                columns: vec![column("user_id", Dtype::Int, Stype::Id)],
            },
            GraphTable {
                name: "events".into(),
                key: vec!["event_id".into()],
                time_column: Some("at".into()),
                end_time_column: None,
                columns: events,
            },
        ],
        links: names
            .iter()
            // Declared last first: the order chosen is not the schema's.
            .rev()
            .map(|n| GraphLink {
                child: "events".into(),
                child_columns: vec![n.clone()],
                parent: "users".into(),
                parent_columns: vec!["user_id".into()],
            })
            .collect(),
        left_out: vec![],
        ..SchemaGraph::default()
    })
}

fn read(keys: usize, plain: bool) -> Validation {
    resolve(
        "PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.user_id",
        &schema(keys, plain),
        &profile("RELATIONAL"),
        &facts(),
        &NoZones,
    )
    .unwrap()
}

/// The links the checked query's aggregation follows: the plan's path from
/// the aggregated table to the table it is joined to.
fn followed(validation: &Validation) -> Vec<String> {
    let query = validation.query.as_ref().expect("the query is accepted");
    let NodeKind::Join {
        target, lhs_key, ..
    } = &query.target.kind
    else {
        panic!("the target is not joined: {:?}", query.target.kind);
    };
    let NodeKind::Aggregation { target, .. } = &target.kind else {
        panic!("the join holds no aggregation");
    };
    let NodeKind::Column { column } = &target.kind else {
        panic!("the aggregation is not of a column");
    };
    let plan = validation.plan.as_ref().expect("planned");
    let path = plan
        .path(&column.table, &lhs_key.table)
        .expect("a path to the joined table");
    path.links().map(|l| l.child_columns.join(", ")).collect()
}

/// The columns of each route offered, in order.
fn offered(validation: &Validation) -> Vec<Vec<String>> {
    let choices = &validation.plan.as_ref().expect("planned").choices;
    let [choice] = choices.as_slice() else {
        panic!("{choices:?}");
    };
    choice
        .paths
        .iter()
        .map(|p| p.links().map(|l| l.child_columns.join(", ")).collect())
        .collect()
}

#[test]
fn one_route_offers_no_choice() {
    let validation = read(1, false);
    assert_eq!(followed(&validation), ["k00"]);
    assert!(validation.plan.unwrap().choices.is_empty());
}

#[test]
fn role_links_tie_in_order_of_their_columns_whatever_the_schema_s_order() {
    let validation = read(3, false);
    assert_eq!(followed(&validation), ["k00"]);
    assert_eq!(offered(&validation), [["k00"], ["k01"], ["k02"]]);
}

#[test]
fn a_plain_link_and_role_links_are_ordered_by_name_alone() {
    // Owner decision D1 (`path-choice.md`): a link named like its key has
    // no say; before the data is read, the first by name.
    let validation = read(2, true);
    assert_eq!(followed(&validation), ["k00"]);
    assert_eq!(offered(&validation), [["k00"], ["k01"], ["user_id"]]);
}

#[test]
fn every_route_is_offered_however_many() {
    let validation = read(13, false);
    assert_eq!(offered(&validation).len(), 13);
}

#[test]
fn two_keys_into_one_table_are_offered_not_refused() {
    // Two role links, trips.driver_id and trips.rider_id, into people:
    // refused through 2.0, now chosen among when the labels are read.
    let validation = resolve(
        "PREDICT COUNT(trips.*, 0, 7, days) FOR EACH people.person_id",
        &named_schema("schema-4"),
        &profile("FINE_TUNING"),
        &facts(),
        &NoZones,
    )
    .unwrap();
    assert_eq!(followed(&validation), ["driver_id"]);
    assert_eq!(offered(&validation), [["driver_id"], ["rider_id"]]);
}
