// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes the planner finds between two tables, in the order the rules
//! that need no data put them (`routes-in-any-direction.md`): up only
//! first, then down, then one turn, then two, then down, up and down;
//! within a kind fewest steps, then fewest role links, then by link
//! columns; never the schema's order.

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph, SchemaValueTable};
use sdm_contract::names;
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, JoinPath};
use sdm_contract::pql::{HopKey, JoinHop};
use sdm_plan::Planner;

fn at(text: &str) -> ColumnRef {
    let (table, column) = text.split_once('.').unwrap();
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// A schema of `tables`, each `(name, key, time, columns)`, every column an
/// integer key but those named, and `links`, `child.column->parent.column`.
fn shape(tables: &[(&str, &str, Option<&str>, &[&str])], links: &[&str]) -> SchemaGraph {
    let column = |name: &str| {
        let (dtype, stype) = match name {
            "amount" => (Dtype::Float, Stype::Numerical),
            "city" | "status" | "name" => (Dtype::String, Stype::Categorical),
            _ => (Dtype::Int, Stype::Id),
        };
        GraphColumn {
            name: name.into(),
            dtype,
            stype,
        }
    };
    SchemaGraph {
        tables: tables
            .iter()
            .map(|(name, key, time, columns)| {
                let mut all = vec![column(key)];
                all.extend(columns.iter().map(|c| column(c)));
                if let Some(time) = time {
                    all.push(GraphColumn {
                        name: (*time).into(),
                        dtype: Dtype::Time,
                        stype: Stype::Timestamp,
                    });
                }
                GraphTable {
                    name: (*name).into(),
                    columns: all,
                    key: vec![(*key).into()],
                    time_column: time.map(Into::into),
                    end_time_column: None,
                }
            })
            .collect(),
        links: links
            .iter()
            .map(|l| {
                let (from, to) = l.split_once("->").unwrap();
                let (from, to) = (at(from), at(to));
                GraphLink::one(from.table, from.column, to.table, to.column)
            })
            .collect(),
        ..SchemaGraph::default()
    }
}

/// A path as text: each link's column, `^` walked up and `v` down.
fn text(path: &JoinPath) -> String {
    path.steps
        .iter()
        .map(|s| {
            let (column, _) = s.link.single().unwrap();
            format!(
                "{}{}.{}",
                if s.up { "^" } else { "v" },
                s.link.child,
                column
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn routes(graph: &SchemaGraph, entity: &str, start: &str) -> Vec<String> {
    let planner = Planner::new(graph, &at(entity)).unwrap();
    let goal = match planner.entity() {
        EntityPlan::Values(name) => name.clone(),
        _ => at(entity).table,
    };
    planner.routes(start, &goal).iter().map(text).collect()
}

/// Countries, customers and their cards, merchants and transactions;
/// promotions by country, and sales linked to promotions through a bridge.
fn shop() -> SchemaGraph {
    shape(
        &[
            ("countries", "country_id", None, &["name"]),
            ("customers", "customer_id", None, &["country_id", "city"]),
            ("cards", "card_id", Some("at"), &["customer_id", "city"]),
            ("merchants", "merchant_id", None, &["country_id"]),
            (
                "transactions",
                "tx_id",
                Some("at"),
                &["customer_id", "merchant_id", "amount"],
            ),
            ("promotions", "promotion_id", Some("at"), &["country_id"]),
            ("sales", "sale_id", Some("at"), &["amount", "status"]),
            (
                "sale_promotions",
                "sp_id",
                Some("at"),
                &["sale_id", "promotion_id"],
            ),
        ],
        &[
            "customers.country_id->countries.country_id",
            "cards.customer_id->customers.customer_id",
            "merchants.country_id->countries.country_id",
            "transactions.customer_id->customers.customer_id",
            "transactions.merchant_id->merchants.merchant_id",
            "promotions.country_id->countries.country_id",
            "sale_promotions.sale_id->sales.sale_id",
            "sale_promotions.promotion_id->promotions.promotion_id",
        ],
    )
}

fn found(paths: &[&str]) -> Vec<String> {
    paths.iter().map(|p| (*p).to_owned()).collect()
}

#[test]
fn upward_routes_come_first_the_shorter_first() {
    assert_eq!(
        routes(&shop(), "countries.country_id", "transactions"),
        found(&[
            "^transactions.customer_id ^customers.country_id",
            "^transactions.merchant_id ^merchants.country_id",
        ])
    );
}

#[test]
fn a_shared_parent_and_a_hub_are_one_turn_the_nearer_first() {
    assert_eq!(
        routes(&shop(), "cards.card_id", "transactions"),
        found(&[
            "^transactions.customer_id vcards.customer_id",
            "^transactions.merchant_id ^merchants.country_id vcustomers.country_id \
                 vcards.customer_id",
        ])
    );
}

#[test]
fn a_bridge_is_followed_down_then_up_either_way() {
    assert_eq!(
        routes(&shop(), "promotions.promotion_id", "sales"),
        found(&["vsale_promotions.sale_id ^sale_promotions.promotion_id"])
    );
    assert_eq!(
        routes(&shop(), "sales.sale_id", "promotions"),
        found(&["vsale_promotions.promotion_id ^sale_promotions.sale_id"])
    );
}

#[test]
fn a_child_of_a_table_a_bridge_links_is_reached_down_up_and_down() {
    let bridged = shape(
        &[
            ("sales", "sale_id", Some("at"), &["amount"]),
            (
                "sale_promotions",
                "sp_id",
                None,
                &["sale_id", "promotion_id"],
            ),
            ("promotions", "promotion_id", None, &["name"]),
            ("notes", "note_id", None, &["promotion_id"]),
        ],
        &[
            "sale_promotions.sale_id->sales.sale_id",
            "sale_promotions.promotion_id->promotions.promotion_id",
            "notes.promotion_id->promotions.promotion_id",
        ],
    );
    assert_eq!(
        routes(&bridged, "notes.note_id", "sales"),
        found(&["vsale_promotions.sale_id ^sale_promotions.promotion_id vnotes.promotion_id"])
    );
}

#[test]
fn the_values_of_a_column_past_a_shared_parent_turn_twice() {
    assert_eq!(
        routes(&shop(), "cards.city", "transactions"),
        found(&[
            "^transactions.customer_id vcards.customer_id ^cards.city",
            "^transactions.merchant_id ^merchants.country_id vcustomers.country_id \
                 vcards.customer_id ^cards.city",
        ])
    );
}

#[test]
fn links_as_short_tie_by_their_columns_whatever_their_names() {
    let roles = shape(
        &[
            ("users", "user_id", None, &["name"]),
            ("profiles", "user_id", None, &["city"]),
            (
                "events",
                "event_id",
                Some("at"),
                &["k01", "k00", "user_id", "amount"],
            ),
        ],
        &[
            "events.k01->users.user_id",
            "events.user_id->users.user_id",
            "events.k00->users.user_id",
            "profiles.user_id->users.user_id",
        ],
    );
    assert_eq!(
        routes(&roles, "users.user_id", "events"),
        found(&["^events.k00", "^events.k01", "^events.user_id"])
    );
    // `profiles` extends `users`, one to one: reached down its link.
    assert_eq!(
        routes(&roles, "profiles.user_id", "events"),
        found(&[
            "^events.k00 vprofiles.user_id",
            "^events.k01 vprofiles.user_id",
            "^events.user_id vprofiles.user_id",
        ])
    );
}

#[test]
fn a_table_of_values_is_passed_as_one_step_up() {
    let mut values = shape(
        &[
            ("regions", "region_id", None, &["name"]),
            ("shops", "shop_id", None, &["city", "region_id"]),
            ("facts", "fact_id", Some("at"), &["city", "amount"]),
        ],
        &[
            "shops.region_id->regions.region_id",
            "facts.city->shops.city",
        ],
    );
    values.value_tables = vec![SchemaValueTable {
        name: names::value_table("shops", "city"),
        key: "city".into(),
        columns: vec![at("facts.city"), at("shops.city")],
    }];
    assert_eq!(
        routes(&values, "regions.region_id", "facts"),
        found(&["^facts.city vshops.city ^shops.region_id"])
    );
    let planner = Planner::new(&values, &at("regions.region_id")).unwrap();
    let paths = planner.routes("facts", "regions");
    assert_eq!(paths[0].steps_len(), 2);
    assert!(paths[0].steps[0].through_values);
    assert_eq!(
        routes(&values, "shops.city", "facts"),
        found(&["^facts.city"])
    );
}

#[test]
fn the_upward_path_a_refusal_names_is_the_shortest_however_long() {
    let planner = Planner::new(&shop(), &at("countries.country_id")).unwrap();
    assert_eq!(
        planner.up_path("cards", "countries"),
        ["cards", "customers", "countries"]
    );
    assert!(planner.up_path("countries", "cards").is_empty());
}

/// The hop from `start` to `end`, each `table.column`.
fn hop(start: &str, end: &str) -> JoinHop {
    let side = |name: &str| {
        let column = at(name);
        HopKey {
            table: column.table,
            columns: vec![column.column],
        }
    };
    JoinHop {
        start: side(start),
        end: side(end),
    }
}

/// A route written as hops is read without a search into the very path the
/// search finds for that route, its directions, tables of values and keyed
/// steps included: a chain, a bridge, a link from a table to itself, a
/// route starting from the table of a column's values, and a step down to
/// a table keyed by its link.
///
/// Assumptions:
/// - Each route is one the search finds between its two tables.
/// - `profiles` is keyed by its link to `users`, one row per user.
#[test]
fn a_written_route_is_the_path_the_search_finds_for_it() {
    let managers = shape(
        &[("employees", "employee_id", Some("at"), &["manager_id"])],
        &["employees.manager_id->employees.employee_id"],
    );
    let extended = shape(
        &[
            ("users", "user_id", None, &["name"]),
            ("profiles", "user_id", None, &["city"]),
            ("events", "event_id", Some("at"), &["user_id", "amount"]),
        ],
        &[
            "events.user_id->users.user_id",
            "profiles.user_id->users.user_id",
        ],
    );
    let city = names::value_table("customers", "city");
    let cases = [
        (
            shop(),
            "countries.country_id",
            "transactions",
            "countries".to_owned(),
            vec![
                hop("countries.country_id", "customers.country_id"),
                hop("customers.customer_id", "transactions.customer_id"),
            ],
        ),
        (
            shop(),
            "promotions.promotion_id",
            "sales",
            "promotions".to_owned(),
            vec![
                hop("promotions.promotion_id", "sale_promotions.promotion_id"),
                hop("sale_promotions.sale_id", "sales.sale_id"),
            ],
        ),
        (
            managers,
            "employees.employee_id",
            "employees",
            "employees".to_owned(),
            vec![hop("employees.employee_id", "employees.manager_id")],
        ),
        (
            shop(),
            "customers.city",
            "transactions",
            city.clone(),
            vec![
                hop(&format!("{city}.city"), "customers.city"),
                hop("customers.customer_id", "transactions.customer_id"),
            ],
        ),
        (
            extended,
            "profiles.user_id",
            "events",
            "profiles".to_owned(),
            vec![
                hop("profiles.user_id", "users.user_id"),
                hop("users.user_id", "events.user_id"),
            ],
        ),
    ];
    for (graph, entity, start, goal, hops) in cases {
        let planner = Planner::new(&graph, &at(entity)).unwrap();
        let searched = planner
            .routes(start, &goal)
            .into_iter()
            .find(|path| path.hops() == hops)
            .unwrap_or_else(|| panic!("no route of {start} to {goal} is {hops:?}"));
        assert_eq!(planner.path(&hops).unwrap(), searched, "{entity}");
    }
}

/// Hops that are no link of the schema, or no hop at all, are refused.
///
/// Assumptions:
/// - No link joins `countries.country_id` and `transactions.customer_id`.
#[test]
fn hops_that_are_no_link_are_refused() {
    let planner = Planner::new(&shop(), &at("countries.country_id")).unwrap();
    let skipped = [hop("countries.country_id", "transactions.customer_id")];
    assert!(planner.path(&skipped).is_err());
    assert!(planner.path(&[]).is_err());
}

/// The routes a refusal lists are every route the search finds from the
/// table to the key's, of every kind, the kinds in their order, each as
/// hops from the key's side.
///
/// Assumptions:
/// - Customers reach countries up their own link, or down to their
///   transactions and up through merchants; no other route exists.
#[test]
fn candidates_are_every_route_of_every_kind_as_hops() {
    let planner = Planner::new(&shop(), &at("countries.country_id")).unwrap();
    assert_eq!(
        planner.candidates("countries", "customers"),
        [
            vec![hop("countries.country_id", "customers.country_id")],
            vec![
                hop("countries.country_id", "merchants.country_id"),
                hop("merchants.merchant_id", "transactions.merchant_id"),
                hop("transactions.customer_id", "customers.customer_id"),
            ],
        ]
    );
}
