// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes the planner lists between two tables, in the order the rules
//! that need no data put them (`routes-in-any-direction.md`): up only
//! first, then down, then one turn, then two, then down, up and down;
//! within a kind fewest steps, then fewest role links, then by link
//! columns; never the schema's order. And the paths a join's hops make.

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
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

/// `table.column` as `FOR EACH` names it.
fn entity_key(text: &str) -> HopKey {
    let ColumnRef { table, column } = at(text);
    HopKey {
        table,
        columns: vec![column],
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
                    later_time_columns: Vec::new(),
                    unique_columns: Vec::new(),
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

/// The kind of `path` as the planner ranks route kinds: up, down, one
/// turn, two turns, then down, up and down; a pass through a table of
/// values one step up.
fn kind(path: &JoinPath) -> u8 {
    let mut runs = path.step_directions();
    runs.dedup();
    match runs.as_slice() {
        [] | [true] => 0,
        [false] => 1,
        [true, false] | [false, true] => 2,
        [true, false, true] => 3,
        _ => 4,
    }
}

/// The routes of the first kind a refusal lists from `start` to the
/// entity's table, each read back from its hops.
fn routes(graph: &SchemaGraph, entity: &str, start: &str) -> Vec<String> {
    let planner = Planner::new(graph, &entity_key(entity));
    let goal = match planner.entity() {
        EntityPlan::Values(name) => name.clone(),
        _ => at(entity).table,
    };
    let paths: Vec<JoinPath> = planner
        .candidates(&goal, start)
        .iter()
        .map(|hops| planner.path(hops).unwrap())
        .collect();
    let first = paths.first().map(kind);
    paths
        .iter()
        .take_while(|path| Some(kind(path)) == first)
        .map(text)
        .collect()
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

/// A route written as hops is one the search lists, read without a search
/// into its path, its directions, tables of values and keyed steps
/// included: a chain, a bridge, a link from a table to itself, a route
/// starting from the table of a column's values, and a step down to a
/// table keyed by its link.
///
/// Assumptions:
/// - Each route is one the search finds between its two tables.
/// - `profiles` is keyed by its link to `users`, one row per user.
/// - The expected paths are the ones the search itself made for these
///   routes before it stopped handing paths out.
#[test]
fn a_written_route_is_a_candidate_and_reads_into_its_path() {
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
    // Each step as (walked up, keyed).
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
            "^transactions.customer_id ^customers.country_id",
            vec![(true, false), (true, false)],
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
            "vsale_promotions.sale_id ^sale_promotions.promotion_id",
            vec![(false, false), (true, false)],
        ),
        (
            managers,
            "employees.employee_id",
            "employees",
            "employees".to_owned(),
            vec![hop("employees.employee_id", "employees.manager_id")],
            "^employees.manager_id",
            vec![(true, false)],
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
            "^transactions.customer_id ^customers.city",
            vec![(true, false), (true, false)],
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
            "^events.user_id vprofiles.user_id",
            vec![(true, false), (false, true)],
        ),
    ];
    for (graph, entity, start, goal, hops, walked, steps) in cases {
        let planner = Planner::new(&graph, &entity_key(entity));
        assert!(
            planner.candidates(&goal, start).contains(&hops),
            "no route of {start} to {goal} is {hops:?}"
        );
        let path = planner.path(&hops).unwrap();
        assert_eq!(text(&path), walked, "{entity}");
        assert_eq!(
            path.steps
                .iter()
                .map(|s| (s.up, s.keyed))
                .collect::<Vec<_>>(),
            steps,
            "{entity}"
        );
    }
}

/// Hops that are no link of the schema, or no hop at all, are refused.
///
/// Assumptions:
/// - No link joins `countries.country_id` and `transactions.customer_id`.
#[test]
fn hops_that_are_no_link_are_refused() {
    let planner = Planner::new(&shop(), &entity_key("countries.country_id"));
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
    let planner = Planner::new(&shop(), &entity_key("countries.country_id"));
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

/// A column join's hops are read from the table the column is read on:
/// a foreign key up to its key, a link down to a table keyed by it, and a
/// chain of both, each hop one link.
///
/// Assumptions:
/// - `profiles` is keyed by its link to `users`, one row per user.
#[test]
fn a_column_s_hops_are_read_from_the_table_it_is_read_on() {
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
    let planner = Planner::new(&extended, &entity_key("users.user_id"));
    let cases = [
        (
            vec![hop("events.user_id", "users.user_id")],
            ("events", "users"),
            "^events.user_id",
            vec![false],
        ),
        (
            vec![hop("users.user_id", "profiles.user_id")],
            ("users", "profiles"),
            "vprofiles.user_id",
            vec![true],
        ),
        (
            vec![
                hop("events.user_id", "users.user_id"),
                hop("users.user_id", "profiles.user_id"),
            ],
            ("events", "profiles"),
            "^events.user_id vprofiles.user_id",
            vec![false, true],
        ),
    ];
    for (hops, (start, goal), walked, keyed) in cases {
        let path = planner.read_path(&hops).unwrap();
        assert_eq!((path.start.as_str(), path.goal.as_str()), (start, goal));
        assert_eq!(text(&path), walked);
        assert_eq!(
            path.steps.iter().map(|s| s.keyed).collect::<Vec<_>>(),
            keyed
        );
    }
}

/// A column join's hop down to a table not keyed by the link, which
/// reaches many rows, is the core's own fault.
///
/// Assumptions:
/// - `transactions.customer_id` is not the transactions' key.
#[test]
fn a_column_s_hop_to_many_rows_is_refused() {
    let planner = Planner::new(&shop(), &entity_key("customers.customer_id"));
    let down = [hop("customers.customer_id", "transactions.customer_id")];
    assert!(planner.read_path(&down).is_err());
}

/// The part of a path between two of its tables is walked from the first
/// named to the other, either way along the path; none for a table off it.
///
/// Assumptions:
/// - The path runs from transactions up to customers and up to countries.
#[test]
fn a_segment_is_walked_from_the_table_it_starts_at() {
    let planner = Planner::new(&shop(), &entity_key("countries.country_id"));
    let path = planner
        .path(&[
            hop("countries.country_id", "customers.country_id"),
            hop("customers.customer_id", "transactions.customer_id"),
        ])
        .unwrap();
    let walked = |from: &str, to: &str| planner.segment(&path, from, to).map(|s| text(&s));
    assert_eq!(
        walked("transactions", "customers").as_deref(),
        Some("^transactions.customer_id")
    );
    assert_eq!(
        walked("countries", "transactions").as_deref(),
        Some("vcustomers.country_id vtransactions.customer_id")
    );
    assert_eq!(walked("transactions", "merchants"), None);
}

/// A group across tables joins the graph as the table of its combinations
/// and its membership table: an aggregation of the summed table follows
/// its rows down to their membership rows, then up to the group; each part
/// keeps its path from the summed table, none for a column of its own.
///
/// Assumptions:
/// - The group counts sales, by their promotions' country through the
///   bridge, and by their own status, in that order.
#[test]
fn a_group_counts_the_summed_rows_down_its_membership_table_then_up() {
    let mut planner = Planner::for_group(&shop());
    let hops = planner
        .join_group(
            "sales",
            &[
                (
                    at("promotions.country_id"),
                    vec![
                        hop("sales.sale_id", "sale_promotions.sale_id"),
                        hop("sale_promotions.promotion_id", "promotions.promotion_id"),
                    ],
                ),
                (at("sales.status"), Vec::new()),
            ],
        )
        .unwrap();
    let parts = [
        ("promotions".to_owned(), "country_id".to_owned()),
        ("sales".to_owned(), "status".to_owned()),
    ];
    let (groups, members) = (names::group_table(&parts), names::member_table(&parts));
    assert_eq!(planner.entity(), &EntityPlan::Group(groups.clone()));
    let path = planner.path(&hops).unwrap();
    assert_eq!(
        (path.start.as_str(), path.goal.as_str()),
        ("sales", groups.as_str())
    );
    assert_eq!(
        text(&path),
        format!(
            "v{members}.{} ^{members}.{}",
            names::MEMBER_ROW,
            names::MEMBER_GROUP
        )
    );
    let [table] = planner.tables() else {
        panic!("{:?}", planner.tables())
    };
    assert_eq!(table.key, ["country_id", "status"]);
    let group = table.group.as_ref().unwrap();
    assert_eq!(
        group.paths.iter().map(text).collect::<Vec<_>>(),
        ["vsale_promotions.sale_id ^sale_promotions.promotion_id", ""]
    );
}
