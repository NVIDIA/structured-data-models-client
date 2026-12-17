// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes the planner finds stay as they were for every pair of tables
//! that had one before routes down, up and down again were searched
//! (step 5, commit 1): over every fixture schema the tests have (one
//! holding every shape the generated suite grows, the running schema of
//! `data-model-design.md`, and the schemas the PQL tests share), for each
//! entity a query may name (a key, a link, the values of a column), each
//! pair (start, goal) keeps its paths in their order. A pair no route
//! reached before may now be reached, by
//! routes down, up and down alone. It lives beside the PQL tests, whose
//! schemas are completed by `sdm-schema`, which the planner's own crate
//! does not reach.
//!
//! [`BEFORE`] is a digest of every pair reached before and its routes; the
//! pairs reached now by a route of a kind searched before must give it.

use std::collections::BTreeMap;

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, JoinPath};
use sdm_contract::pql::HopKey;
use sdm_plan::Planner;

#[expect(dead_code, reason = "the schemas alone are read here")]
mod pql_support;

fn at(text: &str) -> ColumnRef {
    let (table, column) = text.split_once('.').unwrap();
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// A schema of `tables`, each `(name, key, columns)`, every table timed,
/// and `links`, `child.column->parent.column`.
fn shape(tables: &[(&str, &str, &[&str])], links: &[&str]) -> SchemaGraph {
    let column = |name: &str| GraphColumn {
        name: name.into(),
        dtype: if name == "city" {
            Dtype::String
        } else {
            Dtype::Int
        },
        stype: if name == "city" {
            Stype::Categorical
        } else {
            Stype::Id
        },
    };
    SchemaGraph {
        tables: tables
            .iter()
            .map(|(name, key, columns)| {
                let mut all = vec![column(key)];
                all.extend(columns.iter().map(|c| column(c)));
                all.push(GraphColumn {
                    name: "at".into(),
                    dtype: Dtype::Time,
                    stype: Stype::Timestamp,
                });
                GraphTable {
                    name: (*name).into(),
                    columns: all,
                    key: vec![(*key).into()],
                    time_column: Some("at".into()),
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

/// Every shape the generated suite grows, in one schema: a chain with a
/// diamond and a self link, a hub, role links, a snowflake, a bridge with
/// a child of the table it links, a shared parent, a child of the facts,
/// and two turns through listings.
fn grown() -> SchemaGraph {
    shape(
        &[
            ("countries", "countries_id", &["city"]),
            ("p2", "p2_id", &["countries_id", "city"]),
            ("p1", "p1_id", &["p2_id", "prev_p1_id", "city"]),
            ("q1", "q1_id", &["p2_id"]),
            ("d0s", "d0s_id", &["city"]),
            ("d0", "d0_id", &["d0s_id", "city"]),
            ("facts", "fid", &["p1_id", "ship_p1_id", "q1_id", "d0_id"]),
            ("promos", "promos_id", &["countries_id"]),
            ("facts_promos", "link_id", &["fid", "promos_id"]),
            ("promo_notes", "promo_notes_id", &["promos_id"]),
            ("cards", "cards_id", &["p2_id", "countries_id"]),
            ("returns", "returns_id", &["fid"]),
            ("brands", "brands_id", &["countries_id"]),
            ("listings", "listings_id", &["p2_id", "brands_id"]),
        ],
        &[
            "p2.countries_id->countries.countries_id",
            "p1.p2_id->p2.p2_id",
            "p1.prev_p1_id->p1.p1_id",
            "q1.p2_id->p2.p2_id",
            "d0.d0s_id->d0s.d0s_id",
            "facts.p1_id->p1.p1_id",
            "facts.ship_p1_id->p1.p1_id",
            "facts.q1_id->q1.q1_id",
            "facts.d0_id->d0.d0_id",
            "promos.countries_id->countries.countries_id",
            "facts_promos.fid->facts.fid",
            "facts_promos.promos_id->promos.promos_id",
            "promo_notes.promos_id->promos.promos_id",
            "cards.p2_id->p2.p2_id",
            "cards.countries_id->countries.countries_id",
            "returns.fid->facts.fid",
            "brands.countries_id->countries.countries_id",
            "listings.p2_id->p2.p2_id",
            "listings.brands_id->brands.brands_id",
        ],
    )
}

/// The running schema of `data-model-design.md`, section 1.
fn running() -> SchemaGraph {
    shape(
        &[
            ("regions", "region_id", &["city"]),
            ("stores", "store_id", &["region_id", "city"]),
            (
                "customers",
                "customer_id",
                &["region_id", "referred_by", "city"],
            ),
            ("products", "product_id", &["city"]),
            ("dates", "date_id", &[]),
            (
                "orders",
                "order_id",
                &["customer_id", "store_id", "order_date_id", "ship_date_id"],
            ),
            ("order_items", "item_id", &["order_id", "product_id"]),
            ("promotions", "promotion_id", &["city"]),
            ("order_promotions", "op_id", &["order_id", "promotion_id"]),
        ],
        &[
            "stores.region_id->regions.region_id",
            "customers.region_id->regions.region_id",
            "customers.referred_by->customers.customer_id",
            "orders.customer_id->customers.customer_id",
            "orders.store_id->stores.store_id",
            "orders.order_date_id->dates.date_id",
            "orders.ship_date_id->dates.date_id",
            "order_items.order_id->orders.order_id",
            "order_items.product_id->products.product_id",
            "order_promotions.order_id->orders.order_id",
            "order_promotions.promotion_id->promotions.promotion_id",
        ],
    )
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

/// The entities a query may name of `graph`: a table's key (the routes
/// between two tables are the same whichever key is named), each link's
/// column, and the values of a column of the first table holding one that
/// is neither its key, a link's nor its time, and of the last.
fn entities(graph: &SchemaGraph) -> Vec<String> {
    let first = &graph.tables[0];
    let mut out = vec![format!("{}.{}", first.name, first.key[0])];
    let valued: Vec<String> = graph
        .tables
        .iter()
        .filter_map(|t| {
            let column = t.columns.iter().find(|c| {
                !t.key.contains(&c.name)
                    && t.time_column.as_ref() != Some(&c.name)
                    && !graph
                        .links
                        .iter()
                        .any(|l| l.child == t.name && l.child_columns.contains(&c.name))
                    && !sdm_contract::names::is_reserved(&c.name)
            })?;
            Some(format!("{}.{}", t.name, column.name))
        })
        .collect();
    for column in [valued.first(), valued.last()].into_iter().flatten() {
        out.push(column.clone());
    }
    for link in &graph.links {
        out.push(format!("{}.{}", link.child, link.child_columns[0]));
    }
    out.dedup();
    out
}

/// Every fixture schema, by name.
fn schemas() -> Vec<(String, SchemaGraph)> {
    let mut out = vec![
        ("grown".to_owned(), grown()),
        ("running".to_owned(), running()),
    ];
    for at in 1..=7 {
        let name = format!("schema-{at}");
        out.push((name.clone(), pql_support::schema(&name)));
    }
    out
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

/// The routes from `start` to `goal` of the first kind the search lists,
/// in its order, each read back from its hops.
fn first_kind(planner: &Planner, start: &str, goal: &str) -> Vec<JoinPath> {
    let paths: Vec<JoinPath> = planner
        .candidates(goal, start)
        .iter()
        .map(|hops| planner.path(hops).unwrap())
        .collect();
    let first = paths.first().map(kind);
    paths
        .into_iter()
        .take_while(|path| Some(kind(path)) == first)
        .collect()
}

/// Each (schema, entity, start, goal) and the routes found, as text; an
/// entity no plan is made for, as such.
fn found() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (name, graph) in schemas() {
        for entity in entities(&graph) {
            let ColumnRef { table, column } = at(&entity);
            let planner = Planner::new(
                &graph,
                &HopKey {
                    table,
                    columns: vec![column],
                },
            );
            let goals: Vec<String> = match planner.entity() {
                EntityPlan::Values(table) => vec![table.clone()],
                _ => graph.tables.iter().map(|t| t.name.clone()).collect(),
            };
            for start in &graph.tables {
                for goal in &goals {
                    let paths: Vec<String> = first_kind(&planner, &start.name, goal)
                        .iter()
                        .map(text)
                        .collect();
                    out.insert(
                        format!("{name} | {entity} | {} -> {goal}", start.name),
                        paths.join(" ; "),
                    );
                }
            }
        }
    }
    out
}

/// Whether every path of `paths`, as [`text`] writes them, walks links
/// down, then up, then down.
fn down_up_down(paths: &str) -> bool {
    paths.split(" ; ").all(|path| {
        let mut runs: Vec<bool> = path.split(' ').map(|s| s.starts_with('^')).collect();
        runs.dedup();
        runs == [false, true, false]
    })
}

/// A 64-bit FNV-1a digest of `text`: stable across builds and platforms.
fn digest(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The pairs reached before routes down, up and down were searched, with
/// their routes, as (how many, [`digest`] of their lines): read at the
/// commit before, as this test's failure prints them there.
/// Retaken when owner decision D1 dropped the rule that put a link named
/// like its key first: routes as short now tie by their columns alone.
/// Retaken when the named link went: a link column now names the table of
/// its values, and every other entity's pairs read as before.
const BEFORE: (usize, u64) = (728, 0xda57_c6cf_68e7_22af);

#[test]
fn every_pair_reached_before_is_reached_as_before() {
    let now = found();
    // Every pair reached now by some route of a kind searched before.
    let mut lines = String::new();
    let mut count = 0;
    let mut newly = 0;
    for (pair, paths) in &now {
        if paths == "unplanned" {
            // An entity no plan is made for stays so.
            count += 1;
            lines.push_str(&format!("{pair} => {paths}\n"));
            continue;
        }
        if paths.is_empty() {
            continue;
        }
        if down_up_down(paths) {
            newly += 1;
            continue;
        }
        count += 1;
        lines.push_str(&format!("{pair} => {paths}\n"));
    }
    assert_eq!((count, digest(&lines)), BEFORE);
    // Some pair no route reached before is reached now.
    assert!(newly > 0);
}
