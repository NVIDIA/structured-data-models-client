// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The routes the planner finds stay as they were for every pair of tables
//! that had one before routes down, up and down again were searched
//! (step 5, commit 1): over schemas holding every shape the generated
//! suite grows and the running schema of `data-model-design.md`, for each
//! entity a query may name (a key, a link, the values of a column), each
//! pair (start, goal) keeps its paths in their order and how the named
//! link was used. A pair no route reached before may now be reached, by
//! routes down, up and down alone.
//!
//! [`BEFORE`] is a digest of every pair reached before and its routes; the
//! pairs reached now by a route of a kind searched before must give it.

use std::collections::BTreeMap;

use sdm_contract::graph::{GraphColumn, GraphLink, GraphTable, SchemaGraph};
use sdm_contract::ops::{ColumnRef, Dtype, Stype};
use sdm_contract::plan::{EntityPlan, JoinPath};
use sdm_plan::Planner;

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
/// column, and the values of a column of the first table holding a `city`
/// and of the last.
fn entities(graph: &SchemaGraph) -> Vec<String> {
    let first = &graph.tables[0];
    let mut out = vec![format!("{}.{}", first.name, first.key[0])];
    let cities: Vec<&str> = graph
        .tables
        .iter()
        .filter(|t| t.column("city").is_some())
        .map(|t| t.name.as_str())
        .collect();
    for table in [cities.first(), cities.last()].into_iter().flatten() {
        out.push(format!("{table}.city"));
    }
    for link in &graph.links {
        out.push(format!("{}.{}", link.child, link.child_columns[0]));
    }
    out
}

/// Each (schema, entity, start, goal) and the routes found, as text.
fn found() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (name, graph) in [("grown", grown()), ("running", running())] {
        for entity in entities(&graph) {
            let planner = Planner::new(&graph, &at(&entity)).unwrap();
            let goals: Vec<String> = match planner.entity() {
                EntityPlan::Values(table) => vec![table.clone()],
                _ => graph.tables.iter().map(|t| t.name.clone()).collect(),
            };
            for start in &graph.tables {
                for goal in &goals {
                    let (paths, followed) = planner.routes(&start.name, goal);
                    let paths: Vec<String> = paths.iter().map(text).collect();
                    out.insert(
                        format!("{name} | {entity} | {} -> {goal}", start.name),
                        format!("{followed:?} | {}", paths.join(" ; ")),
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
const BEFORE: (usize, u64) = (4373, 0xe0f9f5a635f00e30);

#[test]
fn every_pair_reached_before_is_reached_as_before() {
    let now = found();
    // Every pair reached now by some route of a kind searched before.
    let mut lines = String::new();
    let mut count = 0;
    let mut newly = 0;
    for (pair, routes) in &now {
        let (_, paths) = routes.split_once(" | ").unwrap();
        if paths.is_empty() {
            continue;
        }
        if down_up_down(paths) {
            newly += 1;
            continue;
        }
        count += 1;
        lines.push_str(&format!("{pair} => {routes}\n"));
    }
    assert_eq!((count, digest(&lines)), BEFORE);
    // Some pair no route reached before is reached now.
    assert!(newly > 0);
}
