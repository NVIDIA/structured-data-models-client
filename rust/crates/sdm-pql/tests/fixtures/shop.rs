// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A shop whose order lines are grouped across tables: by their customers,
//! by the promotions their orders had, and by regions reached two ways.

use sdm_pql::Routes;
use sdm_pql::ast::JoinHop;
use sdm_pql::schema::SchemaDefinition;

use crate::fixtures::{key, link, table};

/// Customers, with a gender, an age, a unique email and a region; their
/// dated orders, each with a shipping region; the dated order lines, with
/// an amount, a channel and a unique code; promotions, joined to orders by
/// a bridge where an order has any number; regions; and dated visits of
/// customers, which have no key.
pub fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let mut customers = table(
        "customer_id",
        None,
        &[
            id("customer_id"),
            ("gender", "string", "categorical"),
            ("age", "int", "numerical"),
            ("email", "string", "ID"),
            id("region_id"),
        ],
    );
    customers.unique_cols = vec!["email".into()];
    let mut lines = table(
        "line_id",
        Some("sold"),
        &[
            id("line_id"),
            id("order_id"),
            ("amount", "float", "numerical"),
            ("channel", "string", "categorical"),
            ("code", "string", "ID"),
            ("sold", "time", "timestamp"),
        ],
    );
    lines.unique_cols = vec!["code".into()];
    let mut visits = table(
        "customer_id",
        Some("at"),
        &[id("customer_id"), ("at", "time", "timestamp")],
    );
    visits.key.clear();
    SchemaDefinition {
        tables: vec![
            ("customers".into(), customers),
            (
                "orders".into(),
                table(
                    "order_id",
                    Some("placed"),
                    &[
                        id("order_id"),
                        id("customer_id"),
                        id("ship_region"),
                        ("placed", "time", "timestamp"),
                    ],
                ),
            ),
            ("order_lines".into(), lines),
            (
                "order_promotions".into(),
                table(
                    "link_id",
                    None,
                    &[id("link_id"), id("order_id"), id("promotion_id")],
                ),
            ),
            (
                "promotions".into(),
                table(
                    "promotion_id",
                    None,
                    &[id("promotion_id"), ("name", "string", "categorical")],
                ),
            ),
            (
                "regions".into(),
                table(
                    "region_id",
                    None,
                    &[id("region_id"), ("label", "string", "categorical")],
                ),
            ),
            ("visits".into(), visits),
        ],
        links: vec![
            link("orders.customer_id", "customers.customer_id"),
            link("customers.region_id", "regions.region_id"),
            link("orders.ship_region", "regions.region_id"),
            link("order_lines.order_id", "orders.order_id"),
            link("order_promotions.order_id", "orders.order_id"),
            link("order_promotions.promotion_id", "promotions.promotion_id"),
            link("visits.customer_id", "customers.customer_id"),
        ],
        left_out: vec![],
    }
}

/// The routes from order lines the caller lists, as its planner finds them:
/// one to customers, to the promotions' bridge and to promotions, two to
/// regions.
pub struct Routed;

impl Routes for Routed {
    fn candidates(&self, home: &str, table: &str) -> Vec<Vec<JoinHop>> {
        let hop = |start: &str, end: &str| JoinHop {
            start: key(start),
            end: key(end),
        };
        let to_orders = hop("order_lines.order_id", "orders.order_id");
        let to_customers = hop("orders.customer_id", "customers.customer_id");
        match (home, table) {
            ("order_lines", "customers") => vec![vec![to_orders, to_customers]],
            ("order_lines", "order_promotions") => vec![vec![
                to_orders,
                hop("orders.order_id", "order_promotions.order_id"),
            ]],
            ("order_lines", "promotions") => vec![vec![
                to_orders,
                hop("orders.order_id", "order_promotions.order_id"),
                hop("order_promotions.promotion_id", "promotions.promotion_id"),
            ]],
            ("order_lines", "regions") => vec![
                vec![
                    to_orders.clone(),
                    to_customers,
                    hop("customers.region_id", "regions.region_id"),
                ],
                vec![to_orders, hop("orders.ship_region", "regions.region_id")],
            ],
            _ => Vec::new(),
        }
    }

    fn most_links(&self) -> usize {
        6
    }
}
