// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Customers' orders, with a column of each kind an aggregation reads.

use sdm_pql::schema::SchemaDefinition;

use crate::fixtures::{link, table};

/// Customers; their dated orders, with a text category, a text ID, a
/// boolean, a date, free text, a category and an ID held as integers, an ID
/// held as a float, a float and an integer amount, a list, a text ID
/// declared unique, and an integer declared unique, which returns link to;
/// the orders' dated lines, with a text category, a text ID and a boolean.
pub fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let time = ("t", "time", "timestamp");
    let mut orders = table(
        "order_id",
        Some("t"),
        &[
            id("order_id"),
            id("cid"),
            ("cat", "string", "categorical"),
            ("code", "string", "ID"),
            ("flag", "bool", "categorical"),
            ("ship", "date", "timestamp"),
            ("note", "string", "text"),
            ("rating", "int", "categorical"),
            ("store", "int", "ID"),
            ("number", "int", "numerical"),
            ("ref", "float", "ID"),
            ("amount", "float", "numerical"),
            ("qty", "int", "numerical"),
            ("tags", "stringlist", "multicategorical"),
            ("serial", "string", "ID"),
            time,
        ],
    );
    orders.unique_cols = vec!["number".into(), "serial".into()];
    SchemaDefinition {
        tables: vec![
            ("customers".into(), table("cid", None, &[id("cid")])),
            ("orders".into(), orders),
            (
                "lines".into(),
                table(
                    "line_id",
                    Some("t"),
                    &[
                        id("line_id"),
                        id("order_id"),
                        ("kind", "string", "categorical"),
                        ("sku", "string", "ID"),
                        ("gift", "bool", "categorical"),
                        time,
                    ],
                ),
            ),
            (
                "returns".into(),
                table(
                    "return_id",
                    Some("t"),
                    &[id("return_id"), id("order_number"), time],
                ),
            ),
        ],
        links: vec![
            link("orders.cid", "customers.cid"),
            link("lines.order_id", "orders.order_id"),
            link("returns.order_number", "orders.number"),
        ],
        left_out: vec![],
    }
}
