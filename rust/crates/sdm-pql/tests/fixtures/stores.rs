// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A schema with a key of several columns and links to it by pairs.

use sdm_pql::schema::SchemaDefinition;

use crate::fixtures::{link, table};

/// Stores; budgets keyed `(StoreKey, Month)`, dated by the month and linked
/// to their store; sales and undated visits linked to a budget by pairs;
/// notes keyed by those pairs, declared `(Month, StoreKey)`, one a budget;
/// dated stock keyed `(StoreKey, Day, Bin)`, the day a whole number and the
/// bin text, linked to its store by `StoreKey` alone.
pub fn schema() -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let month = ("Month", "time", "timestamp");
    SchemaDefinition {
        tables: vec![
            (
                "Stores".into(),
                table(
                    "StoreKey",
                    None,
                    &[id("StoreKey"), ("Region", "string", "categorical")],
                ),
            ),
            (
                "Budget".into(),
                table(
                    "(StoreKey, Month)",
                    Some("Month"),
                    &[id("StoreKey"), month, ("Target", "float", "numerical")],
                ),
            ),
            (
                "Sales".into(),
                table(
                    "SaleKey",
                    Some("SoldAt"),
                    &[
                        id("SaleKey"),
                        id("StoreKey"),
                        month,
                        ("Amount", "float", "numerical"),
                        ("SoldAt", "time", "timestamp"),
                    ],
                ),
            ),
            (
                "Visits".into(),
                table("VisitKey", None, &[id("VisitKey"), id("StoreKey"), month]),
            ),
            (
                "Notes".into(),
                table(
                    "(Month, StoreKey)",
                    None,
                    &[month, id("StoreKey"), ("Tone", "string", "categorical")],
                ),
            ),
            (
                "Stock".into(),
                table(
                    "(StoreKey, Day, Bin)",
                    Some("At"),
                    &[
                        id("StoreKey"),
                        id("Day"),
                        ("Bin", "string", "ID"),
                        ("Units", "float", "numerical"),
                        ("At", "time", "timestamp"),
                    ],
                ),
            ),
        ],
        links: vec![
            link("Budget.StoreKey", "Stores.StoreKey"),
            link("Sales.(StoreKey, Month)", "Budget.(StoreKey, Month)"),
            link("Visits.StoreKey", "Stores.StoreKey"),
            link("Visits.(StoreKey, Month)", "Budget.(StoreKey, Month)"),
            link("Notes.(StoreKey, Month)", "Budget.(StoreKey, Month)"),
            link("Stock.StoreKey", "Stores.StoreKey"),
        ],
        left_out: vec![],
    }
}
