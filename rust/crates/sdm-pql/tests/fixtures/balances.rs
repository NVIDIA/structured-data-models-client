// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A schema with a key of one date column, and a link to it.

use sdm_pql::schema::SchemaDefinition;

use crate::fixtures::{link, table};

/// Accounts; balances keyed by the date `snapshot`, also their time, and
/// linked to their account; events linked to a balance by their own
/// `snapshot`. The balances' key is marked a value where `key_is_value`.
pub fn schema(key_is_value: bool) -> SchemaDefinition {
    let id = |name| (name, "int", "ID");
    let snapshot = ("snapshot", "date", "timestamp");
    let mut balances = table(
        "snapshot",
        Some("snapshot"),
        &[
            snapshot,
            id("account_id"),
            ("balance", "float", "numerical"),
        ],
    );
    balances.key_is_value = key_is_value;
    SchemaDefinition {
        tables: vec![
            (
                "accounts".into(),
                table(
                    "account_id",
                    None,
                    &[id("account_id"), ("segment", "string", "categorical")],
                ),
            ),
            ("balances".into(), balances),
            (
                "events".into(),
                table(
                    "event_id",
                    Some("happened_at"),
                    &[
                        id("event_id"),
                        snapshot,
                        ("amount", "float", "numerical"),
                        ("happened_at", "time", "timestamp"),
                    ],
                ),
            ),
        ],
        links: vec![
            link("balances.account_id", "accounts.account_id"),
            link("events.snapshot", "balances.snapshot"),
        ],
        left_out: vec![],
    }
}
