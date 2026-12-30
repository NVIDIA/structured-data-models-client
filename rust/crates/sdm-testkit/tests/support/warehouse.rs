// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The warehouses a read the core sends is planned for, each given its
// namespace as a source given its schema is, read as text: nothing is run.

use sdm_contract::data::DataRequest;
use sdm_host::kit::{Dialect, SqlChoice};
use sdm_testkit::sql_source::SqlSource;

/// A warehouse a read is planned for, given its namespace, as a source
/// given its schema is: its dialect, the namespace's parts and the quote its
/// identifiers are written in.
pub struct Warehouse {
    pub dialect: &'static str,
    namespace: &'static [&'static str],
    quote: char,
}

impl Warehouse {
    /// Postgres given the schema `shop`, Snowflake `DB.SHOP` and Databricks
    /// `cat.shop`.
    pub const ALL: [Warehouse; 3] = [
        Warehouse {
            dialect: "postgres",
            namespace: &["shop"],
            quote: '"',
        },
        Warehouse {
            dialect: "snowflake",
            namespace: &["DB", "SHOP"],
            quote: '"',
        },
        Warehouse {
            dialect: "databricks",
            namespace: &["cat", "shop"],
            quote: '`',
        },
    ];

    /// `name` as the warehouse quotes it.
    pub fn quoted(&self, name: &str) -> String {
        format!("{q}{name}{q}", q = self.quote)
    }

    /// The namespace's parts, quoted, each followed by a dot.
    pub fn under(&self) -> String {
        self.namespace
            .iter()
            .map(|p| self.quoted(p) + ".")
            .collect()
    }

    /// Each of `tables` that `text` names outside the namespace.
    pub fn outside<'t>(&self, text: &str, tables: &[&'t str]) -> Vec<&'t str> {
        let under = self.under();
        tables
            .iter()
            .copied()
            .filter(|table| {
                let table = self.quoted(table);
                text.matches(&table).count() != text.matches(&format!("{under}{table}")).count()
            })
            .collect()
    }

    /// The text of the statements `read` is planned as, or the refusal's
    /// message.
    pub fn planned(&self, read: &DataRequest) -> Result<String, String> {
        let source = SqlSource::new(SqlChoice {
            timestamp_encoding: None,
            dialect: Dialect::new(self.dialect),
            namespace: self
                .namespace
                .iter()
                .map(|p| Some((*p).to_owned()))
                .collect(),
            view: None,
        })
        .unwrap();
        source
            .plan(read)
            .map(|plan| plan.statements.iter().map(|s| s.text.clone()).collect())
            .map_err(|error| error.message)
    }
}
