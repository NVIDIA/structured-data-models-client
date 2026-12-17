// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the crate's tests share: tables and links to build a schema of,
//! and the routes between its tables as a test states them.

use sdm_pql::ast::JoinHop;
use sdm_pql::schema::{Column, ColumnKey, Link, SchemaDefinition, TableDefinition};
use sdm_pql::types::{Dtype, Stype};
use sdm_pql::{Reached, Routes};

/// A table keyed by `key`, timed by `time`, of columns `(name, dtype,
/// stype)` as the type names spell them.
pub fn table(key: &str, time: Option<&str>, cols: &[(&str, &str, &str)]) -> TableDefinition {
    TableDefinition {
        cols: cols
            .iter()
            .map(|(name, dtype, stype)| Column {
                name: (*name).into(),
                dtype: Dtype::parse(dtype).unwrap(),
                stype: Stype::parse(stype).unwrap(),
            })
            .collect(),
        pkey: Some(key.into()),
        time_col: time.map(str::to_owned),
        end_time_col: None,
        values_of: None,
    }
}

/// The link from `from` to `to`, each `table.column`.
pub fn link(from: &str, to: &str) -> Link {
    let column = |name: &str| {
        let (table, column) = name.split_once('.').unwrap();
        ColumnKey::new(table, column)
    };
    Link {
        from: column(from),
        to: column(to),
    }
}

/// Routes as a test states them: a column is read where one link leads up to
/// its table; the candidates, and a window's table for its hops, are the test's.
pub struct Stated<'a> {
    pub schema: &'a SchemaDefinition,
    pub candidates: Vec<Vec<JoinHop>>,
    pub window: fn(&[JoinHop]) -> Option<String>,
}

impl<'a> Stated<'a> {
    /// Routes listing no candidates, whose windows count the aggregated
    /// table's rows.
    pub fn new(schema: &'a SchemaDefinition) -> Self {
        Stated {
            schema,
            candidates: Vec::new(),
            window: |_| None,
        }
    }
}

impl Routes for Stated<'_> {
    fn candidates(&self, _: &str, _: &str) -> Vec<Vec<JoinHop>> {
        self.candidates.clone()
    }

    fn window_rows(&self, hops: &[JoinHop]) -> Option<String> {
        (self.window)(hops)
    }

    fn up_path(&self, _: &str, _: &str) -> Vec<String> {
        Vec::new()
    }

    fn most_links(&self) -> usize {
        1
    }

    fn reference(&self, home: &str, table: &str) -> Reached {
        let up = self
            .schema
            .links
            .iter()
            .any(|l| l.from.table_name == home && l.to.table_name == table);
        if up { Reached::Read } else { Reached::Missing }
    }
}
