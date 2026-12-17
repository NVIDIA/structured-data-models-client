// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the crate's tests share: tables and links to build a schema of,
//! and the routes between its tables as a test states them.

use sdm_pql::Routes;
use sdm_pql::ast::JoinHop;
use sdm_pql::schema::{Column, ColumnKey, Link, TableDefinition};
use sdm_pql::types::{Dtype, Stype};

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

/// Routes as a test states them: the candidates, and a window's table for
/// its hops, are the test's.
pub struct Stated {
    pub candidates: Vec<Vec<JoinHop>>,
    pub window: fn(&[JoinHop]) -> Option<String>,
}

impl Stated {
    /// Routes listing no candidates, whose windows count the aggregated
    /// table's rows.
    pub fn new() -> Self {
        Stated {
            candidates: Vec::new(),
            window: |_| None,
        }
    }
}

impl Routes for Stated {
    fn candidates(&self, _: &str, _: &str) -> Vec<Vec<JoinHop>> {
        self.candidates.clone()
    }

    fn window_rows(&self, hops: &[JoinHop]) -> Option<String> {
        (self.window)(hops)
    }

    fn most_links(&self) -> usize {
        1
    }
}
