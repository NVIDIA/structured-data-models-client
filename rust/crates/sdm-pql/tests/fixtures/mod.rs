// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the crate's tests share: tables and links to build a schema of,
//! and the routes between its tables as a test states them.

use sdm_pql::Routes;
use sdm_pql::ast::{HopKey, JoinHop};
use sdm_pql::schema::{Column, Link, TableDefinition};
use sdm_pql::types::{Dtype, Stype};

/// The columns `text` names: `a`, or `(a, b)` for several.
fn columns(text: &str) -> Vec<String> {
    match text.strip_prefix('(').and_then(|t| t.strip_suffix(')')) {
        Some(several) => several.split(", ").map(str::to_owned).collect(),
        None => vec![text.to_owned()],
    }
}

/// `table.column`, or `table.(a, b)`, as a key.
pub fn key(name: &str) -> HopKey {
    let (table, written) = name.split_once('.').unwrap();
    HopKey {
        table: table.to_owned(),
        columns: columns(written),
    }
}

/// A table keyed by `key`, `a` or `(a, b)`, timed by `time`, of columns
/// `(name, dtype, stype)` as the type names spell them.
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
        key: columns(key),
        key_is_value: false,
        unique_cols: Vec::new(),
        time_col: time.map(str::to_owned),
        later_time_cols: Vec::new(),
        end_time_col: None,
        values_of: None,
    }
}

/// The link from `from` to `to`, each `table.column` or `table.(a, b)`,
/// paired in the order written.
pub fn link(from: &str, to: &str) -> Link {
    Link {
        from: key(from),
        to: key(to),
    }
}

/// Routes as a test states them: the candidates are the test's.
pub struct Stated {
    pub candidates: Vec<Vec<JoinHop>>,
}

impl Stated {
    /// Routes listing no candidates.
    pub fn new() -> Self {
        Stated {
            candidates: Vec::new(),
        }
    }
}

impl Routes for Stated {
    fn candidates(&self, _: &str, _: &str) -> Vec<Vec<JoinHop>> {
        self.candidates.clone()
    }

    fn most_links(&self) -> usize {
        1
    }
}
