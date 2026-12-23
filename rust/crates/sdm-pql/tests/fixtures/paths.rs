// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the tests of written paths share: columns and hops by name, a table
//! of values joined in, and a query resolved, its joins and refusals read.

use sdm_pql::ast::{HopKey, JoinHop, Kind, NodeRef};
use sdm_pql::dates::Reader;
use sdm_pql::schema::{Column, ColumnKey, SchemaDefinition, TableDefinition};
use sdm_pql::types::Stype;
use sdm_pql::validator::values::ValueTable;
use sdm_pql::{Mode, Permits, Resolved, Resolving, Routes, ValidatedQuery, parse, resolve};

use crate::fixtures::{key, link};

/// How the tests read a date literal.
pub const READER: Reader = Reader {
    year: Some(2026),
    pads_year: false,
};

/// `table.column` as a column.
pub fn column(name: &str) -> ColumnKey {
    let (table, column) = name.split_once('.').unwrap();
    ColumnKey::new(table, column)
}

/// The hop from `start` to `end`, each `table.column` or `table.(a, b)`.
pub fn hop(start: &str, end: &str) -> JoinHop {
    JoinHop {
        start: key(start),
        end: key(end),
    }
}

/// `schema` with the table of `entity`'s values joined in, `entity` one
/// column or several (`t.(a, b)`), named, keyed in the order written and
/// linked as the caller joins one; and that table, predicted for.
pub fn with_values(schema: &SchemaDefinition, entity: &str) -> (SchemaDefinition, ValueTable) {
    let held = if entity.contains(".(") {
        key(entity)
    } else {
        HopKey::column(&column(entity))
    };
    let hex = |text: &str| text.bytes().map(|b| format!("{b:02x}")).collect::<String>();
    let parts: Vec<String> = held.columns.iter().map(|c| hex(c)).collect();
    let name = format!("__kumo_values_{}_{}", hex(&held.table), parts.join("_"));
    let table = schema.table(&held.table).unwrap();
    let cols = held
        .columns
        .iter()
        .map(|name| Column {
            name: name.clone(),
            stype: Stype::Id,
            dtype: table.cols.iter().find(|c| c.name == *name).unwrap().dtype,
        })
        .collect();
    let values = ValueTable {
        name: name.clone(),
        key: held.columns.clone(),
        columns: held.column_keys(),
        entity: Some(held.clone()),
    };
    let mut joined = schema.clone();
    joined.tables.push((
        name,
        TableDefinition {
            cols,
            key: held.columns.clone(),
            key_is_value: false,
            unique_cols: Vec::new(),
            time_col: None,
            later_time_cols: Vec::new(),
            end_time_col: None,
            values_of: held.column_keys().last().cloned(),
        },
    ));
    joined
        .links
        .push(link(entity, &values.hop_key().to_string()));
    (joined, values)
}

/// `text` parsed and resolved for training against `joined`, the caller's
/// `schema` with `tables` joined in.
pub fn resolved(
    text: &str,
    schema: &SchemaDefinition,
    joined: &SchemaDefinition,
    tables: Vec<ValueTable>,
    routes: &dyn Routes,
) -> Resolved {
    let training = (Mode::Training, Permits::default());
    resolved_for(text, schema, joined, tables, routes, training)
}

/// [`resolved`] for `mode`, with what the model `permits`.
pub fn resolved_for(
    text: &str,
    schema: &SchemaDefinition,
    joined: &SchemaDefinition,
    tables: Vec<ValueTable>,
    routes: &dyn Routes,
    (mode, permits): (Mode, Permits),
) -> Resolved {
    let parsed = parse(text, mode, READER).outcome.unwrap();
    let resolving = Resolving {
        schema,
        joined,
        tables,
        routes,
    };
    resolve(parsed, resolving, mode, permits)
}

/// The query `text` resolved to; panics with its errors where refused.
pub fn accepted(resolved: Resolved, text: &str) -> ValidatedQuery {
    match resolved {
        Resolved::Accepted(validated) => validated,
        Resolved::Refused(response) => panic!("{text} was refused: {:?}", response.errors),
    }
}

/// A refusal's code, message, and the columns its span starts and ends
/// at, all on row 1.
pub type Refusal = (&'static str, String, Option<(usize, usize)>);

/// What `text` was refused with; panics where it was accepted.
pub fn refusals(resolved: Resolved, text: &str) -> Vec<Refusal> {
    let Resolved::Refused(response) = resolved else {
        panic!("{text} was accepted");
    };
    response
        .errors
        .into_iter()
        .map(|e| {
            let span = e.span.map(|s| {
                assert_eq!((s.start_row, s.end_row), (1, 1), "{text}");
                (s.start_col, s.end_col)
            });
            (e.code, e.message, span)
        })
        .collect()
}

/// The keys and the hops of `node`, a join.
pub fn join_of(node: &NodeRef) -> (HopKey, HopKey, Vec<JoinHop>) {
    match &node.borrow().kind {
        Kind::Join {
            lhs_key,
            rhs_key,
            hops,
            ..
        } => (lhs_key.clone(), rhs_key.clone(), hops.clone()),
        _ => panic!("not a join"),
    }
}
