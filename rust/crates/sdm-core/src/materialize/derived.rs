// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The run's derived times (`sdm_schema::derive`): each table whose time
//! is read through links, from whole numbers written `YYYYMMDD`, or from
//! its key, read whole once, given its hidden time column, and held for the
//! run (a frame graph's tables are given it as the graph is prepared). Every
//! later request on the table is answered from those rows by the in-memory
//! fallback, so a source of any kind, one of the caller's own that answers
//! only `scan` included, is asked only for columns it holds, and with no
//! filter on the time.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array};
use arrow_schema::{Field, Schema};
use sdm_contract::CoreError;
use sdm_engine::graph::{Graph, Table};
use sdm_schema::derive::Derived;

use super::{Times, named, rows_of_table};
use crate::run::{Asker, internal};

/// `rows`, the rows of `derived`'s table, with its hidden time column
/// appended as the column it is read from holds it: the table's own, or
/// the column of the row its links lead up to, null where a link is null
/// or names no row. `parent` gives a table's rows.
pub(crate) fn with_raw_time(
    derived: &Derived,
    rows: &RecordBatch,
    parent: &dyn Fn(&str) -> Result<RecordBatch, CoreError>,
) -> Result<RecordBatch, CoreError> {
    let mut values: ArrayRef = match derived.steps.first() {
        None => Arc::clone(named(rows, &derived.read)?),
        Some(step) => Arc::clone(named(rows, &step.link)?),
    };
    for (at, step) in derived.steps.iter().enumerate() {
        let next = derived
            .steps
            .get(at + 1)
            .map_or(derived.read.as_str(), |s| s.link.as_str());
        let read = parent(&step.parent)?;
        let keys = named(&read, &step.parent_column)?;
        let found = named(&read, next)?;
        // The link's values as the parent's key type, to compare by value.
        let asked = arrow_cast::cast(&values, keys.data_type())
            .map_err(|_| internal("a time path's link does not read as its parent's key"))?;
        let converter =
            arrow_row::RowConverter::new(vec![arrow_row::SortField::new(keys.data_type().clone())])
                .map_err(|_| internal("keys could not be compared"))?;
        let parent_rows = converter
            .convert_columns(std::slice::from_ref(keys))
            .map_err(|_| internal("keys could not be compared"))?;
        let asked_rows = converter
            .convert_columns(std::slice::from_ref(&asked))
            .map_err(|_| internal("keys could not be compared"))?;
        let mut row_of: BTreeMap<arrow_row::Row<'_>, u32> = BTreeMap::new();
        for row in 0..keys.len() {
            if keys.is_valid(row) {
                row_of
                    .entry(parent_rows.row(row))
                    .or_insert(u32::try_from(row).unwrap_or(u32::MAX));
            }
        }
        let indices = UInt32Array::from(
            (0..asked.len())
                .map(|row| {
                    asked
                        .is_valid(row)
                        .then(|| row_of.get(&asked_rows.row(row)).copied())
                        .flatten()
                })
                .collect::<Vec<_>>(),
        );
        values = arrow_select::take::take(found.as_ref(), &indices, None)
            .map_err(|_| internal("a time read through a link could not be taken"))?;
    }
    let mut fields: Vec<Field> = rows
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields.push(Field::new(
        &derived.column,
        values.data_type().clone(),
        true,
    ));
    let mut columns = rows.columns().to_vec();
    columns.push(values);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|_| internal("a derived time does not align with its rows"))
}

/// Each table of `derived` read whole from the run's provider, given its
/// hidden time column read as a time, and held for the run.
pub(crate) async fn hold(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    derived: &[Derived],
) -> Result<(), CoreError> {
    for one in derived {
        let table = table(graph, &one.table)?;
        let own: Vec<String> = table
            .columns
            .iter()
            .filter(|c| c.name != one.column)
            .map(|c| c.name.clone())
            .collect();
        let rows = rows_of_table(asker, times, table, &own).await?;
        let mut parents: BTreeMap<String, RecordBatch> = BTreeMap::new();
        for step in &one.steps {
            let parent = self::table(graph, &step.parent)?;
            let columns: Vec<String> = parent
                .columns
                .iter()
                .filter(|c| !sdm_contract::names::is_reserved(&c.name))
                .map(|c| c.name.clone())
                .collect();
            parents.insert(
                step.parent.clone(),
                rows_of_table(asker, times, parent, &columns).await?,
            );
        }
        let raw = with_raw_time(one, &rows, &|name| {
            parents
                .get(name)
                .cloned()
                .ok_or_else(|| internal("a time path's table was not read"))
        })?;
        let read = times.read(asker, table, raw)?;
        asker.hold(table.source.clone(), read);
    }
    Ok(())
}

fn table<'g>(graph: &'g Graph, name: &str) -> Result<&'g Table, CoreError> {
    graph
        .table(name)
        .ok_or_else(|| internal("a derived time's table is not the graph's"))
}
