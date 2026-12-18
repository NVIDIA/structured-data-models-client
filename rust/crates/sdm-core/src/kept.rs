// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The rows a run keeps of a table of a source whose primary key holds a
//! value in more than one row, as its schema counted: the first row the
//! source returns of a key is kept for the run; a lookup of that key is
//! given the same row, and every other row of the key is dropped wherever
//! a read returns it, as frames drop them. Each read of such a table asks
//! every one of its columns, so the row kept answers any later lookup and
//! a row is told from it by all its values. A table whose schema counts no
//! repeat, or holds no count, is read as it was.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, UInt32Array};
use arrow_row::{RowConverter, SortField};
use arrow_schema::{DataType, Field, Schema};
use sdm_contract::CoreError;
use sdm_contract::data::{DataRequest, Relation};
use sdm_contract::names::{BATCH_COLUMN, MATCHES_COLUMN};

use sdm_contract::Scalar;
use sdm_contract::graph::FoldedKey;
use sdm_contract::ops::SourceDescription;

use crate::run::{ArrowData, Asker, internal};

/// Each table of `description`, read from a source, whose schema counts
/// rows repeating its key, kept to one row a key for the run: a key of one
/// column, or of several folded into one, but not a key of a date (`folds`
/// names those folded alone), nor a table whose time the run derives
/// (`derived`). Every other table is read as it was.
pub(crate) fn keep_first_of(
    asker: &Asker,
    description: &SourceDescription,
    folds: &[FoldedKey],
    derived: &[String],
) {
    for table in &description.tables {
        let repeats = match table.duplicate_keys {
            Some(Scalar::UInt64(repeats)) => repeats,
            _ => 0,
        };
        let [key] = table.primary_key.as_slice() else {
            continue;
        };
        let date = folds
            .iter()
            .any(|fold| fold.table == table.name && &fold.column == key && fold.parts.len() == 1)
            || table
                .columns
                .iter()
                .any(|c| &c.name == key && sdm_schema::fold::folds_alone(c.dtype));
        if repeats == 0 || date || derived.contains(&table.name) {
            continue;
        }
        asker.keep_first(
            table.source.clone(),
            Repeated::new(
                table.name.clone(),
                key.clone(),
                table.columns.iter().map(|c| c.name.clone()).collect(),
                repeats,
            ),
        );
    }
}

/// The reads that give rows of a table by its key, and so keep one a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Read {
    /// A sample of entities; the core keeps one row a key at each anchor
    /// itself.
    Sample,
    /// One row a seed, by the key: given its key's kept row, counted as one
    /// row.
    Lookup,
    /// The rows linked to each seed: the row kept of a key once a seed.
    Neighbors,
    /// Rows of the table: the row kept of a key once.
    Scan,
}

impl Read {
    /// The read `request` is, and the columns it asks, where it reads rows
    /// of a table by its key.
    pub(crate) fn of(request: &DataRequest) -> Option<(Read, &Relation, &[String])> {
        Some(match request {
            DataRequest::SampleEntities { table, columns, .. } => (Read::Sample, table, columns),
            DataRequest::Lookup { table, columns, .. } => (Read::Lookup, table, columns),
            DataRequest::Neighbors { table, columns, .. } => (Read::Neighbors, table, columns),
            DataRequest::Scan { table, columns, .. } => (Read::Scan, table, columns),
            _ => return None,
        })
    }
}

/// `request` asking every one of `columns` too, after its own.
pub(crate) fn widened(mut request: DataRequest, columns: &[String]) -> DataRequest {
    if let DataRequest::SampleEntities { columns: asked, .. }
    | DataRequest::Lookup { columns: asked, .. }
    | DataRequest::Neighbors { columns: asked, .. }
    | DataRequest::Scan { columns: asked, .. } = &mut request
    {
        for column in columns {
            if !asked.contains(column) {
                asked.push(column.clone());
            }
        }
    }
    request
}

/// A table of a source whose key repeats, and the row kept of each key the
/// run has read.
pub(crate) struct Repeated {
    /// The table's name, as the warning names it.
    pub table: String,
    pub key: String,
    /// Every column of the table a read may ask.
    pub columns: Vec<String>,
    /// The rows the schema counted as repeating a key.
    pub repeats: u64,
    /// Whether the run has said the rows it drops of the table.
    pub said: bool,
    kept: Vec<RecordBatch>,
    at: BTreeMap<Vec<u8>, (usize, usize)>,
    /// The row kept of each key, its columns as compared ([`Repeated::compared`]).
    compared: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The types the columns are compared as: those the first read gave.
    types: Option<Vec<DataType>>,
}

impl Repeated {
    pub(crate) fn new(table: String, key: String, columns: Vec<String>, repeats: u64) -> Repeated {
        Repeated {
            table,
            key,
            columns,
            repeats,
            said: false,
            kept: Vec::new(),
            at: BTreeMap::new(),
            compared: BTreeMap::new(),
            types: None,
        }
    }

    /// The bytes the rows kept hold.
    pub(crate) fn bytes(&self) -> u64 {
        let compared = self.compared.iter().fold(0u64, |bytes, (key, row)| {
            bytes.saturating_add((key.len() + row.len()) as u64)
        });
        self.kept.iter().fold(compared, |bytes, batch| {
            bytes.saturating_add(crate::memory::batch_bytes(batch).unwrap_or(u64::MAX))
        })
    }

    /// `data`, a page of `read` asked with every column of the table, as the
    /// run reads it: a lookup's row of a key kept before given that row;
    /// any other read's row of such a key left out unless it is that row,
    /// which may belong to another seed; each other row kept as its key's
    /// first; and, where `read` takes a key once, each row of a key `seen`
    /// already holds left out. With only the columns `asked` and those the
    /// read adds of its own.
    pub(crate) fn keep(
        &mut self,
        read: Read,
        data: ArrowData,
        asked: &[String],
        seen: &mut BTreeSet<(i64, Vec<u8>)>,
    ) -> Result<ArrowData, CoreError> {
        let unread = || internal("a read of a table whose key repeats does not hold its columns");
        let batch = arrow_select::concat::concat_batches(&data.schema, &data.batches)
            .map_err(|_| internal("a read's pages do not make one batch"))?;
        let schema = batch.schema();
        let at = |name: &str| schema.index_of(name).map_err(|_| unread());
        let keys = encoded(batch.column(at(&self.key)?))?;
        let groups: Option<Vec<i64>> = match read {
            Read::Neighbors => Some(integers(batch.column(at(BATCH_COLUMN)?))?),
            Read::Scan => Some(vec![0; batch.num_rows()]),
            Read::Sample | Read::Lookup => None,
        };
        let own: Vec<usize> = self
            .columns
            .iter()
            .map(|c| at(c))
            .collect::<Result<_, _>>()?;
        let compared = self.compared(&batch, &own)?;
        // Each row given: from the answer, or the row kept of its key.
        let mut given: Vec<(usize, Option<(usize, usize)>)> = Vec::with_capacity(keys.len());
        let mut new_rows: Vec<u32> = Vec::new();
        for (row, key) in keys.into_iter().enumerate() {
            let Some(key) = key else {
                given.push((row, None));
                continue;
            };
            // Another row of a key kept before, read for a seed that is no
            // lookup of the key: left out, never given the row kept, which
            // may belong to another seed.
            if read != Read::Lookup
                && self
                    .compared
                    .get(&key)
                    .is_some_and(|kept| *kept != compared[row])
            {
                continue;
            }
            if let Some(groups) = &groups
                && !seen.insert((groups[row], key.clone()))
            {
                continue;
            }
            match self.at.get(&key) {
                Some(&kept) => given.push((row, Some(kept))),
                None => {
                    self.compared.insert(key.clone(), compared[row].clone());
                    let place = (self.kept.len(), new_rows.len());
                    new_rows.push(u32::try_from(row).map_err(|_| internal("too many rows"))?);
                    self.at.insert(key, place);
                    given.push((row, None));
                }
            }
        }
        if !new_rows.is_empty() {
            let indices: Vec<usize> = self
                .columns
                .iter()
                .map(|c| at(c))
                .collect::<Result<_, _>>()?;
            let taken = arrow_select::take::take_record_batch(
                &batch
                    .project(&indices)
                    .map_err(|_| internal("a read's columns do not project"))?,
                &UInt32Array::from(new_rows),
            )
            .map_err(|_| internal("a read's rows cannot be kept"))?;
            self.kept.push(taken);
        }
        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        for (index, field) in schema.fields().iter().enumerate() {
            let name = field.name().as_str();
            let own = self.columns.iter().position(|c| c == name);
            if own.is_some() && !asked.iter().any(|c| c == name) {
                continue;
            }
            let answer = batch.column(index);
            let column = match own {
                Some(kept_at) => self.given(answer, kept_at, &given)?,
                None => {
                    let rows = UInt32Array::from(
                        given
                            .iter()
                            .map(|(row, _)| u32::try_from(*row).unwrap_or(u32::MAX))
                            .collect::<Vec<_>>(),
                    );
                    let taken = arrow_select::take::take(answer, &rows, None)
                        .map_err(|_| internal("a read's rows cannot be taken"))?;
                    if read == Read::Lookup && name == MATCHES_COLUMN {
                        one_each(&taken)?
                    } else {
                        taken
                    }
                }
            };
            fields.push(Field::clone(field));
            columns.push(column);
        }
        let out_schema = Arc::new(Schema::new(fields));
        let out = RecordBatch::try_new(Arc::clone(&out_schema), columns)
            .map_err(|_| internal("a read's rows do not make a batch"))?;
        let received = Arc::new(Schema::new(
            out_schema
                .fields()
                .iter()
                .map(|field| {
                    data.received
                        .field_with_name(field.name())
                        .map_or_else(|_| Field::clone(field), Clone::clone)
                })
                .collect::<Vec<_>>(),
        ));
        Ok(ArrowData {
            schema: out_schema,
            batches: vec![out],
            received,
        })
    }

    /// Each row of `batch`'s own columns, at `own`, as bytes equal where
    /// the rows' values are: each column read as the first read gave it.
    fn compared(&mut self, batch: &RecordBatch, own: &[usize]) -> Result<Vec<Vec<u8>>, CoreError> {
        let types = self
            .types
            .get_or_insert_with(|| {
                own.iter()
                    .map(|&at| batch.column(at).data_type().clone())
                    .collect()
            })
            .clone();
        let columns = own
            .iter()
            .zip(&types)
            .map(|(&at, dtype)| {
                let column = batch.column(at);
                if column.data_type() == dtype {
                    Ok(Arc::clone(column))
                } else {
                    arrow_cast::cast(column, dtype)
                        .map_err(|_| internal("a row read does not read as the row kept"))
                }
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let converter = RowConverter::new(types.into_iter().map(SortField::new).collect())
            .map_err(|_| internal("a row cannot be compared"))?;
        let rows = converter
            .convert_columns(&columns)
            .map_err(|_| internal("a row cannot be compared"))?;
        Ok((0..batch.num_rows())
            .map(|at| rows.row(at).as_ref().to_vec())
            .collect())
    }

    /// The column at `kept_at` of the table, each row as `given` says: from
    /// `answer`, or from the row kept of its key.
    fn given(
        &self,
        answer: &ArrayRef,
        kept_at: usize,
        given: &[(usize, Option<(usize, usize)>)],
    ) -> Result<ArrayRef, CoreError> {
        let mut sources: Vec<ArrayRef> = vec![Arc::clone(answer)];
        for batch in &self.kept {
            let column = batch.column(kept_at);
            sources.push(if column.data_type() == answer.data_type() {
                Arc::clone(column)
            } else {
                arrow_cast::cast(column, answer.data_type())
                    .map_err(|_| internal("a row kept does not read as its table's"))?
            });
        }
        let picks: Vec<(usize, usize)> = given
            .iter()
            .map(|(row, kept)| match kept {
                Some((batch, at)) => (batch + 1, *at),
                None => (0, *row),
            })
            .collect();
        let arrays: Vec<&dyn Array> = sources.iter().map(|a| a.as_ref()).collect();
        arrow_select::interleave::interleave(&arrays, &picks)
            .map_err(|_| internal("a row kept does not read as its table's"))
    }
}

/// Each value of `key` as bytes that compare as the values do; none for a
/// row with no key.
fn encoded(key: &ArrayRef) -> Result<Vec<Option<Vec<u8>>>, CoreError> {
    let converter = RowConverter::new(vec![SortField::new(key.data_type().clone())])
        .map_err(|_| internal("a key cannot be compared"))?;
    let rows = converter
        .convert_columns(&[Arc::clone(key)])
        .map_err(|_| internal("a key cannot be compared"))?;
    Ok((0..key.len())
        .map(|at| key.is_valid(at).then(|| rows.row(at).as_ref().to_vec()))
        .collect())
}

fn integers(array: &ArrayRef) -> Result<Vec<i64>, CoreError> {
    let cast = arrow_cast::cast(array, &DataType::Int64)
        .map_err(|_| internal("a read's batch positions are not whole numbers"))?;
    Ok(cast
        .as_primitive::<Int64Type>()
        .iter()
        .map(|v| v.unwrap_or(-1))
        .collect())
}

/// A lookup's counts, each row a key holds counted once.
fn one_each(counts: &ArrayRef) -> Result<ArrayRef, CoreError> {
    let cast = arrow_cast::cast(counts, &DataType::Int64)
        .map_err(|_| internal("a lookup's counts are not whole numbers"))?;
    let one: Int64Array = cast
        .as_primitive::<Int64Type>()
        .iter()
        .map(|count| count.map(|n| n.min(1)))
        .collect();
    arrow_cast::cast(&one, counts.data_type())
        .map_err(|_| internal("a lookup's counts are not whole numbers"))
}
