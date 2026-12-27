// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The rows a run keeps of a table of a source whose primary key holds a
//! value in more than one row, as its schema counted: the first row the
//! source returns of a key is kept for the run; a lookup of that key is
//! given the same row, and every other row of the key is dropped wherever
//! a read returns it, as frames drop them. Each read of such a table asks
//! every one of its columns, so the row kept answers any later lookup and
//! a row is told from it by all its values. A count of every row of such a
//! table is of its rows kept, and a seed read for its first rows is given
//! as many rows kept as it asks. Incomplete composite keys are excluded
//! before checking for repeats. Rows whose time column holds no date
//! are left out too, as frames leave them out ([`Undated`]), but where they
//! are the run's entities' own rows, or the rows the report of a link's
//! unlinked rows counts ([`Asker::with_undated`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, UInt32Array};
use arrow_buffer::NullBuffer;
use arrow_row::{RowConverter, SortField};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use sdm_contract::CoreError;
use sdm_contract::data::{AttachmentId, DataRequest, NeighborLimit, Relation, SEED_BATCH};
use sdm_contract::names::{BATCH_COLUMN, MATCHES_COLUMN};

use sdm_contract::Scalar;
use sdm_contract::graph::FoldedKey;
use sdm_contract::ops::{Dtype, SourceDescription};
use sdm_schema::derive::Derived;

use crate::run::{ArrowData, Asker, internal};

#[derive(Clone)]
pub(crate) struct RequiredKey {
    pub table: String,
    pub parts: Vec<String>,
    pub reported: bool,
}

impl RequiredKey {
    /// Keep complete keys, even if the source returned extra rows. Remove
    /// only columns added for this check, preserving seed and match columns.
    pub(crate) fn complete(
        &self,
        mut data: ArrowData,
        asked: &[String],
    ) -> Result<(ArrowData, bool), CoreError> {
        let mut dropped = false;
        let parts = self
            .parts
            .iter()
            .map(|name| {
                data.schema
                    .index_of(name)
                    .map_err(|_| internal("a read lacks part of its primary key"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let keep: Vec<_> = (0..data.schema.fields().len())
            .filter(|&i| !parts.contains(&i) || asked.contains(data.schema.field(i).name()))
            .collect();
        let project = keep.len() != data.schema.fields().len();
        let invalid = |_| internal("a primary key read could not be projected");
        for batch in &mut data.batches {
            let mut valid = None;
            for &i in &parts {
                let column = batch.column(i);
                let present = match column.data_type() {
                    DataType::Float32 => Some(NullBuffer::from_iter(
                        column
                            .as_primitive::<arrow_array::types::Float32Type>()
                            .iter()
                            .map(|v| v.is_some_and(|x| !x.is_nan())),
                    )),
                    DataType::Float64 => Some(NullBuffer::from_iter(
                        column
                            .as_primitive::<arrow_array::types::Float64Type>()
                            .iter()
                            .map(|v| v.is_some_and(|x| !x.is_nan())),
                    )),
                    _ => column.logical_nulls(),
                };
                valid = NullBuffer::union(valid.as_ref(), present.as_ref());
            }
            if let Some(mask) = valid.filter(|v| v.null_count() > 0) {
                dropped = true;
                *batch =
                    arrow_select::filter::filter_record_batch(batch, &mask.into_inner().into())
                        .map_err(|_| {
                            internal("rows without a primary key could not be excluded")
                        })?;
            }
            if project {
                *batch = batch.project(&keep).map_err(invalid)?;
            }
        }
        if project {
            data.schema = Arc::new(data.schema.project(&keep).map_err(invalid)?);
            data.received = Arc::new(data.received.project(&keep).map_err(invalid)?);
        }
        Ok((data, dropped))
    }
}

/// Each table of `description`, read from a source, whose schema counts
/// rows repeating its key, kept to one row a key for the run: a key of one
/// column, or of several folded into one, but not a key of a date (`folds`
/// names those folded alone). A table whose time the run derives
/// (`derived`) is kept alike, by its own columns: the time is computed on
/// the rows kept. Every other table is read as it was.
pub(crate) fn keep_first_of(
    asker: &Asker,
    description: &SourceDescription,
    folds: &[FoldedKey],
    derived: &[Derived],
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
        if repeats == 0 || date {
            continue;
        }
        let computed: Vec<&str> = derived
            .iter()
            .filter(|clock| clock.table == table.name)
            .map(|clock| clock.column.as_str())
            .collect();
        let (columns, types) = table
            .columns
            .iter()
            .filter(|c| !computed.contains(&c.name.as_str()))
            .map(|c| {
                let saved = c.received.to_arrow();
                // An all-null read may be reported as integers, including
                // SQLite REAL columns. Keep the schema as a fallback.
                let dtype = match c.dtype {
                    Dtype::Float if saved.is_integer() => DataType::Float64,
                    _ => comparison_type(&saved),
                };
                (c.name.clone(), dtype)
            })
            .unzip();
        asker.keep_first(
            table.source.clone(),
            Repeated::new(table.name.clone(), key.clone(), columns, types, repeats),
        );
    }
}

/// A table of a source whose time column may hold no date in some rows:
/// its reads leave such rows out, as frames leave them out of their graph.
pub(crate) struct Undated {
    /// The table's name, as the warning names it.
    pub table: String,
    /// Its time column, as a window names it.
    pub time: String,
    /// The column of its own a row holds no date where it holds no value
    /// of: the time column, or the one the run reads its time off.
    pub column: String,
    /// The rows holding no date, where its schema counted them (keys were
    /// checked) or the run did ([`Asker::count_undated`]); none where not.
    pub rows: Option<u64>,
    /// Whether the run has said the rows it leaves out.
    pub said: bool,
    /// Its rows whose date is too far to hold, where the run found some
    /// ([`Asker::leave_out_far`]): left out as rows with no date are.
    pub far: Option<FarDates>,
}

/// Each value of a date column read as too far to hold or not.
type FarRead = dyn Fn(&ArrayRef) -> Result<Vec<bool>, CoreError> + Send + Sync;

/// How the rows of a table whose date is too far to hold are told apart:
/// each value of its date column read as far or not.
#[derive(Clone)]
pub(crate) struct FarDates(pub Arc<FarRead>);

/// Each table of `description`, read from a source, whose time column may
/// hold no date in some rows ([`Undated`]): every read of a table whose
/// schema counted such rows leaves them out, and each read that can return
/// them of one whose schema did not count them. A count of no rows changes
/// nothing, until the run finds a date too far to hold in it. A time read
/// through links (`derived`), or one the source derives, is read as it
/// was.
pub(crate) fn drop_undated(asker: &Asker, description: &SourceDescription, derived: &[Derived]) {
    for table in &description.tables {
        let Some(time) = &table.time_column else {
            continue;
        };
        // A time the run reads off the table's own column (stored as text,
        // say) has no date where that column holds none.
        let column = match derived.iter().find(|clock| clock.table == table.name) {
            Some(clock) if clock.steps.is_empty() => &clock.read,
            Some(_) => continue,
            None if sdm_contract::names::is_reserved(time) => continue,
            None => time,
        };
        if !table.columns.iter().any(|c| &c.name == column) {
            continue;
        }
        let rows = match &table.null_time_rows {
            Some(Scalar::UInt64(rows)) => Some(*rows),
            _ => None,
        };
        asker.drop_undated(
            table.source.clone(),
            Undated {
                table: table.name.clone(),
                time: time.clone(),
                column: column.clone(),
                rows,
                said: false,
                far: None,
            },
        );
    }
}

/// `data`, a page of a read of a table, without its rows that hold no
/// value of `column`, the column of its own its date is read off, and how
/// many it left out; with that column only where `asked`. Where `column`
/// was not asked, its rows whose date is too far to hold (`far`) are left
/// out too, uncounted: a read asking it reads such a date itself.
pub(crate) fn dated(
    data: ArrowData,
    column: &str,
    asked: &[String],
    far: Option<&FarDates>,
) -> Result<(ArrowData, usize), CoreError> {
    let batch = arrow_select::concat::concat_batches(&data.schema, &data.batches)
        .map_err(|_| internal("a read's pages do not make one batch"))?;
    let at = batch
        .schema()
        .index_of(column)
        .map_err(|_| internal("a read of a table with undated rows does not hold its date"))?;
    let values = batch.column(at);
    let far = match far {
        Some(far) if !asked.iter().any(|c| c == column) => (far.0)(values)?,
        _ => vec![false; batch.num_rows()],
    };
    let dated = arrow_array::BooleanArray::from(
        (0..batch.num_rows())
            .map(|row| values.is_valid(row) && !far[row])
            .collect::<Vec<_>>(),
    );
    let left = values.null_count();
    let mut batch = arrow_select::filter::filter_record_batch(&batch, &dated)
        .map_err(|_| internal("rows with no date could not be left out"))?;
    let mut schema = Arc::clone(&data.received);
    if !asked.iter().any(|c| c == column) {
        let indices: Vec<usize> = (0..batch.num_columns()).filter(|&i| i != at).collect();
        batch = batch
            .project(&indices)
            .map_err(|_| internal("a read's columns do not project"))?;
        schema = Arc::new(Schema::new(
            batch
                .schema()
                .fields()
                .iter()
                .map(|field| {
                    data.received
                        .field_with_name(field.name())
                        .map_or_else(|_| Field::clone(field), Clone::clone)
                })
                .collect::<Vec<_>>(),
        ));
    }
    Ok((
        ArrowData {
            schema: batch.schema(),
            batches: vec![batch],
            received: schema,
        },
        left,
    ))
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
    /// The rows holding no date, where its time column is empty in some
    /// ([`drop_undated`]), said with them.
    pub undated: u64,
    /// Whether the run has said the rows it drops of the table.
    pub said: bool,
    kept: Vec<RecordBatch>,
    at: BTreeMap<Vec<u8>, (usize, usize)>,
    /// The row kept of each key, its columns as compared ([`Repeated::compared`]).
    compared: BTreeMap<Vec<u8>, Vec<u8>>,
    /// The comparison types, stable even if a driver narrows whole numbers.
    types: Vec<DataType>,
}

impl Repeated {
    pub(crate) fn new(
        table: String,
        key: String,
        columns: Vec<String>,
        types: Vec<DataType>,
        repeats: u64,
    ) -> Repeated {
        Repeated {
            table,
            key,
            columns,
            repeats,
            undated: 0,
            said: false,
            kept: Vec::new(),
            at: BTreeMap::new(),
            compared: BTreeMap::new(),
            types,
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
            Read::Neighbors => Some(positions(&batch)?),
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
            let taken = arrow_select::take::take_record_batch(
                &batch
                    .project(&own)
                    .map_err(|_| internal("a read's columns do not project"))?,
                &UInt32Array::from(new_rows),
            )
            .map_err(|_| internal("a read's rows cannot be kept"))?;
            self.kept.push(taken);
        }
        // Select the contributing batches once. A later lookup can return a
        // different duplicate in a type too narrow for the first row kept.
        let mut parts = Vec::new();
        let mut positions = BTreeMap::new();
        let picks: Vec<_> = given
            .iter()
            .map(|&(row, kept)| {
                let (part, index) = kept.map_or((None, row), |(part, i)| (Some(part), i));
                let source = positions.entry(part).or_insert_with(|| {
                    parts.push(part);
                    parts.len() - 1
                });
                (*source, index)
            })
            .collect();
        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        for (index, field) in schema.fields().iter().enumerate() {
            let mut field = Field::clone(field);
            let name = field.name();
            let own = self.columns.iter().position(|c| c == name);
            if own.is_some() && !asked.contains(name) {
                continue;
            }
            let answer = batch.column(index);
            let column = match own {
                Some(kept_at) => {
                    let arrays = parts
                        .iter()
                        .map(|part| {
                            Arc::clone(match part {
                                Some(i) => self.kept[*i].column(kept_at),
                                None => answer,
                            })
                        })
                        .collect();
                    selected_column(&mut field, arrays, &picks)?
                }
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
            fields.push(field);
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
    /// the rows' values are, even across different integer widths.
    fn compared(&mut self, batch: &RecordBatch, own: &[usize]) -> Result<Vec<Vec<u8>>, CoreError> {
        // Compare as read where the first page has values. The preview
        // can be narrower, and discarded duplicates need not fit it.
        if self.kept.is_empty() {
            for (&at, dtype) in own.iter().zip(&mut self.types) {
                let values = batch.column(at);
                if values.logical_null_count() < values.len() {
                    *dtype = comparison_type(values.data_type());
                }
            }
        }
        let columns = own
            .iter()
            .zip(&self.types)
            .map(|(&at, dtype)| {
                let column = batch.column(at);
                if column.data_type() == dtype {
                    Ok(Arc::clone(column))
                } else if column.logical_null_count() == column.len() {
                    Ok(arrow_array::new_null_array(dtype, column.len()))
                } else if column.data_type().is_numeric()
                    && dtype.is_numeric()
                    && comparison_type(column.data_type()) != *dtype
                {
                    crate::discover::cast_number(batch.schema_ref().field(at).name(), column, dtype)
                } else {
                    arrow_cast::cast(column, dtype)
                        .map_err(|_| internal("a row read does not read as the row kept"))
                }
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let converter = RowConverter::new(self.types.iter().cloned().map(SortField::new).collect())
            .map_err(|_| internal("a row cannot be compared"))?;
        let rows = converter
            .convert_columns(&columns)
            .map_err(|_| internal("a row cannot be compared"))?;
        Ok((0..batch.num_rows())
            .map(|at| rows.row(at).as_ref().to_vec())
            .collect())
    }
}

// Arrow row bytes include the integer width. Use one lossless representation
// for comparison only, so a narrow read still finds the original key and row.
fn comparison_type(dtype: &DataType) -> DataType {
    if dtype.is_integer() || matches!(dtype, DataType::Decimal128(_, 0)) {
        DataType::Decimal128(38, 0)
    } else {
        dtype.clone()
    }
}

/// `data`, a count of every row of a table whose schema counted `repeats`
/// rows repeating a key, as the count of its rows kept: one row a key.
pub(crate) fn rows_kept(data: ArrowData, repeats: u64) -> Result<ArrowData, CoreError> {
    let rows = crate::materialize::row_count(&data)?;
    let batch = arrow_select::concat::concat_batches(&data.schema, &data.batches)
        .map_err(|_| internal("a row count does not make one batch"))?;
    let kept = Int64Array::from(vec![
        i64::try_from(rows.saturating_sub(repeats)).map_err(|_| internal("too many rows"))?,
    ]);
    let mut columns = batch.columns().to_vec();
    columns[0] = arrow_cast::cast(&kept, columns[0].data_type())
        .map_err(|_| internal("a row count does not read as its own type"))?;
    let batch = RecordBatch::try_new(batch.schema(), columns)
        .map_err(|_| internal("a row count does not make a batch"))?;
    Ok(ArrowData {
        schema: batch.schema(),
        batches: vec![batch],
        received: data.received,
    })
}

/// A `neighbors` read of each seed's first rows of a table with dropped
/// rows, held to `limit` rows a seed: each seed is given its first
/// `limit` rows kept, and a seed given fewer, a row read dropped, is read
/// again for more, as frames hold no dropped row to count.
pub(crate) struct Limited {
    /// The read widened to include the columns needed to check each row.
    request: DataRequest,
    /// The read's seeds, as attached.
    seeds: ArrowData,
    /// The most rows a seed is given.
    limit: u64,
    /// The rows a seed was asked in the last read.
    asked: u64,
    /// The rows kept of each read.
    parts: Vec<RecordBatch>,
    /// Each seed's rows given, by its batch position: `(part, row)`, in
    /// the source's order.
    given: BTreeMap<i64, Vec<(usize, usize)>>,
    /// The seeds whose last read returned every row asked yet kept fewer
    /// than `limit`, each with the rows kept.
    short: BTreeMap<i64, u64>,
}

impl Limited {
    /// The seeds of a `neighbors` read held to a number of rows a seed.
    pub(crate) fn seeds_named(request: &DataRequest) -> Option<AttachmentId> {
        match request {
            DataRequest::Neighbors {
                per_seed: Some(NeighborLimit::Unsigned(_)),
                seeds,
                ..
            } => Some(seeds.attachment),
            _ => None,
        }
    }

    /// `request` held to a number of rows a seed, `seeds` its seeds as
    /// attached; none for any other read.
    pub(crate) fn new(request: &DataRequest, seeds: ArrowData) -> Option<Limited> {
        let DataRequest::Neighbors {
            per_seed: Some(NeighborLimit::Unsigned(limit)),
            ..
        } = request
        else {
            return None;
        };
        Some(Limited {
            request: request.clone(),
            seeds,
            limit: *limit,
            asked: *limit,
            parts: Vec::new(),
            given: BTreeMap::new(),
            short: BTreeMap::new(),
        })
    }

    /// Takes `kept`, the rows kept of `raw`, a read of some of the seeds,
    /// each named by its own batch position: each seed read is given its
    /// first `limit` rows kept, in place of any given before.
    pub(crate) fn take(&mut self, raw: &ArrowData, kept: ArrowData) -> Result<(), CoreError> {
        let mut read: BTreeMap<i64, u64> = BTreeMap::new();
        for batch in &raw.batches {
            for seed in positions(batch)? {
                *read.entry(seed).or_default() += 1;
            }
        }
        let batch = arrow_select::concat::concat_batches(&kept.schema, &kept.batches)
            .map_err(|_| internal("a read's pages do not make one batch"))?;
        let kept_of = positions(&batch)?;
        let part = self.parts.len();
        self.parts.push(batch);
        for seed in read.keys() {
            self.given.remove(seed);
            self.short.remove(seed);
        }
        for (row, seed) in kept_of.into_iter().enumerate() {
            let rows = self.given.entry(seed).or_default();
            if (rows.len() as u64) < self.limit {
                rows.push((part, row));
            }
        }
        for (seed, rows) in read {
            let kept = self.given.get(&seed).map_or(0, Vec::len) as u64;
            if rows == self.asked && kept < self.limit {
                self.short.insert(seed, kept);
            }
        }
        Ok(())
    }

    /// Only the seeds still short, numbered from zero for providers that
    /// identify a seed by its position in the request.
    pub(crate) fn again(&mut self) -> Result<Option<(ArrowData, ArrayRef)>, CoreError> {
        let Some(lacking) = self.short.values().map(|kept| self.limit - kept).max() else {
            return Ok(None);
        };
        // Grow the extra allowance geometrically when a run of invalid
        // rows hides the next neighbor. Only retry seeds still short.
        let extra = (self.asked - self.limit).max(lacking);
        self.asked = self.asked.saturating_add(extra);
        let seeds = arrow_select::concat::concat_batches(&self.seeds.schema, &self.seeds.batches)
            .map_err(|_| internal("the seeds do not make one batch"))?;
        let at = seeds
            .schema()
            .index_of(SEED_BATCH)
            .map_err(|_| internal("the seeds hold no batch positions"))?;
        let rows = integers(seeds.column(at))?
            .into_iter()
            .enumerate()
            .filter(|(_, seed)| self.short.contains_key(seed))
            .map(|(row, _)| u32::try_from(row).map_err(|_| internal("too many seeds")))
            .collect::<Result<Vec<u32>, CoreError>>()?;
        let taken = arrow_select::take::take_record_batch(&seeds, &UInt32Array::from(rows))
            .map_err(|_| internal("the seeds read again cannot be taken"))?;
        self.short.clear();
        let mut columns = taken.columns().to_vec();
        let positions = Arc::new(Int64Array::from_iter_values(0..taken.num_rows() as i64));
        let original = std::mem::replace(&mut columns[at], positions);
        let dense = RecordBatch::try_new(taken.schema(), columns)
            .map_err(|_| internal("the seeds read again cannot be numbered"))?;
        Ok(Some((
            ArrowData::new(dense.schema(), vec![dense]),
            original,
        )))
    }

    /// Put each returned neighbor back under its original seed.
    pub(crate) fn restore(data: &mut ArrowData, original: &ArrayRef) -> Result<(), CoreError> {
        let at = batch_position(&data.schema)?;
        let checked = arrow_select::take::TakeOptions { check_bounds: true };
        for batch in &mut data.batches {
            let mut columns = batch.columns().to_vec();
            columns[at] =
                arrow_select::take::take(original, batch.column(at), Some(checked.clone()))
                    .map_err(|_| internal("a neighbors read returned an unknown seed"))?;
            *batch = RecordBatch::try_new(batch.schema(), columns)
                .map_err(|_| internal("a neighbors read cannot restore seed positions"))?;
        }
        Ok(())
    }

    /// The read of the seeds attached as `seeds`, each asked the rows
    /// [`Limited::again`] set.
    pub(crate) fn request(&self, seeds: AttachmentId) -> DataRequest {
        let mut request = self.request.clone();
        if let DataRequest::Neighbors {
            seeds: asked,
            per_seed,
            ..
        } = &mut request
        {
            asked.attachment = seeds;
            *per_seed = Some(NeighborLimit::Unsigned(self.asked));
        }
        request
    }

    /// The rows given, seed by seed in order, as one answer.
    pub(crate) fn data(self, received: SchemaRef) -> Result<ArrowData, CoreError> {
        let schema = self
            .parts
            .first()
            .map(RecordBatch::schema)
            .ok_or_else(|| internal("a read held to a number of rows read nothing"))?;
        let rows: Vec<_> = self.given.values().flatten().copied().collect();
        let seed = batch_position(&schema)?;
        let mut fields = schema.fields().to_vec();
        for part in self.parts.iter().skip(1) {
            let other = part.schema_ref();
            if other.fields().len() != fields.len()
                || batch_position(other)? != seed
                || fields
                    .iter()
                    .enumerate()
                    .any(|(i, f)| i != seed && other.field(i).name() != f.name())
            {
                return Err(crate::run::schema_mismatch(
                    "expected",
                    None,
                    "neighbor retry columns differ",
                ));
            }
        }
        let mut columns = Vec::with_capacity(fields.len());
        for (at, field) in fields.iter_mut().enumerate() {
            let arrays = self
                .parts
                .iter()
                .map(|part| Arc::clone(part.column(at)))
                .collect();
            columns.push(selected_column(Arc::make_mut(field), arrays, &rows)?);
        }
        let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
        let taken = RecordBatch::try_new(schema, columns)
            .map_err(|_| internal("the reads of a table do not make one batch"))?;
        Ok(ArrowData {
            schema: taken.schema(),
            batches: vec![taken],
            received,
        })
    }
}

/// Assemble retained rows across source reads, without casting earlier
/// values to the storage width inferred for a later read.
fn selected_column(
    field: &mut Field,
    mut arrays: Vec<ArrayRef>,
    rows: &[(usize, usize)],
) -> Result<ArrayRef, CoreError> {
    if rows.is_empty() {
        return Ok(arrow_array::new_empty_array(field.data_type()));
    }
    let mismatch = || {
        crate::run::schema_mismatch(
            "expected",
            Some(field.name()),
            "inconsistent source column across reads",
        )
    };
    // A driver may infer the type per read. SQLite reports an all-null
    // column as integers even when the other reads contain text.
    if arrays.iter().any(|a| a.data_type() != field.data_type()) {
        let mut populated = arrays.iter().filter(|a| a.logical_null_count() < a.len());
        let first = populated
            .next()
            .map_or(field.data_type(), |a| a.data_type());
        let target = if populated.any(|a| a.data_type() != first) {
            // Whole numbers of different widths share one exact type
            // until the selected rows are checked against the schema.
            DataType::Decimal128(38, 0)
        } else {
            first.clone()
        };
        for array in &mut arrays {
            let dtype = array.data_type();
            if dtype == &target {
                continue;
            }
            *array = if array.logical_null_count() == array.len() {
                arrow_array::new_null_array(&target, array.len())
            } else if dtype.is_integer() || matches!(dtype, DataType::Decimal128(_, 0)) {
                crate::discover::cast_number(field.name(), array, &target)?
            } else {
                return Err(mismatch());
            };
        }
    }
    let sources: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
    let column = arrow_select::interleave::interleave(&sources, rows).map_err(|_| mismatch())?;
    if column.data_type() != field.data_type() {
        field.set_data_type(column.data_type().clone());
    }
    if !field.is_nullable() && column.logical_null_count() > 0 {
        field.set_nullable(true);
    }
    Ok(column)
}

/// Each value of `key` as bytes that compare as the values do; none for a
/// row with no key.
fn encoded(key: &ArrayRef) -> Result<Vec<Option<Vec<u8>>>, CoreError> {
    let dtype = comparison_type(key.data_type());
    let key = arrow_cast::cast(key, &dtype).map_err(|_| internal("a key cannot be compared"))?;
    let converter = RowConverter::new(vec![SortField::new(dtype)])
        .map_err(|_| internal("a key cannot be compared"))?;
    let rows = converter
        .convert_columns(std::slice::from_ref(&key))
        .map_err(|_| internal("a key cannot be compared"))?;
    Ok((0..key.len())
        .map(|at| key.is_valid(at).then(|| rows.row(at).as_ref().to_vec()))
        .collect())
}

// A provider may fold its unquoted seed alias. Table columns still match exactly.
fn batch_position(schema: &Schema) -> Result<usize, CoreError> {
    sdm_schema::catalog::result_index(schema, BATCH_COLUMN).ok_or_else(|| {
        crate::run::schema_mismatch("expected", Some(BATCH_COLUMN), "missing seed positions")
    })
}

fn positions(batch: &RecordBatch) -> Result<Vec<i64>, CoreError> {
    integers(batch.column(batch_position(batch.schema_ref())?))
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
