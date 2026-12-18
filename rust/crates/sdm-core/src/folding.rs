// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A run's reads of a table keyed, or linked, by several columns
//! (`composite-keys.md`, point 4). The run's schema holds each such key as
//! one hidden column ([`sdm_schema::fold::operational`]), which no source
//! holds: every request naming one is asked of the provider with the key's
//! columns in its place, and the rows it answers are folded back into it
//! here, by `sdm-engine`'s one codec ([`sdm_engine::fold`]). Key sets of
//! folded values are read back into their parts. So every provider, its
//! dialect or a host's own, reads only columns it holds, through the
//! requests it already answers, and the folded values never differ by how
//! the rows were read.
//!
//! A part the source stores as text, and the run reads as a time, is
//! folded as that time ([`Folds::times_of`]), as frames hold it: a part of
//! a key or link of several columns ([`timed_keys`]), or of a group of
//! several columns of one table. So the key or group is the same on every
//! source.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema};
use sdm_contract::data::{DataRequest, Filter, KeySet, Relation, SEED_KEY, TieBreak, TieTerm};
use sdm_contract::graph::FoldedKey as Fold;
use sdm_contract::ops::{DescribedColumn, SourceDescription, Stype};
use sdm_contract::{ColumnType, CoreError, Detail, Sentence};

use crate::run::{ArrowData, Asker, FetchResult, Reply, internal};
use sdm_engine::time::text::Reader;

/// One hidden column of a table: the key's columns it folds, each held as
/// the exact text of numbers or not, and each part's type as the source
/// holds it, or as the run reads it where it reads it as a time.
#[derive(Debug, Clone)]
struct Folded {
    parts: Vec<String>,
    exact: Vec<bool>,
    types: Vec<DataType>,
    /// The parts read as times from the source's text, where any is.
    times: Option<TimesRead>,
}

/// Which parts of a hidden column the run reads as times from text, and
/// how it reads them: the run's reader, and whether offsets are read to
/// UTC.
#[derive(Debug, Clone)]
struct TimesRead {
    parts: Vec<bool>,
    reader: Reader,
    utc: bool,
}

/// What a part read as a time is folded and asked as: a time of no zone.
fn time_type() -> DataType {
    DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, None)
}

/// Whether the run reads `column` as a time though the source holds it
/// otherwise, as SQLite holds a time as text.
pub(crate) fn read_as_time(column: &DescribedColumn) -> bool {
    column.stype == Stype::Timestamp
        && !matches!(
            column.received,
            ColumnType::Timestamp { .. } | ColumnType::Date32
        )
}

/// For each key, or link, of several columns in `folds` whose table, in
/// `description`, holds a part the run reads as a time ([`read_as_time`]):
/// the table, the column the key folds into, and which parts it reads so,
/// to fold as those times ([`Folds::times_of`]).
pub(crate) fn timed_keys(
    folds: &[Fold],
    description: &SourceDescription,
) -> Vec<(String, String, Vec<bool>)> {
    let mut timed = Vec::new();
    for fold in folds.iter().filter(|f| f.parts.len() > 1) {
        let Some(table) = description.tables.iter().find(|t| t.name == fold.table) else {
            continue;
        };
        let read: Vec<bool> = fold
            .parts
            .iter()
            .map(|p| {
                table
                    .columns
                    .iter()
                    .any(|c| &c.name == p && read_as_time(c))
            })
            .collect();
        if read.contains(&true) {
            timed.push((fold.table.clone(), fold.column.clone(), read));
        }
    }
    timed
}

/// The hidden columns of a run, by the source relation of their table.
#[derive(Debug, Clone, Default)]
pub(crate) struct Folds {
    by_source: BTreeMap<Vec<String>, BTreeMap<String, Folded>>,
}

impl Folds {
    /// The hidden columns of `folds`, each read off `description`, the
    /// run's schema.
    pub(crate) fn new(folds: &[Fold], description: &SourceDescription) -> Folds {
        let mut out = Folds::default();
        for fold in folds {
            let Some(table) = description.tables.iter().find(|t| t.name == fold.table) else {
                continue;
            };
            let column = |name: &str| table.columns.iter().find(|c| c.name == name);
            let folded = Folded {
                parts: fold.parts.clone(),
                exact: fold
                    .parts
                    .iter()
                    .map(|p| {
                        column(p).is_some_and(|c| {
                            c.exact_number.is_some() && c.received.to_arrow() == DataType::Utf8
                        })
                    })
                    .collect(),
                types: fold
                    .parts
                    .iter()
                    .map(|p| column(p).map_or(DataType::Null, |c| c.received.to_arrow()))
                    .collect(),
                times: None,
            };
            out.by_source
                .entry(table.source.source.clone())
                .or_default()
                .insert(fold.column.clone(), folded);
        }
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_source.is_empty()
    }

    /// These folds, each hidden column `timed` names, `(table, column,
    /// parts)`, folding each part it marks as the time `reader` reads it
    /// as, offsets to UTC where `utc`, and asking the source for it as a
    /// time; tables are read off `description`.
    pub(crate) fn times_of(
        mut self,
        description: &SourceDescription,
        timed: &[(String, String, Vec<bool>)],
        reader: Reader,
        utc: bool,
    ) -> Folds {
        for (table, column, parts) in timed {
            let Some(folded) = description
                .tables
                .iter()
                .find(|t| &t.name == table)
                .and_then(|t| self.by_source.get_mut(&t.source.source))
                .and_then(|f| f.get_mut(column))
            else {
                continue;
            };
            for (data_type, _) in folded
                .types
                .iter_mut()
                .zip(parts)
                .filter(|(_, read)| **read)
            {
                *data_type = time_type();
            }
            folded.times = Some(TimesRead {
                parts: parts.clone(),
                reader,
                utc,
            });
        }
        self
    }

    /// Whether `relation` holds a hidden column of a folded key.
    pub(crate) fn folds(&self, relation: &Relation) -> bool {
        self.of(relation).is_some_and(|f| !f.is_empty())
    }

    /// Whether `column` of `relation` is a hidden column of a folded key.
    pub(crate) fn folds_column(&self, relation: &Relation, column: &str) -> bool {
        self.of(relation).is_some_and(|f| f.contains_key(column))
    }

    /// These folds and the hidden column `column` of the relation `source`
    /// names, folded from `parts`, each held as the exact text of numbers
    /// where `exact` says, of the types `types`: a table of several
    /// columns' combinations a provider builds, read as any other table of
    /// a key of several columns.
    pub(crate) fn with_column(
        mut self,
        source: &[String],
        column: &str,
        parts: &[String],
        exact: &[bool],
        types: &[DataType],
    ) -> Folds {
        self.by_source.entry(source.to_vec()).or_default().insert(
            column.to_owned(),
            Folded {
                parts: parts.to_vec(),
                exact: exact.to_vec(),
                types: types.to_vec(),
                times: None,
            },
        );
        self
    }

    fn of(&self, relation: &Relation) -> Option<&BTreeMap<String, Folded>> {
        self.by_source.get(&relation.source)
    }
}

fn unread(what: &str) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "a key of several columns cannot be read in this request yet",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text(what.to_owned()))
}

/// `columns` with each hidden one replaced by its parts, each column once.
fn expanded(columns: &[String], folds: &BTreeMap<String, Folded>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(columns.len());
    for column in columns {
        match folds.get(column) {
            Some(folded) => {
                for part in &folded.parts {
                    if !out.contains(part) {
                        out.push(part.clone());
                    }
                }
            }
            None => {
                if !out.contains(column) {
                    out.push(column.clone());
                }
            }
        }
    }
    out
}

/// A request's filters, a conjunction, as the provider is asked them: a
/// not-null filter on a hidden column is one on each of its parts, side by
/// side, so a provider is sent no `all_of` it does not declare.
fn filters(given: &[Filter], folds: &BTreeMap<String, Folded>) -> Result<Vec<Filter>, CoreError> {
    let mut out = Vec::with_capacity(given.len());
    for f in given {
        match filter(f, folds)? {
            Filter::AllOf { filters: parts } if matches!(f, Filter::NotNull { .. }) => {
                out.extend(parts);
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `given` with each key-set filter on one folded column asked of the
/// key's parts, its folded values read back into them ([`seeds`]), as a
/// request's own seeds are (`date-keys.md`).
fn key_sets(
    asker: &Asker,
    given: &[Filter],
    folds: &BTreeMap<String, Folded>,
) -> Result<Vec<Filter>, CoreError> {
    given
        .iter()
        .map(|f| match f {
            Filter::KeyIn { columns, keys } => match columns.as_slice() {
                [one] if folds.contains_key(one) => {
                    let folded = &folds[one];
                    Ok(Filter::KeyIn {
                        columns: folded.parts.clone(),
                        keys: unfolded_keys(asker, keys, folded)?,
                    })
                }
                _ => Ok(f.clone()),
            },
            other => Ok(other.clone()),
        })
        .collect()
}

/// `given`, a key set of one column of folded values, as a key set of the
/// key's parts, each named as the part and cast to the type the table
/// holds it in, so the provider compares like with like.
fn unfolded_keys(asker: &Asker, given: &KeySet, folded: &Folded) -> Result<KeySet, CoreError> {
    let data = asker.taken(given.attachment)?;
    let mut parts_of: Vec<Vec<ArrayRef>> = vec![Vec::new(); folded.parts.len()];
    for batch in &data.batches {
        let values = batch
            .column(0)
            .as_string_opt::<i32>()
            .ok_or_else(|| internal("a folded key set is not text"))?;
        let parts = sdm_engine::fold::decode_typed(values, &folded.types)?;
        for (at, part) in parts.into_iter().enumerate() {
            parts_of[at].push(part);
        }
    }
    let mut fields = Vec::with_capacity(folded.parts.len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(folded.parts.len());
    for (name, arrays) in folded.parts.iter().zip(parts_of) {
        let refs: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
        let joined = if refs.is_empty() {
            arrow_array::new_empty_array(&DataType::Utf8)
        } else {
            arrow_select::concat::concat(&refs)
                .map_err(|_| internal("a folded key set does not join"))?
        };
        fields.push(Arc::new(ArrowField::new(
            name,
            joined.data_type().clone(),
            true,
        )));
        columns.push(joined);
    }
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|_| internal("an unfolded key set does not build"))?;
    crate::materialize::key_set(asker, batch)
}

/// The column `key` was folded from, where it is a key of one column
/// folded into a hidden column (`date-keys.md`); `columns` are its table's.
pub(crate) fn folded_from<'a>(
    key: &str,
    columns: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    columns
        .into_iter()
        .find(|c| sdm_contract::names::folded_key(&[(*c).to_owned()]) == key)
        .map(str::to_owned)
}

/// `folded`, a column of keys folded from one column, as that column's own
/// values in `data_type` (`date-keys.md`).
pub(crate) fn unfolded_column(
    folded: &ArrayRef,
    data_type: &DataType,
) -> Result<ArrayRef, CoreError> {
    let values = folded
        .as_string_opt::<i32>()
        .ok_or_else(|| internal("a folded key is not text"))?;
    sdm_engine::fold::decode_typed(values, std::slice::from_ref(data_type))?
        .into_iter()
        .next()
        .ok_or_else(|| internal("a folded key of one column reads back as no part"))
}

/// Nested filters, inside a value filter, as the provider is asked them.
fn nested(given: &[Filter], folds: &BTreeMap<String, Folded>) -> Result<Vec<Filter>, CoreError> {
    given.iter().map(|f| filter(f, folds)).collect()
}

fn filter(given: &Filter, folds: &BTreeMap<String, Folded>) -> Result<Filter, CoreError> {
    Ok(match given {
        Filter::NotNull { column } => match folds.get(column) {
            // A folded key holds a value where every part does.
            Some(folded) => Filter::AllOf {
                filters: folded
                    .parts
                    .iter()
                    .map(|part| Filter::NotNull {
                        column: part.clone(),
                    })
                    .collect(),
            },
            None => given.clone(),
        },
        Filter::IsNull { column }
        | Filter::Compare { column, .. }
        | Filter::In { column, .. }
        | Filter::HasRows { column, .. }
            if folds.contains_key(column) =>
        {
            return Err(unread("composite_key_filter"));
        }
        Filter::KeyIn { columns, .. } if columns.iter().any(|c| folds.contains_key(c)) => {
            return Err(unread("composite_key_filter"));
        }
        Filter::AnyOf { filters: inner } => Filter::AnyOf {
            filters: nested(inner, folds)?,
        },
        Filter::AllOf { filters: inner } => Filter::AllOf {
            filters: nested(inner, folds)?,
        },
        other => other.clone(),
    })
}

fn order(given: &Option<TieBreak>, folds: &BTreeMap<String, Folded>) -> Option<TieBreak> {
    given.as_ref().map(|tie| {
        TieBreak(
            tie.0
                .iter()
                .flat_map(|term| match folds.get(&term.column) {
                    Some(folded) => folded
                        .parts
                        .iter()
                        .zip(&folded.types)
                        .map(|(part, data_type)| TieTerm {
                            column: part.clone(),
                            string_like: matches!(
                                data_type,
                                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                            ),
                            as_timestamp: data_type == &time_type() && folded.times.is_some(),
                            ..term.clone()
                        })
                        .collect::<Vec<_>>(),
                    None => vec![term.clone()],
                })
                .collect(),
        )
    })
}

/// The key `key` names, as the provider reads it: a hidden column's parts
/// in its place; and the hidden column it was, if it was one.
fn key_of<'a>(key: &[String], folds: &'a BTreeMap<String, Folded>) -> Option<&'a Folded> {
    match key {
        [one] => folds.get(one),
        _ => None,
    }
}

/// How to fold a request's answer back: its columns as asked, each a
/// hidden one or the answer's column at a place among those asked of the
/// provider, after the columns the answer holds before them.
#[derive(Debug, Clone)]
pub(crate) struct Unfold {
    outputs: Vec<(String, Option<Folded>)>,
    asked: Vec<String>,
}

impl Unfold {
    fn new(columns: &[String], asked: &[String], folds: &BTreeMap<String, Folded>) -> Unfold {
        Unfold {
            outputs: columns
                .iter()
                .map(|c| (c.clone(), folds.get(c).cloned()))
                .collect(),
            asked: asked.to_vec(),
        }
    }

    /// `reply` with the folded columns in place of their parts.
    pub(crate) fn apply(&self, reply: Reply) -> Reply {
        match reply {
            Reply::Fetch(FetchResult::Data(data)) => match self.data(data) {
                Ok(data) => Reply::Fetch(FetchResult::Data(data)),
                Err(error) => Reply::Fetch(FetchResult::Refused(error)),
            },
            other => other,
        }
    }

    fn data(&self, data: ArrowData) -> Result<ArrowData, CoreError> {
        // Providers may put bookkeeping columns before or after the requested
        // values. PostgreSQL, for example, appends row_number and matches.
        let positions = self
            .asked
            .iter()
            .map(|name| {
                data.schema
                    .index_of(name)
                    .map_err(|_| internal("a folded reply lacks a requested column"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let first = positions
            .iter()
            .min()
            .copied()
            .unwrap_or(data.schema.fields().len());
        let after = (first..data.schema.fields().len())
            .filter(|i| !positions.contains(i))
            .collect::<Vec<_>>();
        let mut fields: Vec<Arc<ArrowField>> = data.schema.fields()[..first].to_vec();
        for (name, folded) in &self.outputs {
            match folded {
                Some(_) => fields.push(Arc::new(ArrowField::new(name, DataType::Utf8, true))),
                None => {
                    let at = self.at(name)?;
                    fields.push(Arc::clone(&data.schema.fields()[positions[at]]));
                }
            }
        }
        fields.extend(after.iter().map(|i| data.schema.fields()[*i].clone()));
        let schema = Arc::new(Schema::new(fields));
        let mut batches = Vec::with_capacity(data.batches.len());
        for batch in &data.batches {
            let mut columns: Vec<ArrayRef> = batch.columns()[..first].to_vec();
            for (name, folded) in &self.outputs {
                match folded {
                    Some(folded) => {
                        let mut parts = folded
                            .parts
                            .iter()
                            .map(|p| Ok(Arc::clone(batch.column(positions[self.at(p)?]))))
                            .collect::<Result<Vec<_>, CoreError>>()?;
                        if let Some(times) = &folded.times {
                            for (part, _) in parts.iter_mut().zip(&times.parts).filter(|(_, r)| **r)
                            {
                                *part = times.read(part)?;
                            }
                        }
                        let values =
                            sdm_engine::fold::encode_arrays(&parts, &folded.parts, &folded.exact)?;
                        columns.push(Arc::new(values));
                    }
                    None => columns.push(Arc::clone(batch.column(positions[self.at(name)?]))),
                }
            }
            columns.extend(after.iter().map(|i| batch.column(*i).clone()));
            batches.push(
                RecordBatch::try_new(Arc::clone(&schema), columns)
                    .map_err(|_| internal("a folded answer does not build"))?,
            );
        }
        Ok(ArrowData::new(schema, batches))
    }

    fn at(&self, name: &str) -> Result<usize, CoreError> {
        self.asked
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| internal("a folded answer lacks a column it was asked"))
    }
}

impl TimesRead {
    /// `part`, a part as the source answers it, as the time the run reads
    /// it as; a value read as no time is none, a key missing that part.
    fn read(&self, part: &ArrayRef) -> Result<ArrayRef, CoreError> {
        let text = match part.data_type() {
            DataType::Utf8 => Arc::clone(part),
            DataType::LargeUtf8 | DataType::Utf8View => arrow_cast::cast(part, &DataType::Utf8)
                .map_err(|_| internal("a time's text could not be read"))?,
            // A source handing over a time, or no value at all, holds it so.
            _ => return Ok(Arc::clone(part)),
        };
        let values: Vec<Option<&str>> = text.as_string::<i32>().iter().collect();
        let read = self
            .reader
            .column(&values, self.utc)
            .map_err(crate::materialize::text_unread)?;
        let nanos = read
            .into_iter()
            .map(|at| at.and_then(|at| at.to_count(arrow_schema::TimeUnit::Nanosecond, "").ok()))
            .collect::<Vec<_>>();
        Ok(Arc::new(arrow_array::TimestampNanosecondArray::from(nanos)))
    }
}

/// `seeds`, a key set of the hidden column's folded values, with the
/// key's parts in its place: each read back and cast to the type the
/// table holds it in, so the provider compares like with like.
fn seeds(asker: &Asker, given: &KeySet, folded: &Folded) -> Result<KeySet, CoreError> {
    let data = asker.taken(given.attachment)?;
    let names = sdm_contract::data::seed_key_columns(folded.parts.len());
    let schema = &data.schema;
    let mut fields: Vec<Arc<ArrowField>> = Vec::new();
    let mut batches = Vec::with_capacity(data.batches.len());
    for (at, batch) in data.batches.iter().enumerate() {
        let mut columns: Vec<ArrayRef> = Vec::new();
        let mut these: Vec<Arc<ArrowField>> = Vec::new();
        for (index, field) in schema.fields().iter().enumerate() {
            if field.name() != SEED_KEY {
                columns.push(Arc::clone(batch.column(index)));
                these.push(Arc::clone(field));
                continue;
            }
            let values = batch
                .column(index)
                .as_string_opt::<i32>()
                .ok_or_else(|| internal("a folded key set is not text"))?;
            let parts = sdm_engine::fold::decode_typed(values, &folded.types)?;
            for (part, name) in parts.into_iter().zip(&names) {
                these.push(Arc::new(ArrowField::new(
                    name,
                    part.data_type().clone(),
                    true,
                )));
                columns.push(part);
            }
        }
        if at == 0 {
            fields = these.clone();
        }
        let schema = Arc::new(Schema::new(these));
        batches.push(
            RecordBatch::try_new(schema, columns)
                .map_err(|_| internal("a folded key set does not build"))?,
        );
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = if batches.is_empty() {
        RecordBatch::new_empty(schema)
    } else {
        arrow_select::concat::concat_batches(&batches[0].schema(), &batches)
            .map_err(|_| internal("a folded key set does not join"))?
    };
    let mut keyed = crate::materialize::key_set(asker, batch)?;
    // What the given key set says of each column (a window bound's stored
    // spelling, a key's uniqueness) is said of it still: a column kept is
    // the same column, and each part of the key is what the folded key was.
    let said = |name: &str| given.columns.iter().find(|c| c.name == name);
    for column in &mut keyed.columns {
        let from = if names.contains(&column.name) {
            said(SEED_KEY)
        } else {
            said(&column.name)
        };
        if let Some(from) = from {
            column.metadata.clone_from(&from.metadata);
        }
    }
    Ok(keyed)
}

/// `request` as the provider is asked it, and how to fold its answer back;
/// none where it names no hidden column.
pub(crate) fn rewrite(
    asker: &Asker,
    folds: &Folds,
    request: &DataRequest,
) -> Result<Option<(DataRequest, Option<Unfold>)>, CoreError> {
    let named = |relation: &Relation| folds.of(relation).filter(|f| !f.is_empty());
    Ok(Some(match request {
        // The core reads a route in one statement only where it joins on
        // no folded column, and the aggregated table folds none
        // ([`crate::materialize::path::in_one`]).
        DataRequest::PathTotals { path, .. } => {
            let joins_folded = path.hops.iter().any(|hop| {
                folds.folds_column(&hop.table, &hop.key)
                    || folds.folds_column(&hop.table, &hop.column)
            });
            if joins_folded || named(&path.table).is_some() {
                return Err(crate::run::internal(
                    "a join path read names a table whose key is folded",
                ));
            }
            return Ok(None);
        }
        DataRequest::Scan {
            table,
            columns,
            filters: given,
            limit,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(columns, f);
            let given = key_sets(asker, given, f)?;
            (
                DataRequest::Scan {
                    table: table.clone(),
                    columns: asked.clone(),
                    filters: filters(&given, f)?,
                    limit: *limit,
                },
                Some(Unfold::new(columns, &asked, f)),
            )
        }
        DataRequest::Preview {
            table,
            columns,
            limit,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(columns, f);
            (
                DataRequest::Preview {
                    table: table.clone(),
                    columns: asked.clone(),
                    limit: *limit,
                },
                Some(Unfold::new(columns, &asked, f)),
            )
        }
        DataRequest::CountRows {
            table,
            filters: given,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            (
                DataRequest::CountRows {
                    table: table.clone(),
                    filters: filters(given, f)?,
                },
                None,
            )
        }
        DataRequest::KeyCounts { keys } => {
            if !keys.iter().any(|k| named(&k.table).is_some()) {
                return Ok(None);
            }
            let keys = keys
                .iter()
                .map(|k| {
                    let mut k = k.clone();
                    if let Some(f) = named(&k.table) {
                        k.columns = expanded(&k.columns, f);
                    }
                    k
                })
                .collect();
            (DataRequest::KeyCounts { keys }, None)
        }
        DataRequest::RepeatedKey { table, key } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(key, f);
            (
                DataRequest::RepeatedKey {
                    table: table.clone(),
                    key: asked.clone(),
                },
                Some(Unfold::new(key, &asked, f)),
            )
        }
        DataRequest::SampleEntities {
            table,
            key,
            n,
            seed,
            columns,
            filters: given,
            key_dtype,
            rows,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(columns, f);
            let folded_key = key_of(key, f).is_some();
            (
                DataRequest::SampleEntities {
                    table: table.clone(),
                    key: expanded(key, f),
                    n: *n,
                    seed: seed.clone(),
                    columns: asked.clone(),
                    filters: filters(given, f)?,
                    key_dtype: if folded_key { None } else { *key_dtype },
                    rows: *rows,
                },
                Some(Unfold::new(columns, &asked, f)),
            )
        }
        DataRequest::Neighbors {
            table,
            key,
            columns,
            seeds: given,
            window,
            per_seed,
            order: tie,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(columns, f);
            let keyed = match key_of(key, f) {
                Some(folded) => seeds(asker, given, folded)?,
                None => given.clone(),
            };
            (
                DataRequest::Neighbors {
                    table: table.clone(),
                    key: expanded(key, f),
                    columns: asked.clone(),
                    seeds: keyed,
                    window: window.clone(),
                    per_seed: per_seed.clone(),
                    order: order(tie, f),
                },
                Some(Unfold::new(columns, &asked, f)),
            )
        }
        DataRequest::Lookup {
            table,
            key,
            columns,
            seeds: given,
        } => {
            let Some(f) = named(table) else {
                return Ok(None);
            };
            let asked = expanded(columns, f);
            let keyed = match key_of(key, f) {
                Some(folded) => seeds(asker, given, folded)?,
                None => given.clone(),
            };
            (
                DataRequest::Lookup {
                    table: table.clone(),
                    key: expanded(key, f),
                    columns: asked.clone(),
                    seeds: keyed,
                },
                Some(Unfold::new(columns, &asked, f)),
            )
        }
        DataRequest::Describe { .. }
        | DataRequest::TimeBounds { .. }
        | DataRequest::ColumnRanges { .. } => return Ok(None),
    }))
}

/// Whether a folded answer column's values are what `parts` fold to; for
/// tests of the module.
#[cfg(test)]
fn texts(array: &ArrayRef) -> Vec<Option<String>> {
    array
        .as_string::<i32>()
        .iter()
        .map(|v| v.map(str::to_owned))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;

    #[test]
    fn a_folded_scan_stops_on_the_page_past_its_budget() {
        use crate::run::Budget;
        use crate::{CompositionRoot, Run};
        use sdm_contract::{Detail, Sentence, Step};

        let capabilities = serde_json::from_value(serde_json::json!({
            "optional": [],
            "sampling": "seeded_stable",
            "max_seed": u64::MAX,
        }))
        .unwrap();
        let provider = sdm_contract::data::ProviderChoice::new(capabilities);
        let root = CompositionRoot::default();
        let mut run = Run::with_data(root.data_access(&provider).unwrap(), |asker| async move {
            asker.fold(Folds {
                by_source: BTreeMap::from([(
                    vec!["events".into()],
                    BTreeMap::from([(
                        "key".into(),
                        Folded {
                            parts: vec!["a".into(), "b".into()],
                            exact: vec![false, false],
                            types: vec![DataType::Int64, DataType::Int64],
                            times: None,
                        },
                    )]),
                )]),
            });
            let request = DataRequest::Scan {
                table: "events".into(),
                columns: vec!["key".into()],
                filters: vec![],
                limit: Some(2),
            };
            let budget = Budget {
                rows: 1,
                bytes: u64::MAX,
                copies: 2,
                per_row: 64,
                past_rows: crate::fallback::over(&request, "max_rows", 1),
                past_bytes: crate::fallback::over(&request, "max_bytes", u64::MAX),
            };
            match asker.fetch_within(request, budget)?.await {
                Reply::Fetch(FetchResult::Refused(error)) => Err(error),
                _ => panic!("the first over-budget page must be refused"),
            }
        });
        let Step::Fetch { requests } = run.next().unwrap() else {
            panic!("expected raw scan")
        };
        let [request] = requests.as_slice() else {
            panic!("expected one scan")
        };
        assert!(
            matches!(&request.request, DataRequest::Scan { columns, .. } if columns == &["a", "b"])
        );
        let schema = Arc::new(Schema::new(vec![
            ArrowField::new("a", DataType::Int64, true),
            ArrowField::new("b", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![3, 4])),
            ],
        )
        .unwrap();
        run.submit_fetch(
            request.id,
            FetchResult::Page {
                data: ArrowData::new(schema, vec![batch]),
                continuation: "must-not-be-requested".into(),
            },
        )
        .unwrap();
        // A lost budget would ask for the continuation here, retaining and
        // folding arbitrarily many raw pages before discovering the limit.
        let error = run.next().unwrap_err();
        assert_eq!(error.sentence, Sentence::FallbackLimit);
        assert_eq!(error.fields["limit"], Detail::text("max_rows"));
    }

    #[test]
    fn an_answer_is_folded_back_in_the_order_asked() {
        let folded = Folded {
            parts: vec!["a".into(), "b".into()],
            exact: vec![false, false],
            types: vec![DataType::Int64, DataType::Int64],
            times: None,
        };
        let folds = BTreeMap::from([("h".to_owned(), folded)]);
        let columns = vec!["x".to_owned(), "h".to_owned()];
        let asked = expanded(&columns, &folds);
        assert_eq!(asked, vec!["x", "a", "b"]);
        let unfold = Unfold::new(&columns, &asked, &folds);
        let schema = Arc::new(Schema::new(vec![
            ArrowField::new("batch", DataType::Int64, false),
            ArrowField::new("x", DataType::Int64, true),
            ArrowField::new("a", DataType::Int64, true),
            ArrowField::new("b", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![0, 1])),
                Arc::new(Int64Array::from(vec![10, 11])),
                Arc::new(Int64Array::from(vec![Some(1), None])),
                Arc::new(Int64Array::from(vec![2, 3])),
            ],
        )
        .unwrap();
        let data = unfold.data(ArrowData::new(schema, vec![batch])).unwrap();
        let out = &data.batches[0];
        assert_eq!(out.num_columns(), 3);
        assert_eq!(out.schema().field(2).name(), "h");
        assert_eq!(
            texts(out.column(2)),
            vec![Some("i1\u{1f}i2".to_owned()), None]
        );
    }
}
