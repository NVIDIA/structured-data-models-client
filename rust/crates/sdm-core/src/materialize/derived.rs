// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The run's derived times (`sdm_schema::derive`): each table whose time
//! is read through links, from whole numbers written `YYYYMMDD`, or from
//! its key (a frame graph's tables are given the time as the graph is
//! prepared). No source holds the table's hidden time column, so the run
//! computes it on the rows a source returns: a `scan` or `lookup` naming
//! it is asked without it, with every filter that does not name it (a
//! key's above all), and the time is read on the rows returned and its
//! own filters applied to them in memory; any other request naming the
//! table is answered by the in-memory fallback from such scans. A source
//! of any kind, one of the caller's own that answers only `scan` included,
//! is asked only for columns it holds, and with no filter on the time.
//! Whole numbers bounded by a time are bounded as numbers too, where the
//! source compares: `YYYYMMDD` orders as the dates it names, and a number
//! naming no date, inside those bounds or not, is no time, dropped here.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array};
use arrow_schema::{Field, Schema, TimeUnit};
use sdm_contract::data::{Bound, CompareOp, DataRequest, Filter, FilterKind};
use sdm_contract::types::Unit;
use sdm_contract::{CoreError, Scalar};
use sdm_engine::graph::{Graph, Table};
use sdm_engine::time::Instant;
use sdm_schema::derive::Derived;

use super::{Times, named, one_batch, rows_of_table};
use crate::run::{ArrowData, Asker, FetchResult, Reply, internal};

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

/// A table whose time the run derives, as the run reads it: the
/// derivation, the table as the run's graph holds it, the run's reading of
/// times, and the columns of each table up its path, read once.
pub(crate) struct DerivedTime {
    derived: Derived,
    table: Table,
    times: Times,
    /// Each table up the path, and the columns its step reads: its key and
    /// the next link, or the time.
    up: Vec<(Table, Vec<String>)>,
    /// Their rows, read on the first request naming the time.
    parents: Mutex<Option<Arc<BTreeMap<String, RecordBatch>>>>,
    /// The table's own column the time is read from: its first link, or
    /// the column itself.
    raw: String,
    /// Whether `raw` holds whole numbers read as `YYYYMMDD`.
    whole_numbers: bool,
}

impl DerivedTime {
    /// The hidden time column.
    pub(crate) fn column(&self) -> &str {
        &self.derived.column
    }

    /// Whether the time is read from whole numbers of the table's own.
    pub(crate) fn whole_numbers(&self) -> bool {
        self.whole_numbers
    }

    /// The table's own column the time is read from.
    pub(crate) fn raw(&self) -> &str {
        &self.raw
    }

    /// `rows`, read from the table, with the hidden time column appended,
    /// read as a time.
    pub(crate) async fn derive(
        &self,
        asker: &Asker,
        rows: &RecordBatch,
    ) -> Result<RecordBatch, CoreError> {
        let parents = self.parents(asker).await?;
        let raw = with_raw_time(&self.derived, rows, &|name| {
            parents
                .get(name)
                .cloned()
                .ok_or_else(|| internal("a time path's table was not read"))
        })?;
        let at = raw.num_columns() - 1;
        let one = raw
            .project(&[at])
            .map_err(|_| internal("a derived time does not project"))?;
        let read = self.times.read(asker, &self.table, one)?;
        let mut fields: Vec<Field> = raw
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields[at] = read.schema().field(0).clone();
        let mut columns = raw.columns().to_vec();
        columns[at] = Arc::clone(read.column(0));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .map_err(|_| internal("a derived time does not align with its rows"))
    }

    /// The rows of each table up the path, read once.
    async fn parents(
        &self,
        asker: &Asker,
    ) -> Result<Arc<BTreeMap<String, RecordBatch>>, CoreError> {
        if let Some(read) = lock(&self.parents).as_ref() {
            return Ok(Arc::clone(read));
        }
        let mut read = BTreeMap::new();
        for (parent, columns) in &self.up {
            read.insert(
                parent.name.clone(),
                rows_of_table(asker, &self.times, parent, columns).await?,
            );
        }
        let read = Arc::new(read);
        *lock(&self.parents) = Some(Arc::clone(&read));
        Ok(read)
    }

    /// The filters on the table's own columns the source may also apply
    /// for `kept`, the filters naming the time: a time's bounds as
    /// `YYYYMMDD` bounds of its whole numbers, where the source compares,
    /// each widened to the whole day; a time held as the column holding a
    /// value. Each holds wherever its filter does, so the rows the source
    /// returns hold every row `kept` keeps.
    fn sent_for(&self, asker: &Asker, kept: &[Filter]) -> Result<Vec<Filter>, CoreError> {
        let compares = asker.capabilities()?.filters.contains(&FilterKind::Compare);
        let mut sent = Vec::new();
        for filter in kept {
            match filter {
                Filter::NotNull { column } if *column == self.derived.column => {
                    sent.push(Filter::NotNull {
                        column: self.raw.clone(),
                    });
                }
                Filter::TimeRange {
                    column,
                    lower,
                    upper,
                } if *column == self.derived.column && self.whole_numbers && compares => {
                    for (bound, op) in [(lower, CompareOp::Ge), (upper, CompareOp::Le)] {
                        if let Some(day) = bound.as_ref().and_then(day_number) {
                            sent.push(Filter::Compare {
                                column: self.raw.clone(),
                                op,
                                value: Scalar::Int64(day),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(sent)
    }
}

/// The `YYYYMMDD` number of the day `bound` falls on, where it is a time
/// of no zone on a day such a number names.
fn day_number(bound: &Bound) -> Option<i64> {
    let at = match &bound.value {
        Scalar::Timestamp {
            unit,
            zone: None,
            value,
        } => Instant::from_count(
            *value,
            match unit {
                Unit::Ns => TimeUnit::Nanosecond,
                Unit::Us => TimeUnit::Microsecond,
            },
        ),
        Scalar::Date32(days) => Instant::from_days(*days),
        _ => return None,
    };
    let day = at.civil(0);
    (1..=9_999)
        .contains(&day.year)
        .then(|| day.year * 10_000 + i64::from(day.month) * 100 + i64::from(day.day))
}

/// Each table of `derived` read as the run reads it from here on
/// ([`DerivedTime`]): nothing is read until a request names its time, and
/// then only the rows and columns that request asks, and the columns of
/// the tables up its path.
pub(crate) fn register(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    derived: &[Derived],
) -> Result<(), CoreError> {
    for one in derived {
        let table = table(graph, &one.table)?;
        let mut wanted: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
        for (at, step) in one.steps.iter().enumerate() {
            let next = one
                .steps
                .get(at + 1)
                .map_or(one.read.as_str(), |s| s.link.as_str());
            let columns = wanted.entry(step.parent.as_str()).or_default();
            columns.insert(step.parent_column.clone());
            columns.insert(next.to_owned());
        }
        let up = wanted
            .into_iter()
            .map(|(name, columns)| {
                Ok((
                    self::table(graph, name)?.clone(),
                    columns.into_iter().collect(),
                ))
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let raw = one
            .steps
            .first()
            .map_or_else(|| one.read.clone(), |s| s.link.clone());
        let whole_numbers = one.steps.is_empty()
            && table
                .column(&one.read)
                .is_some_and(|c| sdm_schema::derive::whole_numbers(c.dtype));
        asker.derive_time(
            table.source.clone(),
            Arc::new(DerivedTime {
                derived: one.clone(),
                table: table.clone(),
                times: times.reading(),
                up,
                parents: Mutex::new(None),
                raw,
                whole_numbers,
            }),
        );
    }
    Ok(())
}

/// The answer to `request`, a `scan` of `time`'s table naming its time
/// ([`DerivedTime`]).
pub(crate) async fn scan(asker: Asker, time: Arc<DerivedTime>, request: DataRequest) -> Reply {
    refused(scanned(&asker, &time, request).await)
}

/// The answer to `request`, a `lookup` of `time`'s table naming its time
/// among its columns.
pub(crate) async fn lookup(asker: Asker, time: Arc<DerivedTime>, request: DataRequest) -> Reply {
    refused(looked_up(&asker, &time, request).await)
}

fn refused(answer: Result<Reply, CoreError>) -> Reply {
    answer.unwrap_or_else(|error| Reply::Fetch(FetchResult::Refused(error)))
}

async fn scanned(
    asker: &Asker,
    time: &DerivedTime,
    request: DataRequest,
) -> Result<Reply, CoreError> {
    let DataRequest::Scan {
        table,
        columns,
        filters,
        limit,
    } = request
    else {
        return Err(internal("a derived time's scan is not a scan"));
    };
    let hidden = time.column();
    let (kept, mut sent): (Vec<Filter>, Vec<Filter>) = filters
        .into_iter()
        .partition(|f| f.columns().contains(&hidden));
    sent.extend(time.sent_for(asker, &kept)?);
    let mut asked: Vec<String> = columns.iter().filter(|c| *c != hidden).cloned().collect();
    asked.push(time.raw.clone());
    for filter in &kept {
        asked.extend(
            filter
                .columns()
                .into_iter()
                .filter(|c| *c != hidden)
                .map(str::to_owned),
        );
    }
    let reply = asker
        .fetch(DataRequest::Scan {
            table,
            columns: unique(asked),
            filters: sent,
            // Rows the time's filters drop count toward no limit.
            limit: if kept.is_empty() { limit } else { None },
        })?
        .await;
    let Reply::Fetch(FetchResult::Data(data)) = reply else {
        return Ok(reply);
    };
    let mut rows = time.derive(asker, &one_batch(&data)?).await?;
    if !kept.is_empty() {
        let mask = crate::value_filter::may_hold(&rows, &kept)?;
        rows = arrow_select::filter::filter_record_batch(&rows, &mask.into())
            .map_err(|_| internal("a derived time's filters do not apply"))?;
    }
    if let Some(limit) = limit {
        let most = usize::try_from(limit).unwrap_or(usize::MAX);
        rows = rows.slice(0, rows.num_rows().min(most));
    }
    let indices: Vec<usize> = columns
        .iter()
        .map(|name| {
            rows.schema()
                .index_of(name)
                .map_err(|_| internal("a derived time's scan lacks a column it asked for"))
        })
        .collect::<Result<_, _>>()?;
    let rows = rows
        .project(&indices)
        .map_err(|_| internal("a derived time's columns do not project"))?;
    Ok(Reply::Fetch(FetchResult::Data(ArrowData::new(
        rows.schema(),
        vec![rows],
    ))))
}

async fn looked_up(
    asker: &Asker,
    time: &DerivedTime,
    request: DataRequest,
) -> Result<Reply, CoreError> {
    let DataRequest::Lookup {
        table,
        key,
        columns,
        seeds,
    } = request
    else {
        return Err(internal("a derived time's lookup is not a lookup"));
    };
    let hidden = time.column();
    let mut asked: Vec<String> = columns.iter().filter(|c| *c != hidden).cloned().collect();
    asked.push(time.raw.clone());
    let asked = unique(asked);
    let width = asked.len();
    let reply = asker
        .fetch(DataRequest::Lookup {
            table,
            key,
            columns: asked,
            seeds,
        })?
        .await;
    let Reply::Fetch(FetchResult::Data(data)) = reply else {
        return Ok(reply);
    };
    let rows = time.derive(asker, &one_batch(&data)?).await?;
    // The seed's batch position and its count lead, as the source gave
    // them; then the columns asked, in order.
    let leading = rows
        .num_columns()
        .checked_sub(width + 1)
        .ok_or_else(|| internal("a lookup's answer lacks its columns"))?;
    let schema = rows.schema();
    let mut indices: Vec<usize> = (0..leading).collect();
    for name in &columns {
        indices.push(
            schema
                .index_of(name)
                .map_err(|_| internal("a derived time's lookup lacks a column it asked for"))?,
        );
    }
    let rows = rows
        .project(&indices)
        .map_err(|_| internal("a derived time's columns do not project"))?;
    Ok(Reply::Fetch(FetchResult::Data(ArrowData::new(
        rows.schema(),
        vec![rows],
    ))))
}

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> {
    held.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn unique(names: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(name.clone()))
        .collect()
}

fn table<'g>(graph: &'g Graph, name: &str) -> Result<&'g Table, CoreError> {
    graph
        .table(name)
        .ok_or_else(|| internal("a derived time's table is not the graph's"))
}

#[cfg(test)]
mod tests {
    use sdm_contract::Scalar;
    use sdm_contract::data::Bound;
    use sdm_contract::types::Unit;

    use super::day_number;

    fn at(value: i64, unit: Unit) -> Bound {
        Bound {
            value: Scalar::Timestamp {
                unit,
                zone: None,
                value,
            },
            inclusive: true,
        }
    }

    #[test]
    fn a_bound_is_the_number_of_the_day_it_falls_on() {
        // 2024-03-01T00:00Z and a second before it.
        let midnight = 1_709_251_200;
        assert_eq!(
            day_number(&at(midnight * 1_000_000_000, Unit::Ns)),
            Some(20_240_301)
        );
        assert_eq!(
            day_number(&at((midnight - 1) * 1_000_000, Unit::Us)),
            Some(20_240_229)
        );
        assert_eq!(
            day_number(&Bound {
                value: Scalar::Date32(19_783),
                inclusive: false
            }),
            Some(20_240_301)
        );
    }

    #[test]
    fn a_bound_no_day_number_names_or_of_a_zone_bounds_nothing() {
        // Before the year 1.
        assert_eq!(day_number(&at(i64::MIN, Unit::Us)), None);
        let zoned = Bound {
            value: Scalar::Timestamp {
                unit: Unit::Us,
                zone: Some("UTC".into()),
                value: 0,
            },
            inclusive: true,
        };
        assert_eq!(day_number(&zoned), None);
        assert_eq!(
            day_number(&Bound {
                value: Scalar::Int64(1),
                inclusive: true
            }),
            None
        );
    }
}
