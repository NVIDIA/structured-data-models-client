// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables' two tables, as a run makes them in memory on
//! every source (`FOR EACH (customers.gender, promotions.promotion_id)`).
//!
//! Each row of the summed table is followed along each part's path to the
//! values it reaches; each combination of one value of each part is a
//! group it counts for, once however many paths reach it. A row reaching
//! no value of some part belongs to no group. The group's table holds one
//! row for each group, keyed by its one part's value or by its parts
//! folded as a key of several columns is, ordered part by part; where it
//! has several parts it holds each, typed as its column. The membership
//! table holds one row for each summed row and group it counts for: a row
//! number, its key, the summed row's key, and the summed row's date, by
//! which an example's input is cut. A group's first summed row dates when
//! it is first an example ([`Firsts`]).
//!
//! Each table on a path is read once, by a `scan` of the columns the paths
//! read on a source, whole on frames; keys are compared as the walk
//! compares them ([`crate::subgraph::key_values`]).

use super::*;
use sdm_engine::keys::Key;

/// The group's two tables added to `graph`, typed as the run reads their
/// columns (`frames`' types where it reads frames; a date as nanoseconds),
/// and linked: the membership table to the summed table and to the
/// group's table.
pub(super) fn add(
    graph: &mut Graph,
    table: &ValueTable,
    group: &GroupPlan,
    frames: Option<&frames::FrameGraph>,
) -> Result<(), CoreError> {
    let received = |table: &str, column: &DescribedColumn| -> Result<ColumnType, CoreError> {
        if column.stype == Stype::Timestamp {
            return Ok(nanoseconds());
        }
        match frames {
            Some(frames) => {
                ColumnType::from_arrow(&column.name, &frames.column_type(table, &column.name)?)
            }
            None => Ok(column.received.clone()),
        }
    };
    let mut parts = Vec::with_capacity(table.parts.len());
    for (part, column) in table.parts.iter().zip(&table.columns) {
        let held = graph
            .table(&column.table)
            .and_then(|t| t.column(&column.column))
            .ok_or_else(|| internal("a group's part is not the graph's"))?;
        parts.push(DescribedColumn {
            name: part.clone(),
            received: received(&column.table, held)?,
            timestamp_format: None,
            nullable: false,
            unique: false,
            ..held.clone()
        });
    }
    let summed = graph
        .table(&group.summed)
        .ok_or_else(|| internal("the summed table is not the graph's"))?;
    let summed_key = summed
        .primary_key
        .as_ref()
        .and_then(|key| summed.column(key))
        .ok_or_else(|| internal("the summed table has no key"))?;
    let columns = match parts.as_slice() {
        [one] => vec![key_column(&table.key, one)],
        several => {
            let mut columns = vec![folded_column(&table.key, true)];
            columns.extend(several.iter().cloned());
            columns
        }
    };
    let id = |name: &str, column: &DescribedColumn, received: ColumnType| DescribedColumn {
        name: name.to_owned(),
        received,
        stype: Stype::Id,
        timestamp_format: None,
        stype_before_key: None,
        nullable: false,
        unique: false,
        ..column.clone()
    };
    let mut members = vec![
        DescribedColumn {
            name: names::MEMBER_KEY.to_owned(),
            received: ColumnType::Int64,
            dtype: Dtype::Int,
            stype: Stype::Id,
            timestamp_format: None,
            stype_before_key: None,
            nullable: false,
            unique: true,
            declared_type: None,
            catalog: None,
            exact_number: None,
        },
        id(
            names::MEMBER_ROW,
            summed_key,
            received(&summed.name, summed_key)?,
        ),
        id(
            names::MEMBER_GROUP,
            &columns[0],
            columns[0].received.clone(),
        ),
    ];
    let time = summed.time_column.as_deref().map(sent_time);
    if let Some(time) = &time {
        let held = summed
            .time_column
            .as_ref()
            .and_then(|t| summed.column(t))
            .ok_or_else(|| internal("the summed table's time is not its column"))?;
        members.push(DescribedColumn {
            name: time.clone(),
            received: nanoseconds(),
            timestamp_format: None,
            ..held.clone()
        });
    }
    let summed_name = summed.name.clone();
    let summed_key = summed_key.name.clone();
    graph.edges.push(GraphLink::one(
        &group.members,
        names::MEMBER_ROW,
        &summed_name,
        &summed_key,
    ));
    graph.edges.push(GraphLink::one(
        &group.members,
        names::MEMBER_GROUP,
        &table.name,
        &table.key,
    ));
    let made = |name: &str, columns, key: &str, time| Table {
        name: name.to_owned(),
        source: Relation::named(name),
        columns,
        primary_key: Some(key.to_owned()),
        time_column: time,
        later_time_columns: Vec::new(),
        unique_columns: Vec::new(),
        end_time_column: None,
    };
    graph
        .tables
        .push(made(&table.name, columns, &table.key, None));
    graph
        .tables
        .push(made(&group.members, members, names::MEMBER_KEY, time));
    Ok(())
}

/// The name the membership table's date takes: the summed table's time
/// column as a request sends it, a time read from the text of the table's
/// own column by that column's name.
fn sent_time(time: &str) -> String {
    names::derived_time_written(time)
        .filter(|written| !written.contains('.'))
        .unwrap_or_else(|| time.to_owned())
}

/// A zone-less timestamp of nanoseconds: every date a group's tables hold.
fn nanoseconds() -> ColumnType {
    ColumnType::Timestamp {
        unit: sdm_contract::types::Unit::Ns,
        zone: None,
    }
}

/// The rows of one table a part's path passes, as read.
struct Read {
    table: String,
    rows: RecordBatch,
}

/// A group's two tables as a run makes them: over the rows of the summed
/// table and of each table on its parts' paths, each read once.
pub(super) struct Membership<'r> {
    pub asker: &'r Asker,
    pub frames: Option<&'r frames::FrameGraph>,
    pub graph: &'r Graph,
    pub times: &'r Times,
    pub table: &'r ValueTable,
    pub group: &'r GroupPlan,
}

impl Membership<'_> {
    fn graph_table(&self, name: &str) -> Result<&Table, CoreError> {
        self.graph
            .table(name)
            .ok_or_else(|| internal("a table of a group's path is not the graph's"))
    }

    /// The columns read of each table: the summed table's key and time;
    /// on each table a path passes, the column each of its steps joins on
    /// there; on the last, the part's column.
    fn wanted(&self) -> Result<BTreeMap<String, BTreeSet<String>>, CoreError> {
        let summed = self.graph_table(&self.group.summed)?;
        let mut wanted: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let read = wanted.entry(summed.name.clone()).or_default();
        read.extend(summed.primary_key.clone());
        read.extend(summed.time_column.clone());
        for (path, part) in self.group.paths.iter().zip(&self.table.columns) {
            let tables = path.tables();
            for (step, (from, to)) in path.steps.iter().zip(tables.iter().zip(&tables[1..])) {
                wanted
                    .entry((*from).to_owned())
                    .or_default()
                    .insert(link_column(step)?);
                wanted
                    .entry((*to).to_owned())
                    .or_default()
                    .insert(reached_column(step)?);
            }
            wanted
                .entry(part.table.clone())
                .or_default()
                .insert(part.column.clone());
        }
        Ok(wanted)
    }

    /// Each table's rows the paths read, by name.
    async fn reads(&self) -> Result<Vec<Read>, CoreError> {
        let mut reads = Vec::new();
        for (name, columns) in self.wanted()? {
            let table = self.graph_table(&name)?;
            let rows = rows_of(
                self.asker,
                self.frames,
                self.times,
                table,
                &table.ordered(&columns),
            )
            .await?;
            reads.push(Read { table: name, rows });
        }
        Ok(reads)
    }

    /// The two tables: the group's, as it is built, and the membership
    /// table's rows. Each part's column read as it is now, and the rows
    /// holding no value of it, are said.
    pub(super) async fn build(&self) -> Result<(Built, RecordBatch), CoreError> {
        let reads = self.reads().await?;
        let rows = |name: &str| {
            reads
                .iter()
                .find(|r| r.table == name)
                .map(|r| &r.rows)
                .ok_or_else(|| internal("a table of a group's path was not read"))
        };
        let summed = self.graph_table(&self.group.summed)?;
        let summed_rows = rows(&summed.name)?;
        // Each part's values, and the values each summed row reaches,
        // positions in them, each value once.
        let mut values: Vec<ArrayRef> = Vec::new();
        let mut reached: Vec<Vec<Vec<usize>>> = Vec::new();
        for (path, part) in self.group.paths.iter().zip(&self.table.columns) {
            let (held, pairs) = self.followed(path, part, summed_rows, &rows)?;
            self.warn_part(part, &held);
            let compared = fallback::compared(&held);
            let converter = RowConverter::new(vec![SortField::new(compared.data_type().clone())])
                .map_err(|_| not_yet("value_type"))?;
            let converted = converter
                .convert_columns(&[compared])
                .map_err(|_| not_yet("value_type"))?;
            let mut each: Vec<Vec<usize>> = vec![Vec::new(); summed_rows.num_rows()];
            let mut seen: BTreeSet<(usize, OwnedRow)> = BTreeSet::new();
            for (summed_row, at) in pairs {
                if held.is_valid(at) && seen.insert((summed_row, converted.row(at).owned())) {
                    each[summed_row].push(at);
                }
            }
            values.push(held);
            reached.push(each);
        }
        // Each summed row's groups: one value of each part, every
        // combination of them; a row with no key counts for none.
        let summed_key = summed
            .primary_key
            .as_deref()
            .ok_or_else(|| internal("the summed table has no key"))?;
        let keyed = named(summed_rows, summed_key)?;
        let mut combinations: Vec<(usize, Vec<usize>)> = Vec::new();
        for summed_row in (0..summed_rows.num_rows()).filter(|&row| keyed.is_valid(row)) {
            let mut made: Vec<Vec<usize>> = vec![Vec::new()];
            for each in &reached {
                made = made
                    .iter()
                    .flat_map(|before| {
                        each[summed_row].iter().map(move |&at| {
                            let mut next = before.clone();
                            next.push(at);
                            next
                        })
                    })
                    .collect();
            }
            combinations.extend(made.into_iter().map(|parts| (summed_row, parts)));
        }
        let parts = values
            .iter()
            .enumerate()
            .map(|(part, held)| {
                let at: Vec<usize> = combinations.iter().map(|(_, c)| c[part]).collect();
                take(held, &at)
            })
            .collect::<Result<Vec<ArrayRef>, CoreError>>()?;
        // The groups, in their parts' order, part by part.
        let compared: Vec<ArrayRef> = parts.iter().map(fallback::compared).collect();
        let converter = RowConverter::new(
            compared
                .iter()
                .map(|a| SortField::new(a.data_type().clone()))
                .collect(),
        )
        .map_err(|_| not_yet("value_type"))?;
        let converted = converter
            .convert_columns(&compared)
            .map_err(|_| not_yet("value_type"))?;
        let mut order: BTreeMap<OwnedRow, usize> = BTreeMap::new();
        for at in 0..combinations.len() {
            order.entry(converted.row(at).owned()).or_insert(at);
        }
        let first_at: Vec<usize> = order.values().copied().collect();
        for (position, at) in order.values_mut().enumerate() {
            *at = position;
        }
        let group_of: Vec<usize> = (0..combinations.len())
            .map(|at| order[&converted.row(at).owned()])
            .collect();
        let grouped = self.grouped(&parts, &first_at)?;
        let key = Arc::clone(grouped.column(0));
        // The membership rows: each summed row and group it counts for,
        // dated by the summed row.
        let summed_at: Vec<usize> = combinations.iter().map(|(row, _)| *row).collect();
        let mut fields = vec![
            arrow_schema::Field::new(names::MEMBER_KEY, DataType::Int64, false),
            arrow_schema::Field::new(
                names::MEMBER_ROW,
                named(summed_rows, summed_key)?.data_type().clone(),
                false,
            ),
            arrow_schema::Field::new(names::MEMBER_GROUP, key.data_type().clone(), false),
        ];
        let numbers = (0..combinations.len()).map(|n| i64::try_from(n).unwrap_or(i64::MAX));
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(arrow_array::Int64Array::from_iter_values(numbers)),
            take(named(summed_rows, summed_key)?, &summed_at)?,
            take(&key, &group_of)?,
        ];
        let dates = match &summed.time_column {
            Some(time) => {
                let all = times_ns(named(summed_rows, time)?, time)?;
                let dates: Vec<Option<i64>> = summed_at.iter().map(|&row| all[row]).collect();
                fields.push(arrow_schema::Field::new(
                    sent_time(time),
                    DataType::Timestamp(ArrowUnit::Nanosecond, None),
                    true,
                ));
                arrays.push(Arc::new(TimestampNanosecondArray::from(dates.clone())));
                Some(dates)
            }
            None => None,
        };
        let members = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a group's membership rows do not make one batch"))?;
        let mut counts = vec![0; first_at.len()];
        let mut firsts: Vec<Option<i64>> = vec![None; first_at.len()];
        for (at, &group) in group_of.iter().enumerate() {
            counts[group] += 1;
            if let Some(date) = dates.as_ref().and_then(|d| d[at]) {
                firsts[group] = Some(firsts[group].map_or(date, |first| first.min(date)));
            }
        }
        let (index, key_converter) = indexed(&key)?;
        Ok((
            Built {
                table: self.table.clone(),
                rows: grouped,
                firsts: dates.is_some().then_some(firsts),
                counts,
                pushed: None,
                index,
                converter: key_converter,
                null_rows: 0,
            },
            members,
        ))
    }

    /// The group's table's rows: each group's parts at `first_at`, its
    /// first combination, under its key.
    fn grouped(&self, parts: &[ArrayRef], first_at: &[usize]) -> Result<RecordBatch, CoreError> {
        let parts = parts
            .iter()
            .map(|values| take(values, first_at))
            .collect::<Result<Vec<_>, CoreError>>()?;
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        if let [one] = parts.as_slice() {
            fields.push(arrow_schema::Field::new(
                &self.table.key,
                one.data_type().clone(),
                false,
            ));
            arrays.push(Arc::clone(one));
        } else {
            let made = self.graph_table(&self.table.name)?;
            let exact: Vec<bool> = self
                .table
                .parts
                .iter()
                .map(|p| made.column(p).is_some_and(|c| c.exact_number.is_some()))
                .collect();
            let key = sdm_engine::fold::encode_arrays(&parts, &self.table.parts, &exact)?;
            fields.push(arrow_schema::Field::new(
                &self.table.key,
                DataType::Utf8,
                false,
            ));
            arrays.push(Arc::new(key) as ArrayRef);
            for (name, values) in self.table.parts.iter().zip(&parts) {
                fields.push(arrow_schema::Field::new(
                    name,
                    values.data_type().clone(),
                    false,
                ));
                arrays.push(Arc::clone(values));
            }
        }
        RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a group's rows do not make one batch"))
    }

    /// The values of `part` along `path` from the summed rows `summed`:
    /// the part's column of the last table's rows, a date as nanoseconds,
    /// and each (summed row, row of it) pair the path reaches. A null or a
    /// key naming no row reaches nothing.
    fn followed<'b>(
        &self,
        path: &JoinPath,
        part: &ColumnRef,
        summed: &'b RecordBatch,
        rows: &impl Fn(&str) -> Result<&'b RecordBatch, CoreError>,
    ) -> Result<(ArrayRef, Vec<(usize, usize)>), CoreError> {
        let mut pairs: Vec<(usize, usize)> = (0..summed.num_rows()).map(|r| (r, r)).collect();
        let mut at = self.graph_table(&self.group.summed)?;
        let mut held = summed;
        let tables = path.tables();
        for (step, next) in path.steps.iter().zip(&tables[1..]) {
            let (from, to) = (link_column(step)?, reached_column(step)?);
            let next_table = self.graph_table(next)?;
            let next_rows = rows(next)?;
            // Read as the column it refers to is read, as the walk does.
            let leaving = named(held, &from)?;
            let keys = if crate::subgraph::exact_text(next_table, &to) {
                keys::read_numbers(leaving)?
            } else if next_table
                .column(&to)
                .is_some_and(|c| c.received == ColumnType::Utf8)
            {
                keys::read(leaving)?
            } else {
                crate::subgraph::key_values(at, &from, leaving)?
            };
            let mut by_key: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
            let arriving = crate::subgraph::key_values(next_table, &to, named(next_rows, &to)?)?;
            for (row, key) in arriving.into_iter().enumerate() {
                if let Some(key) = key {
                    by_key.entry(key).or_default().push(row);
                }
            }
            pairs = pairs
                .into_iter()
                .flat_map(|(summed_row, row)| {
                    keys[row]
                        .as_ref()
                        .and_then(|key| by_key.get(key))
                        .into_iter()
                        .flatten()
                        .map(move |&next_row| (summed_row, next_row))
                })
                .collect();
            at = next_table;
            held = next_rows;
        }
        let values = named(held, &part.column)?;
        let values = match at.column(&part.column) {
            Some(column) if column.stype == Stype::Timestamp => {
                let read = times_ns(values, &part.column)?;
                Arc::new(TimestampNanosecondArray::from(read)) as ArrayRef
            }
            _ => Arc::clone(values),
        };
        Ok((values, pairs))
    }

    /// Says `part` is read as it is now, and the rows of its table
    /// holding no value of it, `held`, which reach no group.
    fn warn_part(&self, part: &ColumnRef, held: &ArrayRef) {
        let column = format!("{}.{}", part.table, part.column);
        self.asker.warn(
            CoreWarning::new(
                Sentence::ValuesReadAsNow,
                "a column's values are read as they are now",
            )
            .with_fields([("column", Detail::text(&column))]),
        );
        if held.null_count() > 0 {
            self.asker.warn(
                CoreWarning::new(
                    Sentence::ValuesNullsLeftOut,
                    "rows holding no value reach no entity",
                )
                .with_fields([
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(&part.table)),
                    ("rows", count(held.null_count())),
                ]),
            );
        }
    }
}

/// Each of `key`'s values to its row, in the row format, and its
/// converter.
fn indexed(key: &ArrayRef) -> Result<(BTreeMap<OwnedRow, usize>, RowConverter), CoreError> {
    let compared = fallback::compared(key);
    let converter = RowConverter::new(vec![SortField::new(compared.data_type().clone())])
        .map_err(|_| not_yet("value_type"))?;
    let converted = converter
        .convert_columns(&[compared])
        .map_err(|_| not_yet("value_type"))?;
    let index = (0..key.len())
        .map(|at| (converted.row(at).owned(), at))
        .collect();
    Ok((index, converter))
}
