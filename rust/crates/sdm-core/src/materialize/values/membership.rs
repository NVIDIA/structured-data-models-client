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
use sdm_contract::data::{MembershipPart, MembershipStep};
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

/// What the summed rows reach, however it was read: each summed row's key
/// and date, each part's values, and each combination, a summed row and one
/// position in each part's values.
struct Reached {
    keys: ArrayRef,
    dates: Option<Vec<Option<i64>>>,
    values: Vec<ArrayRef>,
    combinations: Vec<(usize, Vec<usize>)>,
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
    /// table's rows, from the rows the source builds where it reads the
    /// group's membership relation, else from the run's own reads. Each
    /// part's column read as it is now, and the rows holding no value of
    /// it, are said.
    pub(super) async fn build(&self) -> Result<(Built, RecordBatch), CoreError> {
        let pushed = match self.pushed()? {
            Some((relation, answer)) => self.read_pushed(relation, &answer).await?,
            None => None,
        };
        let reached = match pushed {
            Some(reached) => reached,
            None => self.read_here().await?,
        };
        self.made(reached)
    }

    /// The membership relation the source builds the group's rows by,
    /// where it reads one, and the table its answer is read as: the summed
    /// row's key, each part's value and the summed row's date, each typed
    /// as its column. None on frames, and where a key, a link or the date
    /// is one the run makes itself, which no source holds.
    fn pushed(&self) -> Result<Option<(Relation, Table)>, CoreError> {
        if self.frames.is_some() || !self.asker.capabilities()?.group_memberships {
            return Ok(None);
        }
        // A table whose key repeats is read by the first row of each key
        // ([`crate::kept`]), which one statement cannot pick.
        for name in self.wanted()?.keys() {
            if self.asker.keeps_first(&self.graph_table(name)?.source) {
                return Ok(None);
            }
        }
        let summed = self.graph_table(&self.group.summed)?;
        let Some(key) = summed
            .primary_key
            .clone()
            .filter(|k| !names::is_reserved(k))
        else {
            return Ok(None);
        };
        let column = |table: &Table, name: &str, as_name: &str| {
            table
                .column(name)
                .map(|c| DescribedColumn {
                    name: as_name.to_owned(),
                    ..c.clone()
                })
                .ok_or_else(|| internal("a column of a group's path is not its table's"))
        };
        let mut columns = vec![column(summed, &key, names::MEMBER_ROW)?];
        let mut parts = Vec::with_capacity(self.group.paths.len());
        for ((path, part), name) in self
            .group
            .paths
            .iter()
            .zip(&self.table.columns)
            .zip(&self.table.parts)
        {
            let tables = path.tables();
            let mut steps = Vec::with_capacity(path.steps.len());
            for (step, next) in path.steps.iter().zip(&tables[1..]) {
                let (from, to) = (link_column(step)?, reached_column(step)?);
                if names::is_reserved(&from) || names::is_reserved(&to) {
                    return Ok(None);
                }
                steps.push(MembershipStep {
                    from,
                    table: self.graph_table(next)?.source.clone(),
                    to,
                });
            }
            columns.push(column(self.graph_table(&part.table)?, &part.column, name)?);
            parts.push(MembershipPart {
                steps,
                column: part.column.clone(),
            });
        }
        // The date as the source holds it: the summed table's own time, one
        // the source derives, or the text a time is read from.
        let time = match &summed.time_column {
            None => None,
            Some(time) if !names::is_reserved(time) || summed.source.derived_time.is_some() => {
                Some((time.clone(), time.clone()))
            }
            Some(time) => match names::derived_time_written(time) {
                Some(written)
                    if !written.contains('.')
                        && summed.column(&written).is_some_and(|c| {
                            matches!(c.received, ColumnType::Utf8 | ColumnType::LargeUtf8)
                        }) =>
                {
                    Some((written, time.clone()))
                }
                _ => return Ok(None),
            },
        };
        if let Some((read, time)) = &time {
            columns.push(column(summed, read, &sent_time(time))?);
        }
        let relation = Relation {
            membership: Some(Box::new(sdm_contract::data::Membership {
                summed: summed.source.clone(),
                key,
                time: time.map(|(read, _)| read),
                parts,
                columns: columns.iter().map(|c| c.name.clone()).collect(),
            })),
            ..Relation::named(self.group.members.clone())
        };
        let answer = Table {
            name: summed.name.clone(),
            source: relation.clone(),
            time_column: summed.time_column.as_deref().map(sent_time),
            primary_key: None,
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
            columns,
        };
        Ok(Some((relation, answer)))
    }

    /// The membership rows the source builds, by one `scan` of `relation`,
    /// read as `answer` describes them; each part's rows holding no value
    /// counted by the source. None where a summed key is held by rows of
    /// two dates: the source's rows hold the rows of a repeated key apart,
    /// and the run reads them itself, the first row of each key kept.
    async fn read_pushed(
        &self,
        relation: Relation,
        answer: &Table,
    ) -> Result<Option<Reached>, CoreError> {
        let rows = one_batch(
            &ask(
                self.asker,
                DataRequest::Scan {
                    table: relation,
                    columns: answer.columns.iter().map(|c| c.name.clone()).collect(),
                    filters: Vec::new(),
                    limit: None,
                },
            )
            .await?,
        )?;
        let rows = self.times.read(self.asker, answer, rows)?;
        let keys = Arc::clone(named(&rows, names::MEMBER_ROW)?);
        let dates = match &answer.time_column {
            Some(time) => Some(times_ns(named(&rows, time)?, time)?),
            None => None,
        };
        let summed = self.graph_table(&self.group.summed)?;
        let summed_key = summed
            .primary_key
            .as_deref()
            .ok_or_else(|| internal("the summed table has no key"))?;
        if let Some(dates) = &dates
            && repeated(summed, summed_key, &keys, dates)?
        {
            return Ok(None);
        }
        for part in &self.table.columns {
            let holding = self.graph_table(&part.table)?;
            let nulls = ask(
                self.asker,
                DataRequest::CountRows {
                    table: holding.source.plain(),
                    filters: vec![Filter::IsNull {
                        column: part.column.clone(),
                    }],
                },
            )
            .await?;
            self.warn_part(
                part,
                usize::try_from(row_count(&nulls)?).unwrap_or(usize::MAX),
            );
        }
        let values = self
            .table
            .parts
            .iter()
            .map(|name| read_values(answer, name, named(&rows, name)?))
            .collect::<Result<Vec<_>, CoreError>>()?;
        Ok(Some(Reached {
            keys,
            dates,
            combinations: (0..rows.num_rows())
                .map(|row| (row, vec![row; values.len()]))
                .collect(),
            values,
        }))
    }

    /// The values the summed rows reach, by the run's own reads of the
    /// summed table and of each table on the parts' paths.
    async fn read_here(&self) -> Result<Reached, CoreError> {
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
            self.warn_part(part, held.null_count());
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
        // Each summed row's combinations: one value of each part, every
        // combination of them.
        let mut combinations: Vec<(usize, Vec<usize>)> = Vec::new();
        for summed_row in 0..summed_rows.num_rows() {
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
        let key = summed
            .primary_key
            .as_deref()
            .ok_or_else(|| internal("the summed table has no key"))?;
        let dates = match &summed.time_column {
            Some(time) => Some(times_ns(named(summed_rows, time)?, time)?),
            None => None,
        };
        Ok(Reached {
            keys: Arc::clone(named(summed_rows, key)?),
            dates,
            values,
            combinations,
        })
    }

    /// The two tables from what the summed rows reach, alike on every
    /// route: the groups in their parts' order, part by part; each summed
    /// row once for each group it reaches, by its key, the group and its
    /// date, in that order; a combination with no key or a missing value
    /// counts for none.
    fn made(&self, reached: Reached) -> Result<(Built, RecordBatch), CoreError> {
        let Reached {
            keys,
            dates,
            values,
            combinations,
        } = reached;
        let combinations: Vec<(usize, Vec<usize>)> = combinations
            .into_iter()
            .filter(|(row, at)| {
                keys.is_valid(*row)
                    && at.iter().zip(&values).all(|(&at, v)| v.is_valid(at))
                    // A summed row with no date makes no membership row, as
                    // frames leave an undated row of a dated table out.
                    && dates.as_ref().is_none_or(|d| d[*row].is_some())
            })
            .collect();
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
            order.entry(converted.row(at).owned()).or_insert(0);
        }
        for (position, at) in order.values_mut().enumerate() {
            *at = position;
        }
        // Each summed row once for each group, by its key, the group and its
        // date.
        let summed = self.graph_table(&self.group.summed)?;
        let summed_key = summed
            .primary_key
            .as_deref()
            .ok_or_else(|| internal("the summed table has no key"))?;
        let rows: Vec<usize> = combinations.iter().map(|(row, _)| *row).collect();
        let row_keys = crate::subgraph::key_values(summed, summed_key, &take(&keys, &rows)?)?;
        let date = |at: usize| dates.as_ref().and_then(|d| d[rows[at]]);
        let mut kept: Vec<(Option<Key>, usize, Option<i64>, usize)> = (0..combinations.len())
            .map(|at| {
                let group = order[&converted.row(at).owned()];
                (row_keys[at].clone(), group, date(at), at)
            })
            .collect();
        // Each summed key once for each group, by its first row read, as a
        // table whose key repeats is kept by its first row.
        kept.sort_by(|a, b| (&a.0, a.1, a.3).cmp(&(&b.0, b.1, b.3)));
        kept.dedup_by(|a, b| (&a.0, a.1) == (&b.0, b.1));
        let mut first_at = vec![usize::MAX; order.len()];
        for &(_, group, _, at) in &kept {
            if first_at[group] == usize::MAX {
                first_at[group] = at;
            }
        }
        let grouped = self.grouped(&parts, &first_at)?;
        let key = Arc::clone(grouped.column(0));
        // The membership rows: each summed row and group it counts for,
        // dated by the summed row.
        let group_of: Vec<usize> = kept.iter().map(|k| k.1).collect();
        let summed_at: Vec<usize> = kept.iter().map(|k| rows[k.3]).collect();
        let mut fields = vec![
            arrow_schema::Field::new(names::MEMBER_KEY, DataType::Int64, false),
            arrow_schema::Field::new(names::MEMBER_ROW, keys.data_type().clone(), false),
            arrow_schema::Field::new(names::MEMBER_GROUP, key.data_type().clone(), false),
        ];
        let numbers = (0..kept.len()).map(|n| i64::try_from(n).unwrap_or(i64::MAX));
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(arrow_array::Int64Array::from_iter_values(numbers)),
            take(&keys, &summed_at)?,
            take(&key, &group_of)?,
        ];
        let member_dates: Option<Vec<Option<i64>>> = dates
            .as_ref()
            .map(|d| summed_at.iter().map(|&row| d[row]).collect());
        if let (Some(time), Some(member_dates)) = (&summed.time_column, &member_dates) {
            fields.push(arrow_schema::Field::new(
                sent_time(time),
                DataType::Timestamp(ArrowUnit::Nanosecond, None),
                true,
            ));
            arrays.push(Arc::new(TimestampNanosecondArray::from(
                member_dates.clone(),
            )));
        }
        let members = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a group's membership rows do not make one batch"))?;
        let mut counts = vec![0; first_at.len()];
        let mut firsts: Vec<Option<i64>> = vec![None; first_at.len()];
        for (at, &group) in group_of.iter().enumerate() {
            counts[group] += 1;
            if let Some(date) = member_dates.as_ref().and_then(|d| d[at]) {
                firsts[group] = Some(firsts[group].map_or(date, |first| first.min(date)));
            }
        }
        let (index, key_converter) = indexed(&key)?;
        Ok((
            Built {
                table: self.table.clone(),
                rows: grouped,
                firsts: member_dates.is_some().then_some(firsts),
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
        let values = read_values(at, &part.column, named(held, &part.column)?)?;
        Ok((values, pairs))
    }

    /// Says `part` is read as it is now, and the `nulls` rows of its table
    /// holding no value of it, which reach no group.
    fn warn_part(&self, part: &ColumnRef, nulls: usize) {
        let column = format!("{}.{}", part.table, part.column);
        self.asker.warn(
            CoreWarning::new(
                Sentence::ValuesReadAsNow,
                "a column's values are read as they are now",
            )
            .with_fields([("column", Detail::text(&column))]),
        );
        if nulls > 0 {
            self.asker.warn(
                CoreWarning::new(
                    Sentence::ValuesNullsLeftOut,
                    "rows holding no value reach no entity",
                )
                .with_fields([
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(&part.table)),
                    ("rows", count(nulls)),
                ]),
            );
        }
    }
}

/// Whether a key of `keys`, of the summed table `summed` keyed by `key`, is
/// held by rows of two of `dates`: two rows of one key.
fn repeated(
    summed: &Table,
    key: &str,
    keys: &ArrayRef,
    dates: &[Option<i64>],
) -> Result<bool, CoreError> {
    let mut seen: BTreeMap<Key, Option<i64>> = BTreeMap::new();
    for (value, date) in crate::subgraph::key_values(summed, key, keys)?
        .into_iter()
        .zip(dates)
    {
        let Some(value) = value else {
            continue;
        };
        if *seen.entry(value).or_insert(*date) != *date {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A part's values, `values`, as the run compares them: column `name` of
/// `table` read so, a date as nanoseconds.
fn read_values(table: &Table, name: &str, values: &ArrayRef) -> Result<ArrayRef, CoreError> {
    Ok(match table.column(name) {
        Some(column) if column.stype == Stype::Timestamp => {
            Arc::new(TimestampNanosecondArray::from(times_ns(values, name)?)) as ArrayRef
        }
        _ => Arc::clone(values),
    })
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
