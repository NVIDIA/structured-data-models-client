// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables' two tables, as a run makes them in memory on
//! every source (`FOR EACH (customers.gender, promotions.promotion_id)`).
//!
//! Each row of the summed table is followed along each part's path to the
//! values it reaches; each combination of one value of each part is a
//! group it counts for, once however many paths reach it. Parts whose
//! paths share their first steps are read on the same rows of those
//! steps: a bridge row's promotion with that row's channel, never another
//! row's. A row reaching no value of some part belongs to no group. The group's table holds one
//! row for each group, keyed by its one part's value or by its parts
//! folded as a key of several columns is, ordered part by part; where it
//! has several parts it holds each, typed as its column. The membership
//! table holds one row for each summed row and group it counts for: a row
//! number, its key, the summed row's key, and when that link was known.
//! A group's first summed row dates when
//! it is first an example ([`Firsts`]).
//!
//! Each table on a path is read once, by a `scan` of the columns the paths
//! read on a source, whole on frames; keys are compared as the walk
//! compares them ([`crate::subgraph::key_values`]).

use super::*;
use sdm_contract::data::{Columns, MembershipPart, MembershipStep};
use sdm_engine::keys::Key;

/// A derived input clock cannot bound a label read by the summed row's date.
pub(in crate::materialize) const MEMBER_AVAILABLE: &str = "__kumo_member_available";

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
    // The membership relation the source serves the membership table by.
    let served = match table.served {
        true => relation(graph, table, group, &member_names(table))?,
        false => None,
    };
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
        match served {
            // Folded from the summed row's key and the group's.
            Some(_) => folded_column(names::MEMBER_KEY, true),
            None => DescribedColumn {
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
    let bridge = group.paths.iter().find_map(|path| {
        path.steps
            .iter()
            .zip(path.tables().into_iter().skip(1))
            .find_map(|(step, name)| {
                let table = graph.table(name)?;
                (!step.up && table.time_column.is_some()).then_some(table)
            })
    });
    let time = match bridge {
        Some(_) => Some(MEMBER_AVAILABLE.to_owned()),
        None => summed.time_column.as_deref().map(sent_time),
    };
    if let Some(time) = &time {
        let dated = bridge.unwrap_or(summed);
        let held = dated
            .time_column
            .as_ref()
            .and_then(|t| dated.column(t))
            .ok_or_else(|| internal("a membership time is not a column"))?;
        members.push(match &served {
            // As the source holds it.
            Some((_, answer)) => answer
                .column(time)
                .cloned()
                .ok_or_else(|| internal("a membership relation holds no date"))?,
            None => DescribedColumn {
                name: time.clone(),
                received: nanoseconds(),
                timestamp_format: None,
                ..held.clone()
            },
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
    let mut membership = made(&group.members, members, names::MEMBER_KEY, time);
    if let Some((relation, _)) = served {
        membership.source = relation;
    }
    graph.tables.push(membership);
    Ok(())
}

/// Marks each group of `tables` the source serves ([`ValueTable::served`]):
/// it reads every read of the group's membership relation and groups it
/// (by several parts where there are several), the relation can be
/// written, no part is a time read from text, and the summed table and
/// each table on the paths hold their keys once, as `description` counted
/// them. A key or a link of several columns, of the run's `folds`, is
/// named by its columns where the source reads such relations.
pub(in crate::materialize) async fn serve(
    tables: &mut [ValueTable],
    graph: &Graph,
    asker: &Asker,
    description: &sdm_contract::ops::SourceDescription,
    folds: &[sdm_contract::graph::FoldedKey],
) -> Result<(), CoreError> {
    let can = asker.capabilities()?;
    if !(can.group_memberships && can.group_member_reads && can.grouped_relations) {
        return Ok(());
    }
    let counted_once = |name: &str| {
        description.tables.iter().any(|t| {
            t.name == name && matches!(t.duplicate_keys, Some(sdm_contract::Scalar::UInt64(0)))
        })
    };
    for table in tables.iter_mut() {
        let Some(group) = &table.group else {
            continue;
        };
        if table.several() && !can.grouped_parts {
            continue;
        }
        // Membership checks the summed row's key. A later table may be
        // joined by other columns, leaving its own missing key unchecked.
        let once = counted_once(&group.summed)
            && group.paths.iter().all(|path| {
                path.tables().into_iter().skip(1).all(|name| {
                    counted_once(name)
                        && graph
                            .table(name)
                            .is_some_and(|t| asker.required_key(&t.source).is_none())
                })
            });
        if can.group_member_paths {
            table.paths = folds
                .iter()
                .filter(|f| f.parts.len() > 1)
                .cloned()
                .collect();
        }
        if once
            && let Some((_, answer)) = relation(graph, table, group, &table.parts)?
            && stored_parts(table, &answer)
            && can_push(graph, group, asker).await?
        {
            table.served = ordered_clock(asker, &answer).await?;
        }
        if !table.served {
            table.paths.clear();
        }
    }
    Ok(())
}

/// Each group key must compare as stored.
fn stored_parts(table: &ValueTable, answer: &Table) -> bool {
    table
        .parts
        .iter()
        .all(|part| answer.column(part).is_some_and(|c| !read_as_times(c)))
}

/// A provider comparing stored strings can still group and bound its
/// membership reads for uniform, zone-free ISO dates. Verify just the raw
/// clock, one page at a time. A single sample cannot rule out a later offset.
async fn ordered_clock(asker: &Asker, answer: &Table) -> Result<bool, CoreError> {
    use sdm_engine::time::text_shapes::{Lead, shape};

    if !text_clock(answer) {
        return Ok(true);
    }
    let Some(members) = &answer.source.membership else {
        return Ok(false);
    };
    let Some(column) = &members.time else {
        return Ok(false);
    };
    if !asker
        .data()
        .is_some_and(|data| data.iso_membership_windows())
        || answer
            .column(column)
            .is_some_and(|c| c.timestamp_format.is_some())
    {
        return Ok(false);
    }
    let limits = asker.fallback_limits()?;
    let request = DataRequest::Scan {
        table: members.summed.clone(),
        columns: vec![column.clone()],
        filters: vec![],
        limit: limits.max_rows.checked_add(1),
    };
    let mut budget = Budget {
        rows: limits.max_rows,
        bytes: limits.max_bytes,
        copies: 1,
        per_row: 0,
        past_rows: crate::fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: crate::fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    let mut scan = asker.fetch_within(request, budget.clone())?;
    let mut layout = None;
    while let Some(page) = scan.next_page(budget.clone()).await {
        for batch in crate::describe::data(page, "scan")?.batches {
            budget.rows = budget.rows.saturating_sub(batch.num_rows() as u64);
            let Some(values) = named(&batch, column)?.as_string_opt::<i32>() else {
                return Ok(false);
            };
            for raw in values.iter().flatten() {
                let Some(date) = shape(raw) else {
                    return Ok(false);
                };
                // Leave boundary years to the common reader, which checks
                // the exact range of a signed nanosecond timestamp.
                let pattern = (raw.len(), date.time.map(|t| t.separator));
                if date.lead != Lead::Year
                    || !("1678"..="2261").contains(&date.fields[0])
                    || date.separators != ['-', '-']
                    || date.time.is_some_and(|t| {
                        t.zone.is_some() || t.fraction.is_some_and(|f| f.len() > 9)
                    })
                    || layout
                        .replace(pattern)
                        .is_some_and(|previous| previous != pattern)
                {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// A membership request filters the summed row's date but cannot check the
/// availability of intermediate rows or date a link created after the fact.
async fn can_push(graph: &Graph, group: &GroupPlan, asker: &Asker) -> Result<bool, CoreError> {
    for path in &group.paths {
        for (step, name) in path.steps.iter().zip(path.tables().into_iter().skip(1)) {
            let table = graph
                .table(name)
                .ok_or_else(|| internal("missing group path table"))?;
            if (!step.up && table.time_column.is_some())
                || asker.drops_rows(&table.source)
                || asker.count_undated(&table.source).await? != Some(0)
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The names the membership relation gives the parts where the source
/// serves the membership table: the group's key itself for one part; each
/// part, folded into the group's key, for several.
fn member_names(table: &ValueTable) -> Vec<String> {
    match table.several() {
        true => table.parts.clone(),
        false => vec![names::MEMBER_GROUP.to_owned()],
    }
}

/// The hidden columns of each membership table the source serves, folded
/// by the run from the relation's columns: its key, from the summed row's
/// key and the group's; and, for several parts, the group's key from the
/// parts.
pub(in crate::materialize) fn member_folds(
    tables: &[ValueTable],
    graph: &Graph,
) -> Result<Vec<PushedFold>, CoreError> {
    let mut folds = Vec::new();
    for table in tables.iter().filter(|t| t.served) {
        let Some(group) = &table.group else {
            continue;
        };
        let names = member_names(table);
        let Some((relation, answer)) = relation(graph, table, group, &names)? else {
            continue;
        };
        let fold = |column: &str, parts: Vec<String>| {
            let held: Vec<Option<&DescribedColumn>> =
                parts.iter().map(|p| answer.column(p)).collect();
            PushedFold {
                source: relation.source.clone(),
                column: column.to_owned(),
                exact: held
                    .iter()
                    .map(|c| {
                        c.is_some_and(|c| {
                            c.exact_number.is_some() && c.received.to_arrow() == DataType::Utf8
                        })
                    })
                    .collect(),
                types: held
                    .iter()
                    .map(|c| c.map_or(DataType::Null, |c| c.received.to_arrow()))
                    .collect(),
                parts,
            }
        };
        // The summed row's key as the relation names its columns: a key
        // of several folded as the summed table folds it.
        let membership = relation
            .membership
            .as_deref()
            .ok_or_else(|| internal("a served group's relation is no membership"))?;
        let mut key = membership.columns[..membership.key.names().len()].to_vec();
        if key.len() > 1 {
            folds.push(fold(names::MEMBER_ROW, key.clone()));
        }
        key.extend(names.iter().cloned());
        folds.push(fold(names::MEMBER_KEY, key));
        if table.several() {
            folds.push(fold(names::MEMBER_GROUP, names));
        }
    }
    Ok(folds)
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

/// A summed row, or a value's position, with the rows its path passed to
/// it, one for each step.
type Passed = (usize, Vec<usize>);

/// For each summed row, one part's values it reaches: each value's
/// position with the rows of the steps the part shares with another.
#[derive(Clone)]
struct Reach {
    row: usize,
    shared: Vec<usize>,
    linked: Option<i64>,
}

type Reaching = Vec<Vec<Reach>>;

struct Combination {
    row: usize,
    parts: Vec<usize>,
    linked: Option<i64>,
}

/// The summed rows a step down into a table leaves with no row: the summed
/// table's name where the step starts past it, the step's two columns, and
/// the rows.
type Lost = (Option<String>, String, String, BTreeSet<usize>);

/// What the summed rows reach, however it was read: each summed row's key
/// and date, each part's values, and each combination, a summed row and one
/// position in each part's values.
struct Reached {
    keys: ArrayRef,
    dates: Option<Vec<Option<i64>>>,
    values: Vec<ArrayRef>,
    combinations: Vec<Combination>,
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
                let columns = wanted.entry((*to).to_owned()).or_default();
                columns.insert(reached_column(step)?);
                if !step.up {
                    columns.extend(self.graph_table(to)?.time_column.clone());
                }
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
        let Some((relation, answer)) = self.pushed().await? else {
            return self.made(self.read_here().await?);
        };
        let Some(reached) = self.read_pushed(relation.clone(), &answer).await? else {
            return self.made(self.read_here().await?);
        };
        // The groups as the source groups the membership relation, where
        // it reads every read of it.
        let grouped = match self.groups_itself(&answer)? {
            true => Some(self.grouped_read(&relation, &answer).await?),
            false => None,
        };
        let (built, members) = self.made(reached)?;
        Ok((grouped.unwrap_or(built), members))
    }

    /// The group's table where the source serves the membership table
    /// ([`ValueTable::served`]): grouped by the source, the membership rows
    /// left with it; each part's rows holding no value counted by the
    /// source.
    pub(super) async fn served(&self) -> Result<Built, CoreError> {
        let (relation, answer) =
            relation(self.graph, self.table, self.group, &self.table.parts)?
                .ok_or_else(|| internal("a group the source serves has no membership relation"))?;
        let built = self.grouped_read(&relation, &answer).await?;
        self.warn_parts().await?;
        Ok(built)
    }

    /// Says each part read as it is now, and its table's rows holding no
    /// value of it: counted by the source where it declares the null test,
    /// else by a read of the column within the fallback's limits where it
    /// declares them, else not counted and not said.
    async fn warn_parts(&self) -> Result<(), CoreError> {
        for part in &self.table.columns {
            let holding = self.graph_table(&part.table)?;
            let nulls = null_count(self.asker, holding, std::slice::from_ref(&part.column)).await?;
            self.warn_part(part, nulls);
        }
        // The summed rows a step down into a table leaves with no row,
        // counted on the summed table, the membership rows left with the
        // source.
        let summed = self.graph_table(&self.group.summed)?;
        super::super::relationships::warn_unreached(
            self.asker,
            &summed.source.plain(),
            &self.down_steps()?,
        )
        .await?;
        Ok(())
    }

    /// Each step of the parts' paths going down into a table, once by its
    /// two columns, with the filters on the summed rows that reach it with a
    /// value to follow and that reach a row past it.
    fn down_steps(&self) -> Result<Vec<super::super::relationships::DownStep>, CoreError> {
        let mut steps: Vec<super::super::relationships::DownStep> = Vec::new();
        for path in &self.group.paths {
            let tables = path.tables();
            // Each step so far: a link's column, the table it reaches and
            // that table's column.
            let mut walked: Vec<(String, Relation, String)> = Vec::new();
            for (step, (from_table, next)) in path.steps.iter().zip(tables.iter().zip(&tables[1..]))
            {
                let (from, to) = (link_column(step)?, reached_column(step)?);
                let followed = (
                    from.clone(),
                    self.graph_table(next)?.source.plain(),
                    to.clone(),
                );
                let (source, target) = (format!("{from_table}.{from}"), format!("{next}.{to}"));
                if !step.up
                    && !steps
                        .iter()
                        .any(|s| s.source == source && s.target == target)
                {
                    let mut through = walked.clone();
                    through.push(followed.clone());
                    steps.push(super::super::relationships::DownStep {
                        source,
                        target,
                        reached: reaching(
                            &walked,
                            vec![Filter::NotNull {
                                column: from.clone(),
                            }],
                        ),
                        past: reaching(&through, Vec::new()),
                        first: walked.is_empty().then(|| followed.clone()),
                        summed: (!walked.is_empty()).then(|| self.group.summed.clone()),
                    });
                }
                walked.push(followed);
            }
        }
        Ok(steps)
    }

    /// Whether the source groups the membership relation, read as `answer`
    /// describes it: it reads every read of it, groups by several parts
    /// where there are several, and holds each part as the run compares
    /// it, a time not read from text.
    fn groups_itself(&self, answer: &Table) -> Result<bool, CoreError> {
        let can = self.asker.capabilities()?;
        Ok(can.group_member_reads
            && can.grouped_relations
            && (!self.table.several() || can.grouped_parts)
            && !text_clock(answer)
            && stored_parts(self.table, answer))
    }

    /// The group's table as the source groups `members`, the membership
    /// relation read as `answer` describes it: by one `scan` of the
    /// grouping, each group with how many membership rows it has and the
    /// earliest of their dates; the groups in their parts' order, keyed as
    /// [`Membership::made`] keys them.
    async fn grouped_read(&self, members: &Relation, answer: &Table) -> Result<Built, CoreError> {
        let parts = self
            .table
            .parts
            .iter()
            .map(|part| {
                answer
                    .column(part)
                    .ok_or_else(|| internal("a group's part is not its membership relation's"))
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let text =
            |c: &DescribedColumn| matches!(c.received, ColumnType::Utf8 | ColumnType::LargeUtf8);
        let float =
            |c: &DescribedColumn| matches!(c.received, ColumnType::Float32 | ColumnType::Float64);
        let several = self.table.several();
        let mut side = self.table.parts.clone();
        side.extend(answer.time_column.clone());
        let mut columns = self.table.parts.clone();
        columns.push(names::VALUE_ROWS.to_owned());
        columns.extend(
            answer
                .time_column
                .as_ref()
                .map(|_| names::VALUE_FIRST.to_owned()),
        );
        let grouping = Relation {
            group: Some(Box::new(sdm_contract::data::Grouped {
                columns: columns.clone(),
                sides: vec![sdm_contract::data::GroupedSide {
                    table: members.clone(),
                    columns: side,
                    members: true,
                }],
                cutoff: None,
                stored: None,
                binary_order: !several && text(parts[0]),
                floats: !several && float(parts[0]),
                parts: match several {
                    true => parts
                        .iter()
                        .map(|c| sdm_contract::data::GroupedPart {
                            binary_order: text(c),
                            floats: float(c),
                        })
                        .collect(),
                    false => Vec::new(),
                },
            })),
            ..Relation::named(self.table.name.clone())
        };
        let read = one_batch(
            &ask(
                self.asker,
                DataRequest::Scan {
                    table: grouping,
                    columns,
                    filters: Vec::new(),
                    limit: None,
                },
            )
            .await?,
        )?;
        let values = self
            .table
            .parts
            .iter()
            .map(|name| read_values(answer, name, named(&read, name)?))
            .collect::<Result<Vec<_>, CoreError>>()?;
        // The groups in their parts' order, part by part.
        let compared: Vec<ArrayRef> = values.iter().map(fallback::compared).collect();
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
        let mut order: Vec<usize> = (0..read.num_rows()).collect();
        order.sort_by(|&a, &b| converted.row(a).cmp(&converted.row(b)));
        let rows = self.grouped(&values, &order)?;
        let counted = arrow_cast::cast(named(&read, names::VALUE_ROWS)?, &DataType::Int64)
            .map_err(|_| internal("a grouping's count is not a count"))?;
        let counted = counted.as_primitive::<arrow_array::types::Int64Type>();
        let counts = order
            .iter()
            .map(|&at| usize::try_from(counted.value(at)).unwrap_or(0))
            .collect();
        // Each group's earliest date, read as the membership rows' dates are.
        let firsts = match &answer.time_column {
            Some(time) => {
                let earliest = named(&read, names::VALUE_FIRST)?;
                let batch = RecordBatch::try_new(
                    Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                        time,
                        earliest.data_type().clone(),
                        true,
                    )])),
                    vec![Arc::clone(earliest)],
                )
                .map_err(|_| internal("a grouping's earliest dates do not make a batch"))?;
                let at = self.times.read_ordered(self.asker, answer, batch, None)?;
                let dates = times_ns(named(&at, time)?, time)?;
                Some(order.iter().map(|&at| dates[at]).collect())
            }
            None => None,
        };
        let (index, converter) = indexed(rows.column(0))?;
        Ok(Built {
            table: self.table.clone(),
            rows,
            firsts,
            counts,
            pushed: None,
            index,
            converter,
            null_rows: 0,
        })
    }

    /// The membership relation the source builds the group's rows by,
    /// where it reads one, and the table its answer is read as: the summed
    /// row's key, each part's value and the summed row's date, each typed
    /// as its column. None on frames, and where a key, a link or the date
    /// is one the run makes itself, which no source holds.
    async fn pushed(&self) -> Result<Option<(Relation, Table)>, CoreError> {
        if self.frames.is_some() || !self.asker.capabilities()?.group_memberships {
            return Ok(None);
        }
        // A table whose key repeats is read by the first row of each key,
        // and one whose rows with no date are left out, without them
        // ([`crate::kept`]), which one statement cannot pick.
        if self
            .asker
            .drops_rows(&self.graph_table(&self.group.summed)?.source)
            || !can_push(self.graph, self.group, self.asker).await?
        {
            return Ok(None);
        }
        relation(self.graph, self.table, self.group, &self.table.parts)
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
        let local = text_clock(answer);
        // Request one extra row to distinguish an exact fit from truncation.
        let request = DataRequest::Scan {
            table: relation,
            columns: answer.columns.iter().map(|c| c.name.clone()).collect(),
            filters: Vec::new(),
            limit: if local {
                self.asker.fallback_limits()?.max_rows.checked_add(1)
            } else {
                None
            },
        };
        let data = if local {
            route_rows(self.asker, request).await?
        } else {
            ask(self.asker, request).await?
        };
        let rows = self.times.read(self.asker, answer, one_batch(&data)?)?;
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
        self.warn_parts().await?;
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
                .map(|row| Combination {
                    row,
                    parts: vec![row; values.len()],
                    linked: None,
                })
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
        // How many first steps each two parts' paths share: their values
        // are then read on the same row of the last table shared.
        let shared = shared_steps(&self.group.paths);
        // Each part's values, and the values each summed row reaches,
        // positions in them with the rows of its shared steps, each value
        // once on those rows.
        let mut values: Vec<ArrayRef> = Vec::new();
        let mut reached: Vec<Reaching> = Vec::new();
        let mut lost = Vec::new();
        for (index, (path, part)) in self.group.paths.iter().zip(&self.table.columns).enumerate() {
            let (held, pairs) = self.followed(path, part, summed_rows, &rows, &mut lost)?;
            self.warn_part(part, Some(held.null_count()));
            let compared = fallback::compared(&held);
            let converter = RowConverter::new(vec![SortField::new(compared.data_type().clone())])
                .map_err(|_| not_yet("value_type"))?;
            let converted = converter
                .convert_columns(&[compared])
                .map_err(|_| not_yet("value_type"))?;
            let kept = shared[index].iter().copied().max().unwrap_or(0);
            let mut each: Reaching = vec![Vec::new(); summed_rows.num_rows()];
            // A foreign key on the fact is known with the fact. A link
            // stored in a child row is only known when that row arrives.
            let mut links = Vec::new();
            for (index, (step, name)) in path
                .steps
                .iter()
                .zip(path.tables().into_iter().skip(1))
                .enumerate()
            {
                if !step.up
                    && let Some(time) = &self.graph_table(name)?.time_column
                {
                    links.push((index, times_ns(named(rows(name)?, time)?, time)?));
                }
            }
            let mut seen = BTreeMap::new();
            for (summed_row, passed) in pairs {
                let at = passed.last().copied().unwrap_or(summed_row);
                if held.is_null(at) {
                    continue;
                }
                let linked = links
                    .iter()
                    .filter_map(|(i, dates)| dates[passed[*i]])
                    .max();
                let on = passed[..kept].to_vec();
                let key = (summed_row, on.clone(), converted.row(at).owned());
                let choices = &mut each[summed_row];
                let index = *seen.entry(key).or_insert_with(|| {
                    choices.push(Reach {
                        row: at,
                        shared: on,
                        linked,
                    });
                    choices.len() - 1
                });
                choices[index].linked = choices[index].linked.min(linked);
            }
            values.push(held);
            reached.push(each);
        }
        // The summed rows a step down into a table leaves with no row: they
        // count for no group. Each step once a run.
        for (summed, source, target, rows) in &lost {
            if self.asker.first_count(source, target)
                && let Some(warning) = super::super::relationships::unreached(
                    summed.as_deref(),
                    source,
                    target,
                    rows.len(),
                )
            {
                self.asker.warn(warning);
            }
        }
        // Each summed row's combinations: one value of each part, every
        // combination of them whose parts sharing steps were read on the
        // same rows of those steps.
        let mut combinations = Vec::new();
        for summed_row in 0..summed_rows.num_rows() {
            let mut made: Vec<Vec<&Reach>> = vec![Vec::new()];
            for (index, each) in reached.iter().enumerate() {
                let shared = &shared[index];
                made = made
                    .iter()
                    .flat_map(|before| {
                        each[summed_row]
                            .iter()
                            .filter(move |part| {
                                before.iter().enumerate().all(|(earlier, other)| {
                                    let steps = shared[earlier];
                                    other.shared[..steps] == part.shared[..steps]
                                })
                            })
                            .map(move |entry| {
                                let mut next = before.clone();
                                next.push(entry);
                                next
                            })
                    })
                    .collect();
            }
            combinations.extend(made.into_iter().map(|parts| Combination {
                row: summed_row,
                parts: parts.iter().map(|p| p.row).collect(),
                linked: parts.iter().filter_map(|p| p.linked).max(),
            }));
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
        let combinations: Vec<_> = combinations
            .into_iter()
            .filter(|c| {
                keys.is_valid(c.row)
                    && c.parts.iter().zip(&values).all(|(&at, v)| v.is_valid(at))
                    // A summed row with no date makes no membership row, as
                    // frames leave an undated row of a dated table out.
                    && dates.as_ref().is_none_or(|d| d[c.row].is_some())
            })
            .collect();
        let parts = values
            .iter()
            .enumerate()
            .map(|(part, held)| {
                let at: Vec<usize> = combinations.iter().map(|c| c.parts[part]).collect();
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
        let rows: Vec<usize> = combinations.iter().map(|c| c.row).collect();
        let row_keys = crate::subgraph::key_values(summed, summed_key, &take(&keys, &rows)?)?;
        let date = |at: usize| {
            dates
                .as_ref()
                .and_then(|d| d[rows[at]])
                .max(combinations[at].linked)
        };
        let mut kept: Vec<(Option<Key>, usize, Option<i64>, usize)> = (0..combinations.len())
            .map(|at| {
                let group = order[&converted.row(at).owned()];
                (row_keys[at].clone(), group, date(at), at)
            })
            .collect();
        // Each summed key once for each group, by its first row read, as a
        // table whose key repeats is kept by its first row.
        // For the same fact and group, the earliest complete path suffices.
        kept.sort_by(|a, b| (&a.0, a.1, rows[a.3], a.2).cmp(&(&b.0, b.1, rows[b.3], b.2)));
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
        // visible once the fact and its links are known.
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
        if let Some(time) = &self.graph_table(&self.group.members)?.time_column {
            fields.push(arrow_schema::Field::new(
                time,
                DataType::Timestamp(ArrowUnit::Nanosecond, None),
                true,
            ));
            arrays.push(Arc::new(TimestampNanosecondArray::from_iter(
                kept.iter().map(|k| k.2),
            )));
        }
        let members = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a group's membership rows do not make one batch"))?;
        let mut counts = vec![0; first_at.len()];
        let mut firsts: Vec<Option<i64>> = vec![None; first_at.len()];
        for (at, &group) in group_of.iter().enumerate() {
            counts[group] += 1;
            if let Some(date) = dates.as_ref().and_then(|d| d[summed_at[at]]) {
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
    /// first combination, under its key; each value as the groups compare
    /// it ([`fallback::compared`]), so a float's -0.0 is written 0.0, as a
    /// source grouping the rows writes it.
    fn grouped(&self, parts: &[ArrayRef], first_at: &[usize]) -> Result<RecordBatch, CoreError> {
        let parts = parts
            .iter()
            .map(|values| take(&fallback::compared(values), first_at))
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
    /// and each (summed row, rows passed) pair the path reaches, the rows
    /// passed one for each step, the last the row the value is read on (the
    /// summed row where the path has no step). A null or a key naming no
    /// row reaches nothing.
    ///
    /// Each step going down into a table records in `lost` the summed rows
    /// that reached its first table with a value to follow but no row past
    /// it, by the step's two columns, with the summed table's name where the
    /// step starts past it.
    fn followed<'b>(
        &self,
        path: &JoinPath,
        part: &ColumnRef,
        summed: &'b RecordBatch,
        rows: &impl Fn(&str) -> Result<&'b RecordBatch, CoreError>,
        lost: &mut Vec<Lost>,
    ) -> Result<(ArrayRef, Vec<Passed>), CoreError> {
        let mut pairs: Vec<Passed> = (0..summed.num_rows()).map(|r| (r, Vec::new())).collect();
        let mut at = self.graph_table(&self.group.summed)?;
        let mut held = summed;
        let tables = path.tables();
        for (at_step, (step, next)) in path.steps.iter().zip(&tables[1..]).enumerate() {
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
            let reached: BTreeSet<usize> = pairs
                .iter()
                .filter(|(summed_row, passed)| {
                    keys[passed.last().copied().unwrap_or(*summed_row)].is_some()
                })
                .map(|(summed_row, _)| *summed_row)
                .collect();
            pairs = pairs
                .into_iter()
                .flat_map(|(summed_row, passed)| {
                    let row = passed.last().copied().unwrap_or(summed_row);
                    keys[row]
                        .as_ref()
                        .and_then(|key| by_key.get(key))
                        .into_iter()
                        .flatten()
                        .map(move |&next_row| {
                            let mut passed = passed.clone();
                            passed.push(next_row);
                            (summed_row, passed)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            if !step.up {
                let past: BTreeSet<usize> =
                    pairs.iter().map(|(summed_row, _)| *summed_row).collect();
                lost.push((
                    (at_step > 0).then(|| self.group.summed.clone()),
                    format!("{}.{from}", at.name),
                    format!("{next}.{to}"),
                    reached.difference(&past).copied().collect(),
                ));
            }
            at = next_table;
            held = next_rows;
        }
        let values = read_values(at, &part.column, named(held, &part.column)?)?;
        Ok((values, pairs))
    }

    /// Says `part` is read as it is now, and the `nulls` rows of its table
    /// holding no value of it, which reach no group, where they were
    /// counted.
    fn warn_part(&self, part: &ColumnRef, nulls: Option<usize>) {
        let column = format!("{}.{}", part.table, part.column);
        self.asker.warn(
            CoreWarning::new(
                Sentence::ValuesReadAsNow,
                "a column's values are read as they are now",
            )
            .with_fields([("column", Detail::text(&column))]),
        );
        if let Some(nulls) = nulls.filter(|n| *n > 0) {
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

/// The group's membership relation, where the source can read one, and the
/// table its rows are read as: the summed row's key, each part's value,
/// named by `names`, and the summed row's date, each typed as its column.
/// A key, or a link walked up, of several columns is named by its columns
/// where the source reads them ([`ValueTable::paths`]). None where a key,
/// a link or the date is one the run makes itself, which no source holds.
fn relation(
    graph: &Graph,
    table: &ValueTable,
    group: &GroupPlan,
    names: &[String],
) -> Result<Option<(Relation, Table)>, CoreError> {
    let at = |name: &str| {
        graph
            .table(name)
            .ok_or_else(|| internal("a table of a group's path is not the graph's"))
    };
    let summed = at(&group.summed)?;
    let held = |on: &Table, column: &str| {
        table.held(&on.name, column).filter(|columns| {
            // A part the run reads as a time from text is folded as that
            // time, not as the source holds it.
            columns.len() == 1
                || !columns
                    .iter()
                    .any(|c| on.column(c).is_some_and(read_as_times))
        })
    };
    let Some(key) = summed.primary_key.as_deref().and_then(|k| held(summed, k)) else {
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
    let mut columns = match key.as_slice() {
        [one] => vec![column(summed, one, names::MEMBER_ROW)?],
        several => several
            .iter()
            .enumerate()
            .map(|(at, part)| column(summed, part, &format!("{}_{at}", names::MEMBER_ROW)))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut parts = Vec::with_capacity(group.paths.len());
    for ((path, part), name) in group.paths.iter().zip(&table.columns).zip(names) {
        let tables = path.tables();
        let mut steps = Vec::with_capacity(path.steps.len());
        for (step, (here, next)) in path.steps.iter().zip(tables.iter().zip(&tables[1..])) {
            let (from, to) = (link_column(step)?, reached_column(step)?);
            let (Some(from), Some(to)) = (held(at(here)?, &from), held(at(next)?, &to)) else {
                return Ok(None);
            };
            // A link of several columns walked down is counted by filters
            // naming its folded columns, which the source does not hold.
            if from.len() != to.len() || (from.len() > 1 && !step.up) {
                return Ok(None);
            }
            steps.push(MembershipStep {
                from: Columns::of(from),
                table: at(next)?.source.clone(),
                to: Columns::of(to),
            });
        }
        columns.push(column(at(&part.table)?, &part.column, name)?);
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
            key: Columns::of(key),
            time: time.map(|(read, _)| read),
            parts,
            columns: columns.iter().map(|c| c.name.clone()).collect(),
        })),
        ..Relation::named(group.members.clone())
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

/// The filters on the summed rows that reach, along `steps` (each a link's
/// column, the table it reaches and that table's column), a row meeting
/// `last`: `last` itself where there is no step.
fn reaching(steps: &[(String, Relation, String)], last: Vec<Filter>) -> Vec<Filter> {
    steps
        .iter()
        .rev()
        .fold(last, |filters, (column, table, key)| {
            vec![Filter::HasRows {
                column: column.clone(),
                table: table.clone(),
                key: key.clone(),
                filters,
                at_least: 1,
            }]
        })
}

/// For each two of `paths`, how many first steps they share, the same link
/// walked the same way; none for a path with itself.
fn shared_steps(paths: &[JoinPath]) -> Vec<Vec<usize>> {
    paths
        .iter()
        .enumerate()
        .map(|(one, a)| {
            paths
                .iter()
                .enumerate()
                .map(|(other, b)| match one == other {
                    true => 0,
                    false => a
                        .steps
                        .iter()
                        .zip(&b.steps)
                        .take_while(|(x, y)| x.link == y.link && x.up == y.up)
                        .count(),
                })
                .collect()
        })
        .collect()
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
