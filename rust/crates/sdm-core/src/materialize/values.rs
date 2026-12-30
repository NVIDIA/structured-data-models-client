// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables of a column's values, or of several columns' combinations, as a
//! run builds them (`docs/development/designs/per-value-entities.md`).
//!
//! The query's validation writes each table into the validated query
//! (the parser's `validator::values`): its name, its key and the columns
//! linked to it. A run adds each to its graph ([`add`]) and
//! builds its rows once ([`build`]): one row per distinct non-null value
//! the linked columns hold, grouped by the row format's order of the
//! values as SQL compares them (`-0.0` and `0.0` one value, every NaN one),
//! text by its bytes. A row holds the value alone; the request sends it
//! twice, as the key, which the model reads as an identifier, and as a
//! feature of the grouping column's own semantic type
//! ([`Values::attributed`]). Every row holding a value is one of its
//! members; the query's entity filter only picks values.
//!
//! A table of several columns of one table holds one row per distinct
//! combination with no missing part, ordered part by part: its key, the
//! combination folded as a key of several columns is ([`folds`]), and each
//! column, sent as a feature of its own semantic type. The table holding
//! the columns links to it by the same fold. The run always builds it
//! from its own reads ([`combined`]).
//!
//! A value is an example at an anchor only where one of its member rows
//! exists by then, by the members' own time column, read as the examples
//! are drawn ([`Firsts`]); where the members have no time column, every
//! value is an example at every anchor.
//!
//! In memory, the frames are grouped and the graph's snapshot prepared
//! again with the tables. A provider's rows are read by a `scan` of the
//! columns the tables need, and the tables held in memory for the run
//! ([`Asker::hold`]) (the design's `Scan` fallback, every path's).
//!
//! The draw of values is the same on every path ([`Values::draw`]): each
//! value's rank in that order, from 1, ordered by RS-2's seeded hash of the
//! rank, then by the rank, the first `n` kept.

mod membership;

pub(super) use membership::{MEMBER_AVAILABLE, member_folds, serve};

use super::*;
use crate::fallback;
use arrow_row::{OwnedRow, RowConverter, SortField};
use sdm_contract::data::Relation;
use sdm_contract::ops::DescribedColumn;
use sdm_contract::plan::{GroupPlan, QueryTable};
use sdm_contract::pql::HopKey;
use sdm_engine::random::hash;

/// A table of a column's values, or of several columns' combinations, as
/// a run builds it: its definition, the plan's.
#[derive(Debug, Clone)]
pub(super) struct ValueTable {
    pub name: String,
    /// The key the run reads: the values, under the name of the column
    /// holding them; for several columns, the column their combinations
    /// fold into ([`names::folded_key`]).
    pub key: String,
    /// The key's columns, named as the columns holding them, in the order
    /// the query writes them.
    pub parts: Vec<String>,
    /// The columns linked to the table, one for each of [`ValueTable::parts`].
    pub columns: Vec<ColumnRef>,
    /// The entity's columns, where the query predicts for each value or
    /// combination.
    pub entity: Option<HopKey>,
    /// Where the table is a group across tables: how its rows are made
    /// ([`membership`]).
    pub group: Option<GroupPlan>,
    /// Whether the source serves the group's membership table on every
    /// read, and groups it into the group's table ([`membership::serve`]).
    pub served: bool,
    /// The run's keys and links of several columns, each with the columns
    /// it folds, where the source serves the group naming those columns
    /// ([`sdm_contract::data::ProviderCapabilities::group_member_paths`]).
    pub paths: Vec<sdm_contract::graph::FoldedKey>,
}

impl ValueTable {
    /// Whether the table holds combinations of several columns.
    fn several(&self) -> bool {
        self.parts.len() > 1
    }

    /// The columns of `table` the source holds `column` as: itself, or the
    /// columns the run folds into it ([`ValueTable::paths`]); none for
    /// another column the run makes itself.
    fn held(&self, table: &str, column: &str) -> Option<Vec<String>> {
        if !names::is_reserved(column) {
            return Some(vec![column.to_owned()]);
        }
        self.paths
            .iter()
            .find(|f| f.table == table && f.column == column)
            .map(|f| f.parts.clone())
    }

    /// The table holding the columns; for a group across tables, the
    /// table whose rows it counts.
    fn members(&self) -> Result<&str, CoreError> {
        if let Some(group) = &self.group {
            return Ok(&group.summed);
        }
        self.columns
            .first()
            .map(|c| c.table.as_str())
            .ok_or_else(|| internal("a table of values links no column"))
    }

    /// The columns as a message names them: `table.column`, or
    /// `table.(a, b)` for several; a group across tables as
    /// [`names::group_shown`] writes it.
    fn shown(&self) -> String {
        if self.group.is_some() {
            let parts: Vec<(String, String)> = self
                .columns
                .iter()
                .map(|c| (c.table.clone(), c.column.clone()))
                .collect();
            return names::group_shown(&parts);
        }
        let table = self.members().unwrap_or(&self.name);
        match self.columns.as_slice() {
            [one] => format!("{table}.{}", one.column),
            several => {
                let names: Vec<&str> = several.iter().map(|c| c.column.as_str()).collect();
                format!("{table}.{}", names::columns_text(&names))
            }
        }
    }
}

/// The tables of values a run adds to its graph: the plan's `tables`, a
/// group's paths read by the run's keys of several columns, `folds`, as
/// the engine reads them.
pub(super) fn tables(
    tables: &[QueryTable],
    folds: &[sdm_contract::graph::FoldedKey],
) -> Vec<ValueTable> {
    let hidden = crate::pql::HiddenKeys(folds);
    tables
        .iter()
        .map(|t| ValueTable {
            name: t.name.clone(),
            key: match t.key.as_slice() {
                [one] => one.clone(),
                several => names::folded_key(several),
            },
            parts: t.key.clone(),
            columns: t.columns.clone(),
            entity: t.entity.clone(),
            group: t.group.clone().map(|mut group| {
                hidden.group(&mut group);
                group
            }),
            served: false,
            paths: Vec::new(),
        })
        .collect()
}

/// The hidden columns of the tables of several columns' combinations: the
/// key of each, and the column of the table holding the columns that
/// links to it, each folded from the columns as a key of several columns
/// is (`composite-keys.md`).
pub(super) fn folds(tables: &[ValueTable]) -> Vec<sdm_contract::graph::FoldedKey> {
    let mut folds = Vec::new();
    for table in tables.iter().filter(|t| t.several()) {
        folds.push(sdm_contract::graph::FoldedKey {
            table: table.name.clone(),
            column: table.key.clone(),
            parts: table.parts.clone(),
        });
        // A group's membership table holds the folded key itself.
        if table.group.is_some() {
            continue;
        }
        let parts: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
        if let Ok(members) = table.members() {
            folds.push(sdm_contract::graph::FoldedKey {
                table: members.to_owned(),
                column: names::folded_key(&parts),
                parts,
            });
        }
    }
    folds
}

/// Whether the run reads `column`'s values as times from values of
/// another type, text or numbers: a source groups them as it stores them,
/// never as the run reads its rows.
fn read_as_times(column: &DescribedColumn) -> bool {
    column.stype == Stype::Timestamp
        && !matches!(
            column.received,
            ColumnType::Timestamp { .. } | ColumnType::Date32
        )
}

/// For each table of several columns' combinations whose table holding
/// the columns, in `graph`, stores one as text the run reads as times: that
/// table, the column the combinations fold into, and which parts it reads
/// so, folded as those times ([`crate::folding::Folds::times_of`]). A
/// column the schema folds already (`folded`), a key of several columns,
/// is left as it is.
pub(super) fn timed_parts(
    tables: &[ValueTable],
    graph: &Graph,
    folded: &[sdm_contract::graph::FoldedKey],
) -> Vec<(String, String, Vec<bool>)> {
    let mut timed = Vec::new();
    for table in tables.iter().filter(|t| t.several()) {
        let Ok(members) = table.members() else {
            continue;
        };
        let Some(holding) = graph.table(members) else {
            continue;
        };
        let parts: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
        let column = names::folded_key(&parts);
        if folded
            .iter()
            .any(|f| f.table == members && f.column == column)
        {
            continue;
        }
        let read: Vec<bool> = parts
            .iter()
            .map(|p| holding.column(p).is_some_and(read_as_times))
            .collect();
        if read.iter().any(|r| *r) {
            timed.push((members.to_owned(), column, read));
        }
    }
    timed
}

/// The hidden key of a table of several columns' combinations the
/// provider builds: its relation's source, the key and its parts, each
/// part held as the exact text of numbers or not and of the type the table
/// holding the columns gives it ([`crate::folding::Folds::with_column`]).
pub(super) struct PushedFold {
    pub source: Vec<String>,
    pub column: String,
    pub parts: Vec<String>,
    pub exact: Vec<bool>,
    pub types: Vec<DataType>,
}

/// Each table of `tables` of several columns' combinations that the
/// provider builds by its relation in `pushed`, read by its key: the run
/// asks for the parts and folds them as the table holding them folds them.
pub(super) fn pushed_folds(
    tables: &[ValueTable],
    pushed: &[Option<Relation>],
    graph: &Graph,
) -> Vec<PushedFold> {
    let mut found = Vec::new();
    for (table, relation) in tables.iter().zip(pushed) {
        let Some(relation) = relation.as_ref().filter(|_| table.several()) else {
            continue;
        };
        let Some(holding) = table.members().ok().and_then(|m| graph.table(m)) else {
            continue;
        };
        let held: Vec<Option<&DescribedColumn>> = table
            .columns
            .iter()
            .map(|c| holding.column(&c.column))
            .collect();
        found.push(PushedFold {
            source: relation.source.clone(),
            column: table.key.clone(),
            parts: table.parts.clone(),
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
        });
    }
    found
}

/// The grouped relation the provider builds `table` by, where it reads
/// the core's grouped relations (`pushdown`), of several columns where it
/// reads those (`parts`). `None` where the run builds the table from its
/// own reads, as it does for times it reads from text.
fn pushed(
    graph: &Graph,
    table: &ValueTable,
    pushdown: bool,
    parts: bool,
) -> Result<Option<Relation>, CoreError> {
    if !pushdown || (table.several() && !parts) {
        return Ok(None);
    }
    for linked in &table.columns {
        // A table whose time the run derives is held in memory, so the
        // values are grouped here (`sdm_schema::derive`).
        if graph
            .table(&linked.table)
            .and_then(|t| t.time_column.as_deref())
            .is_some_and(sdm_contract::names::is_reserved)
        {
            return Ok(None);
        }
    }
    let members = table
        .columns
        .last()
        .ok_or_else(|| internal("a table of values links no column"))?;
    let held = |linked: &ColumnRef| {
        graph
            .table(&linked.table)
            .and_then(|t| t.column(&linked.column))
            .ok_or_else(|| internal("a table of values' column is not the graph's"))
    };
    let linked = table
        .columns
        .iter()
        .map(held)
        .collect::<Result<Vec<_>, CoreError>>()?;
    if linked.iter().any(|c| read_as_times(c)) {
        return Ok(None);
    }
    let text = |c: &DescribedColumn| matches!(c.received, ColumnType::Utf8 | ColumnType::LargeUtf8);
    let float =
        |c: &DescribedColumn| matches!(c.received, ColumnType::Float32 | ColumnType::Float64);
    let column = held(members)?;
    // The members' time, so the source gives each value's earliest member
    // time beside how many members hold it.
    let time = graph
        .table(&members.table)
        .and_then(|t| t.time_column.clone());
    let source = |linked: &ColumnRef| {
        graph
            .table(&linked.table)
            .map(|t| t.source.clone())
            .ok_or_else(|| internal("a linked column's table is not the graph's"))
    };
    let (keys, sides, grouped_parts) = if table.several() {
        // One side, the table holding the columns, each combination of
        // them a value.
        let mut columns: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
        columns.extend(time.clone());
        let side = sdm_contract::data::GroupedSide {
            table: source(members)?,
            columns,
            members: true,
        };
        let grouped_parts = linked
            .iter()
            .map(|c| sdm_contract::data::GroupedPart {
                binary_order: text(c),
                floats: float(c),
            })
            .collect();
        (table.parts.clone(), vec![side], grouped_parts)
    } else {
        let sides = table
            .columns
            .iter()
            .map(|linked| {
                let counted = linked == members;
                let mut columns = vec![linked.column.clone()];
                if counted {
                    columns.extend(time.clone());
                }
                Ok(sdm_contract::data::GroupedSide {
                    table: source(linked)?,
                    columns,
                    members: counted,
                })
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        (vec![table.key.clone()], sides, Vec::new())
    };
    let mut columns = keys;
    columns.push(names::VALUE_ROWS.to_owned());
    if time.is_some() {
        columns.push(names::VALUE_FIRST.to_owned());
    }
    // Every member is counted, and the earliest of all of them read: no
    // cutoff.
    let group = sdm_contract::data::Grouped {
        columns,
        sides,
        cutoff: None,
        stored: None,
        binary_order: grouped_parts.is_empty() && text(column),
        floats: grouped_parts.is_empty() && float(column),
        parts: grouped_parts,
    };
    Ok(Some(Relation {
        group: Some(Box::new(group)),
        ..Relation::named(table.name.clone())
    }))
}

/// The key of a table of values, as the column `column` holding its
/// values is read, a time read from text as a time: an identifier, never
/// null, each value once.
fn key_column(name: &str, column: &DescribedColumn) -> DescribedColumn {
    DescribedColumn {
        name: name.to_owned(),
        received: if read_as_times(column) {
            ColumnType::Timestamp {
                unit: sdm_contract::types::Unit::Ns,
                zone: None,
            }
        } else {
            column.received.clone()
        },
        dtype: column.dtype,
        stype: Stype::Id,
        timestamp_format: None,
        stype_before_key: None,
        nullable: false,
        unique: true,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

/// The column several columns' combinations fold into: text, an
/// identifier, as a key of several columns is folded
/// (`sdm_schema::fold`).
fn folded_column(name: &str, unique: bool) -> DescribedColumn {
    DescribedColumn {
        name: name.to_owned(),
        received: ColumnType::Utf8,
        dtype: Dtype::String,
        stype: Stype::Id,
        timestamp_format: None,
        stype_before_key: None,
        nullable: !unique,
        unique,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

/// Each table of values added to `graph`, with a link from each column
/// holding its values: read through the grouped relation the provider
/// builds it by, where `pushdown` allows, and `parts` for several columns
/// ([`pushed`]). A table of several
/// columns' combinations holds its key and each column, typed as `frames`
/// hold it where the run reads frames, and is linked by the column the
/// combinations fold into, added to the table holding them. The grouped
/// relations, in the tables' order.
pub(super) fn add(
    graph: &mut Graph,
    tables: &[ValueTable],
    pushdown: bool,
    parts: bool,
    frames: Option<&frames::FrameGraph>,
) -> Result<Vec<Option<Relation>>, CoreError> {
    let mut relations = Vec::with_capacity(tables.len());
    for table in tables {
        // A group across tables is made in memory on every source.
        if let Some(group) = &table.group {
            membership::add(graph, table, group, frames)?;
            relations.push(None);
            continue;
        }
        let grouped = pushed(graph, table, pushdown, parts)?;
        let holding = graph
            .table(table.members()?)
            .ok_or_else(|| internal("a table of values' columns are not the graph's"))?;
        let linked = table
            .columns
            .iter()
            .map(|c| {
                holding
                    .column(&c.column)
                    .cloned()
                    .ok_or_else(|| internal("a table of values' column is not the graph's"))
            })
            .collect::<Result<Vec<_>, CoreError>>()?;
        let columns = match linked.as_slice() {
            // The value alone, as the column holding it is read.
            [column] => vec![key_column(&table.key, column)],
            // The combination, and each column as the table holding it
            // reads it.
            several => {
                let mut columns = vec![folded_column(&table.key, true)];
                for (part, column) in table.parts.iter().zip(several) {
                    // A time as frames hold it: of no zone, in nanoseconds.
                    let received = match frames {
                        Some(frames) => ColumnType::from_arrow(
                            part,
                            &frames.column_type(&holding.name, &column.name)?,
                        )?,
                        None if column.stype == Stype::Timestamp => ColumnType::Timestamp {
                            unit: sdm_contract::types::Unit::Ns,
                            zone: None,
                        },
                        None => column.received.clone(),
                    };
                    columns.push(DescribedColumn {
                        name: part.clone(),
                        received,
                        nullable: false,
                        unique: false,
                        ..column.clone()
                    });
                }
                columns
            }
        };
        let members = holding.name.clone();
        if table.several() {
            let folded = names::folded_key(
                &table
                    .columns
                    .iter()
                    .map(|c| c.column.clone())
                    .collect::<Vec<_>>(),
            );
            let holding = graph
                .tables
                .iter_mut()
                .find(|t| t.name == members)
                .ok_or_else(|| internal("a table of values' columns are not the graph's"))?;
            if holding.column(&folded).is_none() {
                holding.columns.push(folded_column(&folded, false));
            }
            graph
                .edges
                .push(GraphLink::one(&members, &folded, &table.name, &table.key));
        } else {
            for linked in &table.columns {
                graph.edges.push(GraphLink::one(
                    &linked.table,
                    &linked.column,
                    &table.name,
                    &table.key,
                ));
            }
        }
        graph.tables.push(Table {
            name: table.name.clone(),
            source: grouped
                .clone()
                .unwrap_or_else(|| Relation::named(table.name.clone())),
            columns,
            primary_key: Some(table.key.clone()),
            time_column: None,
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
        });
        relations.push(grouped);
    }
    Ok(relations)
}

/// One table of values as the run built it.
pub(super) struct Built {
    pub table: ValueTable,
    /// Its rows, in the order of their values: the key alone.
    rows: RecordBatch,
    /// The earliest time of a member row holding each value, where the
    /// run read the members and their table has a time column.
    firsts: Option<Vec<Option<i64>>>,
    /// How many members hold each value; empty where the provider builds
    /// the table.
    counts: Vec<usize>,
    /// The grouped relation the provider builds the table by, where it
    /// does: its rows are then the values only.
    pushed: Option<Relation>,
    /// The values in the row format, each to its row.
    index: BTreeMap<OwnedRow, usize>,
    converter: RowConverter,
    /// How many rows of the entity's table hold no value.
    pub null_rows: usize,
}

/// The tables of values a run built, and the graph it reads them through.
pub(super) struct Values {
    pub built: Vec<Built>,
    /// Group keys requiring more than the model timestamp's six decimals.
    exact_times: BTreeSet<String>,
    /// The frames with the tables added, where the run reads frames.
    pub frames: Option<frames::FrameGraph>,
}

/// A linked column's rows as read: the batch, read for its times.
struct Linked {
    column: ColumnRef,
    rows: RecordBatch,
}

/// The rows of `table` holding `columns`: a frame's admitted rows, or a
/// provider's by one `scan`, read for its times.
async fn rows_of(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    times: &Times,
    table: &Table,
    columns: &[String],
) -> Result<RecordBatch, CoreError> {
    if let Some(frames) = frames {
        return frames.admitted(&table.name);
    }
    let read = one_batch(
        &ask(
            asker,
            DataRequest::Scan {
                table: table.source.clone(),
                columns: columns.to_vec(),
                filters: Vec::new(),
                limit: None,
            },
        )
        .await?,
    )?;
    times.read(asker, table, read)
}

/// Builds each table of values over the rows of the columns linked to it,
/// and the graph the run reads them through: for frames, the frames with
/// the tables added; for a provider, the tables held in memory.
pub(super) async fn build(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    graph: &Graph,
    times: &Times,
    tables: &[ValueTable],
    pushed: &[Option<Relation>],
) -> Result<Values, CoreError> {
    let mut built = Vec::new();
    let mut replaced: BTreeMap<String, RecordBatch> = BTreeMap::new();
    for (table, relation) in tables.iter().zip(pushed) {
        if let Some(relation) = relation {
            built.push(scanned(asker, graph, times, table, relation).await?);
            continue;
        }
        if let Some(group) = &table.group {
            let made = membership::Membership {
                asker,
                frames,
                graph,
                times,
                table,
                group,
            };
            // The membership rows are the source's, read on demand.
            if table.served {
                built.push(made.served().await?);
                continue;
            }
            let (table_built, members) = made.build().await?;
            // The membership table is read as the group's table is.
            if frames.is_none() {
                asker.hold(Relation::named(group.members.clone()), members);
            } else {
                replaced.insert(group.members.clone(), members);
            }
            built.push(table_built);
            continue;
        }
        if table.several() {
            let (table_built, members) = combined(asker, frames, graph, times, table).await?;
            if let Some((name, rows)) = members {
                replaced.insert(name, rows);
            }
            built.push(table_built);
            continue;
        }
        let members = table
            .columns
            .last()
            .ok_or_else(|| internal("a table of values links no column"))?;
        let mut linked = Vec::new();
        let mut null_rows = 0;
        for column in &table.columns {
            let holding = graph
                .table(&column.table)
                .ok_or_else(|| internal("a linked column's table is not the graph's"))?;
            // The columns the table of values reads: its values, and the
            // members' time.
            let mut wanted: BTreeSet<String> = BTreeSet::from([column.column.clone()]);
            if let Some(time) = &holding.time_column {
                wanted.insert(time.clone());
            }
            let wanted = holding.ordered(&wanted);
            let rows = rows_of(asker, frames, times, holding, &wanted).await?;
            if table.entity.is_some() {
                null_rows = named(&rows, &column.column)?.null_count();
            }
            linked.push(Linked {
                column: column.clone(),
                rows,
            });
        }
        let mut table_built = grouped(graph, table, members, &linked)?;
        table_built.null_rows = null_rows;
        built.push(table_built);
    }
    // Decide from the complete group index once. A batch with only whole
    // microseconds must use the same key type as a later, finer batch.
    let mut exact_times = BTreeSet::new();
    for value in &built {
        let key = named(&value.rows, &value.table.key)?;
        if let Some(times) = key.as_primitive_opt::<TimestampNanosecondType>()
            && times.iter().flatten().any(|ns| ns % 1_000 != 0)
        {
            exact_times.insert(value.table.name.clone());
        }
        if value.pushed.is_some() {
            continue;
        }
        if frames.is_none() {
            asker.hold(
                sdm_contract::data::Relation::named(value.table.name.clone()),
                value.rows.clone(),
            );
        } else {
            replaced.insert(value.table.name.clone(), value.rows.clone());
        }
    }
    let frames = frames
        .map(|frames| frames.with_tables(graph, replaced))
        .transpose()?;
    Ok(Values {
        built,
        frames,
        exact_times,
    })
}

/// A table of values the provider builds by `relation`, as the run reads
/// it: its values, how many members hold each and the earliest of their
/// times, by one `scan` of the grouped relation, and the rows of the
/// entity's table holding null.
async fn scanned(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    table: &ValueTable,
    relation: &Relation,
) -> Result<Built, CoreError> {
    let columns = relation
        .group
        .as_ref()
        .map(|g| g.columns.clone())
        .ok_or_else(|| internal("a pushed table of values is no grouped relation"))?;
    let read = one_batch(
        &ask(
            asker,
            DataRequest::Scan {
                table: relation.clone(),
                columns: columns.clone(),
                filters: Vec::new(),
                limit: None,
            },
        )
        .await?,
    )?;
    // The values in their order, whatever order the source gave them in:
    // the run draws from them by their ranks in it, as from a table it
    // builds itself ([`Built::draw`]).
    let read = in_values_order(
        &read,
        if table.several() {
            &table.parts
        } else {
            std::slice::from_ref(&table.key)
        },
    )?;
    let counted = arrow_cast::cast(named(&read, names::VALUE_ROWS)?, &DataType::Int64)
        .map_err(|_| internal("a grouped relation's count is not a count"))?;
    let counts = counted
        .as_primitive::<arrow_array::types::Int64Type>()
        .iter()
        .map(|n| usize::try_from(n.unwrap_or(0)).unwrap_or(0))
        .collect();
    // Each value's earliest member time, read as the run reads the
    // members' time column.
    let firsts = match (
        columns.iter().any(|c| c == names::VALUE_FIRST),
        table.columns.last().and_then(|c| graph.table(&c.table)),
    ) {
        (true, Some(members)) => {
            let time = members
                .time_column
                .as_ref()
                .ok_or_else(|| internal("the members read for their times have none"))?;
            let earliest = named(&read, names::VALUE_FIRST)?;
            let batch = RecordBatch::try_new(
                Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                    time,
                    earliest.data_type().clone(),
                    true,
                )])),
                vec![Arc::clone(earliest)],
            )
            .map_err(|_| internal("a grouped relation's earliest times do not make a batch"))?;
            let (at, far) = times.read_marking(asker, members, batch, None)?;
            if far.is_empty() {
                Some(times_ns(named(&at, time)?, time)?)
            } else {
                // An earliest member time too far to hold: that member row
                // is left out, as frames leave it out, and each value's
                // earliest time read from the members' own rows.
                Some(usable_firsts(asker, graph, times, table, &read).await?)
            }
        }
        _ => None,
    };
    let rows = if table.several() {
        // Each combination's key, its parts folded as the table holding
        // them folds them where the run reads it.
        let holding = graph
            .table(table.members()?)
            .ok_or_else(|| internal("a table of values' columns are not the graph's"))?;
        let names: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
        let exact: Vec<bool> = names
            .iter()
            .map(|n| {
                holding.column(n).is_some_and(|c| {
                    c.exact_number.is_some() && c.received.to_arrow() == DataType::Utf8
                })
            })
            .collect();
        let parts = table
            .parts
            .iter()
            .map(|p| named(&read, p).map(Arc::clone))
            .collect::<Result<Vec<_>, CoreError>>()?;
        let key: ArrayRef = Arc::new(sdm_engine::fold::encode_arrays(&parts, &names, &exact)?);
        let mut fields = vec![arrow_schema::Field::new(&table.key, DataType::Utf8, false)];
        let mut arrays = vec![key];
        for (part, values) in table.parts.iter().zip(parts) {
            fields.push(arrow_schema::Field::new(
                part,
                values.data_type().clone(),
                false,
            ));
            arrays.push(values);
        }
        RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a table of values' columns do not make one batch"))?
    } else {
        let key = named(&read, &table.key)?;
        RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                &table.key,
                key.data_type().clone(),
                false,
            )])),
            vec![Arc::clone(key)],
        )
        .map_err(|_| internal("a table of values' key does not make one batch"))?
    };
    let key = named(&rows, &table.key)?;
    let converter = RowConverter::new(vec![SortField::new(key.data_type().clone())])
        .map_err(|_| not_yet("value_type"))?;
    let converted = converter
        .convert_columns(&[fallback::compared(key)])
        .map_err(|_| not_yet("value_type"))?;
    let index = (0..rows.num_rows())
        .map(|at| (converted.row(at).owned(), at))
        .collect();
    let null_rows = match table.entity.as_ref().and(table.columns.first()) {
        Some(entity) => {
            let holding = graph
                .table(&entity.table)
                .ok_or_else(|| internal("the entity's table is not the graph's"))?;
            // A row missing a part of a combination holds none.
            let columns: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
            null_count(asker, holding, &columns).await?.unwrap_or(0)
        }
        None => 0,
    };
    Ok(Built {
        table: table.clone(),
        rows,
        firsts,
        counts,
        index,
        converter,
        null_rows,
        pushed: Some(relation.clone()),
    })
}

/// `read`'s rows ordered by the values of `keys`, part by part, as the run
/// orders the rows of a table it builds ([`grouped`], [`combined`]).
fn in_values_order(read: &RecordBatch, keys: &[String]) -> Result<RecordBatch, CoreError> {
    let compared = keys
        .iter()
        .map(|key| named(read, key).map(fallback::compared))
        .collect::<Result<Vec<ArrayRef>, CoreError>>()?;
    let converter = RowConverter::new(
        compared
            .iter()
            .map(|values| SortField::new(values.data_type().clone()))
            .collect(),
    )
    .map_err(|_| not_yet("value_type"))?;
    let rows = converter
        .convert_columns(&compared)
        .map_err(|_| not_yet("value_type"))?;
    let mut order: Vec<usize> = (0..read.num_rows()).collect();
    order.sort_by(|a, b| rows.row(*a).cmp(&rows.row(*b)));
    super::take_batch(read, &order)
}

/// The earliest time a member row holding each value of `read`, a grouped
/// relation's answer, holds, read from the members' rows as the run reads
/// them building a table itself: a time too far to hold is left out, and a
/// value with no other member time has none.
async fn usable_firsts(
    asker: &Asker,
    graph: &Graph,
    times: &Times,
    table: &ValueTable,
    read: &RecordBatch,
) -> Result<Vec<Option<i64>>, CoreError> {
    let members = table
        .columns
        .last()
        .ok_or_else(|| internal("a table of values links no column"))?;
    let holding = graph
        .table(&members.table)
        .ok_or_else(|| internal("a table of values' members are not the graph's"))?;
    let time = holding
        .time_column
        .as_ref()
        .ok_or_else(|| internal("the members read for their times have none"))?;
    // The value's columns on the members' rows, and in the answer: one
    // column's, or each part's in the key's order.
    let (held, given): (Vec<String>, Vec<String>) = if table.several() {
        (
            table.columns.iter().map(|c| c.column.clone()).collect(),
            table.parts.clone(),
        )
    } else {
        (vec![members.column.clone()], vec![table.key.clone()])
    };
    let mut wanted: BTreeSet<String> = held.iter().cloned().collect();
    wanted.insert(time.clone());
    let rows = rows_of(asker, None, times, holding, &holding.ordered(&wanted)).await?;
    // Each value folded as a key is, on the members' rows and in the
    // answer alike.
    let exact: Vec<bool> = held
        .iter()
        .map(|c| {
            holding.column(c).is_some_and(|c| {
                c.exact_number.is_some() && c.received.to_arrow() == DataType::Utf8
            })
        })
        .collect();
    let folded = |batch: &RecordBatch, columns: &[String]| {
        let parts = columns
            .iter()
            .map(|c| named(batch, c).map(Arc::clone))
            .collect::<Result<Vec<_>, CoreError>>()?;
        sdm_engine::fold::encode_arrays(&parts, &held, &exact)
    };
    let values = folded(&rows, &held)?;
    let dated = times_ns(named(&rows, time)?, time)?;
    let mut earliest: BTreeMap<&str, i64> = BTreeMap::new();
    for (at, day) in dated.iter().enumerate() {
        if let (true, Some(day)) = (values.is_valid(at), *day) {
            earliest
                .entry(values.value(at))
                .and_modify(|first| *first = (*first).min(day))
                .or_insert(day);
        }
    }
    let keys = folded(read, &given)?;
    Ok((0..keys.len())
        .map(|at| {
            keys.is_valid(at)
                .then(|| earliest.get(keys.value(at)).copied())
                .flatten()
        })
        .collect())
}

/// How many rows of `holding` hold no value in some one of `columns`:
/// counted by the source where it declares the null test (and `any_of`
/// for several columns); else by a read of the columns within the
/// fallback's limits where it declares them, none past them; else not
/// counted.
async fn null_count(
    asker: &Asker,
    holding: &Table,
    columns: &[String],
) -> Result<Option<usize>, CoreError> {
    use sdm_contract::data::FilterKind;
    let can = asker.capabilities()?;
    let missing: Vec<Filter> = columns
        .iter()
        .map(|column| Filter::IsNull {
            column: column.clone(),
        })
        .collect();
    if can.filters.contains(&FilterKind::IsNull)
        && (missing.len() == 1 || can.filters.contains(&FilterKind::AnyOf))
    {
        let filters = match <[Filter; 1]>::try_from(missing) {
            Ok(one) => one.to_vec(),
            Err(several) => vec![Filter::AnyOf { filters: several }],
        };
        let nulls = ask(
            asker,
            DataRequest::CountRows {
                table: holding.source.plain(),
                filters,
            },
        )
        .await?;
        return Ok(Some(
            usize::try_from(row_count(&nulls)?).unwrap_or(usize::MAX),
        ));
    }
    if can.fallback.is_none() {
        return Ok(None);
    }
    let limits = asker.fallback_limits()?;
    let request = DataRequest::Scan {
        table: holding.source.plain(),
        columns: columns.to_vec(),
        filters: Vec::new(),
        limit: Some(limits.max_rows.saturating_add(1)),
    };
    let budget = |rows: u64| Budget {
        rows: limits.max_rows.saturating_add(1).saturating_sub(rows),
        bytes: limits.max_bytes,
        copies: 1,
        per_row: 0,
        past_rows: fallback::over(&request, "max_rows", limits.max_rows),
        past_bytes: fallback::over(&request, "max_bytes", limits.max_bytes),
    };
    let mut scan = asker.fetch_within(request.clone(), budget(0))?;
    let (mut rows, mut nulls) = (0u64, 0usize);
    while let Some(reply) = scan.next_page(budget(rows)).await {
        let data = match crate::describe::data(reply, "scan") {
            Ok(data) => data,
            // Rows past the limits are not read.
            Err(error) if error.sentence == Sentence::FallbackLimit => return Ok(None),
            Err(error) => return Err(error),
        };
        for batch in data.batches {
            rows = rows.saturating_add(batch.num_rows() as u64);
            let held = columns
                .iter()
                .map(|column| named(&batch, column))
                .collect::<Result<Vec<_>, CoreError>>()?;
            nulls += (0..batch.num_rows())
                .filter(|&row| held.iter().any(|values| values.is_null(row)))
                .count();
        }
    }
    Ok((rows <= limits.max_rows).then_some(nulls))
}

/// The values `linked` hold, grouped into the rows of `table`.
fn grouped(
    graph: &Graph,
    table: &ValueTable,
    members: &ColumnRef,
    linked: &[Linked],
) -> Result<Built, CoreError> {
    // The values of every side read as the members' column holds them.
    let key_type = named(
        &linked
            .last()
            .ok_or_else(|| internal("a table of values links no column"))?
            .rows,
        &members.column,
    )?
    .data_type()
    .clone();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    // Each value: its side, and its row there.
    let mut owners: Vec<(usize, usize)> = Vec::new();
    for (side, linked) in linked.iter().enumerate() {
        let held = named(&linked.rows, &linked.column.column)?;
        let values = if held.data_type() == &key_type {
            Arc::clone(held)
        } else {
            arrow_cast::cast(held, &key_type)
                .map_err(|_| internal("a linked column's values do not cast to the key's type"))?
        };
        owners.extend((0..values.len()).map(|row| (side, row)));
        arrays.push(fallback::compared(&values));
    }
    let refs: Vec<&dyn Array> = arrays.iter().map(|a| a.as_ref()).collect();
    let all = arrow_select::concat::concat(&refs)
        .map_err(|_| internal("a table of values' columns do not concatenate"))?;
    let converter = RowConverter::new(vec![SortField::new(key_type.clone())])
        .map_err(|_| not_yet("value_type"))?;
    let rows = converter
        .convert_columns(&[Arc::clone(&all)])
        .map_err(|_| not_yet("value_type"))?;
    // The distinct values, in the row format's order.
    let mut index: BTreeMap<OwnedRow, usize> = BTreeMap::new();
    for at in 0..all.len() {
        if all.is_valid(at) {
            index.entry(rows.row(at).owned()).or_insert(at);
        }
    }
    let first_at: Vec<usize> = index.values().copied().collect();
    for (position, at) in index.values_mut().enumerate() {
        *at = position;
    }
    let keys = take(&all, &first_at)?;
    // The members: each row of the last column's side holding a value.
    let member_side = linked.len() - 1;
    let member_rows = &linked[member_side].rows;
    let member_table = graph
        .table(&members.table)
        .ok_or_else(|| internal("a table of values' members are not the graph's"))?;
    let member_times = match &member_table.time_column {
        Some(time) => Some(times_ns(named(member_rows, time)?, time)?),
        None => None,
    };
    let mut counts = vec![0; first_at.len()];
    let mut firsts: Vec<Option<i64>> = vec![None; first_at.len()];
    for (at, &(side, row)) in owners.iter().enumerate() {
        if side != member_side || !all.is_valid(at) {
            continue;
        }
        let value = index[&rows.row(at).owned()];
        counts[value] += 1;
        if let Some(time) = member_times.as_ref().and_then(|t| t[row]) {
            firsts[value] = Some(firsts[value].map_or(time, |first| first.min(time)));
        }
    }
    let rows = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            &table.key, key_type, false,
        )])),
        vec![keys],
    )
    .map_err(|_| internal("a table of values' columns do not make one batch"))?;
    Ok(Built {
        table: table.clone(),
        rows,
        firsts: member_times.is_some().then_some(firsts),
        counts,
        index,
        converter,
        null_rows: 0,
        pushed: None,
    })
}

/// A table of several columns' combinations, built over the rows of the
/// table holding the columns: one row per distinct combination with no
/// missing part, in the order of its parts' values, part by part, each
/// holding the combination folded, its key, and each part. A combination
/// is folded as a key of several columns is: from the source's rows by
/// the run's reads, from the frames' rows here. Where the frames hold no
/// folded column, also the rows of the table holding the columns with it,
/// which link them to the table.
async fn combined(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    graph: &Graph,
    times: &Times,
    table: &ValueTable,
) -> Result<(Built, Option<(String, RecordBatch)>), CoreError> {
    let holding = graph
        .table(table.members()?)
        .ok_or_else(|| internal("a table of values' columns are not the graph's"))?;
    let columns: Vec<String> = table.columns.iter().map(|c| c.column.clone()).collect();
    let folded = names::folded_key(&columns);
    let mut wanted: BTreeSet<String> = columns.iter().cloned().collect();
    wanted.insert(folded.clone());
    if let Some(time) = &holding.time_column {
        wanted.insert(time.clone());
    }
    let wanted = holding.ordered(&wanted);
    let (rows, members) = match frames {
        Some(frames) => {
            let rows = frames.admitted(&holding.name)?;
            if rows.column_by_name(&folded).is_some() {
                (rows, None)
            } else {
                let values = sdm_engine::fold::encode(&rows, &columns, &[])?;
                let mut fields = rows.schema().fields().to_vec();
                fields.push(Arc::new(arrow_schema::Field::new(
                    &folded,
                    DataType::Utf8,
                    true,
                )));
                let mut arrays = rows.columns().to_vec();
                arrays.push(Arc::new(values));
                let rows =
                    RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
                        .map_err(|_| {
                            internal("a folded combination does not align with its rows")
                        })?;
                (rows.clone(), Some((holding.name.clone(), rows)))
            }
        }
        None => (rows_of(asker, None, times, holding, &wanted).await?, None),
    };
    let keys = named(&rows, &folded)?;
    let parts = columns
        .iter()
        .map(|c| named(&rows, c).map(Arc::clone))
        .collect::<Result<Vec<_>, CoreError>>()?;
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
    // The distinct combinations, in their parts' order: a row whose
    // combination folds to none misses a part.
    let mut order: BTreeMap<OwnedRow, usize> = BTreeMap::new();
    for at in 0..rows.num_rows() {
        if keys.is_valid(at) {
            order.entry(converted.row(at).owned()).or_insert(at);
        }
    }
    let first_at: Vec<usize> = order.values().copied().collect();
    for (position, at) in order.values_mut().enumerate() {
        *at = position;
    }
    let key = take(keys, &first_at)?;
    let key_converter = RowConverter::new(vec![SortField::new(DataType::Utf8)])
        .map_err(|_| not_yet("value_type"))?;
    let key_rows = key_converter
        .convert_columns(&[Arc::clone(&key)])
        .map_err(|_| not_yet("value_type"))?;
    let mut index: BTreeMap<OwnedRow, usize> = BTreeMap::new();
    for position in 0..key.len() {
        if index
            .insert(key_rows.row(position).owned(), position)
            .is_some()
        {
            return Err(internal("two combinations fold alike"));
        }
    }
    let times_read = match &holding.time_column {
        Some(time) => Some(times_ns(named(&rows, time)?, time)?),
        None => None,
    };
    let mut counts = vec![0; first_at.len()];
    let mut firsts: Vec<Option<i64>> = vec![None; first_at.len()];
    for at in 0..rows.num_rows() {
        if !keys.is_valid(at) {
            continue;
        }
        let value = order[&converted.row(at).owned()];
        counts[value] += 1;
        if let Some(time) = times_read.as_ref().and_then(|t| t[at]) {
            firsts[value] = Some(firsts[value].map_or(time, |first| first.min(time)));
        }
    }
    let mut fields = vec![arrow_schema::Field::new(&table.key, DataType::Utf8, false)];
    let mut arrays = vec![key];
    let added = graph
        .table(&table.name)
        .ok_or_else(|| internal("a table of values is not the graph's"))?;
    for (part, values) in table.parts.iter().zip(&parts) {
        let mut values = take(values, &first_at)?;
        // Each part as the table declares it: a time as frames hold it.
        if let Some(declared) = added.column(part).map(|c| c.received.to_arrow())
            && matches!(declared, DataType::Timestamp(..))
            && values.data_type() != &declared
        {
            values = arrow_cast::cast(&values, &declared)
                .map_err(|_| internal("a part of a combination does not read as a time"))?;
        }
        fields.push(arrow_schema::Field::new(
            part,
            values.data_type().clone(),
            false,
        ));
        arrays.push(values);
    }
    let built_rows = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
        .map_err(|_| internal("a table of values' columns do not make one batch"))?;
    Ok((
        Built {
            table: table.clone(),
            rows: built_rows,
            firsts: times_read.is_some().then_some(firsts),
            counts,
            index,
            converter: key_converter,
            null_rows: keys.null_count(),
            pushed: None,
        },
        members,
    ))
}

/// Retain the usual UTC spelling for aligned IDs, including before 1970.
fn exact_time_id(ns: i64) -> String {
    let mut text = sdm_request::payload::iso_microseconds(ns);
    let remainder = ns.rem_euclid(1_000);
    if remainder != 0 {
        text.pop(); // trailing Z
        text.push_str(&format!("{remainder:03}Z"));
    }
    text
}

impl Values {
    /// The entity's table of values `entity` names, if it is one.
    pub(super) fn of(&self, entity: &str) -> Option<&Built> {
        self.built.iter().find(|b| b.table.name == entity)
    }

    /// Each walked table of values with its grouping column's values once
    /// more, as a feature of that column's semantic type
    /// ([`names::group_attribute`]): its key holds the same values, which
    /// the model reads as an identifier only. A table of several columns'
    /// combinations holds each column as such a feature already, named so.
    pub(super) fn attributed(
        &self,
        graph: &Graph,
        tables: &mut [sdm_request::payload::SampledTable],
    ) -> Result<(), CoreError> {
        for sampled in tables {
            let Some(built) = self.of(&sampled.name) else {
                continue;
            };
            if built.table.several() {
                for part in &built.table.parts {
                    let name = names::group_attribute(part);
                    for (column, _) in &mut sampled.columns {
                        if column == part {
                            column.clone_from(&name);
                        }
                    }
                    for (column, _) in &mut sampled.stypes {
                        if column == part {
                            column.clone_from(&name);
                        }
                    }
                }
                continue;
            }
            let key = sampled
                .columns
                .iter_mut()
                .find_map(|(name, column)| match column {
                    sdm_request::payload::SampledColumn::Arrow(array)
                        if *name == built.table.key =>
                    {
                        Some(array)
                    }
                    _ => None,
                })
                .ok_or_else(|| internal("a table of values was sent without its key"))?;
            // Preserve the typed feature. Only the identifier and its
            // references need more precision than the wire timestamp.
            let feature = Arc::clone(key);
            if self.exact_times.contains(&sampled.name) {
                let times = key
                    .as_primitive_opt::<TimestampNanosecondType>()
                    .ok_or_else(|| internal("a timestamp group changed key type"))?;
                *key = Arc::new(arrow_array::StringArray::from_iter(
                    times.iter().map(|ns| ns.map(exact_time_id)),
                ));
            }
            let grouping = built
                .table
                .columns
                .last()
                .ok_or_else(|| internal("a table of values links no column"))?;
            let stype = graph
                .table(&grouping.table)
                .and_then(|t| t.column(&grouping.column))
                .ok_or_else(|| internal("a table of values' column is not the graph's"))?
                .stype;
            let name = names::group_attribute(&grouping.column);
            sampled.columns.push((
                name.clone(),
                sdm_request::payload::SampledColumn::Arrow(feature),
            ));
            sampled.stypes.push((name, stype));
        }
        Ok(())
    }
}

/// When each value of a table of values first has a member row, by the
/// members' own time column, read as the examples are drawn: a value is
/// an example at an anchor only where one of its member rows exists by
/// then. Nothing is added to the table for it.
pub(super) struct Firsts<'r> {
    built: &'r Built,
    /// The members' table, where it has a time column.
    members: Option<&'r Table>,
    /// The latest anchor an example is drawn at: no later member row
    /// makes a value an example.
    until: i64,
}

impl<'r> Firsts<'r> {
    pub(super) fn new(built: &'r Built, graph: &'r Graph, until: i64) -> Self {
        Firsts {
            built,
            members: built.members(graph),
            until,
        }
    }

    /// The earliest time, at or before the latest anchor, of a member row
    /// holding each of `keys`; none for a value with no such row. `None`
    /// where the members have no time column: every value is then an
    /// example at every anchor. Read with the table, by the run or by the
    /// provider building it.
    pub(super) fn of(&self, keys: &ArrayRef) -> Result<Option<Vec<Option<i64>>>, CoreError> {
        if self.members.is_none() {
            return Ok(None);
        }
        let firsts = self
            .built
            .firsts
            .as_ref()
            .ok_or_else(|| internal("a table of values' first member times were not read"))?;
        let rows = self
            .built
            .converter
            .convert_columns(&[fallback::compared(keys)])
            .map_err(|_| not_yet("value_type"))?;
        let until = self.until;
        Ok(Some(
            (0..keys.len())
                .map(|at| {
                    self.built
                        .index
                        .get(&rows.row(at).owned())
                        .and_then(|&value| firsts[value])
                        .filter(|&first| first <= until)
                })
                .collect(),
        ))
    }
}

impl Built {
    /// The table of the rows holding the values, where it has a time
    /// column: when a value first exists is read from it. For a group
    /// across tables, the table whose rows it counts.
    pub(super) fn members<'g>(&self, graph: &'g Graph) -> Option<&'g Table> {
        let members = match &self.table.group {
            Some(group) => &group.summed,
            None => &self.table.columns.last()?.table,
        };
        graph.table(members).filter(|t| t.time_column.is_some())
    }

    /// A seeded draw of at most `n` of the table's values meeting
    /// `filters`, `columns` of them: each value's rank, from 1, in the
    /// values' order, ordered by RS-2's seeded hash of the rank, then the
    /// rank; the first `n` kept, in the values' order.
    pub(super) fn draw(
        &self,
        columns: &[String],
        filters: &[Filter],
        n: usize,
        seed: u128,
    ) -> Result<RecordBatch, CoreError> {
        let passing = crate::value_filter::may_hold(&self.rows, filters)?;
        let mut drawn: Vec<usize> = (0..self.rows.num_rows()).filter(|&r| passing[r]).collect();
        if drawn.len() > n {
            let coefficients = hash::coefficients(seed);
            // The rank among the values the filters keep, as the provider's
            // `ROW_NUMBER` numbers them.
            let mut ranked: Vec<(u64, usize, usize)> = drawn
                .iter()
                .enumerate()
                .map(|(at, &row)| {
                    let rank = i64::try_from(at + 1).unwrap_or(i64::MAX);
                    (hash::seeded_hash(&coefficients, rank), at, row)
                })
                .collect();
            ranked.sort_unstable();
            drawn = ranked.into_iter().take(n).map(|(_, _, row)| row).collect();
            drawn.sort_unstable();
        }
        self.take(columns, &drawn)
    }

    /// At most `limit` of the table's values, `columns` of them, drawn as
    /// frames draw an entity table's rows: the rows, in the values' order,
    /// permuted by the legacy generator of `seed`, the first `limit` kept in
    /// that order; a seed past 32 bits refused as frames refuse it.
    pub(super) fn permuted(
        &self,
        columns: &[String],
        limit: usize,
        seed: &Seed,
    ) -> Result<RecordBatch, CoreError> {
        let rows = self.rows.num_rows();
        let drawn: Vec<usize> = if rows > limit {
            let seed = seed
                .to_u128()
                .and_then(|seed| u32::try_from(seed).ok())
                .ok_or_else(|| {
                    CoreError::new(
                        Sentence::SeedPastRange,
                        "entity seed exceeds the legacy generator range",
                    )
                    .with_field("request", Detail::text("sample_entities"))
                    .with_field("field", Detail::text("seed"))
                    .with_field("max_seed", Detail::Scalar(Scalar::UInt64(u32::MAX as u64)))
                })?;
            sdm_engine::random::Mt19937::seeded(seed)
                .permutation(rows)
                .into_iter()
                .take(limit)
                .collect()
        } else {
            (0..rows).collect()
        };
        self.take(columns, &drawn)
    }

    /// Project the selected groups in the supplied order.
    pub(super) fn take(
        &self,
        columns: &[String],
        drawn: &[usize],
    ) -> Result<RecordBatch, CoreError> {
        let indices = super::take_indices(drawn);
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        for name in columns {
            let array = named(&self.rows, name)?;
            fields.push(arrow_schema::Field::new(
                name,
                array.data_type().clone(),
                true,
            ));
            arrays.push(
                arrow_select::take::take(array.as_ref(), indices.as_ref(), None)
                    .map_err(|_| internal("a draw of values cannot be taken"))?,
            );
        }
        RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), arrays)
            .map_err(|_| internal("a draw of values does not make one batch"))
    }

    pub(super) fn key_type(&self) -> Result<DataType, CoreError> {
        Ok(named(&self.rows, &self.table.key)?.data_type().clone())
    }

    /// Look up supplied values in order. Report missing values as the caller
    /// gave them, with near matches differing only by case or spaces.
    pub(super) fn positions(
        &self,
        indices: &ArrayRef,
        originals: &ArrayRef,
        field: &str,
    ) -> Result<Vec<usize>, CoreError> {
        let rows = self
            .converter
            .convert_columns(&[fallback::compared(indices)])
            .map_err(|_| not_yet("value_type"))?;
        let mut found = Vec::with_capacity(indices.len());
        let mut missing = Vec::new();
        for at in 0..indices.len() {
            match self.index.get(&rows.row(at).owned()) {
                Some(&position) => found.push(position),
                None => missing.push(at),
            }
        }
        if missing.is_empty() {
            return Ok(found);
        }
        let mut keys = Vec::new();
        for &at in &missing {
            let value = sdm_engine::keys::named(originals.as_ref(), at);
            if !keys.contains(&value) {
                keys.push(value);
            }
        }
        let fold = |text: &str| text.trim().to_lowercase();
        let key = named(&self.rows, &self.table.key)?;
        let mut near = Vec::new();
        // A combination's key is its parts folded, no text of the caller's.
        if !self.table.several()
            && matches!(
                key.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
        {
            let wanted: BTreeSet<_> = missing
                .iter()
                .filter_map(|&at| match keys::named(indices.as_ref(), at) {
                    Scalar::Utf8(text) => Some(fold(&text)),
                    _ => None,
                })
                .collect();
            for at in 0..key.len() {
                if let Scalar::Utf8(value) = keys::named(key.as_ref(), at)
                    && wanted.contains(&fold(&value))
                {
                    near.push(Scalar::Utf8(format!("'{value}'")));
                }
            }
        }
        Err(self.absent_error(field, keys, near))
    }

    pub(super) fn absent_error(
        &self,
        field: &str,
        keys: Vec<Scalar>,
        near: Vec<Scalar>,
    ) -> CoreError {
        let column = match self.table.entity {
            Some(_) => self.table.shown(),
            None => self.table.name.clone(),
        };
        let refused = if near.is_empty() {
            invalid(
                Sentence::ValuesAbsent,
                "an entity to predict for is no value of the column",
                field,
            )
        } else {
            invalid(
                Sentence::ValuesAbsentNear,
                "an entity to predict for is no value of the column",
                field,
            )
            .with_field("near_shown", keys::shown_keys(&near))
            .with_field("near_more", keys::more_keys(&near))
            .with_field("near", Detail::List(near))
        };
        refused
            .with_field("reason", Detail::text("not_in_table"))
            .with_field(
                "table",
                Detail::text(match self.table.entity {
                    Some(_) => self.table.members().unwrap_or(&self.table.name),
                    None => &self.table.name,
                }),
            )
            .with_field("column", Detail::text(column))
            .with_field("shown", keys::shown_keys(&keys))
            .with_field("more", keys::more_keys(&keys))
            .with_field("keys", Detail::List(keys))
    }

    /// The warnings of the table: a column read as it is now, the rows
    /// holding no value, values differing only by case or spaces, and
    /// values held by one row each (where the run counted the rows).
    /// `counted` are the tables the query's target counts.
    pub(super) fn warn(&self, asker: &Asker, graph: &Graph, counted: &[String]) {
        let null_rows = self.null_rows;
        let said = |sentence, message: &str, fields: Vec<(&str, Detail)>| {
            asker.warn(CoreWarning::new(sentence, message).with_fields(fields));
        };
        // A group across tables says its parts' as it is built.
        if self.table.entity.is_none() || self.table.group.is_some() {
            return;
        }
        let Ok(members) = self.table.members() else {
            return;
        };
        let column = self.table.shown();
        // A table the query counts, other than the one holding the column:
        // each of its rows could hold its own value in a column of its own.
        let child = counted.iter().find(|t| t.as_str() != members).cloned();
        match child {
            Some(child) => said(
                Sentence::ValuesReadAsNowChild,
                "a column's values are read as they are now",
                vec![
                    ("column", Detail::text(&column)),
                    ("child", Detail::text(child)),
                ],
            ),
            None => said(
                Sentence::ValuesReadAsNow,
                "a column's values are read as they are now",
                vec![("column", Detail::text(&column))],
            ),
        }
        if null_rows > 0 {
            said(
                Sentence::ValuesNullsLeftOut,
                "rows holding no value reach no entity",
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(members)),
                    ("rows", count(null_rows)),
                ],
            );
        }
        if let Ok(key) = named(&self.rows, &self.table.key)
            && let Some(text) = key.as_string_opt::<i32>()
            && !self.table.several()
        {
            let mut folded: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for value in text.iter().flatten() {
                folded
                    .entry(value.trim().to_lowercase())
                    .or_default()
                    .push(value.to_owned());
            }
            // Each group's values by their text's order, not the order the
            // source returned its rows in, which may change between runs.
            let near: Vec<Scalar> = folded
                .into_values()
                .filter(|values| values.len() > 1)
                .flat_map(|mut values| {
                    values.sort_unstable();
                    values
                })
                .map(Scalar::Utf8)
                .collect();
            if !near.is_empty() {
                said(
                    Sentence::ValuesNearDuplicates,
                    "values differing only by case or spaces are kept apart",
                    vec![
                        ("column", Detail::text(&column)),
                        ("values", Detail::List(near)),
                    ],
                );
            }
        }
        let mut sizes: Vec<usize> = self.counts.clone();
        sizes.sort_unstable();
        if let (Some(&median), Some(key)) = (
            sizes.get(sizes.len() / 2),
            graph.table(members).and_then(|t| t.primary_key.clone()),
        ) && median == 1
        {
            said(
                Sentence::ValuesNearUnique,
                "most values are held by one row each",
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(members)),
                    ("key", Detail::text(key)),
                ],
            );
        }
    }
}

/// The most hops a walk takes.
const MOST_HOPS: usize = 6;

/// The hops of a walk from the table of values `built`: one more, in front,
/// for the hop from each value to its rows (two for a group across tables,
/// through its membership table), the last dropped past [`MOST_HOPS`], and
/// said.
pub(super) fn hops(
    asker: &Asker,
    built: &Built,
    hops: options::Hops,
    listed: bool,
) -> options::Hops {
    let group = built.table.group.is_some();
    let (taken, dropped) = hops.with_value_hops(if group { 2 } else { 1 }, MOST_HOPS);
    if dropped
        && built.table.entity.is_some()
        && let Ok(members) = built.table.members()
    {
        let column = built.table.shown();
        let sizes = |hops: &options::Hops| {
            Detail::List(hops.sizes().into_iter().map(Scalar::Utf8).collect())
        };
        let (sentence, fields) = match (group, listed) {
            (false, true) => (
                Sentence::ValuesNeighborDropped,
                vec![
                    ("column", Detail::text(&column)),
                    ("given", sizes(&hops)),
                    ("read", sizes(&taken)),
                    ("hops", count(MOST_HOPS)),
                ],
            ),
            (false, false) => (
                Sentence::ValuesHopTaken,
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(members)),
                    ("hops", count(MOST_HOPS)),
                ],
            ),
            (true, true) => (
                Sentence::GroupNeighborsDropped,
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(members)),
                    ("given", sizes(&hops)),
                    ("read", sizes(&taken)),
                    ("hops", count(MOST_HOPS)),
                ],
            ),
            (true, false) => (
                Sentence::GroupHopsTaken,
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(members)),
                    ("hops", count(MOST_HOPS)),
                ],
            ),
        };
        asker.warn(
            CoreWarning::new(
                sentence,
                "the hop to a table of values is one of the model's",
            )
            .with_fields(fields),
        );
    }
    taken
}
