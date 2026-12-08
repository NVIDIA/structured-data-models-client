// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables of a column's values, as a run builds them
//! (`docs/development/designs/per-value-entities.md`).
//!
//! The query's validation writes each table into the validated query
//! (the parser's `validator::values`): its name, its key, the columns linked to
//! it and the member filter. A run adds each to its graph ([`add`]) and
//! builds its rows once ([`build`]): one row per distinct non-null value
//! the linked columns hold, grouped by the row format's order of the
//! values as SQL compares them (`-0.0` and `0.0` one value, every NaN one),
//! text by its bytes; a list's elements each a value; with the earliest
//! time of a member holding the value (`__kumo_first`) where the members'
//! table has a time column, and the members holding it up to the request's
//! earliest anchor (`__kumo_rows`), counted once the anchors are known
//! ([`Values::sized`]). The member filter nulls the column of each member
//! row it does not hold for, so the graph, the table and the labels see the
//! same members.
//!
//! In memory, the frames are grouped and the graph's snapshot prepared
//! again with the tables. A provider's rows are read by a `scan` of the
//! columns the tables need, and the tables held in memory for the run
//! ([`Asker::hold`]); a table whose column a member filter nulls is held
//! too (the design's `Scan` fallback, every path's).
//!
//! The draw of values is the same on every path ([`Values::draw`]): each
//! value's rank in that order, from 1, ordered by RS-2's seeded hash of the
//! rank, then by the rank, the first `n` kept.

use super::*;
use crate::fallback;
use arrow_row::{OwnedRow, RowConverter, SortField};
use sdm_contract::data::Relation;
use sdm_contract::ops::DescribedColumn;
use sdm_contract::plan::QueryTable;
use sdm_contract::pql::{NamedLink, PqlNode, ValueEntity};
use sdm_engine::random::hash;

use sdm_contract::names::{self, VALUE_FIRST as FIRST, VALUE_ROWS as ROWS};

/// A table of a column's values as a run builds it: its definition, the
/// plan's, and, for the one the query predicts for, what the query reads of
/// the rows of its column's table.
#[derive(Debug, Clone)]
pub(super) struct ValueTable {
    pub name: String,
    /// The key: the values, under the name of the column holding them.
    pub key: String,
    /// The columns linked to the table, the referenced column last.
    pub columns: Vec<ColumnRef>,
    /// The entity's column, where the query predicts for each value.
    pub entity: Option<ColumnRef>,
    /// The member part of the entity filter, over the entity's table.
    pub member: Option<PqlNode>,
    /// The member columns a condition mixing both parts read at the
    /// value's level.
    pub lifted: Vec<ColumnRef>,
}

/// The tables of values a run adds to its graph: the plan's `tables`, the
/// one the query predicts for (`entity`) with what the query reads of it.
pub(super) fn tables(tables: &[QueryTable], entity: Option<&ValueEntity>) -> Vec<ValueTable> {
    tables
        .iter()
        .map(|t| {
            let read = entity.filter(|e| e.table == t.name);
            ValueTable {
                name: t.name.clone(),
                key: t.key.clone(),
                columns: t.columns.clone(),
                entity: t.entity.clone(),
                member: read.and_then(|e| e.member.clone()),
                lifted: read.map(|e| e.lifted.clone()).unwrap_or_default(),
            }
        })
        .collect()
}

/// `error`, about the entity table `name`, naming the table whose rows are
/// the members of a table of values, and their time column, in place of
/// the table and its own; any other as it is.
pub(super) fn members_named(error: CoreError, graph: &Graph, name: &str) -> CoreError {
    let Some(names::Hidden::ValueTable { table, .. }) = names::decode(name) else {
        return error;
    };
    let named = error.fields.contains_key("entity_table");
    let time = graph.table(&table).and_then(|t| t.time_column.clone());
    let mut error = error;
    if named {
        error = error.with_field("entity_table", Detail::text(&table));
        if let Some(time) = time
            && error.fields.contains_key("column")
        {
            error = error.with_field("column", Detail::text(time));
        }
    }
    error
}

/// The column `column` of `table`, `table.column`, as a message names it.
fn dotted(column: &ColumnRef) -> String {
    format!("{}.{}", column.table, column.column)
}

/// Whether the table of values `table` has a time column: one linked
/// column, of a table with one.
fn timed(graph: &Graph, table: &ValueTable) -> bool {
    table.columns.len() == 1
        && table
            .columns
            .first()
            .and_then(|c| graph.table(&c.table))
            .is_some_and(|t| t.time_column.is_some())
}

/// The type of a list's elements, or the type itself.
fn element(column_type: &ColumnType) -> ColumnType {
    match column_type {
        ColumnType::List { item } => item.column_type.clone(),
        other => other.clone(),
    }
}

fn element_dtype(dtype: Dtype) -> Dtype {
    match dtype {
        Dtype::Floatlist => Dtype::Float,
        Dtype::Intlist => Dtype::Int,
        Dtype::Stringlist => Dtype::String,
        other => other,
    }
}

/// What a value filter on a column of `received` compares exactly as the
/// labels do: integers, booleans and text, by equality for text.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Exact {
    Integer,
    Bool,
    Text,
}

impl Exact {
    fn of(received: &ColumnType) -> Option<Exact> {
        Some(match received {
            ColumnType::Int8
            | ColumnType::Int16
            | ColumnType::Int32
            | ColumnType::Int64
            | ColumnType::Uint8
            | ColumnType::Uint16
            | ColumnType::Uint32
            | ColumnType::Uint64 => Exact::Integer,
            ColumnType::Bool => Exact::Bool,
            ColumnType::Utf8 | ColumnType::LargeUtf8 => Exact::Text,
            _ => return None,
        })
    }
}

/// `shape`, a member filter over `table`'s columns, as a value filter
/// holding exactly where it does (or, `negated`, exactly where it does
/// not): a null meets no comparison, and a negated condition holds where
/// the column is null, as the labels read it. `None` where that is not
/// certain, the table then built from the run's own reads.
fn exact(shape: &Shape, table: &Table, negated: bool) -> Option<Filter> {
    use sdm_contract::data::CompareOp;
    let scalar = |constant: &labels::Constant, kind: Exact| match (constant, kind) {
        (labels::Constant::Int(v), Exact::Integer) => i64::try_from(*v).ok().map(Scalar::Int64),
        (labels::Constant::Bool(v), Exact::Bool) => Some(Scalar::Bool(*v)),
        (labels::Constant::Text(v), Exact::Text) => Some(Scalar::Utf8(v.clone())),
        _ => None,
    };
    match shape {
        Shape::Condition { target, test } => {
            let Shape::Column(column) = target.as_ref() else {
                return None;
            };
            let kind = Exact::of(&table.column(column)?.received)?;
            let compare = |op: labels::RelOp, value: Scalar| -> Option<Filter> {
                let (op, flipped) = match op {
                    labels::RelOp::Eq => (CompareOp::Eq, CompareOp::Ne),
                    labels::RelOp::Ne => (CompareOp::Ne, CompareOp::Eq),
                    _ if kind == Exact::Text => return None,
                    labels::RelOp::Lt => (CompareOp::Lt, CompareOp::Ge),
                    labels::RelOp::Le => (CompareOp::Le, CompareOp::Gt),
                    labels::RelOp::Gt => (CompareOp::Gt, CompareOp::Le),
                    labels::RelOp::Ge => (CompareOp::Ge, CompareOp::Lt),
                };
                Some(Filter::Compare {
                    column: column.clone(),
                    op: if negated { flipped } else { op },
                    value,
                })
            };
            let held = match test {
                Test::Compare(op, Some(constant)) => compare(*op, scalar(constant, kind)?)?,
                Test::Compare(_, None) | Test::Text(..) => return None,
                Test::In(values) => {
                    let values = values
                        .iter()
                        .map(|v| scalar(v, kind))
                        .collect::<Option<Vec<_>>>()?;
                    if negated {
                        Filter::AllOf {
                            filters: values
                                .into_iter()
                                .map(|value| Filter::Compare {
                                    column: column.clone(),
                                    op: CompareOp::Ne,
                                    value,
                                })
                                .collect(),
                        }
                    } else {
                        Filter::In {
                            column: column.clone(),
                            values,
                        }
                    }
                }
            };
            Some(if negated {
                Filter::AnyOf {
                    filters: vec![
                        held,
                        Filter::IsNull {
                            column: column.clone(),
                        },
                    ],
                }
            } else {
                held
            })
        }
        Shape::Not(inner) => exact(inner, table, !negated),
        Shape::Both { op, left, right } => {
            let filters = vec![exact(left, table, negated)?, exact(right, table, negated)?];
            Some(if matches!(op, labels::BoolOp::And) != negated {
                Filter::AllOf { filters }
            } else {
                Filter::AnyOf { filters }
            })
        }
        Shape::Column(_) | Shape::Aggregated(_) | Shape::Links(_) => None,
    }
}

/// The grouped relation the provider builds `table` by, where it reads
/// the core's grouped relations (`pushdown`) and the table's member
/// filter, if any, is one it writes exactly; with the member filter
/// written as a mask on the entity's table in `graph`. `None` where the run
/// builds the table from its own reads.
fn pushed(
    graph: &mut Graph,
    table: &ValueTable,
    pushdown: bool,
) -> Result<Option<Relation>, CoreError> {
    if !pushdown {
        return Ok(None);
    }
    // Grouped SQL cutoffs carry no source timestamp type. A zone-less
    // literal can therefore be interpreted in a warehouse's session zone
    // when the member clock holds instants. Use the bounded, normalized
    // core reader for those members; unzoned clocks retain pushdown.
    if table
        .columns
        .last()
        .and_then(|member| graph.table(&member.table))
        .and_then(|table| {
            table
                .time_column
                .as_ref()
                .and_then(|time| table.column(time))
        })
        .is_some_and(|column| !grouped_clock(&column.received, column.declared_type.as_deref()))
    {
        return Ok(None);
    }
    for linked in &table.columns {
        let holding = graph
            .table(&linked.table)
            .and_then(|t| t.column(&linked.column))
            .ok_or_else(|| internal("a linked column is not the graph's"))?;
        if matches!(holding.received, ColumnType::List { .. }) {
            return Ok(None);
        }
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
    if let (Some(member), Some(entity)) = (&table.member, &table.entity) {
        let holding = graph
            .table(&entity.table)
            .ok_or_else(|| internal("the entity's table is not the graph's"))?;
        if holding.source.is_derived() {
            return Ok(None);
        }
        let shape = own_condition(member, &entity.table)?;
        let Some(filter) = exact(&shape, holding, false) else {
            return Ok(None);
        };
        let columns = holding.columns.iter().map(|c| c.name.clone()).collect();
        let masked = sdm_contract::data::Masked {
            column: entity.column.clone(),
            columns,
            filter: sdm_contract::data::MemberFilter(filter),
        };
        if let Some(holding) = graph.tables.iter_mut().find(|t| t.name == entity.table) {
            holding.source.mask = Some(Box::new(masked));
        }
    }
    let members = table
        .columns
        .last()
        .ok_or_else(|| internal("a table of values links no column"))?;
    let member_table = graph
        .table(&members.table)
        .ok_or_else(|| internal("a table of values' members are not the graph's"))?;
    let received = &member_table
        .column(&members.column)
        .ok_or_else(|| internal("a table of values' column is not the graph's"))?
        .received;
    let time = member_table.time_column.clone();
    let sides = table
        .columns
        .iter()
        .map(|linked| {
            let source = graph
                .table(&linked.table)
                .map(|t| t.source.clone())
                .ok_or_else(|| internal("a linked column's table is not the graph's"))?;
            let members = linked == members;
            let mut columns = vec![linked.column.clone()];
            if members {
                columns.extend(time.clone());
            }
            Ok(sdm_contract::data::GroupedSide {
                table: source,
                columns,
                members,
            })
        })
        .collect::<Result<Vec<_>, CoreError>>()?;
    let mut columns = vec![table.key.clone(), ROWS.to_owned()];
    if timed(graph, table) {
        columns.push(FIRST.to_owned());
    }
    let group = sdm_contract::data::Grouped {
        columns,
        sides,
        cutoff: None,
        stored: None,
        binary_order: matches!(received, ColumnType::Utf8 | ColumnType::LargeUtf8),
        floats: matches!(received, ColumnType::Float32 | ColumnType::Float64),
    };
    Ok(Some(Relation {
        group: Some(Box::new(group)),
        ..Relation::named(table.name.clone())
    }))
}

/// Whether a grouped cutoff can compare the clock to a wall-time literal.
/// Some source transports normalize instants and strip the Arrow zone.
/// Admit their opaque declarations only when they explicitly name wall
/// time. Bare TIMESTAMP is ambiguous across sources and falls back too.
fn grouped_clock(received: &ColumnType, declared: Option<&str>) -> bool {
    let ColumnType::Timestamp { zone, .. } = received else {
        return true;
    };
    if zone.is_some() {
        return false;
    }
    let Some(declared) = declared else {
        return true;
    };
    let mut precision = false;
    let kind: String = declared
        .chars()
        .filter(|&c| match c {
            '(' => {
                precision = true;
                false
            }
            ')' => {
                precision = false;
                false
            }
            _ => !precision,
        })
        .collect();
    matches!(
        kind.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_uppercase()
            .as_str(),
        "TIMESTAMP WITHOUT TIME ZONE"
            | "TIMESTAMP_NTZ"
            | "TIMESTAMP_NS"
            | "TIMESTAMP_MS"
            | "TIMESTAMP_S"
    )
}

/// Each table of values added to `graph`, with a link from each column
/// holding its values: read through the grouped relation the provider
/// builds it by, where `pushdown` and its member filter allow
/// ([`pushed`]). The grouped relations, in the tables' order.
pub(super) fn add(
    graph: &mut Graph,
    tables: &[ValueTable],
    pushdown: bool,
) -> Result<Vec<Option<Relation>>, CoreError> {
    let mut relations = Vec::with_capacity(tables.len());
    for table in tables {
        let grouped = pushed(graph, table, pushdown)?;
        let holding = table
            .columns
            .last()
            .ok_or_else(|| internal("a table of values links no column"))?;
        let column = graph
            .table(&holding.table)
            .and_then(|t| t.column(&holding.column))
            .ok_or_else(|| internal("a table of values' column is not the graph's"))?
            .clone();
        let described =
            |name: &str, received: ColumnType, dtype: Dtype, stype: Stype| DescribedColumn {
                name: name.to_owned(),
                received,
                dtype,
                stype,
                timestamp_format: None,
                stype_before_key: None,
                nullable: name != table.key,
                unique: name == table.key,
                declared_type: None,
                catalog: None,
                exact_number: None,
            };
        let mut columns = vec![
            described(
                &table.key,
                element(&column.received),
                element_dtype(column.dtype),
                Stype::Id,
            ),
            described(ROWS, ColumnType::Int64, Dtype::Int, Stype::Numerical),
        ];
        let timed = timed(graph, table);
        if timed {
            columns.push(described(
                FIRST,
                ColumnType::Timestamp {
                    unit: sdm_contract::types::Unit::Ns,
                    zone: None,
                },
                Dtype::Date,
                Stype::Timestamp,
            ));
        }
        graph.tables.push(Table {
            name: table.name.clone(),
            source: grouped
                .clone()
                .unwrap_or_else(|| Relation::named(table.name.clone())),
            columns,
            primary_key: Some(table.key.clone()),
            time_column: timed.then(|| FIRST.to_owned()),
            end_time_column: None,
        });
        for linked in &table.columns {
            graph.edges.push(GraphLink::one(
                &linked.table,
                &linked.column,
                &table.name,
                &table.key,
            ));
        }
        relations.push(grouped);
    }
    Ok(relations)
}

/// One table of values as the run built it.
pub(super) struct Built {
    pub table: ValueTable,
    /// Its rows, in the order of their values: the key, the size feature
    /// (counted by [`Values::sized`]) and, where timed, the time column.
    rows: RecordBatch,
    /// Each value's members' times, ascending; none where the members'
    /// table has no time column, every member then counted. Empty where
    /// the provider builds the table.
    members: Vec<Vec<Option<i64>>>,
    /// How many members hold each value, whatever their time.
    counts: Vec<usize>,
    /// The grouped relation the provider builds the table by, where it
    /// does: its rows are then the values and their counts only.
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
    /// The frames with the tables added, where the run reads frames.
    pub frames: Option<frames::FrameGraph>,
}

/// One linked column's values, each element of a list its own: the
/// values, and the row of its table each came from.
struct Held {
    values: ArrayRef,
    rows: Vec<usize>,
}

/// `array`'s values, a list's elements each its own, with the row each is
/// of; a null list or element holds none.
fn elements(array: &ArrayRef) -> Result<Held, CoreError> {
    let list = match array.data_type() {
        DataType::List(_) => Some(array.as_list::<i32>().clone()),
        DataType::LargeList(_) => {
            let large = array.as_list::<i64>();
            let mut rows = Vec::new();
            let mut taken = Vec::new();
            for row in 0..large.len() {
                if large.is_null(row) {
                    continue;
                }
                let (start, end) = (large.value_offsets()[row], large.value_offsets()[row + 1]);
                for at in start..end {
                    taken.push(u32::try_from(at).map_err(|_| internal("a list past u32"))?);
                    rows.push(row);
                }
            }
            let values =
                arrow_select::take::take(large.values().as_ref(), &UInt32Array::from(taken), None)
                    .map_err(|_| internal("a list's elements cannot be taken"))?;
            return Ok(Held { values, rows });
        }
        _ => None,
    };
    let Some(list) = list else {
        return Ok(Held {
            values: Arc::clone(array),
            rows: (0..array.len()).collect(),
        });
    };
    let mut rows = Vec::new();
    let mut taken = Vec::new();
    for row in 0..list.len() {
        if list.is_null(row) {
            continue;
        }
        let (start, end) = (list.value_offsets()[row], list.value_offsets()[row + 1]);
        for at in start..end {
            taken.push(u32::try_from(at).map_err(|_| internal("a list past u32"))?);
            rows.push(row);
        }
    }
    let values = arrow_select::take::take(list.values().as_ref(), &UInt32Array::from(taken), None)
        .map_err(|_| internal("a list's elements cannot be taken"))?;
    Ok(Held { values, rows })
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

/// `batch` with `column` null where `keep` does not hold.
fn nulled(batch: &RecordBatch, column: &str, keep: &[bool]) -> Result<RecordBatch, CoreError> {
    let at = batch
        .schema()
        .index_of(column)
        .map_err(|_| internal("a member filter's column is not its table's"))?;
    let mask = arrow_array::BooleanArray::from(keep.to_vec());
    let null = arrow_array::new_null_array(batch.column(at).data_type(), batch.num_rows());
    let kept = arrow_select::zip::zip(&mask, batch.column(at), &null)
        .map_err(|_| internal("a member filter does not null its column"))?;
    let mut columns = batch.columns().to_vec();
    columns[at] = kept;
    RecordBatch::try_new(batch.schema(), columns)
        .map_err(|_| internal("a member filter's rows do not keep their schema"))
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
            built.push(scanned(asker, graph, table, relation).await?);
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
            let is_entity = table.entity.as_ref() == Some(column);
            let filter = match (&table.member, is_entity) {
                (Some(member), true) => Some(own_condition(member, &column.table)?),
                _ => None,
            };
            // A member filter's table is held whole, its column nulled
            // where the filter does not hold; any other only by the
            // columns the table of values reads.
            let mut wanted: BTreeSet<String> = BTreeSet::from([column.column.clone()]);
            if let Some(time) = &holding.time_column {
                wanted.insert(time.clone());
            }
            if let Some(filter) = &filter {
                filter.entity_columns(&mut wanted);
                wanted.extend(holding.columns.iter().map(|c| c.name.clone()));
            }
            let wanted = holding.ordered(&wanted);
            let rows = rows_of(asker, frames, times, holding, &wanted).await?;
            if is_entity {
                null_rows = named(&rows, &column.column)?.null_count();
            }
            let rows = match &filter {
                Some(filter) => {
                    let keep = labels::truth(&row_condition(filter, &rows)?)?.values;
                    let kept = nulled(&rows, &column.column, &keep)?;
                    // Held as read, its times read as the run reads them, so
                    // the in-memory fallback compares them on any source.
                    match frames {
                        Some(_) => {
                            replaced.insert(holding.name.clone(), kept.clone());
                        }
                        None => asker.hold(holding.source.clone(), kept.clone()),
                    }
                    kept
                }
                None => rows,
            };
            linked.push(Linked {
                column: column.clone(),
                rows,
            });
        }
        let mut table_built = grouped(graph, table, members, &linked)?;
        table_built.null_rows = null_rows;
        built.push(table_built);
    }
    for value in built.iter().filter(|b| b.pushed.is_none()) {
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
    Ok(Values { built, frames })
}

/// The member filter of the link the entity names, `named`, written as a
/// mask on its table in `graph` (`CASE WHEN <filter> THEN column END`
/// wherever the provider reads it), where the provider reads the core's
/// masked relations (`pushdown`), the table is no derived relation and the
/// filter is one it writes exactly, as for a table of values ([`pushed`]).
/// Whether it was: where not, the run reads the table through
/// [`mask_link`].
pub(super) fn push_link_mask(
    graph: &mut Graph,
    named: &NamedLink,
    pushdown: bool,
) -> Result<bool, CoreError> {
    let Some(member) = &named.member else {
        return Ok(false);
    };
    if !pushdown {
        return Ok(false);
    }
    let holding = graph
        .table(&named.from.table)
        .ok_or_else(|| internal("a named link's table is not the graph's"))?;
    // A table whose time the run derives is held in memory, and masked
    // there (`sdm_schema::derive`).
    if holding.source.is_derived()
        || holding
            .time_column
            .as_deref()
            .is_some_and(sdm_contract::names::is_reserved)
    {
        return Ok(false);
    }
    let shape = own_condition(member, &named.from.table)?;
    let Some(filter) = exact(&shape, holding, false) else {
        return Ok(false);
    };
    let masked = sdm_contract::data::Masked {
        column: named.from.column.clone(),
        columns: holding.columns.iter().map(|c| c.name.clone()).collect(),
        filter: sdm_contract::data::MemberFilter(filter),
    };
    if let Some(holding) = graph.tables.iter_mut().find(|t| t.name == named.from.table) {
        holding.source.mask = Some(Box::new(masked));
    }
    Ok(true)
}

/// The link the entity names, `named`, read through its member filter
/// (`ambiguous-links.md`): its column null in each row of its table the
/// filter does not hold for, so the graph and the labels see only the rows
/// it keeps reach the entity through the link. For frames, the frames with
/// the table replaced; for a provider, the table held in memory for the
/// run, every request on it answered by the in-memory fallback. `None`
/// where there is no member filter, the provider reads it as a mask
/// (`pushed`, [`push_link_mask`]), or nothing is replaced in frames. A
/// condition the filter lifted to the entity's level is said.
pub(super) async fn mask_link(
    asker: &Asker,
    frames: Option<&frames::FrameGraph>,
    graph: &Graph,
    times: &Times,
    named: &NamedLink,
    pushed: bool,
) -> Result<Option<frames::FrameGraph>, CoreError> {
    if !named.lifted.is_empty() {
        asker.warn(
            CoreWarning::new(
                Sentence::ValuesMixedCondition,
                "a condition mixing the link's table's columns with the link is read at the \
                 entity's level",
            )
            .with_fields([
                ("column", Detail::text(dotted(&named.from))),
                (
                    "columns",
                    Detail::List(
                        named
                            .lifted
                            .iter()
                            .map(|c| Scalar::Utf8(dotted(c)))
                            .collect(),
                    ),
                ),
            ]),
        );
    }
    let Some(member) = named.member.as_ref().filter(|_| !pushed) else {
        return Ok(None);
    };
    let holding = graph
        .table(&named.from.table)
        .ok_or_else(|| internal("a named link's table is not the graph's"))?;
    let filter = own_condition(member, &holding.name)?;
    let wanted: BTreeSet<String> = holding.columns.iter().map(|c| c.name.clone()).collect();
    let wanted = holding.ordered(&wanted);
    let rows = rows_of(asker, frames, times, holding, &wanted).await?;
    let keep = labels::truth(&row_condition(&filter, &rows)?)?.values;
    let kept = nulled(&rows, &named.from.column, &keep)?;
    match frames {
        Some(frames) => Ok(Some(
            frames.with_tables(graph, BTreeMap::from([(holding.name.clone(), kept)]))?,
        )),
        None => {
            asker.hold(holding.source.clone(), kept);
            Ok(None)
        }
    }
}

/// A table of values the provider builds by `relation`, as the run reads
/// it: its values and how many members hold each, by one `scan` of the
/// grouped relation, and the rows of the entity's table holding null.
async fn scanned(
    asker: &Asker,
    graph: &Graph,
    table: &ValueTable,
    relation: &Relation,
) -> Result<Built, CoreError> {
    let rows = one_batch(
        &ask(
            asker,
            DataRequest::Scan {
                table: relation.clone(),
                columns: vec![table.key.clone(), ROWS.to_owned()],
                filters: Vec::new(),
                limit: None,
            },
        )
        .await?,
    )?;
    let key = named(&rows, &table.key)?;
    let converter = RowConverter::new(vec![SortField::new(key.data_type().clone())])
        .map_err(|_| not_yet("value_type"))?;
    let converted = converter
        .convert_columns(&[fallback::compared(key)])
        .map_err(|_| not_yet("value_type"))?;
    let index = (0..rows.num_rows())
        .map(|at| (converted.row(at).owned(), at))
        .collect();
    let counted = arrow_cast::cast(named(&rows, ROWS)?, &DataType::Int64)
        .map_err(|_| internal("a grouped relation's size is not a count"))?;
    let counts = counted
        .as_primitive::<Int64Type>()
        .iter()
        .map(|n| usize::try_from(n.unwrap_or(0)).unwrap_or(0))
        .collect();
    let null_rows = match &table.entity {
        Some(entity) => {
            let holding = graph
                .table(&entity.table)
                .ok_or_else(|| internal("the entity's table is not the graph's"))?;
            let nulls = ask(
                asker,
                DataRequest::CountRows {
                    table: holding.source.plain(),
                    filters: vec![Filter::IsNull {
                        column: entity.column.clone(),
                    }],
                },
            )
            .await?;
            usize::try_from(row_count(&nulls)?).unwrap_or(usize::MAX)
        }
        None => 0,
    };
    Ok(Built {
        table: table.clone(),
        rows,
        members: Vec::new(),
        counts,
        index,
        converter,
        null_rows,
        pushed: Some(relation.clone()),
    })
}

/// The values `linked` hold, grouped into the rows of `table`.
fn grouped(
    graph: &Graph,
    table: &ValueTable,
    members: &ColumnRef,
    linked: &[Linked],
) -> Result<Built, CoreError> {
    // The values of every side read as the members' column holds them.
    let mut sides = Vec::with_capacity(linked.len());
    for linked in linked {
        sides.push(elements(named(&linked.rows, &linked.column.column)?)?);
    }
    let key_type = sides
        .last()
        .ok_or_else(|| internal("a table of values links no column"))?
        .values
        .data_type()
        .clone();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    // Each element: its side, and its row there.
    let mut owners: Vec<(usize, usize)> = Vec::new();
    for (side, held) in sides.into_iter().enumerate() {
        let values = if held.values.data_type() == &key_type {
            held.values
        } else {
            arrow_cast::cast(&held.values, &key_type)
                .map_err(|_| internal("a linked column's values do not cast to the key's type"))?
        };
        owners.extend(held.rows.iter().map(|&row| (side, row)));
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
    let firsts: Vec<usize> = index.values().copied().collect();
    for (position, at) in index.values_mut().enumerate() {
        *at = position;
    }
    let keys = take(&all, &firsts)?;
    // The members: each element of the last column's side.
    let member_side = linked.len() - 1;
    let member_rows = &linked[member_side].rows;
    let member_table = graph
        .table(&members.table)
        .ok_or_else(|| internal("a table of values' members are not the graph's"))?;
    let member_times = match &member_table.time_column {
        Some(time) => Some(times_ns(named(member_rows, time)?, time)?),
        None => None,
    };
    let mut held: Vec<Vec<Option<i64>>> = vec![Vec::new(); firsts.len()];
    for (at, &(side, row)) in owners.iter().enumerate() {
        if side != member_side || !all.is_valid(at) {
            continue;
        }
        let value = index[&rows.row(at).owned()];
        held[value].push(member_times.as_ref().map_or(Some(i64::MIN), |t| t[row]));
    }
    for times in &mut held {
        times.sort_unstable();
    }
    let mut fields = vec![
        arrow_schema::Field::new(&table.key, key_type, false),
        arrow_schema::Field::new(ROWS, DataType::Int64, false),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        keys,
        Arc::new(arrow_array::Int64Array::from(vec![0i64; firsts.len()])),
    ];
    if timed(graph, table) {
        fields.push(arrow_schema::Field::new(
            FIRST,
            DataType::Timestamp(ArrowUnit::Nanosecond, None),
            true,
        ));
        columns.push(Arc::new(TimestampNanosecondArray::from(
            held.iter()
                .map(|times| times.iter().flatten().copied().min())
                .collect::<Vec<_>>(),
        )));
    }
    let rows = RecordBatch::try_new(Arc::new(arrow_schema::Schema::new(fields)), columns)
        .map_err(|_| internal("a table of values' columns do not make one batch"))?;
    Ok(Built {
        table: table.clone(),
        rows,
        counts: held.iter().map(Vec::len).collect(),
        members: held,
        index,
        converter,
        null_rows: 0,
        pushed: None,
    })
}

impl Values {
    /// The entity's table of values `entity` names, if it is one.
    pub(super) fn of(&self, entity: &str) -> Option<&Built> {
        self.built.iter().find(|b| b.table.name == entity)
    }

    /// Each walked table of values with its size feature: the members
    /// holding each value whose time is at or before `earliest`, the
    /// request's earliest anchor (every member where they have no time);
    /// counted by the provider where it builds the table, by a lookup of
    /// the walked values in its grouped relation cut off there.
    pub(super) async fn sized(
        &self,
        asker: &Asker,
        graph: &Graph,
        times: &Times,
        tables: &mut [sdm_request::payload::SampledTable],
        earliest: i64,
    ) -> Result<(), CoreError> {
        for sampled in tables {
            let Some(built) = self.of(&sampled.name) else {
                continue;
            };
            let key = sampled
                .columns
                .iter()
                .find_map(|(name, column)| match column {
                    sdm_request::payload::SampledColumn::Arrow(array)
                        if *name == built.table.key =>
                    {
                        Some(Arc::clone(array))
                    }
                    _ => None,
                })
                .ok_or_else(|| internal("a table of values was sent without its key"))?;
            let sizes = match &built.pushed {
                Some(relation) => {
                    built
                        .counted(asker, graph, times, relation, &key, earliest)
                        .await?
                }
                None => {
                    let rows = built
                        .converter
                        .convert_columns(&[fallback::compared(&key)])
                        .map_err(|_| not_yet("value_type"))?;
                    (0..key.len())
                        .map(|at| {
                            built.index.get(&rows.row(at).owned()).map_or(0, |&value| {
                                built.members[value]
                                    .iter()
                                    .filter(|t| t.is_some_and(|t| t <= earliest))
                                    .count() as i64
                            })
                        })
                        .collect()
                }
            };
            for (name, column) in &mut sampled.columns {
                if name == ROWS {
                    *column = sdm_request::payload::SampledColumn::Arrow(Arc::new(
                        arrow_array::Int64Array::from(sizes.clone()),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Built {
    /// The members holding each of `keys` up to `earliest`, counted by the
    /// provider: a lookup of the keys in `relation` cut off there.
    async fn counted(
        &self,
        asker: &Asker,
        graph: &Graph,
        times: &Times,
        relation: &Relation,
        keys: &ArrayRef,
        earliest: i64,
    ) -> Result<Vec<i64>, CoreError> {
        let mut relation = relation.clone();
        if let Some(group) = relation.group.as_mut() {
            group.cutoff = Some(earliest);
            // A source comparing stored text spells the cutoff as one of
            // the members' times is stored.
            let members = self.table.columns.last().map(|c| c.table.clone());
            group.stored = members.and_then(|t| {
                times
                    .stored
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get(&t)
                    .cloned()
                    .flatten()
                    .map(|text| sdm_contract::data::StoredTime(Scalar::Utf8(text)))
            });
        }
        let table = Table {
            source: relation,
            ..graph
                .table(&self.table.name)
                .ok_or_else(|| internal("a table of values is not the graph's"))?
                .clone()
        };
        let looked = one_batch(
            &ask(
                asker,
                sample::by_pkey(
                    &table,
                    vec![self.table.key.clone(), ROWS.to_owned()],
                    key_set(asker, sample::seeds(Arc::clone(keys), vec![])?)?,
                    false,
                )?,
            )
            .await?,
        )?;
        let positions = batches(&looked, keys.len())?;
        let counted = arrow_cast::cast(named(&looked, ROWS)?, &DataType::Int64)
            .map_err(|_| internal("a grouped relation's size is not a count"))?;
        let counted = counted.as_primitive::<Int64Type>();
        let mut sizes = vec![0; keys.len()];
        for (row, &at) in positions.iter().enumerate() {
            if let Some(size) = sizes.get_mut(at) {
                *size = counted.value(row);
            }
        }
        Ok(sizes)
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
        let indices = super::take_indices(&drawn);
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

    /// Whether the run built the table and draws its values in memory.
    pub(super) fn drawn_here(&self) -> bool {
        self.pushed.is_none()
    }

    /// The refusal of entities to predict for that are no value of the
    /// table: `absent`, each as the caller gave it, and the present values
    /// that differ from one only by case or surrounding spaces.
    pub(super) fn absent(
        &self,
        indices: &ArrayRef,
        originals: &ArrayRef,
        field: &str,
    ) -> Result<(), CoreError> {
        let rows = self
            .converter
            .convert_columns(&[fallback::compared(indices)])
            .map_err(|_| not_yet("value_type"))?;
        let missing: Vec<usize> = (0..indices.len())
            .filter(|&at| !self.index.contains_key(&rows.row(at).owned()))
            .collect();
        if missing.is_empty() {
            return Ok(());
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
        if matches!(
            key.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ) {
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
        let column = self
            .table
            .entity
            .as_ref()
            .map(dotted)
            .unwrap_or_else(|| self.table.name.clone());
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
                Detail::text(
                    self.table
                        .entity
                        .as_ref()
                        .map_or(&self.table.name, |c| &c.table),
                ),
            )
            .with_field("column", Detail::text(column))
            .with_field("shown", keys::shown_keys(&keys))
            .with_field("more", keys::more_keys(&keys))
            .with_field("keys", Detail::List(keys))
    }

    /// The warnings of the table: a column read as it is now, the rows
    /// holding no value, values differing only by case or spaces, values
    /// held by one row each, a mixed condition read at the value's level, a
    /// list's elements and a link to a column that is not a key.
    pub(super) fn warn(&self, asker: &Asker, graph: &Graph) {
        let null_rows = self.null_rows;
        let said = |sentence, message: &str, fields: Vec<(&str, Detail)>| {
            asker.warn(CoreWarning::new(sentence, message).with_fields(fields));
        };
        if let [source, target] = self.table.columns.as_slice() {
            said(
                Sentence::ValuesLinkToAValue,
                "a link to a column that is not a key goes through a table of its values",
                vec![
                    ("source", Detail::text(dotted(source))),
                    ("target", Detail::text(dotted(target))),
                    ("source_table", Detail::text(&source.table)),
                    ("target_table", Detail::text(&target.table)),
                    ("table", Detail::text(&self.table.name)),
                ],
            );
        }
        let Some(entity) = &self.table.entity else {
            return;
        };
        let column = dotted(entity);
        let child = graph
            .edges
            .iter()
            .find(|e| e.parent == entity.table && e.child != entity.table)
            .map(|e| e.child.clone());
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
        if graph
            .table(&entity.table)
            .and_then(|t| t.column(&entity.column))
            .is_some_and(|c| matches!(c.received, ColumnType::List { .. }))
        {
            said(
                Sentence::ValuesListElements,
                "each row of a list column counts toward each of its elements",
                vec![("column", Detail::text(&column))],
            );
        }
        if null_rows > 0 {
            said(
                Sentence::ValuesNullsLeftOut,
                "rows holding no value reach no entity",
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(&entity.table)),
                    ("rows", count(null_rows)),
                ],
            );
        }
        if let Ok(key) = named(&self.rows, &self.table.key)
            && let Some(text) = key.as_string_opt::<i32>()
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
            graph
                .table(&entity.table)
                .and_then(|t| t.primary_key.clone()),
        ) && median == 1
        {
            said(
                Sentence::ValuesNearUnique,
                "most values are held by one row each",
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(&entity.table)),
                    ("key", Detail::text(key)),
                ],
            );
        }
        if !self.table.lifted.is_empty() {
            said(
                Sentence::ValuesMixedCondition,
                "a condition mixing member columns with the value is read at the value's level",
                vec![
                    ("column", Detail::text(&column)),
                    (
                        "columns",
                        Detail::List(
                            self.table
                                .lifted
                                .iter()
                                .map(|c| Scalar::Utf8(dotted(c)))
                                .collect(),
                        ),
                    ),
                ],
            );
        }
    }
}

/// The most hops a walk takes.
const MOST_HOPS: usize = 6;

/// The hops of a walk from the table of values `built`: one more, in front,
/// for the hop from each value to its rows, the last dropped past
/// [`MOST_HOPS`], and said.
pub(super) fn hops(
    asker: &Asker,
    built: &Built,
    hops: options::Hops,
    listed: bool,
) -> options::Hops {
    let (taken, dropped) = hops.with_value_hop(MOST_HOPS);
    if dropped && let Some(entity) = &built.table.entity {
        let column = dotted(entity);
        let sizes = |hops: &options::Hops| {
            Detail::List(hops.sizes().into_iter().map(Scalar::Utf8).collect())
        };
        let (sentence, fields) = if listed {
            (
                Sentence::ValuesNeighborDropped,
                vec![
                    ("column", Detail::text(&column)),
                    ("given", sizes(&hops)),
                    ("read", sizes(&taken)),
                    ("hops", count(MOST_HOPS)),
                ],
            )
        } else {
            (
                Sentence::ValuesHopTaken,
                vec![
                    ("column", Detail::text(&column)),
                    ("table", Detail::text(&entity.table)),
                    ("hops", count(MOST_HOPS)),
                ],
            )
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

#[cfg(test)]
mod cutoff_tests {
    use super::*;

    #[test]
    fn grouped_cutoffs_refuse_zones_stripped_by_source_transport() {
        let normalized = ColumnType::Timestamp {
            unit: Unit::Us,
            zone: None,
        };
        for declared in [
            "TIMESTAMP_LTZ(6)",
            "TIMESTAMP_TZ(9)",
            "timestamptz",
            "timestamp(3) with time zone",
            "TIMESTAMP",
        ] {
            assert!(!grouped_clock(&normalized, Some(declared)), "{declared}");
        }
        for declared in [
            None,
            Some("TIMESTAMP_NTZ(9)"),
            Some("TIMESTAMP_NS"),
            Some("timestamp(3) without time zone"),
        ] {
            assert!(grouped_clock(&normalized, declared), "{declared:?}");
        }
        let zoned = ColumnType::Timestamp {
            unit: Unit::Us,
            zone: Some("UTC".into()),
        };
        assert!(!grouped_clock(&zoned, None));
        assert!(grouped_clock(&ColumnType::Date32, Some("DATE")));
    }
}
