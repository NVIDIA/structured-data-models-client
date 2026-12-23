// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The typed numeric/time/categorical frame consumer: detached rows and key maps
//! and DF-1 adjacency, with RS-3 draws owned by its caller's checkpoint.
//! No provider, SQL renderer or host callback participates in this walk.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::frame_strings::{StringColumn, StringEncoding};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int64Array, RecordBatch,
    TimestampNanosecondArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use sdm_contract::data::{BATCH_COLUMN, MATCHES_COLUMN};
use sdm_contract::{CoreError, Detail, Scalar, Sentence};

use crate::frame_identity::IdentityColumn;
use crate::graph::{Graph, NativeGraph};
use crate::keys::{self, Key};
use crate::random::Mt19937;
use crate::time::Instant;
use sdm_contract::graph::GraphLink;

const NANOS_PER_SECOND: i64 = 1_000_000_000;

fn invalid(message: &str) -> CoreError {
    CoreError::protocol(Sentence::InvalidMessage, message)
}

fn named<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef, CoreError> {
    batch
        .column_by_name(name)
        .ok_or_else(|| invalid("a frame lacks a described column"))
}

/// Reuse the shared numeric identifier reader, applying native missingness.
/// Boolean features do not enter this identifying-key path.
fn read_keys(array: &ArrayRef) -> Result<Vec<Option<Key>>, CoreError> {
    if matches!(array.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return crate::frame_strings::read_keys(array, StringEncoding::Utf8);
    }
    if let Some(values) = array.as_any().downcast_ref::<BooleanArray>() {
        return Ok(values
            .iter()
            .map(|value| value.map(|value| Key::Int(i128::from(value))))
            .collect());
    }
    let mut values = keys::read(array)?;
    if let Some(array) = array.as_any().downcast_ref::<Float32Array>() {
        for (row, value) in values.iter_mut().enumerate() {
            if !array.is_null(row) && array.value(row).is_nan() {
                *value = None;
            }
        }
    }
    if let Some(array) = array.as_any().downcast_ref::<Float64Array>() {
        for (row, value) in values.iter_mut().enumerate() {
            if !array.is_null(row) && array.value(row).is_nan() {
                *value = None;
            }
        }
    }
    Ok(values)
}

fn encoded_keys(
    array: &ArrayRef,
    encoding: Option<StringEncoding>,
) -> Result<Vec<Option<Key>>, CoreError> {
    match encoding {
        Some(encoding) => crate::frame_strings::read_keys(array, encoding),
        None => read_keys(array),
    }
}

fn take(batch: &RecordBatch, rows: &[usize], columns: &[String]) -> Result<RecordBatch, CoreError> {
    let indices = UInt64Array::from(rows.iter().map(|&row| row as u64).collect::<Vec<_>>());
    let arrays = columns
        .iter()
        .map(|name| {
            arrow_select::take::take(named(batch, name)?.as_ref(), &indices, None)
                .map_err(|_| invalid("frame row selection failed"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fields = columns
        .iter()
        .zip(&arrays)
        .map(|(name, array)| Field::new(name, array.data_type().clone(), true));
    RecordBatch::try_new(Arc::new(Schema::new(fields.collect::<Vec<_>>())), arrays)
        .map_err(|_| invalid("selected frame columns do not align"))
}

struct Table {
    rows: RecordBatch,
    valid: Vec<usize>,
    index: BTreeMap<Key, usize>,
    /// Each column declared unique that a link points at: the row each
    /// value names, as `index` holds the key's.
    unique: BTreeMap<String, BTreeMap<Key, usize>>,
    missing_time: BTreeSet<Key>,
    /// Original instants in nanoseconds; windows compare their floor
    /// seconds, a sampling cut the instants themselves.
    time: Option<Vec<Option<i64>>>,
    /// Where the table has a time: each row's place in the order a sampling
    /// cut keeps rows of one instant in ([`tie_ranks`]).
    tie: Option<Vec<u32>>,
    /// Each later date's instants, by its column, which a window may count by.
    later: BTreeMap<String, Vec<Option<i64>>>,
    bounds: Option<(Option<i64>, Option<i64>)>,
    key_encoding: Option<StringEncoding>,
    strings: BTreeMap<String, StringEncoding>,
}

/// The row each value of a column names, and how those values are encoded.
type ValueIndex<'a> = (&'a BTreeMap<Key, usize>, Option<StringEncoding>);

impl Table {
    /// The row each value of `column` names, the table's `key` or a column
    /// a link points at, and how those values are encoded.
    fn index_of(&self, key: Option<&str>, column: &str) -> Result<ValueIndex<'_>, CoreError> {
        if key == Some(column) {
            return Ok((&self.index, self.key_encoding));
        }
        self.unique
            .get(column)
            .map(|index| (index, self.strings.get(column).copied()))
            .ok_or_else(|| invalid("a frame read joins on a column no link points at"))
    }
}

/// The column `edge` points at: its parent's key or a column declared
/// unique.
fn pointed(edge: &GraphLink) -> Result<&str, CoreError> {
    edge.single()
        .map(|(_, to)| to)
        .ok_or_else(|| invalid("a frame relationship is of several columns"))
}

/// `table`'s key in `graph`.
fn key_of<'g>(graph: &'g Graph, table: &str) -> Option<&'g str> {
    graph.table(table).and_then(|t| t.primary_key.as_deref())
}

struct Adjacency {
    edge: GraphLink,
    reversed: bool,
    groups: Vec<Vec<usize>>,
}

/// Pure derived indexes of one immutable, admitted snapshot.
pub struct Snapshot {
    graph: Graph,
    tables: BTreeMap<String, Table>,
    adjacency: Vec<Adjacency>,
    /// Accounting for every prepared table, including tables with zero drops.
    pub dropped: Vec<DroppedRows>,
}

pub struct DroppedRows {
    pub table: String,
    pub input: usize,
    pub null_keys: usize,
    pub duplicate_keys: usize,
    pub null_times: usize,
}

impl DroppedRows {
    /// The rows each table drops, as notices and errors say them: none
    /// where no table drops a row.
    pub fn summary(rows: &[DroppedRows]) -> Option<String> {
        if rows.is_empty() {
            return None;
        }
        let detail = rows
            .iter()
            .filter(|row| row.null_keys + row.duplicate_keys + row.null_times > 0)
            .map(|row| {
                let mut causes = Vec::new();
                if row.null_keys > 0 {
                    causes.push(format!("{} with no primary key", row.null_keys));
                }
                if row.duplicate_keys > 0 {
                    causes.push(format!(
                        "{} with a repeated primary key",
                        row.duplicate_keys
                    ));
                }
                if row.null_times > 0 {
                    causes.push(format!("{} with no time", row.null_times));
                }
                format!(
                    "{}: {} of {} rows dropped ({})",
                    row.table,
                    row.null_keys + row.duplicate_keys + row.null_times,
                    row.input,
                    causes.join(", ")
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        (!detail.is_empty()).then(|| format!("[{detail}]"))
    }
}

/// Normalize the already typed input, not a native-language date parser.
/// Graph sanitization reads every timestamp before applying row masks. A
/// column that is none of the table's `times` and holds a time past what
/// nanoseconds hold is kept as given, as a source's is: the payload refuses
/// such a time where it sends one.
fn timestamps(rows: RecordBatch, times: &[&str]) -> Result<RecordBatch, CoreError> {
    let mut fields = Vec::with_capacity(rows.num_columns());
    let mut columns = Vec::with_capacity(rows.num_columns());
    for (field, array) in rows.schema().fields().iter().zip(rows.columns()) {
        let DataType::Timestamp(unit, _) = field.data_type() else {
            fields.push(field.as_ref().clone());
            columns.push(Arc::clone(array));
            continue;
        };
        if field.data_type() == &DataType::Timestamp(TimeUnit::Nanosecond, None) {
            fields.push(field.as_ref().clone());
            columns.push(Arc::clone(array));
            continue;
        }
        let raw: Vec<Option<i64>> = match unit {
            TimeUnit::Second => array.as_primitive::<TimestampSecondType>().iter().collect(),
            TimeUnit::Millisecond => array
                .as_primitive::<TimestampMillisecondType>()
                .iter()
                .collect(),
            TimeUnit::Microsecond => array
                .as_primitive::<TimestampMicrosecondType>()
                .iter()
                .collect(),
            TimeUnit::Nanosecond => array
                .as_primitive::<TimestampNanosecondType>()
                .iter()
                .collect(),
        };
        let nanos = raw
            .into_iter()
            .map(|value| {
                value
                    .map(|value| {
                        Instant::from_count(value, *unit)
                            .to_count(TimeUnit::Nanosecond, field.name())
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>();
        let nanos = match nanos {
            Ok(nanos) => nanos,
            Err(_) if !times.contains(&field.name().as_str()) => {
                fields.push(field.as_ref().clone());
                columns.push(Arc::clone(array));
                continue;
            }
            // The frozen frame route refuses these as INVALID_REQUEST with
            // native date wording, rather than the shared provider range
            // code. Its lossless wide constructor stays admitted; that
            // materializer family remains unfinished.
            Err(_) => return Err(crate::not_yet("frame_wide_timestamps")),
        };
        fields.push(
            field
                .as_ref()
                .clone()
                .with_data_type(DataType::Timestamp(TimeUnit::Nanosecond, None)),
        );
        columns.push(Arc::new(TimestampNanosecondArray::from(nanos)) as ArrayRef);
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .map_err(|_| invalid("normalized frame timestamp columns do not align"))
}

pub struct WalkedTable {
    pub name: String,
    pub rows: RecordBatch,
    pub batch: Vec<usize>,
    /// Original snapshot positions, in the exact selected feature-row order.
    /// These retain native ownership meaning independently of task batches.
    pub source_rows: Vec<usize>,
}

pub struct WalkedLink {
    pub edge: GraphLink,
    pub pairs: Vec<(usize, usize)>,
}

pub struct Walked {
    pub tables: Vec<WalkedTable>,
    pub links: Vec<WalkedLink>,
}

/// Native temporal-hop bounds in floor seconds. Calendar offsets are
/// widened by the existing core offset policy before entering this read;
/// the label executor subsequently applies its exact nanosecond bounds.
#[derive(Debug, Clone, Copy)]
pub struct TemporalWindow {
    pub lower: Option<i128>,
    pub upper: i128,
}

impl TemporalWindow {
    /// Whether the window holds `at`, by its floor second.
    fn holds(&self, at: i64) -> bool {
        let second = i128::from(at.div_euclid(NANOS_PER_SECOND));
        self.lower.is_none_or(|lower| second > lower) && second <= self.upper
    }
}

/// One directed relationship's selection rule at each hop.
#[derive(Debug, Clone)]
pub struct FrameHop {
    pub edge: GraphLink,
    pub reversed: bool,
    pub steps: Vec<FrameNeighbor>,
}

#[derive(Debug, Clone, Copy)]
pub enum FrameNeighbor {
    /// Negative means all rows; zero means no expansion.
    Count(i64),
    /// Relative floor-second bounds, lower exclusive and upper inclusive.
    Window(TemporalWindow),
}

impl Snapshot {
    /// How many rows the snapshot admits across its tables: a walk reaches
    /// no row it has not reached at any hop past this many, since each hop
    /// that reaches anything reaches at least one row anew.
    pub fn rows(&self) -> usize {
        self.tables.values().map(|table| table.valid.len()).sum()
    }

    /// Physical storage of one admitted column, without scanning or sampling rows.
    pub fn column_type(&self, table: &str, column: &str) -> Result<DataType, CoreError> {
        let rows = &self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown table"))?
            .rows;
        Ok(rows
            .schema()
            .field_with_name(column)
            .map_err(|_| invalid("unknown column"))?
            .data_type()
            .clone())
    }

    /// Row indices that survive key and time checks, in input order.
    pub fn admitted_indices(&self, table: &str) -> Result<&[usize], CoreError> {
        self.tables
            .get(table)
            .map(|t| t.valid.as_slice())
            .ok_or_else(|| invalid("unknown table"))
    }

    /// Shared column storage before invalid rows are removed from sampling.
    pub fn column(&self, table: &str, column: &str) -> Result<ArrayRef, CoreError> {
        let rows = &self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown table"))?
            .rows;
        named(rows, column).cloned()
    }

    pub fn new(graph: &Graph, input: BTreeMap<String, RecordBatch>) -> Result<Self, CoreError> {
        Self::prepare(graph, input, None, BTreeMap::new())
    }

    /// Explicit native logical text bindings are validated once with the
    /// same admitted immutable source. Ordinary/provider construction keeps
    /// its existing boundary; arbitrary Binary does not become text.
    pub fn new_native(
        graph: &Graph,
        input: BTreeMap<String, RecordBatch>,
        strings: BTreeMap<String, BTreeMap<String, StringEncoding>>,
    ) -> Result<Self, CoreError> {
        Self::prepare(graph, input, Some(strings), BTreeMap::new())
    }

    /// Complete native identity data is independent of scalar feature rows.
    pub fn new_frame(
        graph: &NativeGraph,
        input: BTreeMap<String, RecordBatch>,
        strings: Option<BTreeMap<String, BTreeMap<String, StringEncoding>>>,
        identities: BTreeMap<String, IdentityColumn>,
    ) -> Result<Self, CoreError> {
        graph.validate()?;
        let expected = graph
            .primary_keys
            .iter()
            .filter(|(_, key)| key.len() > 1)
            .map(|(name, _)| name)
            .collect::<BTreeSet<_>>();
        if expected != identities.keys().collect::<BTreeSet<_>>() {
            return Err(invalid(
                "native graph lacks complete compound identity bindings",
            ));
        }
        Self::prepare(&graph.topology, input, strings, identities)
    }

    fn prepare(
        graph: &Graph,
        mut input: BTreeMap<String, RecordBatch>,
        mut strings: Option<BTreeMap<String, BTreeMap<String, StringEncoding>>>,
        mut identities: BTreeMap<String, IdentityColumn>,
    ) -> Result<Self, CoreError> {
        let names = graph
            .tables
            .iter()
            .map(|table| &table.name)
            .collect::<BTreeSet<_>>();
        if names.len() != graph.tables.len()
            || graph
                .edges
                .iter()
                .any(|edge| !names.contains(&edge.child) || !names.contains(&edge.parent))
        {
            return Err(invalid(
                "frame graph has duplicate tables or unresolved relationships",
            ));
        }
        let mut tables = BTreeMap::new();
        let mut dropped = Vec::new();
        let native = strings.is_some();
        for table in &graph.tables {
            let rows = input
                .remove(&table.name)
                .ok_or_else(|| invalid("a frame source lacks one table"))?;
            let encodings = strings
                .as_mut()
                .and_then(|strings| strings.remove(&table.name))
                .unwrap_or_default();
            if native
                && rows.schema().fields().iter().any(|field| {
                    matches!(
                        field.data_type(),
                        DataType::Utf8
                            | DataType::LargeUtf8
                            | DataType::Binary
                            | DataType::LargeBinary
                    ) && !encodings.contains_key(field.name())
                })
            {
                return Err(invalid(
                    "native string source lacks its explicit logical encoding",
                ));
            }
            for (name, encoding) in &encodings {
                let values =
                    StringColumn::new(named(&rows, name)?.as_ref(), *encoding).map_err(|_| {
                        invalid("native frame text encoding does not match its source column")
                    })?;
                for row in 0..values.len() {
                    values.get(row).map_err(|_| {
                        invalid("native frame source contains invalid text encoding")
                    })?;
                }
            }
            let times: Vec<&str> = table
                .time_column
                .iter()
                .chain(&table.later_time_columns)
                .chain(&table.end_time_column)
                .map(String::as_str)
                .collect();
            let rows = timestamps(rows, &times)?;
            let time = table
                .time_column
                .as_ref()
                .map(|column| {
                    let array = named(&rows, column)?;
                    if !matches!(
                        array.data_type(),
                        DataType::Timestamp(TimeUnit::Nanosecond, None)
                    ) {
                        return Err(crate::not_yet("frame_time_type"));
                    }
                    Ok(array
                        .as_primitive::<TimestampNanosecondType>()
                        .iter()
                        .collect::<Vec<_>>())
                })
                .transpose()?;
            // A later time column is typed as the first one is.
            let mut later = BTreeMap::new();
            for column in &table.later_time_columns {
                let array = named(&rows, column)?;
                if !matches!(
                    array.data_type(),
                    DataType::Timestamp(TimeUnit::Nanosecond, None)
                ) {
                    return Err(crate::not_yet("frame_time_type"));
                }
                let instants = array.as_primitive::<TimestampNanosecondType>().iter();
                later.insert(column.clone(), instants.collect());
            }
            let identity = identities.remove(&table.name);
            if identity.as_ref().is_some_and(|identity| {
                identity.values.len() != rows.num_rows() || identity.values.null_count() != 0
            }) {
                return Err(invalid(
                    "native identity differs from its complete aligned source rows",
                ));
            }
            let key_encoding = identity
                .as_ref()
                .map(|identity| identity.encoding)
                .or_else(|| {
                    table
                        .primary_key
                        .as_ref()
                        .and_then(|key| encodings.get(key))
                        .copied()
                });
            let mut index = BTreeMap::new();
            let mut seen = BTreeSet::new();
            let mut null_keys = 0;
            let mut duplicate_keys = 0;
            let mut null_times = 0;
            let mut missing_time = BTreeSet::new();
            let mut has_time = |row: usize| {
                if time.as_ref().is_some_and(|values| values[row].is_none()) {
                    null_times += 1;
                    false
                } else {
                    true
                }
            };
            let valid: Vec<usize> = match &table.primary_key {
                None => (0..rows.num_rows()).filter(|&row| has_time(row)).collect(),
                Some(key) => encoded_keys(
                    identity
                        .as_ref()
                        .map_or_else(|| named(&rows, key), |identity| Ok(&identity.values))?,
                    key_encoding,
                )?
                .into_iter()
                .enumerate()
                .filter_map(|(row, key)| {
                    let Some(key) = key else {
                        null_keys += 1;
                        return None;
                    };
                    // Duplicate detection precedes time removal, so a
                    // later duplicate cannot replace a missing-time row.
                    if !seen.insert(key.clone()) {
                        duplicate_keys += 1;
                        None
                    } else if !has_time(row) {
                        missing_time.insert(key);
                        None
                    } else {
                        index.insert(key, row);
                        Some(row)
                    }
                })
                .collect(),
            };
            if table.primary_key.is_some() && valid.is_empty() {
                return Err(CoreError::new(
                    Sentence::FrameNoValidRows,
                    "a frame has no valid primary-key rows",
                )
                .with_field("table", Detail::text(&table.name))
                .with_field(
                    "input_rows",
                    Detail::Scalar(Scalar::UInt64(rows.num_rows() as u64)),
                )
                .with_field("output_rows", Detail::Scalar(Scalar::UInt64(0)))
                .with_field(
                    "null_primary_key_rows",
                    Detail::Scalar(Scalar::UInt64(null_keys as u64)),
                )
                .with_field(
                    "duplicate_primary_key_rows",
                    Detail::Scalar(Scalar::UInt64(duplicate_keys as u64)),
                )
                .with_field(
                    "null_time_rows",
                    Detail::Scalar(Scalar::UInt64(null_times as u64)),
                )
                .with_field(
                    "requirements",
                    Detail::text(if time.is_some() {
                        "primary key and time column pairs"
                    } else {
                        "primary keys"
                    }),
                ));
            }
            dropped.push(DroppedRows {
                table: table.name.clone(),
                input: rows.num_rows(),
                null_keys,
                duplicate_keys,
                null_times,
            });
            let bounds = time.as_ref().map(|time| {
                let values = valid.iter().filter_map(|&row| time[row]);
                (values.clone().min(), values.max())
            });
            let tie = match &time {
                Some(_) => {
                    let keys = match (&table.primary_key, &identity) {
                        (Some(_), Some(identity)) => Some(&identity.values),
                        (Some(key), None) => Some(named(&rows, key)?),
                        (None, _) => None,
                    };
                    Some(tie_ranks(
                        table,
                        &rows,
                        &valid,
                        keys,
                        key_encoding,
                        &encodings,
                    ))
                }
                None => None,
            };
            tables.insert(
                table.name.clone(),
                Table {
                    rows,
                    valid,
                    index,
                    unique: BTreeMap::new(),
                    missing_time,
                    time,
                    tie,
                    later,
                    bounds,
                    key_encoding,
                    strings: encodings,
                },
            );
        }
        if strings.is_some_and(|strings| !strings.is_empty()) {
            return Err(invalid("native text bindings name an absent frame table"));
        }
        if !identities.is_empty() {
            return Err(invalid("native identity names an absent frame table"));
        }
        if !input.is_empty() {
            return Err(invalid("a snapshot binds an undescribed frame"));
        }
        // Each column a link points at that is not its table's key, indexed
        // by value; a repeated value keeps its first row, which a run
        // refuses before it reads one.
        for edge in &graph.edges {
            let to = pointed(edge)?;
            let parent = tables
                .get_mut(&edge.parent)
                .ok_or_else(|| invalid("frame link parent is absent"))?;
            if key_of(graph, &edge.parent) == Some(to) || parent.unique.contains_key(to) {
                continue;
            }
            let values = encoded_keys(named(&parent.rows, to)?, parent.strings.get(to).copied())?;
            let mut index = BTreeMap::new();
            for &row in &parent.valid {
                if let Some(value) = &values[row] {
                    index.entry(value.clone()).or_insert(row);
                }
            }
            parent.unique.insert(to.to_owned(), index);
        }
        let mut adjacency = Vec::new();
        for edge in &graph.edges {
            let src = &tables[&edge.child];
            let dst = &tables[&edge.parent];
            let keys = encoded_keys(
                named(&src.rows, edge.column()?)?,
                src.strings.get(edge.column()?).copied(),
            )?;
            let (index, _) = dst.index_of(key_of(graph, &edge.parent), pointed(edge)?)?;
            let mut forward = vec![Vec::new(); dst.rows.num_rows()];
            let mut reverse = vec![Vec::new(); src.rows.num_rows()];
            // DF-1: stable grouping by destination, preserving source row
            // order within each neighborhood, independently of Torch.
            for &row in &src.valid {
                if let Some(key) = &keys[row]
                    && let Some(&at) = index.get(key)
                {
                    forward[at].push(row);
                    reverse[row].push(at);
                }
            }
            if let Some(times) = &src.time {
                for group in &mut forward {
                    // DF-1: equal seconds keep source-row order, including
                    // timestamps on opposite sides of a subsecond anchor.
                    group.sort_by_key(|&row| {
                        times[row].map(|time| time.div_euclid(NANOS_PER_SECOND))
                    });
                }
            }
            adjacency.push(Adjacency {
                edge: edge.clone(),
                reversed: false,
                groups: forward,
            });
            adjacency.push(Adjacency {
                edge: edge.clone(),
                reversed: true,
                groups: reverse,
            });
        }
        Ok(Self {
            graph: graph.clone(),
            tables,
            adjacency,
            dropped,
        })
    }

    /// The one native graph-sanitization summary used by notices and errors.
    pub fn dropped_summary(&self) -> Option<String> {
        DroppedRows::summary(&self.dropped)
    }

    /// The graph's valid nanosecond values, before second sampler cuts.
    /// Inspect the borrowed full target, stopping after the third distinct value.
    /// Nulls and NaNs are missing; fractions and infinities are not whole labels.
    pub fn two_whole_values(&self, table: &str, column: &str) -> Result<bool, CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown target table"))?;
        let array = named(&table.rows, column)?;
        fn two<T: PartialEq + Copy>(
            values: impl Iterator<Item = Option<T>>,
            whole: impl Fn(T) -> bool,
        ) -> bool {
            let mut first = None;
            let mut second = None;
            for value in values.flatten() {
                if !whole(value) {
                    return false;
                }
                if first.is_none() {
                    first = Some(value);
                } else if first != Some(value) {
                    if second.is_none() {
                        second = Some(value);
                    } else if second != Some(value) {
                        return false;
                    }
                }
            }
            second.is_some()
        }
        macro_rules! integer {
            ($($ty:ty),*) => { $(
                if let Some(values) = array.as_any().downcast_ref::<$ty>() {
                    return Ok(two(values.iter(), |_| true));
                }
            )* };
        }
        integer!(
            arrow_array::Int8Array,
            arrow_array::Int16Array,
            arrow_array::Int32Array,
            Int64Array,
            arrow_array::UInt8Array,
            arrow_array::UInt16Array,
            arrow_array::UInt32Array,
            UInt64Array,
            BooleanArray
        );
        if let Some(values) = array.as_any().downcast_ref::<Float64Array>() {
            return Ok(two(values.iter().map(|v| v.filter(|v| !v.is_nan())), |v| {
                v.is_finite() && v.fract() == 0.0
            }));
        }
        if let Some(values) = array.as_any().downcast_ref::<Float32Array>() {
            return Ok(two(values.iter().map(|v| v.filter(|v| !v.is_nan())), |v| {
                v.is_finite() && v.fract() == 0.0
            }));
        }
        if let Some(values) = array
            .as_any()
            .downcast_ref::<arrow_array::Decimal128Array>()
        {
            let divisor = 10_i128.checked_pow(values.scale().max(0) as u32);
            return Ok(two(values.iter(), |v| divisor.is_some_and(|d| v % d == 0)));
        }
        Ok(false)
    }

    pub fn time_bounds(&self, table: &str) -> Result<(Option<i64>, Option<i64>), CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown timed frame"))?;
        table
            .bounds
            .ok_or_else(|| invalid("an untimed frame was bounded in time"))
    }

    /// Every admitted row of `table`, every column: what a table of a
    /// column's values is grouped from, and what a snapshot of the graph
    /// that table is added to is prepared from again.
    pub fn admitted(&self, table: &str) -> Result<RecordBatch, CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown frame table"))?;
        let columns: Vec<String> = table
            .rows
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let rows = take(&table.rows, &table.valid, &columns)?;
        // The admitted rows keep their columns' own nullability.
        RecordBatch::try_new(table.rows.schema(), rows.columns().to_vec())
            .map_err(|_| invalid("admitted frame rows do not keep their schema"))
    }

    /// Entity sampling uses the sanitized primary-key map, before RS-1.
    pub fn entities(
        &self,
        table: &str,
        columns: &[String],
        limit: usize,
        seed: u128,
    ) -> Result<RecordBatch, CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown entity table"))?;
        let rows = if table.valid.len() > limit {
            let seed = u32::try_from(seed).map_err(|_| {
                CoreError::new(
                    Sentence::SeedPastRange,
                    "entity seed exceeds the legacy generator range",
                )
                .with_field("request", Detail::text("sample_entities"))
                .with_field("field", Detail::text("seed"))
                .with_field("max_seed", Detail::Scalar(Scalar::UInt64(u32::MAX as u64)))
            })?;
            Mt19937::seeded(seed)
                .permutation(table.valid.len())
                .into_iter()
                .take(limit)
                .map(|row| table.valid[row])
                .collect()
        } else {
            table.valid.clone()
        };
        take(&table.rows, &rows, columns)
    }

    /// Rebind an already selected raw context to this immutable snapshot.
    /// Positions are original source ordinals, including repetitions, and
    /// must have survived sanitization. This does not reset or draw a stream.
    pub fn selected_rows(
        &self,
        table: &str,
        rows: &[usize],
        columns: &[String],
    ) -> Result<RecordBatch, CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("selected rows name an unknown frame"))?;
        if rows
            .iter()
            .any(|row| table.valid.binary_search(row).is_err())
        {
            return Err(invalid(
                "selected rows name an absent or sanitized frame position",
            ));
        }
        take(&table.rows, rows, columns)
    }

    /// Replay one selected relationship using immutable source positions and
    /// example ownership. No stream is read and no neighborhood is resampled.
    pub fn selected_link_pairs(
        &self,
        edge: &GraphLink,
        source_rows: &[usize],
        source_batch: &[usize],
        target_rows: &[usize],
        target_batch: &[usize],
    ) -> Result<Vec<(usize, usize)>, CoreError> {
        if source_rows.len() != source_batch.len() || target_rows.len() != target_batch.len() {
            return Err(invalid(
                "selected relationship rows do not align with example ownership",
            ));
        }
        let source = self
            .tables
            .get(&edge.child)
            .ok_or_else(|| invalid("selected relationship source is absent"))?;
        let target = self
            .tables
            .get(&edge.parent)
            .ok_or_else(|| invalid("selected relationship target is absent"))?;
        if source_rows
            .iter()
            .any(|row| source.valid.binary_search(row).is_err())
            || target_rows
                .iter()
                .any(|row| target.valid.binary_search(row).is_err())
        {
            return Err(invalid(
                "selected relationship names an absent or sanitized source position",
            ));
        }
        let targets = target_rows
            .iter()
            .zip(target_batch)
            .enumerate()
            .map(|(position, (&row, &batch))| ((batch, row), position))
            .collect::<BTreeMap<_, _>>();
        if targets.len() != target_rows.len() {
            return Err(invalid(
                "selected relationship repeats a source position within one example",
            ));
        }
        let selected = take(&source.rows, source_rows, edge.child_columns.as_slice())?;
        let keys = encoded_keys(
            named(&selected, edge.column()?)?,
            source.strings.get(edge.column()?).copied(),
        )?;
        Ok(source_rows
            .iter()
            .zip(source_batch)
            .enumerate()
            .filter_map(|(position, (_, &batch))| {
                let target_row = keys[position]
                    .as_ref()
                    .and_then(|key| target.index.get(key))?;
                targets
                    .get(&(batch, *target_row))
                    .map(|&target_position| (position, target_position))
            })
            .collect())
    }

    pub fn entity_rows(&self, table: &str, keys: &ArrayRef) -> Result<Vec<usize>, CoreError> {
        self.entity_rows_many(table, &[keys])
    }

    /// Small immutable logical text descriptors, independent of fetched rows.
    pub fn string_encodings(
        &self,
        table: &str,
    ) -> Result<BTreeMap<String, StringEncoding>, CoreError> {
        self.tables
            .get(table)
            .map(|table| table.strings.clone())
            .ok_or_else(|| invalid("unknown frame source table"))
    }

    /// Keys selected from this snapshot retain the source column's explicit
    /// native encoding. This is distinct from later native cast outcomes.
    pub fn source_keys(
        &self,
        table: &str,
        column: &str,
        values: &ArrayRef,
    ) -> Result<Vec<Option<Key>>, CoreError> {
        let table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown frame source column"))?;
        encoded_keys(values, table.strings.get(column).copied())
    }

    /// Resolve a complete task's ordered key columns without concatenating
    /// or copying their Arrow buffers. Validation is independent of neighbor
    /// seed/reset/draw state and reports every unresolved task reference.
    pub fn entity_rows_many(
        &self,
        table: &str,
        columns: &[&ArrayRef],
    ) -> Result<Vec<usize>, CoreError> {
        let columns = columns
            .iter()
            .map(|column| (*column, None))
            .collect::<Vec<_>>();
        self.entity_rows_encoded(table, &columns)
    }

    /// Actual native reference encodings remain explicit at complete-task
    /// and later per-batch positions, independently of the source encoding.
    pub fn entity_rows_encoded(
        &self,
        table: &str,
        columns: &[(&ArrayRef, Option<StringEncoding>)],
    ) -> Result<Vec<usize>, CoreError> {
        let mut missing = crate::keys::MissingEntities::default();
        let rows = self.resolve_rows(table, columns, |column, at, time| {
            missing.record(column, at, time);
            Ok(())
        })?;
        match missing.error(table, key_of(&self.graph, table), "indices", || {
            self.dropped_summary()
        }) {
            Some(error) => Err(error),
            None => Ok(rows),
        }
    }

    fn resolve_rows(
        &self,
        table: &str,
        columns: &[(&ArrayRef, Option<StringEncoding>)],
        mut absent: impl FnMut(&ArrayRef, usize, bool) -> Result<(), CoreError>,
    ) -> Result<Vec<usize>, CoreError> {
        let named_table = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown entity table"))?;
        let mut found = Vec::new();
        for (column, encoding) in columns {
            let encoding = encoding.or_else(|| {
                (named_table.key_encoding.is_some()
                    && matches!(column.data_type(), DataType::Utf8 | DataType::LargeUtf8))
                .then_some(StringEncoding::Utf8)
            });
            let wanted = encoded_keys(column, encoding)?;
            for (at, key) in wanted.iter().enumerate() {
                let row = key
                    .as_ref()
                    .and_then(|key| named_table.index.get(key))
                    .copied();
                if let Some(row) = row {
                    found.push(row);
                } else {
                    absent(
                        column,
                        at,
                        key.as_ref()
                            .is_some_and(|k| named_table.missing_time.contains(k)),
                    )?;
                }
            }
        }
        Ok(found)
    }

    pub fn requested_rows(
        &self,
        table: &str,
        keys: &ArrayRef,
        mut absent: impl FnMut(usize, bool) -> Result<(), CoreError>,
    ) -> Result<Vec<usize>, CoreError> {
        self.resolve_rows(table, &[(keys, None)], |_, at, time| absent(at, time))
    }

    /// Resolve task IDs while the caller still holds their original, pre-cast
    /// identities. A batch with missing rows cannot be used for scoring.
    pub fn lookup_requested(
        &self,
        table: &str,
        keys: &ArrayRef,
        columns: &[String],
        absent: impl FnMut(usize, bool) -> Result<(), CoreError>,
    ) -> Result<Option<RecordBatch>, CoreError> {
        let rows = self.requested_rows(table, keys, absent)?;
        if rows.len() != keys.len() {
            return Ok(None);
        }
        self.lookup_rows(table, &rows, columns).map(Some)
    }

    /// The existing materializer's example lookup shape, without a provider.
    pub fn lookup(
        &self,
        table: &str,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<RecordBatch, CoreError> {
        let rows = self.entity_rows(table, keys)?;
        self.lookup_rows(table, &rows, columns)
    }

    fn lookup_rows(
        &self,
        table: &str,
        rows: &[usize],
        columns: &[String],
    ) -> Result<RecordBatch, CoreError> {
        let selected = take(&self.tables[table].rows, rows, columns)?;
        let mut fields = selected
            .schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect::<Vec<_>>();
        let mut arrays = selected.columns().to_vec();
        fields.push(Field::new(BATCH_COLUMN, DataType::Int64, false));
        fields.push(Field::new(MATCHES_COLUMN, DataType::Int64, false));
        arrays.push(Arc::new(Int64Array::from(
            (0..rows.len()).map(|n| n as i64).collect::<Vec<_>>(),
        )));
        arrays.push(Arc::new(Int64Array::from(vec![1; rows.len()])));
        RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
            .map_err(|_| invalid("frame lookup columns do not align"))
    }

    /// A complete temporal neighborhood for label computation, without a
    /// provider, random draw, source scan or second adjacency index.
    /// The original LocalSampler query hop uses this same sanitized CSC
    /// order. Each key reaches the rows whose link names it, as a source's
    /// join does: through a link of a table to itself, a key's own row is
    /// none of them unless it names itself.
    pub fn temporal_rows(
        &self,
        edge: &GraphLink,
        date: &str,
        keys: &ArrayRef,
        windows: &[TemporalWindow],
        columns: &[String],
    ) -> Result<WalkedTable, CoreError> {
        if windows.len() != keys.len() {
            return Err(invalid("frame label windows do not align with entity keys"));
        }
        let adjacency = self
            .adjacency
            .iter()
            .find(|adjacency| !adjacency.reversed && adjacency.edge == *edge)
            .ok_or_else(|| invalid("frame label read names an absent relationship"))?;
        let source = &self.tables[&edge.child];
        let (time, sorted) = self.dates(&edge.child, date)?;
        let entity = self
            .tables
            .get(&edge.parent)
            .ok_or_else(|| invalid("frame label entity is absent"))?;
        let to = pointed(edge)?;
        let entities = if key_of(&self.graph, &edge.parent) == Some(to) {
            self.entity_rows_encoded(&edge.parent, &[(keys, entity.key_encoding)])?
        } else {
            // Read by a column declared unique: each value is a row's own.
            let (_, (index, encoding)) = self.indexed(&edge.parent, to)?;
            encoded_keys(keys, encoding)?
                .iter()
                .map(|key| {
                    key.as_ref()
                        .and_then(|key| index.get(key))
                        .copied()
                        .ok_or_else(|| invalid("frame label read names a value no row holds"))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut selected = Vec::new();
        for (batch, (&entity, window)) in entities.iter().zip(windows).enumerate() {
            let group = &adjacency.groups[entity];
            let held: Vec<usize> = if sorted {
                let second = |row: usize| {
                    // Adjacency contains only rows that survived null-time
                    // sanitization, and groups sort by this exact coarse time.
                    i128::from(time[row].unwrap().div_euclid(NANOS_PER_SECOND))
                };
                let begin = window.lower.map_or(0, |lower| {
                    group.partition_point(|&row| second(row) <= lower)
                });
                let end =
                    begin + group[begin..].partition_point(|&row| second(row) <= window.upper);
                group[begin..end].to_vec()
            } else {
                // A later date sorts no group: each row is tested, a blank one never held.
                group
                    .iter()
                    .copied()
                    .filter(|&row| time[row].is_some_and(|at| window.holds(at)))
                    .collect()
            };
            selected.extend(held.into_iter().map(|row| (batch, row)));
        }
        let source_rows = selected.iter().map(|&(_, row)| row).collect::<Vec<_>>();
        Ok(WalkedTable {
            name: edge.child.clone(),
            rows: take(&source.rows, &source_rows, columns)?,
            batch: selected.iter().map(|&(batch, _)| batch).collect(),
            source_rows,
        })
    }

    /// The table `table`, the row each value of its `column` names (its key
    /// or a column a link points at), and how those values are encoded.
    fn indexed(&self, table: &str, column: &str) -> Result<(&Table, ValueIndex<'_>), CoreError> {
        let held = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("frame keyed read names an absent table"))?;
        Ok((held, held.index_of(key_of(&self.graph, table), column)?))
    }

    /// The rows of `table` whose `column`, its key or a column a link points
    /// at, holds each of `keys`, `columns` of them, each with the position of
    /// its key: one step down a route walked from the entity's side, which
    /// reads the parent a child's foreign key names. A key naming no row,
    /// and a null, reach nothing.
    pub fn keyed_rows(
        &self,
        table: &str,
        column: &str,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<WalkedTable, CoreError> {
        let (held, (index, encoding)) = self.indexed(table, column)?;
        let wanted = encoded_keys(keys, encoding)?;
        let selected: Vec<(usize, usize)> = wanted
            .iter()
            .enumerate()
            .filter_map(|(batch, key)| {
                key.as_ref()
                    .and_then(|key| index.get(key))
                    .map(|&row| (batch, row))
            })
            .collect();
        let source_rows = selected.iter().map(|&(_, row)| row).collect::<Vec<_>>();
        Ok(WalkedTable {
            name: table.to_owned(),
            rows: take(&held.rows, &source_rows, columns)?,
            batch: selected.iter().map(|&(batch, _)| batch).collect(),
            source_rows,
        })
    }

    /// The rows of `table` whose `column` holds each of `keys` and whose
    /// time falls in that key's window, `columns` of them, each with the
    /// position of its key: the aggregated table read by the column a link
    /// pointing at it joins, where a route leaves it down that link
    /// (through a bridge table). A key naming no row, a null, and a row with
    /// no time reach nothing.
    pub fn temporal_keyed_rows(
        &self,
        table: &str,
        column: &str,
        date: &str,
        keys: &ArrayRef,
        windows: &[TemporalWindow],
        columns: &[String],
    ) -> Result<WalkedTable, CoreError> {
        if windows.len() != keys.len() {
            return Err(invalid("frame label windows do not align with entity keys"));
        }
        let (held, (index, encoding)) = self.indexed(table, column)?;
        let (time, _) = self.dates(table, date)?;
        let wanted = encoded_keys(keys, encoding)?;
        let mut selected = Vec::new();
        for (batch, (key, window)) in wanted.iter().zip(windows).enumerate() {
            let Some(&row) = key.as_ref().and_then(|key| index.get(key)) else {
                continue;
            };
            let Some(at) = time[row] else {
                continue;
            };
            if window.holds(at) {
                selected.push((batch, row));
            }
        }
        let source_rows = selected.iter().map(|&(_, row)| row).collect::<Vec<_>>();
        Ok(WalkedTable {
            name: table.to_owned(),
            rows: take(&held.rows, &source_rows, columns)?,
            batch: selected.iter().map(|&(batch, _)| batch).collect(),
            source_rows,
        })
    }

    /// How many of `table`'s admitted rows there are, and how many of them
    /// hold a value of `column`: a key column's coverage, as a source's
    /// key count gives it.
    /// The instants of `table`'s date `date`, its first or a later one, and
    /// whether it is the first, which its adjacency groups are sorted by.
    fn dates(&self, table: &str, date: &str) -> Result<(&[Option<i64>], bool), CoreError> {
        let held = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("frame label read names an absent table"))?;
        let first = self
            .graph
            .table(table)
            .and_then(|t| t.time_column.as_deref());
        if first == Some(date) {
            let time = held
                .time
                .as_deref()
                .ok_or_else(|| invalid("frame label read requires a temporal source"))?;
            return Ok((time, true));
        }
        held.later
            .get(date)
            .map(|later| (later.as_slice(), false))
            .ok_or_else(|| invalid("frame label read names no date of its table"))
    }

    pub fn non_null(&self, table: &str, column: &str) -> Result<(usize, usize), CoreError> {
        let held = self
            .tables
            .get(table)
            .ok_or_else(|| invalid("unknown frame table"))?;
        let values = named(&held.rows, column)?;
        let present = held
            .valid
            .iter()
            .filter(|&&row| values.is_valid(row))
            .count();
        Ok((held.valid.len(), present))
    }

    /// One step along a chain of links, with no window and no time: every
    /// row of `edge.child` whose foreign key names a row of `edge.parent` keyed
    /// by one of `keys`, each with the position of its key. A key that
    /// names no row reaches nothing.
    pub fn linked_rows(
        &self,
        edge: &GraphLink,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<WalkedTable, CoreError> {
        let adjacency = self
            .adjacency
            .iter()
            .find(|adjacency| !adjacency.reversed && adjacency.edge == *edge)
            .ok_or_else(|| invalid("frame link read names an absent relationship"))?;
        let source = &self.tables[&edge.child];
        let (_, (index, encoding)) = self.indexed(&edge.parent, pointed(edge)?)?;
        let wanted = encoded_keys(keys, encoding)?;
        let mut selected = Vec::new();
        for (batch, key) in wanted.iter().enumerate() {
            let Some(&row) = key.as_ref().and_then(|key| index.get(key)) else {
                continue;
            };
            selected.extend(adjacency.groups[row].iter().map(|&child| (batch, child)));
        }
        let source_rows = selected.iter().map(|&(_, row)| row).collect::<Vec<_>>();
        Ok(WalkedTable {
            name: edge.child.clone(),
            rows: take(&source.rows, &source_rows, columns)?,
            batch: selected.iter().map(|&(batch, _)| batch).collect(),
            source_rows,
        })
    }

    /// One step up a link, with no window and no time: for each of `keys`,
    /// a key of `edge.child`, the row of `edge.parent` its foreign key names,
    /// with the position of its key. A key naming no row, a null foreign
    /// key, and one naming no row of `edge.parent` reach nothing.
    pub fn parent_rows(
        &self,
        edge: &GraphLink,
        keys: &ArrayRef,
        columns: &[String],
    ) -> Result<WalkedTable, CoreError> {
        let adjacency = self
            .adjacency
            .iter()
            .find(|adjacency| adjacency.reversed && adjacency.edge == *edge)
            .ok_or_else(|| invalid("frame link read names an absent relationship"))?;
        let child = self
            .tables
            .get(&edge.child)
            .ok_or_else(|| invalid("frame link child is absent"))?;
        let parent = self
            .tables
            .get(&edge.parent)
            .ok_or_else(|| invalid("frame link parent is absent"))?;
        let wanted = encoded_keys(keys, child.key_encoding)?;
        let mut selected = Vec::new();
        for (batch, key) in wanted.iter().enumerate() {
            let Some(&row) = key.as_ref().and_then(|key| child.index.get(key)) else {
                continue;
            };
            selected.extend(adjacency.groups[row].iter().map(|&up| (batch, up)));
        }
        let source_rows = selected.iter().map(|&(_, row)| row).collect::<Vec<_>>();
        Ok(WalkedTable {
            name: edge.parent.clone(),
            rows: take(&parent.rows, &source_rows, columns)?,
            batch: selected.iter().map(|&(batch, _)| batch).collect(),
            source_rows,
        })
    }

    /// The local sampler's node mapper and edge order, per example and hop.
    pub fn walk(
        &self,
        graph: &Graph,
        entity: &str,
        keys: &ArrayRef,
        anchors: &[i64],
        hops: &[i64],
        rng: &mut Mt19937,
    ) -> Result<Walked, CoreError> {
        let entity_rows = self.entity_rows(entity, keys)?;
        self.walk_resolved(graph, entity, &entity_rows, anchors, hops, rng)
    }

    /// Walk concrete node references after task/native key conversion.
    /// The caller binds the task and graph identity; this boundary also
    /// rejects rows removed by sanitization before consuming any draws.
    /// Repeated rows retain their distinct ordered example identities.
    pub fn walk_resolved(
        &self,
        graph: &Graph,
        entity: &str,
        entity_rows: &[usize],
        anchors: &[i64],
        hops: &[i64],
        rng: &mut Mt19937,
    ) -> Result<Walked, CoreError> {
        let configured = self
            .adjacency
            .iter()
            .map(|adj| FrameHop {
                edge: adj.edge.clone(),
                reversed: adj.reversed,
                steps: hops.iter().copied().map(FrameNeighbor::Count).collect(),
            })
            .collect::<Vec<_>>();
        self.walk_configured(graph, entity, entity_rows, anchors, &configured, rng)
    }

    /// Walk per-relationship rules without exporting or rebuilding graph state.
    pub fn walk_configured(
        &self,
        graph: &Graph,
        entity: &str,
        entity_rows: &[usize],
        anchors: &[i64],
        hops: &[FrameHop],
        rng: &mut Mt19937,
    ) -> Result<Walked, CoreError> {
        if graph != &self.graph {
            return Err(invalid(
                "frame walk graph differs from the retained snapshot",
            ));
        }
        let table = self
            .tables
            .get(entity)
            .filter(|_| graph.table(entity).is_some())
            .ok_or_else(|| invalid("unknown resolved frame entity table"))?;
        if anchors.len() != entity_rows.len() {
            return Err(invalid("frame anchors do not align with entity rows"));
        }
        if entity_rows
            .iter()
            .any(|row| table.valid.binary_search(row).is_err())
        {
            return Err(invalid("a frame reference names a removed or unknown row"));
        }
        let mut rules = vec![None; self.adjacency.len()];
        for hop in hops {
            let which = self
                .adjacency
                .iter()
                .position(|adj| adj.edge == hop.edge && adj.reversed == hop.reversed)
                .ok_or_else(|| invalid("frame hop names an absent relationship"))?;
            if rules[which].replace(hop.steps.as_slice()).is_some() {
                return Err(invalid("frame hop repeats a directed relationship"));
            }
            let target = if hop.reversed {
                &hop.edge.parent
            } else {
                &hop.edge.child
            };
            for step in &hop.steps {
                if let FrameNeighbor::Window(window) = step
                    && (self.tables[target].time.is_none()
                        || window.lower.is_some_and(|lower| lower > window.upper))
                {
                    return Err(invalid(
                        "frame temporal hop requires a timed target and ordered bounds",
                    ));
                }
            }
        }
        let depth = hops.iter().map(|hop| hop.steps.len()).max().unwrap_or(0);
        let mut nodes: BTreeMap<String, Vec<(usize, usize)>> = graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), Vec::new()))
            .collect();
        let mut maps: BTreeMap<String, BTreeMap<(usize, usize), usize>> = graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), BTreeMap::new()))
            .collect();
        for (batch, row) in entity_rows.iter().copied().enumerate() {
            let at = nodes[entity].len();
            nodes.get_mut(entity).unwrap().push((batch, row));
            maps.get_mut(entity).unwrap().insert((batch, row), at);
        }
        let mut slices = graph
            .tables
            .iter()
            .map(|t| (t.name.clone(), (0, nodes[&t.name].len())))
            .collect::<BTreeMap<_, _>>();
        let mut pairs = vec![Vec::new(); self.adjacency.len()];
        for depth in 0..depth {
            for (which, adj) in self.adjacency.iter().enumerate() {
                let Some(rule) = rules[which].and_then(|steps| steps.get(depth)) else {
                    continue;
                };
                if matches!(rule, FrameNeighbor::Count(0)) {
                    continue;
                }
                let (from, to) = if adj.reversed {
                    (&adj.edge.child, &adj.edge.parent)
                } else {
                    (&adj.edge.parent, &adj.edge.child)
                };
                let (begin, end) = slices[from];
                for at in begin..end {
                    let (batch, row) = nodes[from][at];
                    let group = &adj.groups[row];
                    let selected: Vec<usize> = match *rule {
                        FrameNeighbor::Window(window) => {
                            let times = self.tables[to]
                                .time
                                .as_ref()
                                .expect("temporal target validated");
                            let anchor = i128::from(anchors[batch].div_euclid(NANOS_PER_SECOND));
                            let second = |row: usize| {
                                i128::from(
                                    times[row]
                                        .expect("sanitized time")
                                        .div_euclid(NANOS_PER_SECOND),
                                )
                            };
                            let upper = anchor.saturating_add(window.upper);
                            let begin = window.lower.map_or(0, |lower| {
                                let lower = anchor.saturating_add(lower);
                                group.partition_point(|&row| second(row) <= lower)
                            });
                            let end =
                                begin + group[begin..].partition_point(|&row| second(row) <= upper);
                            (begin..end).collect()
                        }
                        FrameNeighbor::Count(count) => {
                            if let Some(times) = &self.tables[to].time {
                                let anchor = anchors[batch];
                                let tie = self.tables[to].tie.as_deref().unwrap_or_default();
                                let rank = |row: usize| tie.get(row).copied().unwrap_or(u32::MAX);
                                let end = group.partition_point(|&row| {
                                    times[row].is_some_and(|time| {
                                        time.div_euclid(NANOS_PER_SECOND)
                                            <= anchor.div_euclid(NANOS_PER_SECOND)
                                    })
                                });
                                let instant = |position: usize| times[group[position]];
                                latest_eligible(
                                    end,
                                    count,
                                    |position| instant(position).is_some_and(|time| time <= anchor),
                                    |position| {
                                        instant(position)
                                            .map(|time| time.div_euclid(NANOS_PER_SECOND))
                                    },
                                    |a, b| {
                                        instant(b)
                                            .cmp(&instant(a))
                                            .then(rank(group[a]).cmp(&rank(group[b])))
                                    },
                                )
                            } else if count < 0 {
                                (0..group.len()).collect()
                            } else {
                                rng.floyd(group.len(), count as usize)
                            }
                        }
                    };
                    for position in selected {
                        let key = (batch, group[position]);
                        let next = if let Some(&known) = maps[to].get(&key) {
                            known
                        } else {
                            let next = nodes[to].len();
                            nodes.get_mut(to).unwrap().push(key);
                            maps.get_mut(to).unwrap().insert(key, next);
                            next
                        };
                        pairs[which].push(if adj.reversed { (at, next) } else { (next, at) });
                    }
                }
            }
            for table in &graph.tables {
                let slice = slices.get_mut(&table.name).unwrap();
                *slice = (slice.1, nodes[&table.name].len());
            }
        }
        let mut output = Vec::new();
        for table in &graph.tables {
            let nodes = &nodes[&table.name];
            if nodes.is_empty() {
                continue;
            }
            let rows = nodes.iter().map(|&(_, row)| row).collect::<Vec<_>>();
            let columns = self.tables[&table.name]
                .rows
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect::<Vec<_>>();
            output.push(WalkedTable {
                name: table.name.clone(),
                rows: take(&self.tables[&table.name].rows, &rows, &columns)?,
                batch: nodes.iter().map(|&(batch, _)| batch).collect(),
                source_rows: rows,
            });
        }
        let links = self
            .adjacency
            .iter()
            .zip(pairs)
            .filter(|(_, pairs)| !pairs.is_empty())
            .map(|(adj, pairs)| WalkedLink {
                edge: adj.edge.clone(),
                pairs,
            })
            .collect();
        Ok(Walked {
            tables: output,
            links,
        })
    }
}

/// The positions below `end` of the newest `count` rows `eligible` keeps
/// (every one for a negative count), in position order, as a source keeps
/// them (`sample::tie_break`): the latest instant first, then by `newer`,
/// which orders rows of one instant by key. Positions hold rows in the
/// order of their whole `second`, so the scan ends at the first second
/// before the one the last row kept is in.
fn latest_eligible(
    end: usize,
    count: i64,
    mut eligible: impl FnMut(usize) -> bool,
    second: impl Fn(usize) -> Option<i64>,
    newer: impl Fn(usize, usize) -> Ordering,
) -> Vec<usize> {
    let limit = if count < 0 {
        usize::MAX
    } else {
        count as usize
    };
    let mut kept = Vec::new();
    let mut cut = None;
    for position in (0..end).rev() {
        if cut.is_some_and(|cut| second(position) < cut) {
            break;
        }
        if !eligible(position) {
            continue;
        }
        kept.push(position);
        if kept.len() == limit {
            cut = Some(second(position));
        }
    }
    kept.sort_by(|&a, &b| newer(a, b));
    kept.truncate(limit);
    kept.sort_unstable();
    kept
}

/// Each row's place among the `valid` rows of `table` in the order a source
/// keeps rows of one instant in at a sampling cut (`sample::tie_break`):
/// by the key `keys`, the smaller first, a key of several columns part by
/// part; a table with no key by each of its other columns in name order,
/// but its time and lists, the smaller first. A missing value comes last;
/// a column whose values are not read as keys is left out. Rows this
/// cannot tell apart keep the table's order.
fn tie_ranks(
    table: &crate::graph::Table,
    rows: &RecordBatch,
    valid: &[usize],
    keys: Option<&ArrayRef>,
    key_encoding: Option<StringEncoding>,
    strings: &BTreeMap<String, StringEncoding>,
) -> Vec<u32> {
    let columns: Vec<(Vec<Option<Key>>, bool)> = match (keys, &table.primary_key) {
        (Some(keys), Some(key)) => encoded_keys(keys, key_encoding)
            .map(|values| {
                let folded = key.starts_with(sdm_contract::names::FOLDED_PREFIX);
                vec![(values, folded)]
            })
            .unwrap_or_default(),
        _ => {
            let mut names: Vec<&str> = table
                .columns
                .iter()
                .filter(|c| {
                    Some(&c.name) != table.time_column.as_ref()
                        && !matches!(
                            c.dtype,
                            sdm_contract::ops::Dtype::Floatlist
                                | sdm_contract::ops::Dtype::Intlist
                                | sdm_contract::ops::Dtype::Stringlist
                        )
                })
                .map(|c| c.name.as_str())
                .collect();
            names.sort_unstable();
            names
                .into_iter()
                .filter_map(|name| {
                    let array = rows.column_by_name(name)?;
                    let values = encoded_keys(array, strings.get(name).copied()).ok()?;
                    Some((values, false))
                })
                .collect()
        }
    };
    let mut order = valid.to_vec();
    order.sort_by(|&a, &b| {
        columns
            .iter()
            .map(|(values, folded)| match (&values[a], &values[b]) {
                (Some(a), Some(b)) => key_order(a, b, *folded),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            })
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    });
    let mut ranks = vec![u32::MAX; rows.num_rows()];
    for (place, row) in order.into_iter().enumerate() {
        ranks[row] = u32::try_from(place).unwrap_or(u32::MAX);
    }
    ranks
}

/// Two keys of one column by value: numbers whatever their kind, text by
/// its bytes, a folded key of several columns part by part
/// ([`crate::fold::order`]).
fn key_order(a: &Key, b: &Key, folded: bool) -> Ordering {
    let number = |key: &Key| match key {
        Key::Int(value) => *value as f64,
        Key::Decimal { value, scale } => *value as f64 / 10f64.powi(i32::from(*scale)),
        Key::Float(bits) => f64::from_bits(*bits),
        Key::Text(_) => f64::NAN,
    };
    match (a, b) {
        (Key::Text(a), Key::Text(b)) if folded => crate::fold::order(a, b),
        (Key::Text(a), Key::Text(b)) => a.cmp(b),
        (Key::Int(a), Key::Int(b)) => a.cmp(b),
        (Key::Text(_), _) => Ordering::Greater,
        (_, Key::Text(_)) => Ordering::Less,
        _ => number(a).total_cmp(&number(b)),
    }
}

#[cfg(test)]
mod performance_tests {
    use super::latest_eligible;

    #[test]
    fn bounded_neighbors_stop_after_the_requested_eligible_rows() {
        let mut inspected = 0;
        let selected = latest_eligible(
            1_000_000,
            2,
            |position| {
                inspected += 1;
                position % 2 == 0
            },
            |position| Some(position as i64),
            |a, b| b.cmp(&a),
        );
        assert_eq!(selected, [999_996, 999_998]);
        assert_eq!(inspected, 4);
    }

    /// Of rows of one second, the later instant is kept first, then of rows
    /// of one instant the smaller key, whatever their positions.
    ///
    /// Assumptions:
    /// - Positions 0 to 4 hold instants of 1.0 s, 2.25 s, 2.75 s, 2.5 s and
    ///   2.5 s (written in milliseconds), keys 5, 4, 3, 2 and 1; all
    ///   eligible.
    /// - Counted by hand: kept two, 2.75 s (position 2) then the 2.5 s row
    ///   of key 1 (position 4); kept three, also key 2's (position 3).
    #[test]
    fn a_tie_keeps_the_later_instant_then_the_smaller_key() {
        let instants = [1_000, 2_250, 2_750, 2_500, 2_500];
        let keys = [5, 4, 3, 2, 1];
        let kept = |count| {
            latest_eligible(
                5,
                count,
                |_| true,
                |at| Some(instants[at] / 1_000),
                |a, b| instants[b].cmp(&instants[a]).then(keys[a].cmp(&keys[b])),
            )
        };

        assert_eq!(kept(2), [2, 4]);
        assert_eq!(kept(3), [2, 3, 4]);
    }
}
