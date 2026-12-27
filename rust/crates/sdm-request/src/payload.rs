// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The prediction request's payload, laid out as the reference's engine
//! lays it out (`predict_request_to_json`): the task, the schema, the
//! context and predict halves, each an instance table and the related
//! tables sampled for it, the output fields, the inference options and the
//! metadata. The payload is `sdm-wire`'s typed one
//! ([`sdm_wire::payload::StatePayload`]), whose derived schema is the
//! contract's locked definition of it; each cell is a JSON value
//! whose number is the token written ([`sdm_wire::json::Value`]).
//!
//! Each column's wire dtype comes from the Arrow type sampled, by the
//! reference's rule for that type (`_dtype_name`): integers as `int64`,
//! floats at their width, text as `string`, booleans, timestamps at UTC
//! as `timestamp[us]` (a time of day too, each cell null, as the
//! reference's engine reads it as no time), and a `DECIMAL(38, s)` by what it holds
//! (`_decimal_dtype_name`): a fraction's scale as `float64`, whole numbers
//! as `int64` where every value fits, else as `string`, its digits kept;
//! every cell is written under its column's dtype (`_cell_json_value`): an
//! integer past the JSON-safe range as its digits, a missing value or a
//! float NaN as null, a time as its UTC wall clock to the microsecond, a
//! decimal float64 does not hold exactly refused as the caller's error, as
//! the reference refuses it. Any other type is refused by name.
//!
//! the layout is the task's (`_task_spec`, `_target_dtype`): a
//! regression's target at the labels' type, a binary task's as booleans
//! with the classes `false` and `true`, a multiclass task's as text where
//! the labels are booleans (`'False'`, `'True'`) and its classes in the
//! order the context first holds them; the outputs the task answers, the
//! regression's statistic where one was chosen, the run mode and the
//! inference options ([`crate::options`]). And the context that answers
//! the question is taken out, as the reference's client takes it out
//! (`_drop_context_that_answers_the_question`): a context row whose entity
//! is one predicted for, at the same anchor for a windowed target and at
//! any for a static one, with the related rows that hang off it; how many
//! is [`Built::answering`], which the core gives as its notice.

use std::collections::BTreeSet;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef};
use arrow_schema::{DataType, TimeUnit};
use sdm_contract::names::{
    self, ANCHOR_TIME, INSTANCE_ID, INSTANCE_TABLE, NODE_ID, TARGET, entity_reference,
};
use sdm_contract::ops::Stype;
use sdm_contract::{CoreError, Detail, Scalar, Sentence};
use sdm_engine::labels::Labels;
use sdm_wire::json::Value;
use sdm_wire::payload::{
    ClassTarget, ColumnSpec, Dtype, Format, Half, Inference, Metadata, Named, Output,
    PayloadSchema, PrimaryKey, Relationship, Rows, StatePayload, TableSchema, Target, Task,
};
use serde::{Serialize, Serializer};

use crate::options::{Kind, Options, RunMode};

/// `pd.Timestamp.min` in nanoseconds: an anchor every example has at this
/// value is no anchor at all.
const NO_ANCHOR: i64 = -9_223_372_036_854_775_807;
/// The largest integer a JSON number carries exactly in every reader.
const JSON_SAFE: i128 = 9_007_199_254_740_991;

/// One column of a sampled table: as sampled, or a text feature as the
/// reference's sampler sends it, each value its words
/// (`sdm_engine::words`), written as a `stringlist` column.
#[derive(Debug, Clone)]
pub enum SampledColumn {
    Arrow(ArrayRef),
    Words(Vec<Vec<String>>),
}

impl SampledColumn {
    fn len(&self) -> usize {
        match self {
            SampledColumn::Arrow(array) => array.len(),
            SampledColumn::Words(words) => words.len(),
        }
    }
}

/// One table of the sampled subgraph: its rows in the order sampled, each
/// with the example it was sampled for.
#[derive(Debug, Clone)]
pub struct SampledTable {
    pub name: String,
    /// The table's key, for an entity table.
    pub primary_key: Option<String>,
    /// The example each row was sampled for.
    pub batch: Vec<usize>,
    /// The columns sent, in order, each as sampled, its rows aligned with
    /// `batch`.
    pub columns: Vec<(String, SampledColumn)>,
    /// The semantic type of each feature column the table sends.
    pub stypes: Vec<(String, Stype)>,
}

/// A foreign key between two sampled tables: for each row of `src`, the
/// row of `dst` it refers to, if any. The links of one foreign key may come
/// more than once, as the reference's sampled edge types of both
/// directions. Their partial maps are consolidated by sampled source-row
/// position: the first partial map with a valid mapping supplies its key.
/// Within one partial map, the last valid pair retains precedence.
#[derive(Debug, Clone)]
pub struct SampledLink {
    pub src: String,
    pub fkey: String,
    pub dst: String,
    pub pairs: Vec<(usize, usize)>,
    /// The column of `dst` declared unique that the link points at; none
    /// for a link to its key.
    pub unique: Option<String>,
}

/// The values of one lagged target column (`__kumo_arl<k>__`), one
/// per example of the request, a missing one `None`: an aggregation's at
/// float32, or a condition's.
#[derive(Debug, Clone, PartialEq)]
pub enum LagValues {
    Float(Vec<Option<f32>>),
    Bool(Vec<Option<bool>>),
    /// A condition's column that no example of the whole request has a
    /// value in, so many rows: `float64` nulls, as pandas types a column of
    /// booleans with nothing in it ( fix 3: decided over the request,
    /// not over one call's rows).
    Empty(usize),
}

/// One lagged target column of the instance table, as the reference's
/// engine adds it to the task (`add_lagged_target`) and lays it out
/// (`_instance_dataframe`): after the label, with no semantic type; an
/// aggregation's as `float64`, its float32s as doubles; a condition's as
/// `bool`, or `float64` where no example of the whole request has a value
/// ([`LagValues::Empty`]), whatever rows one call of it holds; a missing
/// value null.
#[derive(Debug, Clone, PartialEq)]
pub struct LagColumn {
    pub name: String,
    pub values: LagValues,
}

impl LagColumn {
    /// The column at `rows`, its type kept: a call's slice of the
    /// request's column, a condition's `bool` though the
    /// call's rows hold no value.
    pub fn rows(&self, rows: &[usize]) -> LagColumn {
        fn picked<T: Copy>(values: &[Option<T>], rows: &[usize]) -> Vec<Option<T>> {
            rows.iter()
                .map(|&at| values.get(at).copied().flatten())
                .collect()
        }
        LagColumn {
            name: self.name.clone(),
            values: match &self.values {
                LagValues::Float(v) => LagValues::Float(picked(v, rows)),
                LagValues::Bool(v) => LagValues::Bool(picked(v, rows)),
                LagValues::Empty(_) => LagValues::Empty(rows.len()),
            },
        }
    }
}

/// What a request is built from.
#[derive(Debug, Clone)]
pub struct Sampled {
    /// The examples with a label, then those to predict.
    pub num_train: usize,
    pub num_test: usize,
    /// Each example's anchor time, nanoseconds since the epoch.
    pub anchors: Vec<i64>,
    /// The task's kind.
    pub kind: Kind,
    /// The labels of the examples with one, in order, as the reference's
    /// executor gives them.
    pub labels: Labels,
    /// Whether the target is a window over time: then only a context row at
    /// a predicted row's own anchor answers its question; a static
    /// target's answers it at any anchor (`windowed`).
    pub windowed: bool,
    /// The entity table first, then each table sampled, in the order
    /// sampled.
    pub tables: Vec<SampledTable>,
    pub links: Vec<SampledLink>,
    pub entity_table: String,
    /// The query, as the reference writes it back.
    pub source_query: String,
    pub run_mode: RunMode,
    /// Whether the model is told each example's anchor time
    /// (`use_prediction_time`).
    pub use_prediction_time: bool,
    /// Whether the outputs name `embeddings` (`return_embeddings`,
    /// `_output_fields`).
    pub return_embeddings: bool,
    /// The inference options, read for this task ([`crate::options`]).
    pub options: Options,
    /// The regression's statistic the caller chose.
    pub statistic: Option<String>,
    /// How many candidates the call asked be kept (`top_k`), written into
    /// the task as the engine writes it.
    pub top_k: Option<u32>,
    /// The lagged target columns (`lag_timesteps`), in order; none
    /// where the call asks for none.
    pub lags: Vec<LagColumn>,
    /// The text a float's class is spelled in: the shortest digits that
    /// read back to the double, laid out as the reference's `str` lays them
    /// out (`_class_label`). The parser crate holds it; the caller passes
    /// it in.
    pub float_text: fn(f64) -> String,
}

/// A payload built: its JSON text, the bytes the request sends, and how
/// many context examples answered the question and were taken out.
#[derive(Debug, Clone)]
pub struct Built {
    pub bytes: Vec<u8>,
    pub answering: usize,
}

fn invalid(sentence: Sentence, message: &str, column: &str) -> CoreError {
    CoreError::new(sentence, message).with_field("column", Detail::text(column))
}

/// A value no request holds, with the value as Python writes a float
/// (`inf`, `-inf`) for the host's words (the reference's `_NON_FINITE_MSG`).
fn not_finite(column: &str, value: f64) -> CoreError {
    non_finite_error(column, column, value, 1)
}

fn non_finite_error(column: &str, location: &str, value: f64, total: usize) -> CoreError {
    let shown = if value.is_nan() {
        "nan"
    } else if value > 0.0 {
        "inf"
    } else {
        "-inf"
    };
    invalid(
        Sentence::NotFinite,
        "a value is not finite, and a request holds finite numbers or nulls",
        column,
    )
    .with_field("field", Detail::text("request"))
    .with_field("reason", Detail::text("not_finite"))
    .with_field("value", Detail::text(shown))
    .with_field("location", Detail::text(location))
    .with_field("count", count(total))
    .with_field(
        "unit",
        Detail::text(if total == 1 { "value" } else { "values" }),
    )
}

/// Check only selected values. Row positions and counts refer to this input batch.
pub fn check_infinities(
    table: &str,
    column: &str,
    values: impl Iterator<Item = Option<f64>>,
) -> Result<(), CoreError> {
    let mut invalid = values
        .enumerate()
        .filter_map(|(row, value)| value.filter(|v| v.is_infinite()).map(|v| (row, v)));
    let Some((row, first)) = invalid.next() else {
        return Ok(());
    };
    let total = 1 + invalid.count();
    Err(
        non_finite_error(column, &format!("{table}.{column}"), first, total)
            .with_field("table", Detail::text(table))
            .with_field("row", count(row)),
    )
}

pub fn check_column(table: &str, column: &str, values: &ArrayRef) -> Result<(), CoreError> {
    match values.data_type() {
        DataType::Float32 => check_infinities(
            table,
            column,
            values
                .as_primitive::<Float32Type>()
                .iter()
                .map(|v| v.map(f64::from)),
        ),
        DataType::Float64 => {
            check_infinities(table, column, values.as_primitive::<Float64Type>().iter())
        }
        _ => Ok(()),
    }
}

fn count(n: usize) -> Detail {
    Detail::Scalar(Scalar::UInt64(u64::try_from(n).unwrap_or(u64::MAX)))
}

fn internal(message: &str) -> CoreError {
    CoreError::new(Sentence::Internal, message)
}

/// The wire dtype of a column of `data_type`, or a refusal naming the rule:
/// the types whose dtype does not depend on the values.
fn type_dtype(data_type: &DataType) -> Result<Dtype, CoreError> {
    Ok(match data_type {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Dtype::Int64,
        DataType::Float32 => Dtype::Float32,
        DataType::Float64 => Dtype::Float64,
        DataType::Utf8 => Dtype::String,
        DataType::Boolean => Dtype::Bool,
        // A time of day is a timestamp column the reference's engine reads
        // as holding no time: every cell null ([`cell`]). A date is the
        // timestamp of its midnight, as frames hold it.
        DataType::Timestamp(..) | DataType::Date32 | DataType::Time32(_) | DataType::Time64(_) => {
            Dtype::TimestampMicros
        }
        _ => return Err(sdm_engine::not_yet("wire_dtype")),
    })
}

/// The wire dtype of `array`, as the reference names a column by what it
/// holds (`_dtype_name`, for a decimal `_decimal_dtype_name`'s Arrow
/// branch), at any precision: a decimal with a scale as `float64`; a whole
/// one of up to 18 digits as `int64`; a wider whole one as `int64` where
/// every value fits, and as `string` where one does not. A decimal of
/// negative scale, which no source this core reads hands over, is refused
/// by name (`wire_dtype`, B-3).
pub fn wire_dtype(array: &ArrayRef) -> Result<Dtype, CoreError> {
    match array.data_type() {
        DataType::Decimal128(_, scale) if *scale > 0 => Ok(Dtype::Float64),
        DataType::Decimal128(precision, 0) if *precision <= 18 => Ok(Dtype::Int64),
        DataType::Decimal128(_, 0) => {
            let values = array.as_primitive::<Decimal128Type>();
            let fits = values.iter().flatten().all(|v| i64::try_from(v).is_ok());
            Ok(if fits { Dtype::Int64 } else { Dtype::String })
        }
        other => type_dtype(other),
    }
}

/// The wire dtype of a key's column (the entity table's key, and the
/// instance table's reference to it), as the reference names a whole
/// decimal by what it holds (`_decimal_dtype_name`), at any precision: up
/// to 18 digits as `int64`; more as `int64` where every value fits and
/// `string` where one does not. A decimal key with a scale, which the
/// reference cannot sample, is `string`, each value its exact decimal text
/// with no trailing zeros, never a double, which could make two keys one
/// ( fix round 1, P1B-33). No question sums a key, so the declared
/// precision a decimal feature's sum is held to (`wire_dtype`) never
/// applies to one.
pub fn key_dtype(array: &ArrayRef) -> Result<Dtype, CoreError> {
    match array.data_type() {
        DataType::Decimal128(precision, 0) if *precision <= 18 => Ok(Dtype::Int64),
        DataType::Decimal128(_, 0) => {
            let values = array.as_primitive::<Decimal128Type>();
            let fits = values.iter().flatten().all(|v| i64::try_from(v).is_ok());
            Ok(if fits { Dtype::Int64 } else { Dtype::String })
        }
        DataType::Decimal128(_, scale) if *scale > 0 => Ok(Dtype::String),
        // The timestamp wire type would merge distinct keys within one
        // microsecond. Keep the key and its references exact as ISO text.
        DataType::Timestamp(TimeUnit::Nanosecond, _)
            if array
                .as_primitive::<TimestampNanosecondType>()
                .iter()
                .flatten()
                .any(|ns| ns % 1_000 != 0) =>
        {
            Ok(Dtype::String)
        }
        _ => wire_dtype(array),
    }
}

/// A decimal's exact text: `value` ten-to-the-`scale`ths, with no trailing
/// zeros after the point (and no point for a whole one).
fn decimal_text(value: i128, scale: i8) -> String {
    let digits = value.unsigned_abs().to_string();
    let sign = if value < 0 { "-" } else { "" };
    if scale <= 0 {
        let zeros = "0".repeat(usize::from(scale.unsigned_abs()));
        return if value == 0 {
            "0".to_owned()
        } else {
            format!("{sign}{digits}{zeros}")
        };
    }
    let scale = usize::from(scale.unsigned_abs());
    let padded = format!("{digits:0>width$}", width = scale + 1);
    let (whole, fraction) = padded.split_at(padded.len() - scale);
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        if whole.trim_start_matches('0').is_empty() {
            return "0".to_owned();
        }
        format!("{sign}{whole}")
    } else {
        format!("{sign}{whole}.{fraction}")
    }
}

/// An integer cell: past the JSON-safe range, its digits as text; past
/// int64, refused, as the reference refuses it.
pub(crate) fn int_cell(value: i128, column: &str) -> Result<Value, CoreError> {
    if value < i128::from(i64::MIN) || value > i128::from(i64::MAX) {
        // The range, for the host's words (the reference's
        // `_cell_json_value`), never the value; the table and
        // row are its caller's.
        return Err(invalid(
            Sentence::PastInt64,
            "a value is outside the range int64 holds",
            column,
        )
        .with_field("field", Detail::text("request"))
        .with_field("reason", Detail::text("past_int64"))
        .with_field("dtype", Detail::text("int64")));
    }
    if value.abs() > JSON_SAFE {
        return Ok(Value::Text(value.to_string()));
    }
    Ok(Value::int(value as i64))
}

pub(crate) fn float_cell(value: f64, column: &str) -> Result<Value, CoreError> {
    if value.is_nan() {
        return Ok(Value::Null);
    }
    Value::float(value).ok_or_else(|| not_finite(column, value))
}

/// A decimal's unscaled `value` at `scale` as a float64 cell: the nearest
/// double to its exact value, rounded once, whatever its digits (
/// the reference since `main`'s eb6c68eb sends every decimal feature as a
/// float64, where it refused one a double does not hold exactly; its cast
/// can be one unit in the last place off, where this is the nearest).
fn decimal_float(value: i128, scale: i8, column: &str) -> Result<Value, CoreError> {
    let float: f64 = format!("{value}e{}", -i32::from(scale))
        .parse()
        .map_err(|_| internal("a decimal's text is not a number"))?;
    Value::float(float).ok_or_else(|| not_finite(column, float))
}

/// `ns` nanoseconds since the epoch as the reference writes a time:
/// `YYYY-MM-DDTHH:MM:SS.ffffffZ`, the nanoseconds past the microsecond
/// left out.
pub fn iso_microseconds(ns: i64) -> String {
    iso_microsecond_count(i128::from(ns).div_euclid(1_000))
}

/// An exact microsecond count, without imposing the nanosecond storage range.
/// The existing warehouse entrypoint retains its nanosecond input contract.
pub(crate) fn iso_microsecond_count(micros: i128) -> String {
    let seconds = micros.div_euclid(1_000_000);
    let fraction = micros.rem_euclid(1_000_000);
    let days = seconds.div_euclid(86_400);
    let of_day = seconds.rem_euclid(86_400);
    // Howard Hinnant's `civil_from_days`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i128::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{fraction:06}Z",
        of_day / 3_600,
        of_day / 60 % 60,
        of_day % 60
    )
}

/// The time `value` in `unit` as nanoseconds, or a refusal: the reference
/// holds every time at nanoseconds.
fn to_ns(value: i64, unit: TimeUnit, column: &str) -> Result<i64, CoreError> {
    let per = match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    };
    value
        .checked_mul(per)
        .ok_or_else(|| past_nanoseconds(column))
}

/// The refusal of a time in `column` past what nanoseconds since the
/// epoch hold, the years 1677 to 2262, said by the column alone: one of
/// the payload's own, the target's or a link target's, of no table.
fn past_nanoseconds(column: &str) -> CoreError {
    CoreError::new(
        Sentence::PayloadTimePastNanoseconds,
        "a time is outside what nanoseconds since the epoch hold",
    )
    .with_field("column", Detail::text(column))
}

/// [`past_nanoseconds`] in `table`'s column `column`, said by both.
pub fn table_past_nanoseconds(table: &str, column: &str) -> CoreError {
    in_table(past_nanoseconds(column), table)
}

/// `error`, met writing a cell of `table`, naming the table: a time past
/// what nanoseconds hold then said by its table and column.
fn in_table(error: CoreError, table: &str) -> CoreError {
    let error = error.with_field("table", Detail::text(table));
    if error.sentence != Sentence::PayloadTimePastNanoseconds {
        return error;
    }
    CoreError {
        sentence: Sentence::ColumnTimePastNanoseconds,
        ..error
    }
}

/// Row `row` of `array`, written under its column's wire dtype `dtype`.
fn cell(array: &ArrayRef, row: usize, column: &str, dtype: Dtype) -> Result<Value, CoreError> {
    if array.is_null(row) {
        return Ok(Value::Null);
    }
    macro_rules! int {
        ($t:ty) => {
            int_cell(i128::from(array.as_primitive::<$t>().value(row)), column)
        };
    }
    match array.data_type() {
        DataType::Int8 => int!(Int8Type),
        DataType::Int16 => int!(Int16Type),
        DataType::Int32 => int!(Int32Type),
        DataType::Int64 => int!(Int64Type),
        DataType::UInt8 => int!(UInt8Type),
        DataType::UInt16 => int!(UInt16Type),
        DataType::UInt32 => int!(UInt32Type),
        DataType::UInt64 => int!(UInt64Type),
        DataType::Float32 => float_cell(
            f64::from(array.as_primitive::<Float32Type>().value(row)),
            column,
        ),
        DataType::Float64 => float_cell(array.as_primitive::<Float64Type>().value(row), column),
        DataType::Utf8 => Ok(Value::text(array.as_string::<i32>().value(row))),
        DataType::Boolean => Ok(Value::Bool(array.as_boolean().value(row))),
        // Arrow stores zoned timestamps as UTC ticks. A pushed group key
        // may still carry its zone here. Applying its offset would shift it.
        DataType::Timestamp(unit, _) => {
            let value = match unit {
                TimeUnit::Second => array.as_primitive::<TimestampSecondType>().value(row),
                TimeUnit::Millisecond => {
                    array.as_primitive::<TimestampMillisecondType>().value(row)
                }
                TimeUnit::Microsecond => {
                    array.as_primitive::<TimestampMicrosecondType>().value(row)
                }
                TimeUnit::Nanosecond => array.as_primitive::<TimestampNanosecondType>().value(row),
            };
            let ns = to_ns(value, *unit, column)?;
            let mut text = iso_microseconds(ns);
            if dtype == Dtype::String && ns % 1_000 != 0 {
                text.pop(); // trailing Z
                text.push_str(&format!("{:03}Z", ns.rem_euclid(1_000)));
            }
            Ok(Value::Text(text))
        }
        DataType::Date32 => {
            let seconds = i64::from(array.as_primitive::<Date32Type>().value(row)) * 86_400;
            Ok(Value::Text(iso_microseconds(to_ns(
                seconds,
                TimeUnit::Second,
                column,
            )?)))
        }
        // A time of day, which the reference's engine reads as no time.
        DataType::Time32(_) | DataType::Time64(_) => Ok(Value::Null),
        DataType::Decimal128(_, scale) => {
            let value = array.as_primitive::<Decimal128Type>().value(row);
            match dtype {
                // A whole decimal's own digits (`_decimal_text`).
                Dtype::String => Ok(Value::Text(decimal_text(value, *scale))),
                Dtype::Int64 => int_cell(value, column),
                Dtype::Float64 => decimal_float(value, *scale, column),
                _ => Err(internal("a decimal's dtype is not one a decimal takes")),
            }
        }
        _ => Err(sdm_engine::not_yet("wire_dtype")),
    }
}

/// `prefix`, or `prefix_1`, `prefix_2` and on, whichever `occupied` does not
/// hold first.
fn unique_name(occupied: &[String], prefix: &str) -> String {
    if !occupied.iter().any(|o| o == prefix) {
        return prefix.to_owned();
    }
    (1..)
        .map(|n| format!("{prefix}_{n}"))
        .find(|name| !occupied.contains(name))
        .unwrap_or_default()
}

/// A related table as sent: its name, its frame, its key column and the
/// semantic types its schema gives.
type Related = (String, Frame, String, Vec<(String, Stype)>);

/// One column of a frame: its name, wire dtype and cells.
struct FrameColumn {
    name: String,
    dtype: Dtype,
    cells: Vec<Value>,
}

/// A table as the reference's frame of it: columns in order, one cell per
/// row each.
struct Frame {
    columns: Vec<FrameColumn>,
    rows: usize,
}

/// Write rows directly from the sampled columns without building a second
/// table of cells for the wire format.
struct SelectedRows<'a> {
    columns: Vec<&'a FrameColumn>,
    indices: Vec<usize>,
}

impl Serialize for SelectedRows<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Row<'a>(&'a [&'a FrameColumn], usize);

        impl Serialize for Row<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().map(|column| &column.cells[self.1]))
            }
        }

        serializer.collect_seq(self.indices.iter().map(|&i| Row(&self.columns, i)))
    }
}

impl Frame {
    fn names(&self) -> Vec<String> {
        self.columns.iter().map(|c| c.name.clone()).collect()
    }

    fn column(&self, name: &str) -> Option<&FrameColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    fn rows(&self, keep: impl Fn(usize) -> bool, drop: Option<&str>) -> Rows<SelectedRows<'_>> {
        let columns: Vec<_> = self
            .columns
            .iter()
            .filter(|c| Some(c.name.as_str()) != drop)
            .collect();
        Rows {
            format: Format::Arrays,
            columns: columns.iter().map(|c| c.name.clone()).collect(),
            rows: SelectedRows {
                columns,
                indices: (0..self.rows).filter(|&row| keep(row)).collect(),
            },
        }
    }
}

fn int_column(name: &str, values: impl Iterator<Item = usize>) -> FrameColumn {
    FrameColumn {
        name: name.to_owned(),
        dtype: Dtype::Int64,
        cells: values.map(|v| Value::int(v as i64)).collect(),
    }
}

fn arrow_column(
    name: &str,
    array: &ArrayRef,
    rows: &[usize],
    key: bool,
) -> Result<FrameColumn, CoreError> {
    let dtype = if key {
        key_dtype(array)?
    } else {
        wire_dtype(array)?
    };
    Ok(FrameColumn {
        name: name.to_owned(),
        dtype,
        cells: rows
            .iter()
            .map(|&row| cell(array, row, name, dtype).map_err(|e| e.with_field("row", count(row))))
            .collect::<Result<_, _>>()?,
    })
}

/// A column of `rows`: as sampled, or, for words, a `stringlist` of them,
/// as the reference types a column holding lists (`_list_dtype_name`;
/// a column of no rows holds no list, and is `string`).
fn sampled_column(
    table: &SampledTable,
    answered: &BTreeSet<usize>,
    name: &str,
    column: &SampledColumn,
    rows: &[usize],
    key: bool,
) -> Result<FrameColumn, CoreError> {
    match column {
        SampledColumn::Arrow(array) => {
            if let Err(error) = check_column(&table.name, name, array) {
                if answered.is_empty() {
                    return Err(error);
                }
                // Count only rows that survive the holdout. Keep row offsets
                // intact for links and avoid building a mask for finite data.
                let hidden = arrow_array::BooleanArray::from_iter(
                    table.batch.iter().map(|id| Some(answered.contains(id))),
                );
                let visible = arrow_select::nullif::nullif(array.as_ref(), &hidden)
                    .map_err(|_| internal("the held-out rows do not align"))?;
                check_column(&table.name, name, &visible)?;
                return arrow_column(name, &visible, rows, key);
            }
            arrow_column(name, array, rows, key)
        }
        SampledColumn::Words(words) => Ok(FrameColumn {
            name: name.to_owned(),
            dtype: if rows.is_empty() {
                Dtype::String
            } else {
                Dtype::StringList
            },
            cells: rows
                .iter()
                .map(|&row| Value::texts(words[row].iter().map(String::as_str)))
                .collect(),
        }),
    }
}

/// A table's schema: each column's dtype, its semantic type where one is
/// given, and not nullable where it is part of the key.
fn table_schema(frame: &Frame, stypes: &[(String, Stype)], key: &[String]) -> TableSchema {
    let columns = frame
        .columns
        .iter()
        .map(|c| {
            let spec = ColumnSpec {
                dtype: c.dtype,
                stype: stypes
                    .iter()
                    .rev()
                    .find(|(n, _)| *n == c.name)
                    .map(|(_, stype)| *stype),
                nullable: key.contains(&c.name).then_some(false),
            };
            (c.name.clone(), spec)
        })
        .collect();
    let primary_key = match key {
        [one] => PrimaryKey::One(one.clone()),
        several => PrimaryKey::Several(several.to_vec()),
    };
    TableSchema {
        columns: Named(columns),
        primary_key,
    }
}

/// The label column of the context, as the reference writes it for `kind`
/// (`_target_dtype`, `_target_json_value`): its dtype and one cell per
/// label; and a classification's classes, in the order the context first
/// holds them (`pd.unique`), as their text (`_class_label`). A multiclass
/// float target's labels are its float32s as doubles, and its classes the
/// distinct values, a negative and a positive zero one class spelled as
/// first met, each as `float_text` spells its double.
fn target(
    kind: Kind,
    labels: &Labels,
    float_text: fn(f64) -> String,
) -> Result<(Dtype, Vec<Value>, Vec<String>), CoreError> {
    let classes = |texts: Vec<String>| {
        let mut seen = BTreeSet::new();
        texts
            .into_iter()
            .filter(|t| seen.insert(t.clone()))
            .collect::<Vec<_>>()
    };
    Ok(match (kind, labels) {
        (Kind::Binary, Labels::Bool(values)) => (
            Dtype::Bool,
            values.iter().map(|v| Value::Bool(*v)).collect(),
            vec!["false".to_owned(), "true".to_owned()],
        ),
        (Kind::Binary, _) => return Err(internal("a binary task's labels are not booleans")),
        (Kind::Multiclass, Labels::Bool(values)) => {
            let texts: Vec<String> = values
                .iter()
                .map(|v| if *v { "True" } else { "False" }.to_owned())
                .collect();
            (
                Dtype::String,
                texts.iter().map(|t| Value::text(t)).collect(),
                classes(texts),
            )
        }
        (Kind::Multiclass, Labels::Text(values)) => (
            Dtype::String,
            values.iter().map(|t| Value::text(t)).collect(),
            classes(values.clone()),
        ),
        (Kind::Multiclass, Labels::Int(values)) => (
            Dtype::Int64,
            values
                .iter()
                .map(|v| int_cell(i128::from(*v), TARGET))
                .collect::<Result<_, _>>()?,
            classes(values.iter().map(i64::to_string).collect()),
        ),
        (Kind::Multiclass, Labels::Float(values)) => {
            let mut seen = BTreeSet::new();
            (
                Dtype::Float32,
                values
                    .iter()
                    .map(|v| float_cell(f64::from(*v), TARGET))
                    .collect::<Result<_, _>>()?,
                values
                    .iter()
                    // Adding zero makes a negative zero positive.
                    .filter(|v| seen.insert((**v + 0.0).to_bits()))
                    .map(|v| float_text(f64::from(*v)))
                    .collect(),
            )
        }
        (Kind::Multiclass, Labels::Float64(values)) => {
            let mut seen = BTreeSet::new();
            (
                Dtype::Float64,
                values
                    .iter()
                    .map(|v| float_cell(*v, TARGET))
                    .collect::<Result<_, _>>()?,
                values
                    .iter()
                    .filter(|v| seen.insert((**v + 0.0).to_bits()))
                    .map(|v| float_text(*v))
                    .collect(),
            )
        }
        (Kind::Regression, Labels::Float(values)) => (
            Dtype::Float32,
            values
                .iter()
                .map(|v| float_cell(f64::from(*v), TARGET))
                .collect::<Result<_, _>>()?,
            vec![],
        ),
        (Kind::Regression, Labels::Int(values)) => (
            Dtype::Int64,
            values
                .iter()
                .map(|v| int_cell(i128::from(*v), TARGET))
                .collect::<Result<_, _>>()?,
            vec![],
        ),
        (Kind::Regression, Labels::Bool(values)) => (
            Dtype::Bool,
            values.iter().map(|v| Value::Bool(*v)).collect(),
            vec![],
        ),
        (Kind::Regression, Labels::Text(_) | Labels::Float64(_)) => {
            return Err(internal(
                "a regression's labels have a classification-only type",
            ));
        }
    })
}

/// A lagged target column of the instance table ([`LagColumn`]).
fn lag_column(lag: &LagColumn, examples: usize) -> Result<FrameColumn, CoreError> {
    let (dtype, cells): (Dtype, Vec<Value>) = match &lag.values {
        LagValues::Float(values) => {
            check_infinities(
                INSTANCE_TABLE,
                &lag.name,
                values.iter().map(|v| v.map(f64::from)),
            )?;
            (
                Dtype::Float64,
                values
                    .iter()
                    .map(|v| match v {
                        Some(v) => float_cell(f64::from(*v), &lag.name),
                        None => Ok(Value::Null),
                    })
                    .collect::<Result<_, _>>()?,
            )
        }
        LagValues::Bool(values) => (
            Dtype::Bool,
            values
                .iter()
                .map(|v| v.map_or(Value::Null, Value::Bool))
                .collect(),
        ),
        LagValues::Empty(rows) => (Dtype::Float64, vec![Value::Null; *rows]),
    };
    if cells.len() != examples {
        return Err(internal("a lagged column does not align with the examples"));
    }
    Ok(FrameColumn {
        name: lag.name.clone(),
        dtype,
        cells,
    })
}

/// The instance ids of the context examples that answer the question: a
/// context row whose entity is a predicted row's, at that row's anchor
/// for a windowed target and at any anchor for a static one
/// (`_entities_at_anchors`, `_instances_matching`). A windowed target with
/// no anchor column takes none out.
fn answering(
    instance: &Frame,
    num_train: usize,
    windowed: bool,
    anchor: Option<&str>,
    reference: &str,
) -> Result<BTreeSet<usize>, CoreError> {
    let entities = &instance
        .column(reference)
        .ok_or_else(|| internal("the instance table has no entity column"))?
        .cells;
    let anchors = match (windowed, anchor) {
        (true, None) => return Ok(BTreeSet::new()),
        (true, Some(name)) => Some(
            &instance
                .column(name)
                .ok_or_else(|| internal("the instance table has no anchor column"))?
                .cells,
        ),
        (false, _) => None,
    };
    let key = |row: usize| {
        let mut key = entities[row].to_bytes();
        if let Some(anchors) = anchors {
            key.push(0);
            key.extend(anchors[row].to_bytes());
        }
        key
    };
    let asked: BTreeSet<Vec<u8>> = (num_train..instance.rows).map(key).collect();
    Ok((0..num_train)
        .filter(|&row| asked.contains(&key(row)))
        .collect())
}

/// Target entity and list-valued labels of a materialized link request.
/// Shared by frame and warehouse sampling, separate from scalar labels.
pub struct LinkTarget {
    pub table: String,
    pub labels: Vec<Vec<sdm_engine::frame_labels::LinkValue>>,
}

fn link_target_cells(
    link: &LinkTarget,
    float_text: fn(f64) -> String,
) -> Result<Vec<Value>, CoreError> {
    use sdm_engine::frame_labels::LinkValue;
    link.labels
        .iter()
        .map(|list| {
            list.iter()
                .map(|value| {
                    let text = match value {
                        LinkValue::Int(value) => value.to_string(),
                        LinkValue::UInt(value) => value.to_string(),
                        LinkValue::Float(value) => {
                            if !value.is_finite() {
                                return Err(not_finite(TARGET, *value));
                            }
                            float_text(*value)
                        }
                        LinkValue::Bool(value) => if *value { "True" } else { "False" }.into(),
                        LinkValue::Text(value) => value.clone(),
                        LinkValue::Decimal(value, scale) => decimal_text(*value, *scale),
                    };
                    Ok(Value::text(&text))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        })
        .collect()
}

/// Validate caller labels before graph/provider work begins.
pub fn validate_supplied_target(
    kind: Kind,
    labels: &ArrayRef,
    float_text: fn(f64) -> String,
) -> Result<(), CoreError> {
    supplied_target(kind, labels, float_text).map(|_| ())
}

fn supplied_target(
    kind: Kind,
    labels: &ArrayRef,
    float_text: fn(f64) -> String,
) -> Result<(Dtype, Vec<Value>, Vec<String>), CoreError> {
    let dtype = wire_dtype(labels)?;
    let finite = match labels.data_type() {
        DataType::Float32 => labels
            .as_primitive::<Float32Type>()
            .iter()
            .all(|v| v.is_some_and(f32::is_finite)),
        DataType::Float64 => labels
            .as_primitive::<Float64Type>()
            .iter()
            .all(|v| v.is_some_and(f64::is_finite)),
        _ => true,
    };
    if !finite {
        check_column("context", TARGET, labels)?;
        return Err(invalid(
            Sentence::SchemaRefinement,
            "supplied labels must be finite",
            TARGET,
        ));
    }

    if labels.null_count() != 0 {
        return Err(invalid(
            Sentence::SchemaRefinement,
            "supplied labels must not be null",
            TARGET,
        ));
    }
    if kind == Kind::Binary {
        let values = labels.as_boolean_opt().ok_or_else(|| {
            invalid(
                Sentence::SchemaRefinement,
                "binary labels must be booleans",
                TARGET,
            )
        })?;
        return target(
            kind,
            &Labels::Bool(values.values().iter().collect()),
            float_text,
        );
    }
    if kind == Kind::Multiclass && dtype == Dtype::Bool {
        return target(
            kind,
            &Labels::Bool(labels.as_boolean().values().iter().collect()),
            float_text,
        );
    }
    if kind == Kind::Regression && !matches!(dtype, Dtype::Int64 | Dtype::Float32 | Dtype::Float64)
    {
        return Err(invalid(
            Sentence::SchemaRefinement,
            "regression and forecast labels must be numeric",
            TARGET,
        ));
    }
    let cells = (0..labels.len())
        .map(|row| cell(labels, row, TARGET, dtype))
        .collect::<Result<Vec<_>, _>>()?;
    let mut classes = Vec::new();
    if kind == Kind::Multiclass {
        let mut seen = BTreeSet::new();
        for (row, value) in cells.iter().enumerate() {
            let (identity, text) = match labels.data_type() {
                DataType::Float32 => {
                    let v = f64::from(labels.as_primitive::<Float32Type>().value(row));
                    ((v + 0.0).to_bits().to_string(), float_text(v))
                }
                DataType::Float64 => {
                    let v = labels.as_primitive::<Float64Type>().value(row);
                    ((v + 0.0).to_bits().to_string(), float_text(v))
                }
                _ => {
                    let text = match value {
                        Value::Text(v) | Value::Number(v) => v.clone(),
                        _ => {
                            return Err(invalid(
                                Sentence::SchemaRefinement,
                                "unsupported classification labels",
                                TARGET,
                            ));
                        }
                    };
                    (text.clone(), text)
                }
            };
            if seen.insert(identity) {
                classes.push(text);
            }
        }
    }
    Ok((dtype, cells, classes))
}

/// Link encoding for either source; scalar task labels are unused.
pub fn build_links(sampled: &Sampled, target: &LinkTarget) -> Result<Built, CoreError> {
    build_mode(sampled, Some(target), None, &[])
}

/// The payload of one batch's request, as the reference's engine builds it
/// (`predict_request_to_json`) and its client then sends it, the context
/// that answers the question taken out.
pub fn build(sampled: &Sampled) -> Result<Built, CoreError> {
    build_excluding(sampled, &[])
}

/// Remove globally scored context examples after the caller's sample has
/// been selected, keeping the same instance IDs across prediction batches.
pub fn build_excluding(sampled: &Sampled, excluded: &[usize]) -> Result<Built, CoreError> {
    build_mode(sampled, None, None, excluded)
}

/// Caller-provided labels are retained, including overlapping context examples.
pub struct Supplied<'a> {
    pub labels: &'a ArrayRef,
    pub forecast: Option<(i64, u32)>,
}

pub fn build_supplied(
    sampled: &Sampled,
    link: Option<&LinkTarget>,
    supplied: &Supplied<'_>,
) -> Result<Built, CoreError> {
    build_mode(sampled, link, Some(supplied), &[])
}

fn build_mode(
    sampled: &Sampled,
    link: Option<&LinkTarget>,
    supplied: Option<&Supplied<'_>>,
    excluded: &[usize],
) -> Result<Built, CoreError> {
    let examples = sampled.num_train + sampled.num_test;
    if sampled.anchors.len() != examples
        || link.map_or_else(
            || supplied.map_or_else(|| sampled.labels.len(), |s| s.labels.len()),
            |link| link.labels.len(),
        ) != sampled.num_train
    {
        return Err(internal("the examples, anchors and labels do not align"));
    }
    let kind = sampled.kind;

    // The instance table: one row per example.
    let entity = sampled
        .tables
        .iter()
        .find(|t| t.name == sampled.entity_table)
        .ok_or_else(|| internal("the entity table was not sampled"))?;
    let key = entity
        .primary_key
        .as_deref()
        .ok_or_else(|| internal("the entity table has no key"))?;
    let key_array = entity
        .columns
        .iter()
        .find_map(|(n, column)| match column {
            SampledColumn::Arrow(array) if n == key => Some(array),
            _ => None,
        })
        .ok_or_else(|| internal("the entity table's key was not sampled"))?;
    let mut first = vec![None; examples];
    for (row, &instance) in entity.batch.iter().enumerate() {
        if instance < examples && first[instance].is_none() {
            first[instance] = Some(row);
        }
    }
    // The lagged target columns are the task's own, which the wire's names
    // keep clear of (`occupied`).
    let mut occupied = vec![INSTANCE_ID.to_owned(), TARGET.to_owned()];
    occupied.extend(sampled.lags.iter().map(|lag| lag.name.clone()));
    let reference = unique_name(&occupied, &entity_reference(0));
    occupied.push(reference.clone());
    let mut instance = Frame {
        columns: vec![int_column(INSTANCE_ID, 0..examples)],
        rows: examples,
    };
    // A float32 key's reference is a float64: the reference builds the
    // column from the keys as Python floats, which pandas types float64
    // (each value is written widened either way).
    let reference_dtype = match key_dtype(key_array)? {
        Dtype::Float32 => Dtype::Float64,
        dtype => dtype,
    };
    let reference_cells = first
        .iter()
        .enumerate()
        .map(|(at, row)| match row {
            Some(row) => cell(key_array, *row, &reference, reference_dtype)
                .map_err(|e| in_table(e, INSTANCE_TABLE).with_field("row", count(at))),
            None => Ok(Value::Null),
        })
        .collect::<Result<Vec<_>, _>>()?;
    instance.columns.push(FrameColumn {
        name: reference.clone(),
        dtype: reference_dtype,
        cells: reference_cells,
    });
    let mut entity_names = vec![sampled.entity_table.clone()];
    let mut link_reference = None;
    if let Some(link) = link {
        entity_names.push(link.table.clone());
        let target = sampled
            .tables
            .iter()
            .find(|table| table.name == link.table)
            .ok_or_else(|| internal("the link target table was not sampled"))?;
        let key = target
            .primary_key
            .as_deref()
            .ok_or_else(|| internal("the link target table has no key"))?;
        let array = target
            .columns
            .iter()
            .find_map(|(name, column)| match column {
                SampledColumn::Arrow(array) if name == key => Some(array),
                _ => None,
            })
            .ok_or_else(|| internal("the link target key was not sampled"))?;
        let name = unique_name(&occupied, &entity_reference(1));
        occupied.push(name.clone());
        let dtype = match key_dtype(array)? {
            Dtype::Float32 => Dtype::Float64,
            dtype => dtype,
        };
        let mut first = vec![None; examples];
        for (row, &example) in target.batch.iter().enumerate() {
            if example < examples && first[example].is_none() {
                first[example] = Some(row);
            }
        }
        let cells = first
            .iter()
            .map(|row| row.map_or(Ok(Value::Null), |row| cell(array, row, &name, dtype)))
            .collect::<Result<Vec<_>, _>>()?;
        instance.columns.push(FrameColumn {
            name: name.clone(),
            dtype,
            cells,
        });
        link_reference = Some(name);
    }
    let anchor_column =
        if !sampled.anchors.is_empty() && sampled.anchors.iter().any(|a| *a != NO_ANCHOR) {
            let name = unique_name(&occupied, ANCHOR_TIME);
            occupied.push(name.clone());
            instance.columns.push(FrameColumn {
                name: name.clone(),
                dtype: Dtype::TimestampMicros,
                cells: sampled
                    .anchors
                    .iter()
                    .map(|a| {
                        // A missing anchor (an entity's own time null,
                        // `NaT`) is sent as null, as the reference sends it.
                        if *a == sdm_engine::sample::MISSING_ANCHOR {
                            Value::Null
                        } else {
                            Value::Text(iso_microseconds(*a))
                        }
                    })
                    .collect(),
            });
            Some(name)
        } else {
            None
        };
    // Determine exclusions before deriving classes, so a class represented
    // only by scored rows cannot become a prediction answer.
    let answered = if supplied.is_some() {
        BTreeSet::new()
    } else {
        let mut answered = answering(
            &instance,
            sampled.num_train,
            sampled.windowed,
            anchor_column.as_deref(),
            &reference,
        )?;
        if excluded.iter().any(|&row| row >= sampled.num_train) {
            return Err(internal(
                "an excluded context instance is outside the context",
            ));
        }
        answered.extend(excluded.iter().copied());
        answered
    };
    let (target_dtype, mut target_cells, mut classes) = match link {
        Some(link) => (
            Dtype::StringList,
            link_target_cells(link, sampled.float_text)?,
            Vec::new(),
        ),
        None => match supplied {
            Some(s) => supplied_target(kind, s.labels, sampled.float_text)?,
            None => target(kind, &sampled.labels, sampled.float_text)?,
        },
    };
    if kind == Kind::Multiclass && link.is_none() && supplied.is_none() && !excluded.is_empty() {
        let keep: Vec<bool> = (0..sampled.num_train)
            .map(|row| !answered.contains(&row))
            .collect();
        classes = target(
            kind,
            &sampled.labels.clone().kept(&keep),
            sampled.float_text,
        )?
        .2;
    }
    target_cells.resize(examples, Value::Null);
    instance.columns.push(FrameColumn {
        name: TARGET.to_owned(),
        dtype: target_dtype,
        cells: target_cells,
    });
    for lag in &sampled.lags {
        instance.columns.push(lag_column(lag, examples)?);
    }

    // The related tables: each row with the example it belongs to, and a
    // key of its own where the table sends none.
    let mut frames: Vec<Related> = Vec::new();
    let mut client_generated_keys = std::collections::BTreeMap::new();
    for table in &sampled.tables {
        let rows: Vec<usize> = (0..table.batch.len()).collect();
        let mut frame = Frame {
            columns: vec![int_column(INSTANCE_ID, table.batch.iter().copied())],
            rows: rows.len(),
        };
        for (name, column) in &table.columns {
            if column.len() != rows.len() {
                return Err(internal("a sampled column does not align with its rows"));
            }
            let key = table.primary_key.as_deref() == Some(name.as_str());
            frame.columns.push(
                sampled_column(table, &answered, name, column, &rows, key)
                    .map_err(|e| in_table(e, &table.name))?,
            );
        }
        let mut stypes = vec![(INSTANCE_ID.to_owned(), Stype::Id)];
        stypes.extend(table.stypes.iter().cloned());
        let key_column = match &table.primary_key {
            Some(key) if frame.column(key).is_some() => key.clone(),
            _ => {
                let name = unique_name(&frame.names(), NODE_ID);
                client_generated_keys.insert(table.name.clone(), name.clone());
                frame.columns.insert(1, int_column(&name, 0..frame.rows));
                stypes.push((name.clone(), Stype::Id));
                name
            }
        };
        frames.push((table.name.clone(), frame, key_column, stypes));
    }

    let mut relationships = Vec::new();
    {
        let (_, _, target_column, _) = frames
            .iter()
            .find(|(n, ..)| *n == sampled.entity_table)
            .ok_or_else(|| internal("the entity table was not sampled"))?;
        if Some(target_column.as_str()) != entity.primary_key.as_deref() {
            return Err(internal("the entity table sends no key of its own"));
        }
        relationships.push(Relationship {
            source_table: None,
            source_columns: vec![reference.clone()],
            target_table: sampled.entity_table.clone(),
            target_columns: vec![target_column.clone()],
        });
    }
    if let (Some(link), Some(reference)) = (link, &link_reference) {
        let (_, _, target_column, _) = frames
            .iter()
            .find(|(name, ..)| name == &link.table)
            .ok_or_else(|| internal("link target rows are absent"))?;
        relationships.push(Relationship {
            source_table: None,
            source_columns: vec![reference.clone()],
            target_table: link.table.clone(),
            target_columns: vec![target_column.clone()],
        });
    }
    // Each foreign key once, merging every partial link row by row. The
    // first partial map supplying a sampled source row gives its key,
    // preserving last-valid-pair precedence within each map. Only a row
    // no link supplies is null. An integer key keeps its exact value beside
    // the nulls; a float32 key's column is written as float64, as pandas
    // types such a column.
    let mut written: Vec<(&str, &str, &str)> = Vec::new();
    for link in &sampled.links {
        let edge = (link.src.as_str(), link.fkey.as_str(), link.dst.as_str());
        if written.contains(&edge) {
            continue;
        }
        let (Some(src), Some(dst)) = (
            frames.iter().position(|(n, ..)| *n == link.src),
            frames.iter().position(|(n, ..)| *n == link.dst),
        ) else {
            continue;
        };
        if link.pairs.is_empty() {
            continue;
        }
        // A link to a column declared unique keeps that column's values
        // and names it; any other is written as its parent's key.
        let dst_key = link.unique.clone().unwrap_or_else(|| frames[dst].2.clone());
        let (dst_rows, key_cells, key_dtype) = {
            let column = frames[dst]
                .1
                .column(&dst_key)
                .ok_or_else(|| internal("a table's key column is missing"))?;
            (frames[dst].1.rows, &column.cells, column.dtype)
        };
        let src_rows = frames[src].1.rows;
        let mut values = vec![None; src_rows];
        for partial in sampled.links.iter().filter(|partial| {
            partial.src == link.src && partial.fkey == link.fkey && partial.dst == link.dst
        }) {
            for &(row, at) in partial.pairs.iter().rev() {
                if row < src_rows && at < dst_rows && values[row].is_none() {
                    values[row] = Some(key_cells[at].clone());
                }
            }
        }
        if values.iter().all(Option::is_none) {
            continue;
        }
        let cells = values
            .into_iter()
            .map(|v| v.unwrap_or(Value::Null))
            .collect();
        // A link whose column is its own table's key (a one-to-one
        // extension table) is written as a copy of that column, since one
        // column cannot be both a table's key and a link in the request.
        let fkey = if link.fkey == frames[src].2 {
            names::link_copy(&link.fkey)
        } else {
            link.fkey.clone()
        };
        // A float32 key's foreign key is a float64, as pandas types the
        // column the reference fills with the keys as Python floats (
        // each value is written widened either way).
        let column = FrameColumn {
            name: fkey.clone(),
            dtype: if key_dtype == Dtype::Float32 {
                Dtype::Float64
            } else {
                key_dtype
            },
            cells,
        };
        let frame = &mut frames[src].1;
        match frame.columns.iter_mut().find(|c| c.name == fkey) {
            Some(slot) => *slot = column,
            None => frame.columns.push(column),
        }
        frames[src].3.push((fkey.clone(), Stype::Id));
        relationships.push(Relationship {
            source_table: Some(link.src.clone()),
            source_columns: vec![fkey],
            target_table: link.dst.clone(),
            target_columns: vec![dst_key.clone()],
        });
        written.push(edge);
    }
    // A foreign key whose link was not written points at a table outside
    // the sample. It is no feature, and is not sent.
    for (_, frame, key, stypes) in &mut frames {
        frame.columns.retain(|column| {
            column.name == INSTANCE_ID
                || column.name == *key
                || stypes.iter().any(|(name, _)| *name == column.name)
        });
    }

    let num_train = sampled.num_train;
    let mut instance_stypes = vec![
        (INSTANCE_ID.to_owned(), Stype::Id),
        (reference.clone(), Stype::Id),
    ];
    if let Some(reference) = &link_reference {
        instance_stypes.push((reference.clone(), Stype::Id));
    }
    if let Some(anchor) = &anchor_column {
        instance_stypes.push((anchor.clone(), Stype::Timestamp));
    }
    instance_stypes.push((
        TARGET.to_owned(),
        if link.is_some() {
            Stype::Multicategorical
        } else if kind.is_classification() {
            Stype::Categorical
        } else {
            Stype::Numerical
        },
    ));
    let mut instance_schema = table_schema(&instance, &instance_stypes, &[INSTANCE_ID.to_owned()]);
    if let Some(anchor) = &anchor_column
        && let Some((_, spec)) = instance_schema
            .columns
            .0
            .iter_mut()
            .find(|(k, _)| k == anchor)
    {
        spec.nullable = Some(false);
    }
    let related_schema = frames
        .iter()
        .map(|(name, frame, key, stypes)| {
            (
                name.clone(),
                table_schema(frame, stypes, &[INSTANCE_ID.to_owned(), key.clone()]),
            )
        })
        .collect();

    // The context that answers the question, taken out of both the
    // instance table and the related rows that hang off it.
    // The context rows sent: those left once the rows that answer the
    // question are taken out (`context-all-scored.md`). None left is no
    // request: refused here, where it is known, with the same words a
    // prediction uses, never sent empty.
    let context_rows = (0..num_train).filter(|i| !answered.contains(i)).count();
    if num_train > 0 && context_rows == 0 {
        return Err(
            CoreError::new(Sentence::NoContextRows, "no context rows are left")
                .with_field("model", Detail::text("kumo-relational"))
                .with_field("context_rows", Detail::Scalar(Scalar::UInt64(0))),
        );
    }
    let half = |context: bool| {
        let in_half = |instance: usize| {
            (instance < num_train) == context && !(context && answered.contains(&instance))
        };
        let instance_table = instance.rows(in_half, (!context).then_some(TARGET));
        let related = frames
            .iter()
            .zip(&sampled.tables)
            .map(|((name, frame, ..), table)| {
                (
                    name.clone(),
                    frame.rows(|row| in_half(table.batch[row]), None),
                )
            })
            .collect();
        Half {
            instance_table,
            related_tables: Named(related),
        }
    };

    let context = half(true);
    let predict = half(false);

    let mut fields: Vec<String> = if link.is_some() {
        vec!["rankings".into()]
    } else {
        match kind {
            Kind::Regression if sampled.options.output_type == "quantiles" => {
                vec!["quantiles".into()]
            }
            Kind::Regression => vec!["prediction".into()],
            Kind::Binary | Kind::Multiclass => vec!["prediction".into(), "probabilities".into()],
        }
    };
    if sampled.return_embeddings {
        fields.push("embeddings".into());
    }
    // The task's and the inference's sections, typed by the task's kind.
    macro_rules! task {
        ($target:expr) => {
            Task {
                kind: if supplied.is_some_and(|s| s.forecast.is_some()) {
                    "forecasting".into()
                } else {
                    kind.wire_name().to_owned()
                },
                step_size: supplied.and_then(|s| s.forecast.map(|f| f.0)),
                num_forecasts: supplied
                    .and_then(|s| s.forecast.and_then(|f| (f.1 != 1).then_some(f.1))),
                target: $target,
                entity_table_names: vec![sampled.entity_table.clone()],
                anchor_time_column: anchor_column.clone(),
                top_k: sampled.top_k,
            }
        };
    }
    macro_rules! inference {
        ($config:expr) => {
            Inference {
                run_mode: sampled.run_mode.wire_name().to_owned(),
                use_prediction_time: sampled.use_prediction_time,
                inference_config: $config,
            }
        };
    }
    let schema = PayloadSchema {
        instance_table: instance_schema,
        related_tables: Named(related_schema),
        relationships,
    };
    let output = Output {
        fields,
        prediction_statistic: sampled.statistic.clone(),
    };
    let metadata = Metadata {
        source_query: (!sampled.source_query.is_empty()).then(|| sampled.source_query.clone()),
        num_context_examples: context_rows as u64,
        num_prediction_examples: sampled.num_test as u64,
    };
    let model = "kumo-relational".to_owned();
    let bytes = if link.is_some() {
        StatePayload {
            client_entity_key: None,
            client_analysis_delta: None,
            client_generated_keys,
            model,
            task: sdm_wire::payload::TemporalLinkTask {
                kind: "temporal_link_prediction".into(),
                target: sdm_wire::payload::TemporalLinkTarget {
                    column_name: TARGET.into(),
                    dtype: target_dtype,
                },
                entity_table_names: entity_names,
                anchor_time_column: anchor_column.clone(),
                top_k: sampled.top_k,
            },
            schema,
            context,
            predict,
            output,
            inference: inference!(crate::options::frame_link_config(&sampled.options)),
            metadata,
        }
        .to_bytes()
    } else if kind.is_classification() {
        StatePayload {
            client_entity_key: None,
            client_analysis_delta: None,
            client_generated_keys,
            model,
            task: task!(ClassTarget {
                column_name: TARGET.to_owned(),
                dtype: target_dtype,
                classes,
                positive_class: (kind == Kind::Binary).then(|| "true".to_owned()),
            }),
            schema,
            context,
            predict,
            output,
            inference: inference!(sampled.options.classification()),
            metadata,
        }
        .to_bytes()
    } else {
        StatePayload {
            client_entity_key: None,
            client_analysis_delta: None,
            client_generated_keys,
            model,
            task: task!(Target {
                column_name: TARGET.to_owned(),
                dtype: target_dtype,
            }),
            schema,
            context,
            predict,
            output,
            inference: inference!(sampled.options.regression()),
            metadata,
        }
        .to_bytes()
    };
    Ok(Built {
        bytes,
        answering: answered.len(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, TimestampMicrosecondArray};
    use sdm_contract::{Detail, ErrorCode, Sentence};

    use super::{Dtype, TARGET, cell, decimal_float, in_table, iso_microseconds};
    use sdm_wire::json::Value;

    /// A time past what nanoseconds hold is said by its column alone in a
    /// cell of no table, as the target's, and by its table and column once
    /// its cell's table is named.
    ///
    /// Assumptions:
    /// - 2400-01-01 is 157,054 days after the epoch (430 years, 104 of them
    ///   leap), 13,569,465,600,000,000 microseconds.
    #[test]
    fn a_time_past_nanoseconds_names_its_table_where_its_cell_has_one() {
        let far: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            13_569_465_600_000_000,
        ]));
        let refused = cell(&far, 0, TARGET, Dtype::TimestampMicros).unwrap_err();
        assert_eq!(refused.sentence, Sentence::PayloadTimePastNanoseconds);
        assert_eq!(refused.fields.get("table"), None);
        let named = in_table(refused, "orders");
        assert_eq!(named.sentence, Sentence::ColumnTimePastNanoseconds);
        assert_eq!(named.code, ErrorCode::ValueOutOfRange);
        assert_eq!(named.fields["table"], Detail::text("orders"));
        assert_eq!(named.fields["column"], Detail::text(TARGET));
    }

    #[test]
    fn times_are_written_as_the_reference_writes_them() {
        assert_eq!(iso_microseconds(0), "1970-01-01T00:00:00.000000Z");
        assert_eq!(
            iso_microseconds(1_700_000_000_123_456_789),
            "2023-11-14T22:13:20.123456Z"
        );
        assert_eq!(iso_microseconds(-1), "1969-12-31T23:59:59.999999Z");
        assert_eq!(
            iso_microseconds(1_706_659_200_000_000_000),
            "2024-01-31T00:00:00.000000Z"
        );
    }

    #[test]
    fn a_decimal_is_sent_as_its_nearest_double() {
        let number = |t: &str| Value::Number(t.to_owned());
        // 1.5 at scale 2, a whole 5, and the nearest double to 0.1.
        assert_eq!(decimal_float(150, 2, "c").unwrap(), number("1.5"));
        assert_eq!(decimal_float(500, 2, "c").unwrap(), number("5.0"));
        assert_eq!(decimal_float(1, 1, "c").unwrap(), number("0.1"));
        // 0.70, where pyarrow's cast gives 0.7000000000000001, and an
        // 18-digit fraction, where it gives 0.12345678901234569.
        assert_eq!(decimal_float(70, 2, "c").unwrap(), number("0.7"));
        assert_eq!(
            decimal_float(123_456_789_012_345_678, 18, "c").unwrap(),
            number("0.12345678901234568")
        );
        // What a double does not hold exactly is sent rounded, not refused
        //: 2**53 + 1 whole, and 2**53 - 1 + 0.5.
        let unit = 10_i128.pow(18);
        assert_eq!(
            decimal_float(((1_i128 << 53) + 1) * unit, 18, "c").unwrap(),
            Value::float(9_007_199_254_740_992.0).unwrap()
        );
        assert_eq!(
            decimal_float(9_007_199_254_740_991 * 10 + 5, 1, "c").unwrap(),
            Value::float(9_007_199_254_740_992.0).unwrap()
        );
        // The widest DECIMAL(38, 0) and DECIMAL(38, 38).
        let largest = 10_i128.pow(38) - 1;
        assert_eq!(
            decimal_float(largest, 0, "c").unwrap(),
            Value::float(1e38).unwrap()
        );
        assert_eq!(
            decimal_float(largest, 38, "c").unwrap(),
            Value::float(1.0).unwrap()
        );
    }
}
