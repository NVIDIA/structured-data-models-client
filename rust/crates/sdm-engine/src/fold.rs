// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The values of a key of several columns folded into one text value, and
//! back (`composite-keys.md`). The one codec for every route: a source's
//! rows and frames in memory fold alike, so a folded key never differs by
//! how its rows were read.
//!
//! Each part is written by its value, tagged by its kind, the parts joined
//! by the unit separator (`0x1f`; a backslash and a separator inside text
//! escaped): a number as [`Key`] holds it (`i` a whole number of any width
//! or type, `d` a decimal fraction as its digits and scale, `f` a float
//! that is no whole number by its bits), so a part read as an `int32`, an
//! `int64`, a decimal or a float folds alike where the values are equal; a
//! time (`t`) as its UTC nanoseconds, a date at its midnight, so a date
//! meets a timestamp; text (`s`); a boolean (`b`). A row missing any part
//! folds to null: it has no key, and a foreign key of it links nothing
//! (SQL's `MATCH SIMPLE`).

use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, Decimal128Builder, Float64Builder, Int64Builder, StringBuilder,
    TimestampNanosecondBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Date64Type};
use arrow_array::{Array, ArrayRef, RecordBatch, StringArray};
use arrow_schema::DataType;
use sdm_contract::{CoreError, Detail, Sentence};

use crate::keys::{self, Key};

/// The unit separator between two parts.
const SEPARATOR: char = '\u{1f}';

const NANOS_PER_DAY: i128 = 86_400 * 1_000_000_000;

fn refused(column: &str, data_type: &DataType) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "a column of this type cannot be one part of a key of several columns",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text("key_part_type"))
    .with_field("column", Detail::text(column))
    .with_field("dtype", Detail::text(data_type.to_string()))
}

fn escape(text: &str, out: &mut String) {
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            SEPARATOR => out.push_str("\\u"),
            other => out.push(other),
        }
    }
}

/// Each value of one part, written with its tag; `None` for a null.
fn written(name: &str, array: &ArrayRef, exact: bool) -> Result<Vec<Option<String>>, CoreError> {
    let len = array.len();
    // A NaN part is a missing part, as a null is, so its row is no key
    // (`composite-key-fixes.md`, rule 1).
    let number = |key: Key| match key {
        Key::Float(bits) if f64::from_bits(bits).is_nan() => None,
        Key::Int(value) => Some(format!("i{value}")),
        Key::Decimal { value, scale } => Some(format!("d{value}e{scale}")),
        Key::Float(bits) => Some(format!("f{bits:016x}")),
        Key::Text(text) => {
            let mut out = String::from("n");
            escape(&text, &mut out);
            Some(out)
        }
    };
    Ok(match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View if exact => {
            let text = arrow_cast_utf8(array);
            keys::read_numbers(&text)?
                .into_iter()
                .map(|key| key.and_then(number))
                .collect()
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let text = arrow_cast_utf8(array);
            let values = text.as_string::<i32>();
            (0..len)
                .map(|row| {
                    (!values.is_null(row)).then(|| {
                        let mut out = String::from("s");
                        escape(values.value(row), &mut out);
                        out
                    })
                })
                .collect()
        }
        DataType::Boolean => {
            let values = array.as_boolean();
            (0..len)
                .map(|row| {
                    (!values.is_null(row))
                        .then(|| if values.value(row) { "b1" } else { "b0" }.to_owned())
                })
                .collect()
        }
        DataType::Date32 => {
            let values = array.as_primitive::<Date32Type>();
            (0..len)
                .map(|row| {
                    (!values.is_null(row))
                        .then(|| format!("t{}", i128::from(values.value(row)) * NANOS_PER_DAY))
                })
                .collect()
        }
        DataType::Date64 => {
            let values = array.as_primitive::<Date64Type>();
            (0..len)
                .map(|row| {
                    (!values.is_null(row)).then(|| {
                        // Milliseconds of a midnight, as a date's instant.
                        format!("t{}", i128::from(values.value(row)) * 1_000_000)
                    })
                })
                .collect()
        }
        DataType::Timestamp(_, _) => keys::read(array)?
            .into_iter()
            .map(|key| match key {
                Some(Key::Int(nanos)) => Some(format!("t{nanos}")),
                _ => None,
            })
            .collect(),
        other if keys::supported(other) => keys::read(array)
            .map_err(|_| refused(name, other))?
            .into_iter()
            .map(|key| key.and_then(number))
            .collect(),
        other => return Err(refused(name, other)),
    })
}

fn arrow_cast_utf8(array: &ArrayRef) -> ArrayRef {
    if array.data_type() == &DataType::Utf8 {
        return Arc::clone(array);
    }
    let values: Vec<Option<String>> = match array.data_type() {
        DataType::LargeUtf8 => array
            .as_string::<i64>()
            .iter()
            .map(|v| v.map(str::to_owned))
            .collect(),
        DataType::Utf8View => array
            .as_string_view()
            .iter()
            .map(|v| v.map(str::to_owned))
            .collect(),
        _ => vec![None; array.len()],
    };
    Arc::new(StringArray::from(values))
}

/// Each value of `array`, a key of one column, as the key codec writes it,
/// so two columns of different number types compare by value: a whole
/// float as the integer it is (`3.0` as `3`), a decimal without trailing
/// zeros (`2.00` as `2`), a NaN or a null as no key. Any join the client
/// does itself compares keys of two types through this.
pub fn key_values(array: &ArrayRef) -> Result<StringArray, CoreError> {
    encode_arrays(std::slice::from_ref(array), &["key".to_owned()], &[false])
}

/// The parts `arrays`, one per column of the key in its order, folded row
/// by row; `exact` marks each part held as the exact text of numbers (a
/// Postgres `numeric` with no precision), read by its value so `1.0` and
/// `1.00` fold alike. `names` names each part in a refusal.
pub fn encode_arrays(
    arrays: &[ArrayRef],
    names: &[String],
    exact: &[bool],
) -> Result<StringArray, CoreError> {
    let rows = arrays.first().map_or(0, |a| a.len());
    let mut parts = Vec::with_capacity(arrays.len());
    for (at, array) in arrays.iter().enumerate() {
        let name = names.get(at).map_or("", String::as_str);
        parts.push(written(
            name,
            array,
            exact.get(at).copied().unwrap_or(false),
        )?);
    }
    let mut out = StringBuilder::with_capacity(rows, rows * 8 * arrays.len());
    'rows: for row in 0..rows {
        let mut joined = String::new();
        for (at, part) in parts.iter().enumerate() {
            let Some(value) = &part[row] else {
                out.append_null();
                continue 'rows;
            };
            if at != 0 {
                joined.push(SEPARATOR);
            }
            joined.push_str(value);
        }
        out.append_value(joined);
    }
    Ok(out.finish())
}

/// The columns `parts` of `rows`, folded ([`encode_arrays`]).
pub fn encode(
    rows: &RecordBatch,
    parts: &[String],
    exact: &[bool],
) -> Result<StringArray, CoreError> {
    let arrays = parts
        .iter()
        .map(|name| {
            rows.column_by_name(name).cloned().ok_or_else(|| {
                CoreError::new(
                    Sentence::Internal,
                    "a key of several columns names a column its rows lack",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    encode_arrays(&arrays, parts, exact)
}

fn broken() -> CoreError {
    CoreError::new(
        Sentence::Internal,
        "a folded key does not read back as its parts",
    )
}

/// One folded value's parts, unescaped, with their tags.
fn split(value: &str) -> Result<Vec<String>, CoreError> {
    let mut parts = vec![String::new()];
    let mut chars = value.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('\\') => parts.last_mut().ok_or_else(broken)?.push('\\'),
                Some('u') => parts.last_mut().ok_or_else(broken)?.push(SEPARATOR),
                _ => return Err(broken()),
            },
            SEPARATOR => parts.push(String::new()),
            other => parts.last_mut().ok_or_else(broken)?.push(other),
        }
    }
    Ok(parts)
}

/// What one part of a folded key holds, read back.
pub enum Part {
    Int(i128),
    Decimal(i128, i8),
    Float(f64),
    Time(i128),
    Text(String),
    Bool(bool),
}

fn part(text: &str) -> Result<Part, CoreError> {
    let (tag, rest) = text.split_at_checked(1).ok_or_else(broken)?;
    Ok(match tag {
        "i" => Part::Int(rest.parse().map_err(|_| broken())?),
        "d" => {
            let (value, scale) = rest.split_once('e').ok_or_else(broken)?;
            Part::Decimal(
                value.parse().map_err(|_| broken())?,
                scale.parse().map_err(|_| broken())?,
            )
        }
        "f" => Part::Float(f64::from_bits(
            u64::from_str_radix(rest, 16).map_err(|_| broken())?,
        )),
        "t" => Part::Time(rest.parse().map_err(|_| broken())?),
        "s" | "n" => Part::Text(rest.to_owned()),
        "b" => Part::Bool(rest == "1"),
        _ => return Err(broken()),
    })
}

/// Decode one identity without coercing the parts to a shared Arrow type.
pub fn parts(value: &str) -> Result<Vec<Part>, CoreError> {
    split(value)?.iter().map(|p| part(p)).collect()
}

impl Part {
    /// This part against `other`, a part of the same place, by value:
    /// numbers whatever their kind, times by their instant, text by its
    /// bytes, `false` before `true`.
    fn order(&self, other: &Part) -> std::cmp::Ordering {
        match (self, other) {
            (Part::Int(a), Part::Int(b)) | (Part::Time(a), Part::Time(b)) => a.cmp(b),
            (Part::Text(a), Part::Text(b)) => a.cmp(b),
            (Part::Bool(a), Part::Bool(b)) => a.cmp(b),
            (a, b) => match (a.number(), b.number()) {
                (Some(a), Some(b)) => a.value_order(&b),
                _ => std::cmp::Ordering::Equal,
            },
        }
    }

    /// Restore a numeric key without rounding its digits.
    fn number(&self) -> Option<Key> {
        match self {
            Part::Int(value) => Some(Key::Int(*value)),
            Part::Decimal(value, scale) => Some(Key::Decimal {
                value: *value,
                scale: *scale,
            }),
            Part::Float(value) => Some(Key::Float(value.to_bits())),
            _ => None,
        }
    }
}

/// Two folded keys ([`encode_arrays`]) in the order a source sorts a key of
/// several columns: part by part, each by its value. A value that does not
/// read back comes after every one that does.
pub fn order(a: &str, b: &str) -> std::cmp::Ordering {
    let read = |value: &str| -> Option<Vec<Part>> {
        split(value).ok()?.iter().map(|p| part(p).ok()).collect()
    };
    match (read(a), read(b)) {
        (Some(a), Some(b)) => a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.order(y))
            .find(|order| order.is_ne())
            .unwrap_or_else(|| a.len().cmp(&b.len())),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.cmp(b),
    }
}

/// The `width` parts of each of `values`, folded keys ([`encode_arrays`]),
/// read back as one array per part, each of the one type that holds every
/// value of it exactly: whole numbers as `int64` (a `decimal128(38, 0)`
/// past its range), decimal fractions as a `decimal128(38, s)` at the
/// largest scale held, a float as a double, a time as nanoseconds, text
/// and booleans as themselves. A null value is null in every part.
pub fn decode(values: &StringArray, width: usize) -> Result<Vec<ArrayRef>, CoreError> {
    decode_columns(values, width, &[])
}

/// Decode components at their declared physical types, including the original timezone.
pub fn decode_typed(values: &StringArray, types: &[DataType]) -> Result<Vec<ArrayRef>, CoreError> {
    decode_columns(values, types.len(), types)
}

fn decode_columns(
    values: &StringArray,
    width: usize,
    types: &[DataType],
) -> Result<Vec<ArrayRef>, CoreError> {
    let mut rows: Vec<Option<Vec<Part>>> = Vec::with_capacity(values.len());
    for row in 0..values.len() {
        if values.is_null(row) {
            rows.push(None);
            continue;
        }
        let parts = parts(values.value(row))?;
        if parts.len() != width {
            return Err(broken());
        }
        rows.push(Some(parts));
    }
    let mut out = Vec::with_capacity(width);
    for at in 0..width {
        let column = rows.iter().map(|row| row.as_ref().map(|parts| &parts[at]));
        let held: Vec<&Part> = column.clone().flatten().collect();
        let any = |f: fn(&Part) -> bool| held.iter().any(|p| f(p));
        let scale = || {
            held.iter()
                .map(|p| match p {
                    Part::Decimal(_, s) => *s,
                    _ => 0,
                })
                .max()
                .unwrap_or(0)
        };
        // An unbounded numeric key is stored as text. Its components can
        // mix whole numbers, fractions and numbers too wide for Decimal128.
        // Preserve the usual shared scale without rescaling through i128.
        let numeric_text = matches!(types.get(at), Some(DataType::Utf8))
            && any(|p| matches!(p, Part::Int(_) | Part::Decimal(_, _)));
        let array: ArrayRef = if numeric_text || any(|p| matches!(p, Part::Text(_))) {
            let scale = if numeric_text { scale() } else { 0 };
            let number = |v: i128, from: i8| {
                let mut digits = v.to_string();
                digits.extend(std::iter::repeat_n('0', usize::from(scale.abs_diff(from))));
                keys::decimal_text(&digits, scale)
            };
            let mut b = StringBuilder::new();
            for value in column {
                match value {
                    Some(Part::Text(t)) => b.append_value(t),
                    Some(Part::Int(v)) if numeric_text => b.append_value(number(*v, 0)),
                    Some(Part::Decimal(v, s)) if numeric_text => b.append_value(number(*v, *s)),
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        } else if any(|p| matches!(p, Part::Time(_))) {
            if let Some(dtype @ (DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _))) =
                types.get(at)
            {
                use arrow_schema::TimeUnit;
                let divisor = match dtype {
                    DataType::Date32 => NANOS_PER_DAY,
                    DataType::Date64 | DataType::Timestamp(TimeUnit::Millisecond, _) => 1_000_000,
                    DataType::Timestamp(TimeUnit::Second, _) => 1_000_000_000,
                    DataType::Timestamp(TimeUnit::Microsecond, _) => 1_000,
                    _ => 1,
                };
                let counts = column
                    .map(|value| match value {
                        Some(Part::Time(t)) if t % divisor == 0 => {
                            Ok(Some(i64::try_from(t / divisor).map_err(|_| broken())?))
                        }
                        None => Ok(None),
                        _ => Err(broken()),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let physical: ArrayRef = if dtype == &DataType::Date32 {
                    let days = counts
                        .into_iter()
                        .map(|n| n.map(i32::try_from).transpose().map_err(|_| broken()))
                        .collect::<Result<Vec<_>, _>>()?;
                    Arc::new(arrow_array::Date32Array::from(days))
                } else {
                    let integers = arrow_array::Int64Array::from(counts);
                    arrow_cast::cast(&integers, dtype).map_err(|_| broken())?
                };
                out.push(physical);
                continue;
            }
            let mut b = TimestampNanosecondBuilder::new();
            for value in column {
                match value {
                    Some(Part::Time(t)) => b.append_value(i64::try_from(*t).map_err(|_| broken())?),
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        } else if any(|p| matches!(p, Part::Bool(_))) {
            let mut b = BooleanBuilder::new();
            for value in column {
                match value {
                    Some(Part::Bool(v)) => b.append_value(*v),
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        } else if any(|p| matches!(p, Part::Float(_))) {
            let mut b = Float64Builder::new();
            for value in column {
                match value {
                    Some(Part::Float(v)) => b.append_value(*v),
                    Some(Part::Int(v)) => b.append_value(*v as f64),
                    Some(Part::Decimal(v, s)) => {
                        b.append_value(*v as f64 / 10f64.powi(i32::from(*s)))
                    }
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        } else {
            let scale = scale();
            let small = scale == 0
                && held
                    .iter()
                    .all(|p| matches!(p, Part::Int(v) if i64::try_from(*v).is_ok()));
            if small {
                let mut b = Int64Builder::new();
                for value in column {
                    match value {
                        Some(Part::Int(v)) => {
                            b.append_value(i64::try_from(*v).map_err(|_| broken())?)
                        }
                        _ => b.append_null(),
                    }
                }
                Arc::new(b.finish())
            } else {
                let mut b = Decimal128Builder::new();
                for value in column {
                    match value {
                        Some(Part::Int(v)) => b.append_value(
                            v.checked_mul(10i128.pow(u32::try_from(scale).map_err(|_| broken())?))
                                .ok_or_else(broken)?,
                        ),
                        Some(Part::Decimal(v, s)) => b.append_value(
                            v.checked_mul(
                                10i128.pow(u32::try_from(scale - s).map_err(|_| broken())?),
                            )
                            .ok_or_else(broken)?,
                        ),
                        _ => b.append_null(),
                    }
                }
                Arc::new(
                    b.finish()
                        .with_precision_and_scale(38, scale)
                        .map_err(|_| broken())?,
                )
            }
        };
        out.push(match types.get(at) {
            Some(dtype) if dtype != &DataType::Null && array.data_type() != dtype => {
                arrow_cast::cast(&array, dtype).map_err(|_| broken())?
            }
            _ => array,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        Date32Array, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array,
        TimestampMicrosecondArray,
    };

    fn fold(arrays: Vec<ArrayRef>) -> StringArray {
        let names: Vec<String> = (0..arrays.len()).map(|i| format!("c{i}")).collect();
        encode_arrays(&arrays, &names, &[]).unwrap()
    }

    /// Folded keys sort part by part by value, as a source sorts a key of
    /// several columns, not by their text.
    ///
    /// Assumptions:
    /// - Keys (10, a), (2, b), (2, a) and (1.5, c): the text of (10, a)
    ///   sorts before (2, a)'s, as `1` comes before `2`.
    /// - Counted by hand by value: (1.5, c), (2, a), (2, b), (10, a).
    #[test]
    fn folded_keys_sort_part_by_part_by_value() {
        let folded = fold(vec![
            Arc::new(Float64Array::from(vec![10.0, 2.0, 2.0, 1.5])),
            Arc::new(StringArray::from(vec!["a", "b", "a", "c"])),
        ]);
        let mut at: Vec<usize> = (0..folded.len()).collect();

        at.sort_by(|&x, &y| order(folded.value(x), folded.value(y)));

        assert_eq!(at, [3, 2, 1, 0]);
    }

    #[test]
    fn a_part_missing_folds_the_row_to_null() {
        let folded = fold(vec![
            Arc::new(Int64Array::from(vec![Some(1), None])),
            Arc::new(StringArray::from(vec![Some("a"), Some("b")])),
        ]);
        assert!(!folded.is_null(0));
        assert!(folded.is_null(1));
    }

    #[test]
    fn widths_and_kinds_of_one_value_fold_alike() {
        let a = fold(vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Date32Array::from(vec![1])),
            Arc::new(Float32Array::from(vec![2.5])),
        ]);
        let b = fold(vec![
            Arc::new(
                Decimal128Array::from(vec![100])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(TimestampMicrosecondArray::from(vec![86_400_000_000])),
            Arc::new(Float64Array::from(vec![2.5])),
        ]);
        assert_eq!(a.value(0), b.value(0));
    }

    #[test]
    fn a_folded_key_reads_back_as_its_parts() {
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(7), Some(8), None])),
            Arc::new(StringArray::from(vec![
                Some("a\u{1f}b\\c"),
                Some("x"),
                Some("y"),
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(150), Some(200), Some(1)])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(Float64Array::from(vec![0.1, 1e300, 2.0])),
        ];
        let folded = fold(arrays);
        let back = decode(&folded, 4).unwrap();
        assert_eq!(
            back[0]
                .as_primitive::<arrow_array::types::Int64Type>()
                .value(0),
            7
        );
        assert_eq!(back[1].as_string::<i32>().value(0), "a\u{1f}b\\c");
        let decimals = back[2].as_primitive::<arrow_array::types::Decimal128Type>();
        assert_eq!(back[2].data_type(), &DataType::Decimal128(38, 1));
        assert_eq!(decimals.value(0), 15);
        assert_eq!(decimals.value(1), 20);
        assert_eq!(
            back[3]
                .as_primitive::<arrow_array::types::Float64Type>()
                .value(0),
            0.1
        );
        assert!(back[0].is_null(2));
        // Folding the parts read back gives the same keys.
        let names: Vec<String> = (0..4).map(|i| format!("c{i}")).collect();
        let again = encode_arrays(&back, &names, &[]).unwrap();
        assert_eq!(again.value(0), folded.value(0));
        assert_eq!(again.value(1), folded.value(1));
    }
}
