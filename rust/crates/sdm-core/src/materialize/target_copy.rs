// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A column sent with the examples that holds the answer: on the example's
//! own row, equal to the label on every labelled example sent, with at
//! least two different labels among them. Read from the rows the request
//! already holds; the column is still sent.

use arrow_array::types::{
    Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};

use super::*;
use sdm_request::payload::SampledColumn;

/// A label or a value as compared: a number by its value, text as it is.
#[derive(Debug, Clone, PartialEq)]
enum Compared {
    Int(i128),
    Float(f64),
    Text(String),
}

impl Compared {
    /// Whether `self` and `other` are the same number, or the same text.
    fn same(&self, other: &Compared) -> bool {
        match (self, other) {
            (Compared::Int(a), Compared::Int(b)) => a == b,
            (Compared::Float(a), Compared::Float(b)) => a == b,
            (Compared::Int(a), Compared::Float(b)) | (Compared::Float(b), Compared::Int(a)) => {
                *a as f64 == *b
            }
            (Compared::Text(a), Compared::Text(b)) => a == b,
            _ => false,
        }
    }
}

/// The labelled examples of one call's request, each with its own row of
/// the entity table and its label.
pub(super) struct Copies<'a> {
    entity: &'a payload::SampledTable,
    /// Each labelled example sent: its row of the entity table and label.
    sent: Vec<(usize, Compared)>,
    /// Whether the labels are single-precision floats, which a value is
    /// compared at too.
    narrow: bool,
}

impl<'a> Copies<'a> {
    /// The labelled examples of `sampled` but those `excluded` leaves out
    /// of the request; none where an example's own row was not sampled.
    pub(super) fn of(sampled: &'a Sampled, excluded: &[usize]) -> Option<Copies<'a>> {
        let entity = sampled
            .tables
            .iter()
            .find(|t| t.name == sampled.entity_table)?;
        // Each example's own row: its first of the entity table, as the
        // request keys the example by it.
        let mut own = vec![None; sampled.num_train];
        for (row, &example) in entity.batch.iter().enumerate() {
            if example < sampled.num_train && own[example].is_none() {
                own[example] = Some(row);
            }
        }
        let mut sent = Vec::new();
        for (example, label) in compared_labels(&sampled.labels)
            .into_iter()
            .enumerate()
            .take(sampled.num_train)
        {
            if excluded.contains(&example) {
                continue;
            }
            sent.push((own[example]?, label));
        }
        Some(Copies {
            entity,
            sent,
            narrow: matches!(sampled.labels, labels::Labels::Float(_)),
        })
    }

    /// How many labelled examples are sent.
    pub(super) fn examples(&self) -> usize {
        self.sent.len()
    }

    /// Each column of the entity table equal to the label on every
    /// labelled example sent, where they hold two labels or more.
    pub(super) fn columns(&self) -> Vec<String> {
        let Some((_, first)) = self.sent.first() else {
            return Vec::new();
        };
        if self.sent.iter().all(|(_, label)| label.same(first)) {
            return Vec::new();
        }
        self.entity
            .columns
            .iter()
            .filter_map(|(name, column)| match column {
                SampledColumn::Arrow(array) => Some((name, values(array, self.narrow)?)),
                _ => None,
            })
            .filter(|(_, values)| {
                self.sent.iter().all(|(row, label)| {
                    values[*row].as_ref().is_some_and(|value| value.same(label))
                })
            })
            .map(|(name, _)| name.clone())
            .collect()
    }
}

/// The labels as compared: a boolean as 0 or 1.
fn compared_labels(labels: &labels::Labels) -> Vec<Compared> {
    match labels {
        labels::Labels::Float(v) => v.iter().map(|&x| Compared::Float(f64::from(x))).collect(),
        labels::Labels::Float64(v) => v.iter().map(|&x| Compared::Float(x)).collect(),
        labels::Labels::Int(v) => v.iter().map(|&x| Compared::Int(i128::from(x))).collect(),
        labels::Labels::Bool(v) => v.iter().map(|&x| Compared::Int(i128::from(x))).collect(),
        labels::Labels::Text(v) => v.iter().map(|x| Compared::Text(x.clone())).collect(),
    }
}

/// Each value of `array` as compared, a missing one none; a number at
/// single precision where `narrow`; none where the column holds neither
/// numbers, booleans nor text.
fn values(array: &ArrayRef, narrow: bool) -> Option<Vec<Option<Compared>>> {
    let float = |x: f64| match narrow {
        true => Compared::Float(f64::from(x as f32)),
        false => Compared::Float(x),
    };
    let int = |x: i128| match narrow {
        true => Compared::Float(f64::from(x as f32)),
        false => Compared::Int(x),
    };
    macro_rules! each {
        ($t:ty, $f:expr) => {{
            let held = array.as_primitive::<$t>();
            (0..held.len())
                .map(|at| held.is_valid(at).then(|| $f(held.value(at))))
                .collect()
        }};
    }
    Some(match array.data_type() {
        DataType::Int8 => each!(Int8Type, |x| int(i128::from(x))),
        DataType::Int16 => each!(Int16Type, |x| int(i128::from(x))),
        DataType::Int32 => each!(Int32Type, |x| int(i128::from(x))),
        DataType::Int64 => each!(Int64Type, |x| int(i128::from(x))),
        DataType::UInt8 => each!(UInt8Type, |x| int(i128::from(x))),
        DataType::UInt16 => each!(UInt16Type, |x| int(i128::from(x))),
        DataType::UInt32 => each!(UInt32Type, |x| int(i128::from(x))),
        DataType::UInt64 => each!(UInt64Type, |x| int(i128::from(x))),
        DataType::Float32 => each!(Float32Type, |x| float(f64::from(x))),
        DataType::Float64 => each!(Float64Type, float),
        DataType::Decimal128(_, scale) => {
            let scale = 10f64.powi(i32::from(*scale));
            each!(Decimal128Type, |x: i128| float(x as f64 / scale))
        }
        DataType::Boolean => {
            let held = array.as_boolean();
            (0..held.len())
                .map(|at| held.is_valid(at).then(|| int(i128::from(held.value(at)))))
                .collect()
        }
        DataType::Utf8 => {
            let held = array.as_string::<i32>();
            (0..held.len())
                .map(|at| {
                    held.is_valid(at)
                        .then(|| Compared::Text(held.value(at).to_owned()))
                })
                .collect()
        }
        DataType::LargeUtf8 => {
            let held = array.as_string::<i64>();
            (0..held.len())
                .map(|at| {
                    held.is_valid(at)
                        .then(|| Compared::Text(held.value(at).to_owned()))
                })
                .collect()
        }
        _ => return None,
    })
}
