// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! List-valued link labels from materialized in-memory or warehouse rows.

use crate::labels::{Bounds, Column, Groups, Kept};
use sdm_contract::{CoreError, Sentence};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq)]
pub enum LinkValue {
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Text(String),
    Decimal(i128, i8),
}

impl LinkValue {
    fn key(&self) -> Vec<u8> {
        match self {
            Self::Int(value) => value.to_le_bytes().to_vec(),
            Self::UInt(value) => value.to_le_bytes().to_vec(),
            Self::Float(value) => (value + 0.0).to_bits().to_le_bytes().to_vec(),
            Self::Bool(value) => vec![u8::from(*value)],
            Self::Text(value) => value.as_bytes().to_vec(),
            Self::Decimal(value, _) => value.to_le_bytes().to_vec(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinkLabels {
    /// One bit per input example; only nonempty groups produce labels.
    pub mask: Vec<bool>,
    pub labels: Vec<Vec<LinkValue>>,
}

fn invalid() -> CoreError {
    CoreError::protocol(
        Sentence::InvalidMessage,
        "link label values, groups and windows do not align",
    )
}

/// Group values already selected by the query, retaining first-seen order.
pub fn distinct_selected(
    examples: usize,
    batch: &[usize],
    column: &Column,
) -> Result<LinkLabels, CoreError> {
    distinct_rows(examples, batch, column, |_, _| true)
}

/// Select exact temporal bounds, then group nonmissing values by example.
pub fn distinct(
    examples: usize,
    batch: &[usize],
    column: &Column,
    times: &[Option<i64>],
    bounds: Bounds<'_>,
    kept: Option<&[bool]>,
) -> Result<LinkLabels, CoreError> {
    if times.len() != batch.len()
        || bounds.ends.len() != examples
        || bounds.starts.is_some_and(|values| values.len() != examples)
        || kept.is_some_and(|values| values.len() != batch.len())
    {
        return Err(invalid());
    }
    distinct_rows(examples, batch, column, |row, at| {
        kept.is_none_or(|values| values[row])
            && times[row].is_some_and(|time| {
                time <= bounds.ends[at] && bounds.starts.is_none_or(|values| time > values[at])
            })
    })
}

fn distinct_rows(
    examples: usize,
    batch: &[usize],
    column: &Column,
    included: impl Fn(usize, usize) -> bool,
) -> Result<LinkLabels, CoreError> {
    let values: Vec<Option<LinkValue>> = match column {
        Column::Int(values) => values.iter().map(|v| v.map(LinkValue::Int)).collect(),
        Column::UInt(values) => values.iter().map(|v| v.map(LinkValue::UInt)).collect(),
        Column::Float(values) => values
            .iter()
            .map(|v| {
                v.filter(|v| !v.is_nan())
                    .map(|v| LinkValue::Float(f64::from(v)))
            })
            .collect(),
        Column::Bool(values) => values.iter().map(|v| v.map(LinkValue::Bool)).collect(),
        Column::Text(values) => values
            .iter()
            .map(|v| v.clone().map(LinkValue::Text))
            .collect(),
        Column::Decimal { values, scale, .. } => values
            .iter()
            .map(|v| v.map(|v| LinkValue::Decimal(v, *scale)))
            .collect(),
        Column::Time(_) => return Err(crate::not_yet("frame_link_time_target")),
    };
    group_values(examples, batch, values, included)
}

fn group_values(
    examples: usize,
    batch: &[usize],
    values: Vec<Option<LinkValue>>,
    included: impl Fn(usize, usize) -> bool,
) -> Result<LinkLabels, CoreError> {
    if values.len() != batch.len() || batch.iter().any(|&at| at >= examples) {
        return Err(invalid());
    }
    let mut seen = vec![BTreeSet::new(); examples];
    let mut groups = vec![Vec::new(); examples];
    for (row, (value, &at)) in values.into_iter().zip(batch).enumerate() {
        if let Some(value) = value
            && included(row, at)
            && seen[at].insert(value.key())
        {
            groups[at].push(value);
        }
    }
    Ok(LinkLabels {
        mask: groups.iter().map(|group| !group.is_empty()).collect(),
        labels: groups
            .into_iter()
            .filter(|group| !group.is_empty())
            .collect(),
    })
}

/// Link targets identify entities rather than numerical model labels.
/// Preserve the source identifier width, especially Float64 precision.
/// Each example's distinct values among the rows of `groups` its window
/// holds and `kept` keeps for it, in row order.
pub fn distinct_identifiers(
    groups: &Groups,
    array: &arrow_array::ArrayRef,
    bounds: Bounds<'_>,
    kept: Kept<'_>,
) -> Result<LinkLabels, CoreError> {
    let examples = groups.examples();
    if array.len() != groups.rows()
        || bounds.ends.len() != examples
        || bounds.starts.is_some_and(|values| values.len() != examples)
        || !kept.aligned(groups.rows(), examples)
    {
        return Err(invalid());
    }
    let values = identifier_values(array)?;
    let mut rows = Vec::new();
    let mut mask = Vec::with_capacity(examples);
    let mut labels = Vec::new();
    for example in 0..examples {
        groups.rows_of(example, bounds, &mut rows);
        let mut seen = BTreeSet::new();
        let mut group = Vec::new();
        for &row in &rows {
            if let Some(value) = &values[row]
                && kept.keeps(example, row)
                && seen.insert(value.key())
            {
                group.push(value.clone());
            }
        }
        mask.push(!group.is_empty());
        if !group.is_empty() {
            labels.push(group);
        }
    }
    Ok(LinkLabels { mask, labels })
}

/// Read identifiers without grouping or deduplicating caller-supplied labels.
pub fn identifier_values(
    array: &arrow_array::ArrayRef,
) -> Result<Vec<Option<LinkValue>>, CoreError> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::*;
    use arrow_schema::DataType;
    macro_rules! values {
        ($ty:ty, $map:expr) => {
            array
                .as_primitive::<$ty>()
                .iter()
                .map(|v| v.map($map))
                .collect()
        };
    }
    let values = match array.data_type() {
        DataType::Int8 => values!(Int8Type, |v| LinkValue::Int(i64::from(v))),
        DataType::Int16 => values!(Int16Type, |v| LinkValue::Int(i64::from(v))),
        DataType::Int32 => values!(Int32Type, |v| LinkValue::Int(i64::from(v))),
        DataType::Int64 => values!(Int64Type, LinkValue::Int),
        DataType::UInt8 => values!(UInt8Type, |v| LinkValue::UInt(u64::from(v))),
        DataType::UInt16 => values!(UInt16Type, |v| LinkValue::UInt(u64::from(v))),
        DataType::UInt32 => values!(UInt32Type, |v| LinkValue::UInt(u64::from(v))),
        DataType::UInt64 => values!(UInt64Type, LinkValue::UInt),
        DataType::Float32 => array
            .as_primitive::<Float32Type>()
            .iter()
            .map(|v| {
                v.filter(|v| !v.is_nan())
                    .map(|v| LinkValue::Float(f64::from(v)))
            })
            .collect(),
        DataType::Float64 => array
            .as_primitive::<Float64Type>()
            .iter()
            .map(|v| v.filter(|v| !v.is_nan()).map(LinkValue::Float))
            .collect(),
        DataType::Boolean => array
            .as_boolean()
            .iter()
            .map(|v| v.map(LinkValue::Bool))
            .collect(),
        DataType::Utf8 => array
            .as_string::<i32>()
            .iter()
            .map(|v| v.map(|v| LinkValue::Text(v.into())))
            .collect(),
        DataType::LargeUtf8 => array
            .as_string::<i64>()
            .iter()
            .map(|v| v.map(|v| LinkValue::Text(v.into())))
            .collect(),
        DataType::Decimal128(_, scale) => {
            values!(Decimal128Type, |v| LinkValue::Decimal(v, *scale))
        }
        _ => return Err(crate::not_yet("frame_link_identifier_type")),
    };
    Ok(values)
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use arrow_array::{ArrayRef, Float64Array};
    use std::sync::Arc;

    #[test]
    fn float_links_retain_exact_identity_and_window_rules() {
        let array: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(16777216.0),
            Some(16777217.0),
            Some(16777217.0),
            None,
            Some(f64::NAN),
            Some(99.0),
        ]));
        let groups = Groups::new(&[1, 2, 3, 3, 3, 9], &[0; 6], &[vec![0]], &[Some(0)], 1).unwrap();
        let labels = distinct_identifiers(
            &groups,
            &array,
            Bounds {
                starts: Some(&[0]),
                ends: &[3],
            },
            Kept::Every,
        )
        .unwrap();
        assert_eq!(
            labels.labels,
            vec![vec![
                LinkValue::Float(16777216.0),
                LinkValue::Float(16777217.0)
            ]]
        );
    }

    /// Where a filter's answer depends on each example's anchor, each
    /// example lists the values of the rows its own mask keeps, and one
    /// with no mask lists none.
    ///
    /// Assumptions:
    /// - Three examples of one group, every window holding rows 0..3 with
    ///   values 7, 8 and 7; example 0 keeps rows 0 and 2, example 1 row 1,
    ///   example 2 has no mask.
    #[test]
    fn each_example_lists_the_rows_its_own_mask_keeps() {
        let array: ArrayRef = Arc::new(arrow_array::Int64Array::from(vec![7, 8, 7]));
        let groups = Groups::new(&[1, 2, 3], &[0; 3], &[vec![0]], &[Some(0); 3], 1).unwrap();
        let masks = [vec![true, false, true], vec![false, true, false]];
        let labels = distinct_identifiers(
            &groups,
            &array,
            Bounds {
                starts: None,
                ends: &[5; 3],
            },
            Kept::PerExample {
                masks: &masks,
                of: &[Some(0), Some(1), None],
            },
        )
        .unwrap();
        assert_eq!(labels.mask, [true, true, false]);
        assert_eq!(
            labels.labels,
            vec![vec![LinkValue::Int(7)], vec![LinkValue::Int(8)]]
        );
    }
}
