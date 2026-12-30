// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An Arrow C stream's batches, as each binding imports them: the checks
//! before Arrow's importer reads a batch ([`preflight`]), and the batch the
//! imported data makes once its buffers are aligned and validated
//! ([`batch`]). A binding keeps only the calls into the C stream, which are
//! its own unsafe code; what it reads is checked and built here, the same
//! for every host language.

use arrow_array::{RecordBatch, RecordBatchOptions, StructArray};
use arrow_data::ffi::FFI_ArrowArray;
use arrow_data::{ArrayData, BufferSpec, layout};
use arrow_schema::{DataType, SchemaRef};

use crate::Unreadable;

/// Checks C buffer structure and the addresses Arrow's importer reads as typed
/// offsets or variadic lengths. Other value buffers stay bytes until
/// `ArrayData::align_buffers` prepares them for typed construction below.
/// Arrow's layout supplies alignments, including in children and dictionaries.
pub fn preflight(array: &FFI_ArrowArray, data_type: &DataType) -> bool {
    let mut pending = vec![(array, data_type)];
    while let Some((array, data_type)) = pending.pop() {
        if array.length < 0 || array.offset < 0 || array.n_buffers < 0 || array.n_children < 0 {
            return false;
        }
        let Some(extent) = array.len().checked_add(array.offset()) else {
            return false;
        };
        let physical = layout(data_type);
        let first = usize::from(physical.can_contain_null_mask);
        let minimum = first + physical.buffers.len() + usize::from(physical.variadic);
        if array.num_buffers() < minimum
            || (!physical.variadic && array.num_buffers() != minimum)
            || (array.num_buffers() != 0 && array.buffers.is_null())
        {
            return false;
        }
        let offsets = matches!(
            data_type,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::List(_)
                | DataType::LargeList(_)
                | DataType::Map(_, _)
        );
        for (index, buffer) in physical.buffers.iter().enumerate() {
            // Offset arrays carry length+1 entries, including on an empty
            // array. Other zero-byte buffers may legally be dangling; the
            // Arrow importer replaces those without dereferencing them.
            if let BufferSpec::FixedWidth { alignment, .. } = buffer
                && (extent != 0 || (offsets && index == 0))
            {
                let pointer = array.buffer(first + index);
                if pointer.is_null()
                    || (offsets && index == 0 && pointer.align_offset(*alignment) != 0)
                {
                    return false;
                }
            }
        }
        if physical.variadic && array.num_buffers() > minimum {
            // The final C buffer stores i64 lengths for the variadic byte
            // buffers. The importer reads it before constructing ArrayData.
            let pointer = array.buffer(array.num_buffers() - 1);
            if pointer.is_null() || pointer.align_offset(std::mem::align_of::<i64>()) != 0 {
                return false;
            }
        }
        let children: Vec<&DataType> = match data_type {
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::FixedSizeList(field, _)
            | DataType::ListView(field)
            | DataType::LargeListView(field)
            | DataType::Map(field, _) => {
                vec![field.data_type()]
            }
            DataType::Struct(fields) => fields.iter().map(|field| field.data_type()).collect(),
            DataType::Union(fields, _) => {
                fields.iter().map(|(_, field)| field.data_type()).collect()
            }
            DataType::RunEndEncoded(ends, values) => vec![ends.data_type(), values.data_type()],
            _ => Vec::new(),
        };
        if array.num_children() != children.len()
            || (!children.is_empty() && array.children.is_null())
        {
            return false;
        }
        for (index, child_type) in children.into_iter().enumerate() {
            pending.push((array.child(index), child_type));
        }
        match (array.dictionary(), data_type) {
            (Some(dictionary), DataType::Dictionary(_, values)) => {
                pending.push((dictionary, values))
            }
            (None, DataType::Dictionary(_, _)) | (Some(_), _) => return false,
            _ => {}
        }
    }
    true
}

/// The batch of `schema` that `data`, a struct array imported from a C
/// stream, holds: its value buffers aligned first, since a producer's
/// buffers need only the alignment its own language gives them (Java's
/// allocator gives a decimal's 16-byte values 8), with only misaligned
/// buffers copied, then validated in full before any typed array reads
/// them. Data that does not validate, or does not make a batch of
/// `schema`, fails check (a).
pub fn batch(mut data: ArrayData, schema: &SchemaRef) -> Result<RecordBatch, Unreadable> {
    data.align_buffers();
    data.validate_full().map_err(|_| Unreadable::Declared)?;
    let length = data.len();
    RecordBatch::try_new_with_options(
        schema.clone(),
        StructArray::from(data).into_parts().1,
        &RecordBatchOptions::new().with_row_count(Some(length)),
    )
    .map_err(|_| Unreadable::Declared)
}
