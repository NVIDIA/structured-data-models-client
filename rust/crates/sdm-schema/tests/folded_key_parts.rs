// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parts of a key of several columns, once a run folds the key, keep
//! the meaning the schema shows them with, however often the run marks the
//! keys again.

use sdm_contract::ops::{DescribedColumn, DescribedTable, Dtype, SourceDescription, Stype};
use sdm_contract::{ColumnType, data::Relation};
use sdm_schema::{assemble, fold};

fn column(name: &str, dtype: Dtype, stype: Stype) -> DescribedColumn {
    DescribedColumn {
        name: name.into(),
        received: match dtype {
            Dtype::String => ColumnType::Utf8,
            _ => ColumnType::Int64,
        },
        dtype,
        stype,
        timestamp_format: None,
        stype_before_key: None,
        nullable: true,
        unique: false,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

/// `lanes`, keyed by `(shop, name)`, a number and text before they are
/// key parts, with its keys marked.
fn marked() -> SourceDescription {
    let mut description = SourceDescription {
        inference: None,
        tables: vec![DescribedTable {
            calculated_columns: Vec::new(),
            name: "lanes".into(),
            source: Relation::of(vec!["lanes".into()]),
            columns: vec![
                column("shop", Dtype::Int, Stype::Numerical),
                column("name", Dtype::String, Stype::Text),
                column("size", Dtype::Int, Stype::Numerical),
            ],
            primary_key: vec!["shop".into(), "name".into()],
            time_column: None,
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
            time_column_inferred: None,
            duplicate_keys: None,
        }],
        links: Vec::new(),
    };
    assemble::mark_keys(&mut description);
    description
}

/// Each column of `lanes` by its meaning and the meaning it had before it
/// was a key part.
fn meanings(description: &SourceDescription) -> Vec<(&str, Stype, Option<Stype>)> {
    description.tables[0]
        .columns
        .iter()
        .filter(|c| ["shop", "name", "size"].contains(&c.name.as_str()))
        .map(|c| (c.name.as_str(), c.stype, c.stype_before_key))
        .collect()
}

/// A run marks the keys of its folded schema again: the parts stay
/// identifiers, and the column no key holds keeps its meaning.
///
/// Assumptions:
/// - Marking the keys made `shop` and `name` identifiers, keeping that they
///   meant a number and text.
#[test]
fn the_parts_of_a_folded_key_stay_identifiers_when_a_run_marks_the_keys_again() {
    let description = marked();
    assert_eq!(
        meanings(&description),
        [
            ("shop", Stype::Id, Some(Stype::Numerical)),
            ("name", Stype::Id, Some(Stype::Text)),
            ("size", Stype::Numerical, None),
        ]
    );

    let mut folded = fold::operational(&description).description;
    assemble::mark_keys(&mut folded);

    assert_eq!(
        meanings(&folded),
        [
            ("shop", Stype::Id, None),
            ("name", Stype::Id, None),
            ("size", Stype::Numerical, None),
        ]
    );
}
