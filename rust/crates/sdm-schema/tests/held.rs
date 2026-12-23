// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The schema as a host holds it, read into the schema the core works on
//! and written back: each column's facts the host's, as handed; a
//! column with none given the facts the source was asked for, else read
//! by its data type and written back with none, else, where no data type
//! is to be read by, left out; a table or column held twice refused.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::ops::{Dtype, HeldColumn, HeldSchema, HeldTable, SourceFacts, Stype};
use sdm_contract::{ColumnType, ErrorCode, Scalar, Sentence};
use sdm_schema::held;

fn facts(dtype: Dtype, received: ColumnType) -> SourceFacts {
    SourceFacts {
        relation: "app_users".into(),
        dtype,
        received,
        nullable: false,
        unique: true,
        declared_type: Some("HUGEINT".into()),
        catalog: None,
        exact_number: None,
    }
}

fn schema() -> HeldSchema {
    HeldSchema {
        inference: None,
        tables: vec![HeldTable {
            calculated_columns: vec![],
            name: "users".into(),
            source: "app_users".into(),
            columns: vec![
                HeldColumn {
                    name: "user_id".into(),
                    dtype: Some("int64".into()),
                    stype: Stype::Id,
                    timestamp_format: None,
                    stype_before_key: Some(Stype::Numerical),
                    source: Some(facts(Dtype::Int, ColumnType::Int64)),
                },
                HeldColumn {
                    name: "seen".into(),
                    dtype: Some("timestamp[us]".into()),
                    stype: Stype::Timestamp,
                    timestamp_format: None,
                    stype_before_key: None,
                    source: None,
                },
            ],
            primary_key: vec!["user_id".into()],
            time_column: Some("seen".into()),
            later_time_columns: Vec::new(),
            unique_columns: Vec::new(),
            end_time_column: None,
            duplicate_keys: Some(Scalar::UInt64(3)),
            null_time_rows: None,
        }],
        links: vec![],
    }
}

#[test]
fn facts_held_are_read_as_handed_and_written_back_whole() {
    let read = held::read(schema(), &BTreeMap::new(), true).unwrap();
    let users = &read.description.tables[0];
    assert_eq!(users.source, "app_users".into());
    assert_eq!(users.duplicate_keys, Some(Scalar::UInt64(3)));
    let key = &users.columns[0];
    assert_eq!(
        (key.dtype, &key.received, key.nullable, key.unique),
        (Dtype::Int, &ColumnType::Int64, false, true)
    );
    assert_eq!(key.declared_type.as_deref(), Some("HUGEINT"));
    assert_eq!(key.stype_before_key, Some(Stype::Numerical));
    // A column with no facts is read by its data type, and written back
    // with none.
    assert_eq!(users.columns[1].dtype, Dtype::Time);
    assert_eq!(
        read.unfacted,
        BTreeSet::from([("users".to_owned(), "seen".to_owned())])
    );
    assert_eq!(
        held::held(&read.description, &read.unfacted, &read.retyped),
        schema()
    );
}

/// A table's count of rows with no date is read as held and written back.
///
/// Assumptions:
/// - [`schema`] whose users hold 2 rows with no `seen`.
#[test]
fn a_count_of_rows_with_no_date_is_read_as_held_and_written_back() {
    let mut given = schema();
    given.tables[0].null_time_rows = Some(Scalar::UInt64(2));
    let read = held::read(given.clone(), &BTreeMap::new(), true).unwrap();
    assert_eq!(
        read.description.tables[0].null_time_rows,
        Some(Scalar::UInt64(2))
    );
    assert_eq!(
        held::held(&read.description, &read.unfacted, &read.retyped),
        given
    );
}

#[test]
fn facts_the_source_gave_fill_a_column_that_held_none() {
    let found = BTreeMap::from([(
        ("users".to_owned(), "seen".to_owned()),
        facts(
            Dtype::Time,
            ColumnType::Time64 {
                unit: sdm_contract::Unit::Us,
            },
        ),
    )]);
    let read = held::read(schema(), &found, false).unwrap();
    assert!(read.unfacted.is_empty());
    // The source's data type, which tells a time of day from a date where
    // the wire's name does not.
    assert_eq!(read.description.tables[0].columns[1].dtype, Dtype::Time);
    let written = held::held(&read.description, &read.unfacted, &read.retyped);
    assert_eq!(
        written.tables[0].columns[1]
            .source
            .as_ref()
            .map(|f| f.dtype),
        Some(Dtype::Time)
    );
}

#[test]
fn a_column_the_source_gave_nothing_for_is_left_out_where_none_is_read_by_type() {
    let read = held::read(schema(), &BTreeMap::new(), false).unwrap();
    let names: Vec<&str> = read.description.tables[0]
        .columns
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["user_id"]);
}

#[test]
fn a_data_type_no_name_gives_is_one_no_meaning_but_its_own_supports() {
    assert_eq!(held::wire_dtype("timestamp[us]"), Dtype::Time);
    assert_eq!(held::wire_dtype("int64"), Dtype::Int);
    assert_eq!(held::wire_dtype("float64"), Dtype::Float);
    assert_eq!(held::wire_dtype("decimal(9, 2)"), Dtype::Unsupported);
    // A 32-bit integer or float is the language's integer or float, as the
    // old client maps it; every other wire name reads back as itself.
    assert_eq!(held::wire_dtype("int32"), Dtype::Int);
    assert_eq!(held::wire_dtype("float32"), Dtype::Float);
    for dtype in [
        Dtype::Bool,
        Dtype::Int,
        Dtype::Float,
        Dtype::String,
        Dtype::Date,
    ] {
        assert_eq!(
            held::wire_dtype(dtype.wire_name()).wire_name(),
            dtype.wire_name()
        );
    }
}

#[test]
fn a_table_or_column_held_twice_is_the_host_s_fault() {
    let mut twice = schema();
    twice.tables.push(twice.tables[0].clone());
    let refused = held::read(twice, &BTreeMap::new(), true).unwrap_err();
    assert_eq!(refused.code, ErrorCode::InvalidRequest);
    let mut twice = schema();
    let column = twice.tables[0].columns[0].clone();
    twice.tables[0].columns.push(column);
    let refused = held::read(twice, &BTreeMap::new(), true).unwrap_err();
    assert_eq!(refused.code, ErrorCode::InvalidRequest);
}

#[test]
fn facts_of_another_relation_are_none_of_the_table_s() {
    let mut pointed = schema();
    pointed.tables[0].source = "other_users".into();
    let read = held::read(pointed.clone(), &BTreeMap::new(), true).unwrap();
    assert_eq!(read.unfacted.len(), 2);
    assert_eq!(held::lacking_facts(&pointed)[0].1, ["user_id", "seen"]);
    // Read by its data type, as a column with none is.
    assert_eq!(read.description.tables[0].columns[0].dtype, Dtype::Int);
    assert!(!read.description.tables[0].columns[0].unique);
}

#[test]
fn the_data_type_the_host_holds_is_the_one_its_schema_is_read_by() {
    // The caller retyped a described column: its schema says `string`, its
    // facts what the source handed over. The schema the core works on is the
    // caller's, as the old client's checks read it ( review round 1);
    // what is fetched is still the source's.
    let mut retyped = schema();
    retyped.tables[0].columns[0].dtype = Some("string".into());
    let read = held::read(retyped, &BTreeMap::new(), true).unwrap();
    let key = &read.description.tables[0].columns[0];
    assert_eq!(key.dtype, Dtype::String);
    assert_eq!(key.received, ColumnType::Int64);
    // The source's type is the one its data is read as, and the one the
    // facts written back keep.
    assert_eq!(read.by_the_source().tables[0].columns[0].dtype, Dtype::Int);
    let written = held::held(&read.description, &read.unfacted, &read.retyped);
    let column = &written.tables[0].columns[0];
    assert_eq!(column.dtype.as_deref(), Some("string"));
    assert_eq!(column.source.as_ref().map(|f| f.dtype), Some(Dtype::Int));
    // Held as the source gave it, the source's more exact type stands.
    let read = held::read(schema(), &BTreeMap::new(), true).unwrap();
    assert_eq!(read.description.tables[0].columns[0].dtype, Dtype::Int);
}

#[test]
fn every_spelling_the_old_client_takes_names_its_data_type() {
    // Each timestamp unit, as the old client maps it, and the language's own
    // names, as the old client passes them through.
    for unit in ["s", "ms", "us", "ns"] {
        assert_eq!(
            held::wire_dtype(&format!("timestamp[{unit}]")).wire_name(),
            "timestamp[us]",
            "{unit}"
        );
    }
    for (name, dtype) in [
        ("int", Dtype::Int),
        ("float", Dtype::Float),
        ("time", Dtype::Time),
        ("date", Dtype::Date),
        ("int16", Dtype::Int16),
        ("byte", Dtype::Byte),
    ] {
        assert_eq!(held::wire_dtype(name), dtype, "{name}");
    }
}

#[test]
fn explicitly_missing_dtype_survives_reads_and_edits_with_or_without_source_facts() {
    for source_facts in [false, true] {
        let mut input = schema();
        input.tables[0].columns[0].dtype = None;
        if !source_facts {
            input.tables[0].columns[0].source = None;
        }
        let read = held::read(input, &BTreeMap::new(), true).unwrap();
        assert!(read.types.is_unknown("users", "user_id"));
        let answer = read.hold(&read.description);
        assert_eq!(answer.tables[0].columns[0].dtype, None);
        assert_eq!(answer.tables[0].columns[0].source.is_some(), source_facts);
        let json = serde_json::to_value(&answer).unwrap();
        assert!(json["tables"][0]["columns"][0]["dtype"].is_null());
    }
}

#[test]
fn frame_float_width_preserves_original_source_facts_and_unfacted_columns() {
    for source_dtype in [
        None,
        Some(Dtype::Float),
        Some(Dtype::Float64),
        Some(Dtype::Float32),
    ] {
        let mut input = schema();
        let column = &mut input.tables[0].columns[0];
        column.dtype = Some("float32".into());
        column.stype = Stype::Numerical;
        column.source = source_dtype.map(|dtype| facts(dtype, ColumnType::Float64));
        let original_source = column.source.clone();
        let read = held::read_frame(input, true).unwrap();
        assert_eq!(read.description.tables[0].columns[0].dtype, Dtype::Float32);
        let answer = read.hold(&read.description);
        assert_eq!(
            answer.tables[0].columns[0].dtype.as_deref(),
            Some("float32")
        );
        assert_eq!(answer.tables[0].columns[0].source, original_source);
    }
}

#[test]
fn explicit_boolean_integer_flags_keep_their_reading_and_original_storage() {
    let mut given = schema();
    given.tables[0].columns[0].dtype = Some("bool".into());
    let read = held::read(given, &BTreeMap::new(), true).unwrap();
    let source = read.by_the_source();
    assert_eq!(source.tables[0].columns[0].dtype, Dtype::Bool);
    assert_eq!(source.tables[0].columns[0].received, ColumnType::Int64);
    assert!(held::type_matches("bool", Dtype::Int));
    assert!(!held::type_matches("bool", Dtype::Float));
    assert!(!held::type_matches("bool", Dtype::String));
    let saved = read.hold(&read.description);
    assert_eq!(
        saved.tables[0].columns[0].source.as_ref().unwrap().dtype,
        Dtype::Int
    );
    assert_eq!(saved.tables[0].columns[0].dtype.as_deref(), Some("bool"));
}

/// A time read through links, held as a path, is refused when read: `ON`
/// names such a date in the query now.
///
/// Assumptions:
/// - `seen.at` names no column of users.
#[test]
fn a_time_column_held_as_a_path_is_refused() {
    let mut held_schema = schema();
    held_schema.tables[0].time_column = Some("seen.at".into());
    let error = held::read(held_schema, &BTreeMap::new(), true).unwrap_err();
    assert_eq!(
        (error.code, error.sentence),
        (ErrorCode::InvalidRequest, Sentence::NoColumn)
    );
}

/// A table's unique columns, held, are read into the schema and written
/// back whole.
///
/// Assumptions:
/// - Users hold `seen`, which is not their key.
#[test]
fn unique_columns_held_are_read_and_written_back() {
    let mut held_schema = schema();
    held_schema.tables[0].unique_columns = vec!["seen".into()];
    let read = held::read(held_schema.clone(), &BTreeMap::new(), true).unwrap();
    assert_eq!(read.description.tables[0].unique_columns, ["seen"]);
    assert_eq!(
        held::held(&read.description, &read.unfacted, &read.retyped),
        held_schema
    );
}
