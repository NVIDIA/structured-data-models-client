// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Where a schema's keys and semantic types came from, as the schema's
//! record keeps them for the report (`key_inferred`, `stype_declared`):
//! on the paths a database's description does not reach, a key taken from
//! the links, frames, fresh inference, and edits. `sdm-testkit`'s
//! `schema_provenance.rs` holds describing a database to them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use arrow_schema::{Field, Schema};
use sdm_contract::catalog::CatalogColumn;
use sdm_contract::ops::{
    ColumnRef, DescribedColumn, DescribedTable, Dtype, Given, SchemaEdit, SchemaInference,
    SourceDescription, Stype, TimeColumns,
};
use sdm_contract::{ColumnType, Unit};
use sdm_schema::assemble::{self, HostTypes};
use sdm_schema::infer::{self, InferredTable, TextShare, TextTimes, TextUnread, TimeChoice};
use serde_json::{Value, json};

struct NoTimes;

impl TextTimes for NoTimes {
    fn read(&self, values: &[Option<&str>], _utc: bool) -> Result<Vec<Option<i128>>, TextUnread> {
        Ok(vec![None; values.len()])
    }

    fn share(&self, _values: &[Option<&str>]) -> Result<TextShare, TextUnread> {
        Ok(TextShare {
            fewest: 0,
            listed: 0,
            most: 0,
            unshaped: 0,
        })
    }

    fn day_first_format(&self, _values: &[Option<&str>]) -> Option<String> {
        None
    }
}

/// Table `name` of `columns`, as inference reads it from a catalog that
/// declares no key.
fn inferred(name: &str, columns: Vec<(&str, ArrayRef)>) -> InferredTable {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(column, values)| Field::new(*column, values.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let catalog: Vec<CatalogColumn> = columns
        .iter()
        .map(|(column, _)| CatalogColumn {
            name: (*column).to_owned(),
            declared_type: String::new(),
            not_null: false,
            primary_key: false,
            key_nullable: false,
            unique: false,
            dtype: None,
        })
        .collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        columns.into_iter().map(|(_, values)| values).collect(),
    )
    .unwrap();
    let previewed = infer::preview(
        name,
        &name.into(),
        &catalog,
        &[],
        &schema,
        &[batch],
        &NoTimes,
        infer::Floats::NanValue,
    )
    .unwrap();
    infer::finish_unchecked(previewed).unwrap()
}

fn texts(values: &[&str]) -> ArrayRef {
    Arc::new(StringArray::from(values.to_vec()))
}

/// `description`'s record, as JSON.
fn record(description: &SourceDescription) -> Value {
    serde_json::to_value(description.inference.as_ref().expect("a record")).unwrap()
}

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// A keyless table keyed by the one column a declared link points at is
/// keyed by the client: its key is marked.
///
/// Assumptions:
/// - Plans names no key and none is found by name and values: `code`
///   repeats a value and is not named as the table.
/// - Subscriptions has no key either; its `plan` refers to `plans.code`.
#[test]
fn a_key_the_declared_links_point_at_is_marked_inferred() {
    let mut tables = vec![
        inferred("plans", vec![("code", texts(&["a", "a", "b"]))]),
        inferred(
            "subscriptions",
            vec![
                ("plan", texts(&["a", "b", "a"])),
                (
                    "amount",
                    Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])) as ArrayRef,
                ),
            ],
        ),
    ];
    let declared = vec![vec![at("subscriptions", "plan"), at("plans", "code")]];
    assemble::key_by_reference(&mut tables, &declared).unwrap();
    let made = assemble::assemble(tables, declared, assemble::Given::default(), None).unwrap();
    assert_eq!(record(&made.description)["key_inferred"], json!(["plans"]));
}

fn column(name: &str, dtype: Dtype, stype: Stype) -> DescribedColumn {
    DescribedColumn {
        name: name.into(),
        received: match dtype {
            Dtype::Time => ColumnType::Timestamp {
                unit: Unit::Us,
                zone: None,
            },
            _ => ColumnType::Int64,
        },
        dtype,
        stype,
        stype_before_key: None,
        timestamp_format: None,
        nullable: true,
        unique: false,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

fn described_table(name: &str, key: &[&str], columns: Vec<DescribedColumn>) -> DescribedTable {
    DescribedTable {
        calculated_columns: vec![],
        name: name.into(),
        source: name.into(),
        columns,
        primary_key: key.iter().map(|k| (*k).into()).collect(),
        time_column: None,
        later_time_columns: vec![],
        unique_columns: vec![],
        end_time_column: None,
        time_column_inferred: None,
        duplicate_keys: None,
        null_time_rows: None,
    }
}

/// Users keyed by `user_id`, with an age.
fn users(key: &[&str]) -> DescribedTable {
    described_table(
        "users",
        key,
        vec![
            column("user_id", Dtype::Int, Stype::Id),
            column("age", Dtype::Int, Stype::Numerical),
        ],
    )
}

/// Events keyed by `event_id`, with two times.
fn events() -> DescribedTable {
    described_table(
        "events",
        &["event_id"],
        vec![
            column("event_id", Dtype::Int, Stype::Id),
            column("at", Dtype::Time, Stype::Timestamp),
            column("done", Dtype::Time, Stype::Timestamp),
        ],
    )
}

/// `tables` with the record `inference`.
fn schema(tables: Vec<DescribedTable>, inference: Option<SchemaInference>) -> SourceDescription {
    SourceDescription {
        inference,
        tables,
        links: vec![],
    }
}

/// A record as describing gives one: the tables whose key was `picked`,
/// and no type declared.
fn fresh(picked: &[&str]) -> Option<SchemaInference> {
    Some(
        serde_json::from_value(json!({
            "unknown_tables": [], "key_declared": [], "time_declared": [], "times": {},
            "links": [], "key_inferred": picked, "stype_declared": [],
        }))
        .unwrap(),
    )
}

fn edited(description: SourceDescription, edit: SchemaEdit) -> SourceDescription {
    sdm_schema::edit::edit(
        description,
        &edit,
        &|_: Stype, _: Dtype| true,
        &HostTypes::default(),
    )
    .unwrap()
    .description
}

/// Frames have no catalog: each key the caller does not name was found by
/// name and values, and is marked; the time column the caller names is a
/// declared type.
///
/// Assumptions:
/// - Both tables come keyed from frame inference; the caller names users'
///   key and events' time column.
#[test]
fn frame_keys_the_caller_did_not_name_are_marked_inferred() {
    let made = assemble::assemble_frames(
        schema(vec![users(&["user_id"]), events()], None),
        vec![TimeChoice::default(), TimeChoice::default()],
        &BTreeMap::from([(
            "users".to_owned(),
            Given::Value(Some(vec!["user_id".to_owned()])),
        )]),
        &BTreeMap::from([(
            "events".to_owned(),
            Given::Value(Some(TimeColumns::One("at".into()))),
        )]),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    let record = record(&made.description);
    assert_eq!(record["key_inferred"], json!(["events"]));
    assert_eq!(record["key_declared"], json!(["users"]));
    assert_eq!(
        record["stype_declared"],
        json!([{"table": "events", "column": "at"}])
    );
}

/// A key fresh inference gives a keyless table is marked as that
/// inference found it: a pick stays a pick, the source's key is no pick.
///
/// Assumptions:
/// - The schema's users has no key and no key named; fresh inference keys
///   it by `user_id`.
#[test]
fn a_key_from_fresh_inference_is_marked_as_it_was_found() {
    for (picked, marked) in [(&["users"][..], json!(["users"])), (&[], Value::Null)] {
        let candidate = schema(vec![users(&["user_id"])], fresh(picked));
        let made = edited(
            schema(vec![users(&[])], fresh(&[])),
            SchemaEdit::Infer {
                candidate: Box::new(sdm_schema::held::held(
                    &candidate,
                    &BTreeSet::new(),
                    &BTreeMap::new(),
                )),
                links: false,
            },
        );
        assert_eq!(
            made.tables[0].primary_key,
            ["user_id"],
            "picked: {picked:?}"
        );
        assert_eq!(record(&made)["key_inferred"], marked, "picked: {picked:?}");
    }
}

/// The time column an edit names, and each later one, are declared types.
///
/// Assumptions:
/// - Events has no time column before the edit.
#[test]
fn a_time_column_named_by_an_edit_and_its_later_ones_are_declared() {
    let made = edited(
        schema(vec![events()], fresh(&[])),
        SchemaEdit::TimeColumn {
            table: "events".into(),
            column: Given::Value(Some(TimeColumns::Several(vec!["at".into(), "done".into()]))),
        },
    );
    assert_eq!(
        record(&made)["stype_declared"],
        json!([
            {"table": "events", "column": "at"},
            {"table": "events", "column": "done"},
        ])
    );
}

/// A schema handed over with no record says nothing of its types after an
/// edit: which of the others the caller gave is not known.
///
/// Assumptions:
/// - The schema was built by hand and carries no record.
#[test]
fn an_edit_of_a_schema_with_no_record_says_no_declared_type() {
    let made = edited(
        schema(vec![users(&["user_id"])], None),
        SchemaEdit::Stype {
            table: "users".into(),
            column: "age".into(),
            stype: Given::Value("categorical".into()),
        },
    );
    assert_eq!(record(&made).get("stype_declared"), None);
}
