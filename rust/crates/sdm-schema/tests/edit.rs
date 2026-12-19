// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The schema's edit semantics, edit by edit, each
//! held to what the reference client's setters make of the same assignment
//! on a table in its source (`Column.__setattr__`,
//! `_TableShape.__setattr__`, `SourceTable.__delitem__`,
//! `Schema.__setattr__` and its list); each refusal seeded, so a core that
//! took an edit the reference refuses fails here; and a schema as a host
//! holds it, with its facts, read as the description.

use std::collections::{BTreeMap, BTreeSet};

use sdm_contract::ops::{
    ColumnRef, DescribedColumn, DescribedTable, Dtype, Given, SchemaEdit, SourceDescription, Stype,
    TimeColumns,
};
use sdm_contract::{ColumnType, CoreError, Detail, ErrorCode, Scalar, Sentence};
use sdm_schema::edit::{self, Edited};

/// The language's answer, as `sdm-core` passes it: the schema's tests hold
/// only what the edit rules do with it.
fn supports(stype: Stype, dtype: Dtype) -> bool {
    let number = matches!(
        dtype,
        Dtype::Int | Dtype::Int32 | Dtype::Int64 | Dtype::Float | Dtype::Float64
    );
    match stype {
        Stype::Numerical => number,
        Stype::Categorical => number || matches!(dtype, Dtype::Bool | Dtype::String),
        Stype::Id => number || dtype == Dtype::String,
        Stype::Text | Stype::Multicategorical | Stype::Sequence => dtype == Dtype::String,
        Stype::Timestamp => matches!(dtype, Dtype::Date | Dtype::Time | Dtype::String),
        Stype::Image | Stype::Unsupported => true,
    }
}

fn column(name: &str, dtype: Dtype, stype: Stype) -> DescribedColumn {
    DescribedColumn {
        name: name.into(),
        received: match dtype {
            Dtype::String => ColumnType::Utf8,
            Dtype::Float => ColumnType::Float64,
            Dtype::Date => ColumnType::Timestamp {
                unit: sdm_contract::Unit::Us,
                zone: None,
            },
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

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// The shop: users keyed by `user_id`, ordered by `signup`; orders keyed by
/// `order_id`, ordered by `ts`, each naming its user.
fn shop() -> SourceDescription {
    let mut users = vec![
        column("user_id", Dtype::Int, Stype::Id),
        column("age", Dtype::Int, Stype::Numerical),
        column("country", Dtype::String, Stype::Categorical),
        column("signup", Dtype::Date, Stype::Timestamp),
        column("seen", Dtype::Date, Stype::Timestamp),
    ];
    users[0].stype_before_key = Some(Stype::Numerical);
    let mut orders = vec![
        column("order_id", Dtype::Int, Stype::Id),
        column("user_id", Dtype::Int, Stype::Id),
        column("price", Dtype::Float, Stype::Numerical),
        column("ts", Dtype::Date, Stype::Timestamp),
    ];
    orders[1].stype_before_key = Some(Stype::Numerical);
    SourceDescription {
        inference: None,
        tables: vec![
            DescribedTable {
                calculated_columns: vec![],
                name: "users".into(),
                source: "users".into(),
                columns: users,
                primary_key: vec!["user_id".into()],
                time_column: Some("signup".into()),
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),
                end_time_column: None,
                time_column_inferred: None,
                duplicate_keys: Some(Scalar::UInt64(0)),
                null_time_rows: None,
            },
            DescribedTable {
                calculated_columns: vec![],
                name: "orders".into(),
                source: "orders".into(),
                columns: orders,
                primary_key: vec!["order_id".into()],
                time_column: Some("ts".into()),
                later_time_columns: Vec::new(),
                unique_columns: Vec::new(),
                end_time_column: None,
                time_column_inferred: None,
                duplicate_keys: Some(Scalar::UInt64(0)),
                null_time_rows: None,
            },
        ],
        links: vec![vec![at("orders", "user_id"), at("users", "user_id")]],
    }
}

fn made(description: SourceDescription, edit: &SchemaEdit) -> Result<Edited, CoreError> {
    edit::edit(
        description,
        edit,
        &supports,
        &sdm_schema::assemble::HostTypes::default(),
    )
}

fn table<'a>(description: &'a SourceDescription, name: &str) -> &'a DescribedTable {
    description.tables.iter().find(|t| t.name == name).unwrap()
}

fn meaning(description: &SourceDescription, name: &str, of: &str) -> (Stype, Option<Stype>) {
    let column = table(description, name)
        .columns
        .iter()
        .find(|c| c.name == of)
        .unwrap();
    (column.stype, column.stype_before_key)
}

/// A refusal is the reference's at the assignment: `INVALID_REQUEST`
/// naming the field.
fn refused(result: Result<Edited, CoreError>, field: &str) {
    let error = result.expect_err("the reference refuses this edit");
    assert_eq!(error.code, ErrorCode::InvalidRequest);
    assert_eq!(error.fields.get("field"), Some(&Detail::text(field)));
}

fn key(table: &str, key: Option<&[&str]>) -> SchemaEdit {
    SchemaEdit::PrimaryKey {
        table: table.into(),
        key: Given::Value(key.map(|k| k.iter().map(|s| (*s).to_owned()).collect())),
    }
}

fn time(table: &str, column: Option<&str>) -> SchemaEdit {
    SchemaEdit::TimeColumn {
        table: table.into(),
        column: Given::Value(column.map(|name| TimeColumns::One(name.into()))),
    }
}

fn stype(table: &str, column: &str, text: &str) -> SchemaEdit {
    SchemaEdit::Stype {
        table: table.into(),
        column: column.into(),
        stype: Given::Value(text.into()),
    }
}

fn links(given: &[(&str, &str, &str, &str)]) -> SchemaEdit {
    SchemaEdit::Relationships {
        links: given
            .iter()
            .map(|(a, b, c, d)| Given::Value(vec![at(a, b), at(c, d)]))
            .collect(),
    }
}

#[test]
fn a_key_set_marks_its_column_and_gives_the_old_key_back() {
    // A link names user_id: moving the key would leave it pointing at a
    // column neither the key nor declared unique, so it is refused.
    let error = made(shop(), &key("users", Some(&["age"]))).unwrap_err();
    assert_eq!(error.sentence, Sentence::LinkNotTheKey);
    // `schema['users'].primary_key = 'age'` once no link names user_id: age
    // is an identifier, what it meant kept; user_id, no longer the key,
    // means what it meant; the table's repeats are uncounted (`_adopt_key`
    // on a table in its source).
    let unlinked = made(shop(), &links(&[])).unwrap().description;
    let done = made(unlinked, &key("users", Some(&["age"]))).unwrap();
    let users = table(&done.description, "users");
    assert_eq!(users.primary_key, ["age"]);
    assert_eq!(users.duplicate_keys, None);
    assert_eq!(
        meaning(&done.description, "users", "age"),
        (Stype::Id, Some(Stype::Numerical))
    );
    assert_eq!(
        meaning(&done.description, "users", "user_id"),
        (Stype::Numerical, None)
    );
    assert_eq!(done.declared, None);
    assert!(done.warnings.is_empty());
}

#[test]
fn a_key_cleared_counts_no_repeats_and_releases_its_column() {
    let unlinked = made(shop(), &links(&[])).unwrap().description;
    let done = made(unlinked, &key("users", None)).unwrap();
    let users = table(&done.description, "users");
    assert!(users.primary_key.is_empty());
    assert_eq!(users.duplicate_keys, Some(Scalar::UInt64(0)));
    assert_eq!(
        meaning(&done.description, "users", "user_id"),
        (Stype::Numerical, None)
    );
}

#[test]
fn a_released_timestamp_orders_a_table_that_has_no_time_column() {
    // A key that meant a timestamp, released, orders its table when the
    // table has none and it is not the key (`_release_as_key` then
    // `_adopt_as_time_column`).
    let mut shop = shop();
    shop.links.clear();
    let users = &mut shop.tables[0];
    users.time_column = None;
    users.columns[0].stype_before_key = Some(Stype::Timestamp);
    let done = made(shop, &key("users", Some(&["age"]))).unwrap();
    let users = table(&done.description, "users");
    assert_eq!(users.time_column.as_deref(), Some("user_id"));
    assert_eq!(
        meaning(&done.description, "users", "user_id"),
        (Stype::Timestamp, None)
    );
}

#[test]
fn a_key_the_reference_refuses_is_refused_at_the_assignment() {
    for (edit, why) in [
        (key("users", Some(&[])), "empty"),
        (key("users", Some(&["nope"])), "a column the table lacks"),
        (key("nope", Some(&["age"])), "a table the schema lacks"),
    ] {
        let result = made(shop(), &edit);
        assert!(result.is_err(), "{why}");
        refused(result, "primary_key");
    }
    // A date or timestamp column, even the time column, is a key
    // (`date-keys.md`), once no link names the old one.
    let unlinked = made(shop(), &links(&[])).unwrap().description;
    assert!(made(unlinked.clone(), &key("users", Some(&["signup"]))).is_ok());
    assert!(made(shop(), &key("orders", Some(&["ts"]))).is_ok());
    // A value no contract type holds (a set, a number) is refused as the
    // reference refuses it.
    refused(
        made(
            shop(),
            &SchemaEdit::PrimaryKey {
                table: "users".into(),
                key: Given::Unreadable,
            },
        ),
        "primary_key",
    );
    // A column that is the time column may be the key too (step 8): text
    // named both stays the time.
    let mut text_time = unlinked;
    text_time.tables[0].time_column = Some("country".into());
    let done = made(text_time, &key("users", Some(&["country"]))).unwrap();
    let users = table(&done.description, "users");
    assert_eq!(users.primary_key, ["country"]);
    assert_eq!(users.time_column.as_deref(), Some("country"));
}

#[test]
fn a_composite_key_is_taken_as_the_reference_takes_it() {
    let unlinked = made(shop(), &links(&[])).unwrap().description;
    let done = made(unlinked, &key("users", Some(&["user_id", "age"]))).unwrap();
    assert_eq!(
        table(&done.description, "users").primary_key,
        ["user_id", "age"]
    );
    assert_eq!(meaning(&done.description, "users", "age").0, Stype::Id);
}

#[test]
fn a_time_column_set_means_a_timestamp_the_caller_chose() {
    let done = made(shop(), &time("users", Some("seen"))).unwrap();
    assert_eq!(
        table(&done.description, "users").time_column.as_deref(),
        Some("seen")
    );
    assert_eq!(
        meaning(&done.description, "users", "seen"),
        (Stype::Timestamp, None)
    );
    assert_eq!(done.declared, Some(at("users", "seen")));
    // Text can hold a time: its meaning becomes timestamp.
    let done = made(shop(), &time("users", Some("country"))).unwrap();
    assert_eq!(
        meaning(&done.description, "users", "country").0,
        Stype::Timestamp
    );
    // A date foreign key named as the time column keeps meaning a
    // timestamp: it travels folded (`date-keys.md`).
    let mut shop = shop();
    shop.tables[1].columns[1] = column("user_id", Dtype::Date, Stype::Id);
    shop.tables[1].columns[1].stype_before_key = Some(Stype::Timestamp);
    shop.tables[0].columns[0] = column("user_id", Dtype::Date, Stype::Id);
    let done = made(shop, &time("orders", Some("user_id"))).unwrap();
    assert_eq!(
        meaning(&done.description, "orders", "user_id"),
        (Stype::Timestamp, None)
    );
}

/// A time column moved to another column forgets the schema's count of
/// rows with no date, counted of the column before; set to the column it
/// was, it keeps it.
///
/// Assumptions:
/// - [`shop`] whose users hold 2 rows with no `signup`.
#[test]
fn a_time_column_moved_forgets_its_count_of_rows_with_no_date() {
    let mut counted = shop();
    counted.tables[0].null_time_rows = Some(Scalar::UInt64(2));
    let kept = made(counted.clone(), &time("users", Some("signup"))).unwrap();
    assert_eq!(
        table(&kept.description, "users").null_time_rows,
        Some(Scalar::UInt64(2))
    );
    let moved = made(counted, &time("users", Some("seen"))).unwrap();
    assert_eq!(table(&moved.description, "users").null_time_rows, None);
}

#[test]
fn a_time_column_cleared_changes_nothing_else() {
    let done = made(shop(), &time("users", None)).unwrap();
    let users = table(&done.description, "users");
    assert_eq!(users.time_column, None);
    assert_eq!(
        meaning(&done.description, "users", "signup"),
        (Stype::Timestamp, None)
    );
    assert_eq!(done.declared, None);
}

#[test]
fn a_time_column_the_reference_refuses_is_refused_at_the_assignment() {
    for edit in [time("users", Some("nope")), time("nope", Some("signup"))] {
        refused(made(shop(), &edit), "time_column");
    }
    // The key, and whole numbers written `YYYYMMDD`, may time the table
    // (step 8): each keeps what it means.
    for column in ["user_id", "age"] {
        let done = made(shop(), &time("users", Some(column))).unwrap();
        let users = table(&done.description, "users");
        assert_eq!(users.time_column.as_deref(), Some(column));
        assert_eq!(users.primary_key, ["user_id"]);
        assert_ne!(
            meaning(&done.description, "users", column).0,
            Stype::Timestamp
        );
    }
    refused(
        made(
            shop(),
            &SchemaEdit::TimeColumn {
                table: "users".into(),
                column: Given::Unreadable,
            },
        ),
        "time_column",
    );
}

#[test]
fn a_meaning_is_held_as_the_reference_holds_it() {
    let done = made(shop(), &stype("users", "age", "categorical")).unwrap();
    assert_eq!(
        meaning(&done.description, "users", "age"),
        (Stype::Categorical, None)
    );
    assert_eq!(done.declared, Some(at("users", "age")));
    // A key's meaning declared: it stays an identifier, the declared
    // meaning what it gives back (`_stay_a_key_if_the_schema_joins_on_this`).
    let done = made(shop(), &stype("orders", "user_id", "categorical")).unwrap();
    assert_eq!(
        meaning(&done.description, "orders", "user_id"),
        (Stype::Id, Some(Stype::Categorical))
    );
    // ID forgets what the column meant before it was a key.
    let done = made(shop(), &stype("orders", "user_id", "ID")).unwrap();
    assert_eq!(
        meaning(&done.description, "orders", "user_id"),
        (Stype::Id, None)
    );
    // A timestamp orders a table that has none, unless it is the key.
    let cleared = made(shop(), &time("users", None)).unwrap().description;
    let done = made(cleared, &stype("users", "seen", "timestamp")).unwrap();
    assert_eq!(
        table(&done.description, "users").time_column.as_deref(),
        Some("seen")
    );
    let done = made(shop(), &stype("users", "seen", "timestamp")).unwrap();
    assert_eq!(
        table(&done.description, "users").time_column.as_deref(),
        Some("signup")
    );
}

#[test]
fn a_meaning_the_reference_refuses_is_refused_at_the_assignment() {
    for edit in [
        stype("users", "age", "banana"),
        stype("users", "age", "image"),
        stype("users", "country", "numerical"),
        stype("users", "age", "timestamp"),
        stype("users", "nope", "categorical"),
    ] {
        refused(made(shop(), &edit), "stype");
    }
    refused(
        made(
            shop(),
            &SchemaEdit::Stype {
                table: "users".into(),
                column: "age".into(),
                stype: Given::Unreadable,
            },
        ),
        "stype",
    );
}

#[test]
fn a_column_left_out_is_gone_and_the_links_are_kept() {
    let done = made(
        shop(),
        &SchemaEdit::LeaveOut {
            table: "orders".into(),
            column: Given::Value("user_id".into()),
        },
    )
    .unwrap();
    assert!(
        !table(&done.description, "orders")
            .columns
            .iter()
            .any(|c| c.name == "user_id")
    );
    assert_eq!(done.description.links.len(), 1);
    for (column, why) in [
        ("order_id", "the key"),
        ("ts", "the time column"),
        ("nope", ""),
    ] {
        let result = made(
            shop(),
            &SchemaEdit::LeaveOut {
                table: "orders".into(),
                column: Given::Value(column.into()),
            },
        );
        assert!(result.is_err(), "{why}");
        refused(result, "column");
    }
}

#[test]
fn the_relationships_are_checked_settled_and_warned_of() {
    // Each once, in order; one table reaching another two ways is said.
    let done = made(
        shop(),
        &links(&[
            ("orders", "user_id", "users", "user_id"),
            ("orders", "order_id", "users", "user_id"),
            ("orders", "user_id", "users", "user_id"),
        ]),
    )
    .unwrap();
    assert_eq!(done.description.links.len(), 2);
    let codes: Vec<&str> = done.warnings.iter().map(|w| w.code.as_str()).collect();
    assert_eq!(codes, ["TWO_WAYS_TO_A_TABLE"]);
    assert_eq!(
        meaning(&done.description, "orders", "order_id").0,
        Stype::Id
    );
    // Two tables naming each other are said first.
    let mut keyed = made(shop(), &key("orders", Some(&["user_id"])))
        .unwrap()
        .description;
    keyed = made(keyed, &links(&[])).unwrap().description;
    let done = made(
        keyed,
        &links(&[
            ("orders", "user_id", "users", "user_id"),
            ("users", "user_id", "orders", "user_id"),
        ]),
    )
    .unwrap();
    let codes: Vec<&str> = done.warnings.iter().map(|w| w.code.as_str()).collect();
    assert_eq!(codes, ["TABLES_NAME_EACH_OTHER"]);
    // A link to a column neither the key nor declared unique is refused.
    for refused_links in [
        links(&[("orders", "user_id", "users", "age")]),
        links(&[("orders", "nope", "users", "user_id")]),
        links(&[("orders", "user_id", "nope", "user_id")]),
        links(&[("orders", "ts", "users", "user_id")]),
        SchemaEdit::Relationships {
            links: vec![Given::Unreadable],
        },
    ] {
        refused(made(shop(), &refused_links), "relationships");
    }
}

#[test]
fn a_refused_edit_changes_nothing() {
    // The edit is checked whole before anything of the schema changes, so
    // a host that keeps its schema on a refusal keeps the reference's.
    let bad = links(&[
        ("orders", "order_id", "users", "user_id"),
        ("orders", "user_id", "users", "nope"),
    ]);
    assert!(made(shop(), &bad).is_err());
    let bad = key("users", Some(&["age", "nope"]));
    assert!(made(shop(), &bad).is_err());
}

#[test]
fn a_schema_held_with_its_facts_reads_as_the_description() {
    //: the schema a host holds, each column with its facts, is the
    // schema the edits work on, whatever the core answered of it before.
    let shop = shop();
    let held = sdm_schema::held::held(&shop, &BTreeSet::new(), &BTreeMap::new());
    let read = sdm_schema::held::read(held, &BTreeMap::new(), false).unwrap();
    assert!(read.unfacted.is_empty());
    let mut expected = shop;
    for table in &mut expected.tables {
        table.time_column_inferred = None;
    }
    assert_eq!(read.description, expected);
}

#[test]
fn standalone_declarations_check_meaning_before_compatibility() {
    let mut input = sdm_contract::ops::CheckColumn {
        timestamp_format: None,
        name: "amount".into(),
        dtype: Some("string".into()),
        stype: Given::Value("nonsense".into()),
        validate_stype: true,
    };
    assert_eq!(
        edit::check_column(&input, &supports).unwrap_err().sentence,
        sdm_contract::Sentence::NotASemanticType
    );
    input.stype = Given::Value("numerical".into());
    assert_eq!(
        edit::check_column(&input, &supports).unwrap_err().sentence,
        sdm_contract::Sentence::MeaningNotCarried
    );
    input.dtype = Some("unknown-extension".into());
    edit::check_column(&input, &supports).unwrap();
}

#[test]
fn inspect_schema_preserves_time_choice_and_declared_state() {
    let mut original = shop();
    original.tables[0].time_column = None;
    let result = edit::edit(
        original.clone(),
        &SchemaEdit::Check {},
        &supports,
        &sdm_schema::assemble::HostTypes::default(),
    )
    .unwrap();
    assert_eq!(result.description, original);
    assert_eq!(result.declared, None);
    assert!(result.warnings.is_empty());
}

#[test]
fn inspect_schema_checks_columns_before_relationships() {
    let mut original = shop();
    original.tables[0].columns[1].dtype = Dtype::String;
    original
        .links
        .push(vec![at("absent", "missing"), at("users", "user_id")]);
    let error = edit::edit(
        original,
        &SchemaEdit::Check {},
        &supports,
        &sdm_schema::assemble::HostTypes::default(),
    )
    .unwrap_err();
    assert_eq!(error.sentence, sdm_contract::Sentence::MeaningNotCarried);
}

#[test]
fn compatibility_ledger_names_each_semantic_assignment_contract() {
    let ledger: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/compatibility/manifest.json"
    ))
    .unwrap();
    let record = ledger["type_contracts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|record| record["id"] == "semantic-types")
        .unwrap();
    let declared: BTreeSet<_> = record["semantic_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    // Exhaustive matching also makes a new Rust semantic type a compile-time
    // obligation, even if nobody updated the ledger.
    let expected = |stype| match stype {
        Stype::Numerical => ("numerical", "float", true),
        Stype::Categorical => ("categorical", "string", true),
        Stype::Multicategorical => ("multicategorical", "string", true),
        Stype::Id => ("ID", "int", true),
        Stype::Text => ("text", "string", true),
        Stype::Timestamp => ("timestamp", "string", true),
        Stype::Sequence => ("sequence", "string", true),
        Stype::Image => ("image", "string", false),
        Stype::Unsupported => ("unsupported", "string", false),
    };
    let types = [
        Stype::Numerical,
        Stype::Categorical,
        Stype::Multicategorical,
        Stype::Id,
        Stype::Text,
        Stype::Timestamp,
        Stype::Sequence,
        Stype::Image,
        Stype::Unsupported,
    ];
    assert_eq!(
        declared,
        types.iter().map(|stype| expected(*stype).0).collect()
    );
    for stype in types {
        let (name, dtype, accepted) = expected(stype);
        let input = sdm_contract::ops::CheckColumn {
            timestamp_format: None,
            name: "feature".into(),
            dtype: Some(dtype.into()),
            stype: Given::Value(name.into()),
            validate_stype: true,
        };
        let result = edit::check_column(&input, &supports);
        if accepted {
            result.unwrap();
        } else {
            assert_eq!(
                result.unwrap_err().sentence,
                sdm_contract::Sentence::NotASemanticType
            );
        }
    }
}

#[test]
fn refinement_preserves_unknown_origins_and_is_atomic() {
    use sdm_contract::ops::InferenceOrigin;
    let original = shop();
    let link = original.links[0].clone();
    let same = made(
        original.clone(),
        &SchemaEdit::AddLink { link: link.clone() },
    )
    .unwrap()
    .description;
    assert_eq!(same.links, original.links);
    assert_eq!(
        same.inference.as_ref().unwrap().links[0].origin,
        InferenceOrigin::Unknown
    );
    let removed = made(same, &SchemaEdit::RemoveLink { link: link.clone() })
        .unwrap()
        .description;
    assert!(removed.links.is_empty());
    assert!(removed.inference.as_ref().unwrap().links.is_empty());
    assert!(
        made(
            removed.clone(),
            &SchemaEdit::RemoveLink { link: link.clone() }
        )
        .is_err()
    );
    let added = made(removed, &SchemaEdit::AddLink { link })
        .unwrap()
        .description;
    assert_eq!(
        added.inference.unwrap().links[0].origin,
        InferenceOrigin::Declared
    );
    assert_eq!(original.links.len(), 1);
    let removed = made(
        original,
        &SchemaEdit::RemoveTable {
            table: "users".into(),
        },
    )
    .unwrap()
    .description;
    assert!(removed.links.is_empty());
    assert_eq!(removed.tables.len(), 1);
    assert!(
        made(
            removed,
            &SchemaEdit::RemoveTable {
                table: "users".into()
            }
        )
        .is_err()
    );
}

#[test]
fn link_removal_reconsiders_only_engine_chosen_time() {
    use sdm_contract::ops::{InferredTime, SchemaInference};
    let mut schema = shop();
    schema.tables[0].time_column = None;
    schema.inference = Some(SchemaInference {
        times: [(
            "users".into(),
            InferredTime {
                column: Some("signup".into()),
                only_unlinked: true,
            },
        )]
        .into(),
        ..Default::default()
    });
    let link = schema.links[0].clone();
    let removed = made(
        schema.clone(),
        &SchemaEdit::RemoveLink { link: link.clone() },
    )
    .unwrap()
    .description;
    assert_eq!(
        table(&removed, "users").time_column.as_deref(),
        Some("signup")
    );
    let declared = made(schema, &time("users", None)).unwrap().description;
    let removed = made(declared, &SchemaEdit::RemoveLink { link })
        .unwrap()
        .description;
    assert_eq!(table(&removed, "users").time_column, None);
}

/// An edit that leaves out a later time column, or gives it a meaning
/// other than a timestamp, is refused, as leaving out the time column is.
///
/// Assumptions:
/// - Users' time columns are `signup`, then `seen`, both dates.
#[test]
fn a_later_time_column_left_out_or_retyped_is_refused() {
    let both = SchemaEdit::TimeColumn {
        table: "users".into(),
        column: Given::Value(Some(TimeColumns::Several(vec![
            "signup".into(),
            "seen".into(),
        ]))),
    };
    let timed = made(shop(), &both).unwrap().description;
    let left_out = SchemaEdit::LeaveOut {
        table: "users".into(),
        column: Given::Value("seen".into()),
    };
    let refused = made(timed.clone(), &left_out).unwrap_err();
    assert_eq!(refused.sentence, Sentence::LeftOutTimeColumn);
    let refused = made(timed, &stype("users", "seen", "text")).unwrap_err();
    assert_eq!(refused.sentence, Sentence::SchemaRefinement);
}

/// `schema['users'].unique_columns = [...]` with `columns` given.
fn unique(columns: Given<Option<Vec<String>>>) -> SchemaEdit {
    SchemaEdit::UniqueColumns {
        table: "users".into(),
        columns,
    }
}

/// An edit sets a table's unique columns, after which a relationship may
/// point at one; clearing a column a relationship points at is refused,
/// and clearing one no relationship points at leaves the table none.
///
/// Assumptions:
/// - Users hold `age`, which is not their key; orders link to users.
#[test]
fn unique_columns_are_set_and_cleared_by_an_edit() {
    let age = Given::Value(Some(vec!["age".to_owned()]));
    let declared = made(shop(), &unique(age)).unwrap().description;
    assert_eq!(table(&declared, "users").unique_columns, ["age"]);
    let to_age = links(&[("orders", "user_id", "users", "age")]);
    let linked = made(declared.clone(), &to_age).unwrap().description;
    let error = made(linked, &unique(Given::Value(None))).unwrap_err();
    assert_eq!(error.sentence, Sentence::LinkNotTheKey);
    let cleared = made(declared, &unique(Given::Value(None)))
        .unwrap()
        .description;
    assert!(table(&cleared, "users").unique_columns.is_empty());
}

/// Unique columns given as no list of names, or naming no column of the
/// table, are refused at the edit.
///
/// Assumptions:
/// - Users hold no `nope`.
#[test]
fn unique_columns_that_name_no_column_are_refused_at_the_edit() {
    for (columns, sentence) in [
        (Given::Unreadable, Sentence::ColumnNotAName),
        (
            Given::Value(Some(vec!["nope".to_owned()])),
            Sentence::NoColumn,
        ),
    ] {
        let error = made(shop(), &unique(columns)).unwrap_err();
        assert_eq!(error.sentence, sentence);
        refused(Err(error), "unique_columns");
    }
}

/// A key moved off a column a relationship points at is refused, naming
/// the relationship; that column declared unique first, the move is taken.
///
/// Assumptions:
/// - Orders link to `users.user_id`, the users' key.
#[test]
fn a_key_moved_off_a_linked_column_needs_it_unique() {
    let error = made(shop(), &key("users", Some(&["age"]))).unwrap_err();
    assert_eq!(error.sentence, Sentence::LinkNotTheKey);
    assert_eq!(error.fields["target_column"], Detail::text("user_id"));
    let user_id = Given::Value(Some(vec!["user_id".to_owned()]));
    let declared = made(shop(), &unique(user_id)).unwrap().description;
    let moved = made(declared, &key("users", Some(&["age"]))).unwrap();
    assert_eq!(table(&moved.description, "users").primary_key, ["age"]);
}
