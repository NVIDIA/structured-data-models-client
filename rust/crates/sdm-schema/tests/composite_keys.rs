// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keys of several columns (`docs/development/designs/composite-keys.md`):
//! a schema keeps them whole, keeps each link between them apart from its
//! links of one column, orders each such link's pairs as the referenced
//! key, checks the pairs' types, and folds both only for a run. A link of
//! pairs exists only where the caller or the catalog declares it, never by
//! names. One the caller gives is kept, in assembly and in each link edit,
//! or refused where it does not join; one the source declares is dropped
//! with a warning instead. A link of one column to one column of such a
//! key is refused unless that column is declared unique.

use std::collections::BTreeMap;

use sdm_contract::ops::{
    self, ColumnRef, DescribedColumn, DescribedTable, Dtype, Given, SchemaEdit, SourceDescription,
    Stype,
};
use sdm_contract::{ColumnType, CoreError, Detail, Sentence, Unit};
use sdm_schema::assemble::{self, HostTypes};
use sdm_schema::fold;

fn received(dtype: Dtype) -> ColumnType {
    match dtype {
        Dtype::String => ColumnType::Utf8,
        Dtype::Float => ColumnType::Float64,
        Dtype::Date => ColumnType::Timestamp {
            unit: Unit::Us,
            zone: None,
        },
        _ => ColumnType::Int64,
    }
}

fn column(name: &str, dtype: Dtype) -> DescribedColumn {
    DescribedColumn {
        name: name.into(),
        received: received(dtype),
        dtype,
        stype: if dtype == Dtype::Date {
            Stype::Timestamp
        } else {
            Stype::Numerical
        },
        timestamp_format: None,
        stype_before_key: None,
        nullable: true,
        unique: false,
        declared_type: None,
        catalog: None,
        exact_number: None,
    }
}

fn table(name: &str, columns: Vec<DescribedColumn>, key: &[&str]) -> DescribedTable {
    DescribedTable {
        calculated_columns: Vec::new(),
        name: name.into(),
        source: sdm_contract::data::Relation::of(vec![name.into()]),
        columns,
        primary_key: key.iter().map(|k| (*k).to_owned()).collect(),
        time_column: None,
        later_time_columns: Vec::new(),
        unique_columns: Vec::new(),
        end_time_column: None,
        time_column_inferred: None,
        duplicate_keys: None,
        null_time_rows: None,
    }
}

fn at(table: &str, column: &str) -> ColumnRef {
    ColumnRef {
        table: table.into(),
        column: column.into(),
    }
}

/// `offers` keyed by `(offer_id, product_id)`; `lines` naming an offer by
/// both, its second part of `part` type.
fn shop(part: Dtype) -> Vec<DescribedTable> {
    vec![
        table(
            "offers",
            vec![
                column("offer_id", Dtype::Int),
                column("product_id", Dtype::Int),
                column("price", Dtype::Float),
            ],
            &["offer_id", "product_id"],
        ),
        table(
            "lines",
            vec![
                column("line_id", Dtype::Int),
                column("offer_id", Dtype::Int),
                column("product_id", part),
            ],
            &["line_id"],
        ),
    ]
}

fn composite() -> Vec<ColumnRef> {
    vec![
        at("lines", "offer_id"),
        at("lines", "product_id"),
        at("offers", "offer_id"),
        at("offers", "product_id"),
    ]
}

/// [`composite`] with its pairs in the other order.
fn shuffled() -> Vec<ColumnRef> {
    vec![
        at("lines", "product_id"),
        at("lines", "offer_id"),
        at("offers", "product_id"),
        at("offers", "offer_id"),
    ]
}

/// `tables` assembled as frames, with `given` as the caller's
/// relationships.
fn assembled(
    tables: Vec<DescribedTable>,
    given: &[Vec<ColumnRef>],
) -> Result<assemble::Assembled, CoreError> {
    let choices = vec![Default::default(); tables.len()];
    assemble::assemble_frames(
        SourceDescription {
            inference: None,
            tables,
            links: Vec::new(),
        },
        choices,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        Some(given),
    )
}

/// `tables`, holding `held` as their links of several columns, with `edit`
/// made.
fn edited(
    tables: Vec<DescribedTable>,
    held: Vec<Vec<ColumnRef>>,
    edit: SchemaEdit,
) -> Result<sdm_schema::edit::Edited, CoreError> {
    let description = SourceDescription {
        inference: Some(ops::SchemaInference {
            composite_links: held,
            ..Default::default()
        }),
        tables,
        links: Vec::new(),
    };
    sdm_schema::edit::edit(
        description,
        &edit,
        &|_: Stype, _: Dtype| true,
        &HostTypes::default(),
    )
}

/// [`shop`] as a semantic model converts it, the catalog declaring
/// [`composite`], with `given` as the caller's relationships.
fn declared_by_the_catalog(
    given: Option<&[Vec<ColumnRef>]>,
) -> Result<assemble::Assembled, CoreError> {
    assemble::assemble_converted(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::Int),
            links: vec![composite()],
        },
        vec![Default::default(), Default::default()],
        &BTreeMap::new(),
        &BTreeMap::new(),
        given,
    )
}

/// The links of pairs `description` holds.
fn pairs(description: &SourceDescription) -> &[Vec<ColumnRef>] {
    fold::composite_links(description.inference.as_ref())
}

/// The origin `description` records for `link`, if any.
fn origin(description: &SourceDescription, link: &[ColumnRef]) -> Option<ops::InferenceOrigin> {
    description
        .inference
        .as_ref()?
        .links
        .iter()
        .find(|record| record.link == link)
        .map(|record| record.origin)
}

/// The text field `name` of `refused`.
fn text<'a>(refused: &'a CoreError, name: &str) -> &'a Detail {
    &refused.fields[name]
}

#[test]
fn a_link_of_two_columns_is_ordered_as_the_referenced_key() {
    let tables = shop(Dtype::Int);
    let given = vec![
        at("lines", "product_id"),
        at("lines", "offer_id"),
        at("offers", "product_id"),
        at("offers", "offer_id"),
    ];
    assert_eq!(fold::settled(&tables, &given), Ok(composite()));
}

#[test]
fn a_pair_whose_types_cannot_match_drops_the_link_with_a_warning() {
    let tables = shop(Dtype::String);
    let said = fold::settled(&tables, &composite()).unwrap_err().unwrap();
    assert_eq!(said.sentence, Sentence::CompositeLinkTypes);
    // A safe cast (integer to float, a date to a timestamp) is no warning.
    assert!(fold::settled(&shop(Dtype::Float), &composite()).is_ok());
}

#[test]
fn a_link_to_columns_that_are_not_the_key_is_left_out_with_a_warning() {
    let mut tables = shop(Dtype::Int);
    tables[0].primary_key = vec!["offer_id".into(), "price".into()];
    let said = fold::settled(&tables, &composite()).unwrap_err().unwrap();
    assert_eq!(said.sentence, Sentence::CompositeLinkNotTheKey);
}

/// A link of pairs the catalog declares is kept apart from the links of
/// one column, and said once.
///
/// Assumptions:
/// - The catalog declares the link; nothing else is given.
#[test]
fn assembling_keeps_the_link_apart_and_says_it_once() {
    let assembled = declared_by_the_catalog(None).unwrap();
    assert!(assembled.description.links.iter().all(|l| l.len() == 2));
    assert_eq!(
        fold::composite_links(assembled.description.inference.as_ref()),
        [composite()]
    );
    let said: Vec<_> = assembled
        .warnings
        .iter()
        .filter(|w| w.sentence == Sentence::CompositeLinksRead)
        .collect();
    assert_eq!(said.len(), 1);
}

#[test]
fn a_date_timestamp_or_time_column_may_be_one_part_of_a_key_of_several() {
    let mut tables = vec![table(
        "snapshots",
        vec![
            column("account_id", Dtype::Int),
            column("snapshot_date", Dtype::Date),
            column("balance", Dtype::Float),
        ],
        &[],
    )];
    tables[0].time_column = Some("snapshot_date".into());
    let key = |columns: &[&str]| {
        BTreeMap::from([(
            "snapshots".to_owned(),
            Given::Value(Some(columns.iter().map(|c| (*c).to_owned()).collect())),
        )])
    };
    let applied = assemble::assemble_frames(
        SourceDescription {
            inference: None,
            tables: tables.clone(),
            links: Vec::new(),
        },
        vec![Default::default()],
        &key(&["account_id", "snapshot_date"]),
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    let snapshots = &applied.description.tables[0];
    assert_eq!(snapshots.primary_key, ["account_id", "snapshot_date"]);
    assert_eq!(snapshots.time_column.as_deref(), Some("snapshot_date"));
    // The time column alone is a key too (`date-keys.md`).
    assert!(
        assemble::assemble_frames(
            SourceDescription {
                inference: None,
                tables,
                links: Vec::new(),
            },
            vec![Default::default()],
            &key(&["snapshot_date"]),
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
        )
        .is_ok()
    );
}

#[test]
fn a_run_folds_each_key_and_link_of_several_columns_into_one_column() {
    let description = SourceDescription {
        inference: Some(ops::SchemaInference {
            composite_links: vec![composite()],
            ..Default::default()
        }),
        tables: shop(Dtype::Int),
        links: Vec::new(),
    };
    let folded = fold::operational(&description);
    let name = sdm_contract::names::folded_key(&["offer_id".into(), "product_id".into()]);
    assert_eq!(
        folded.description.tables[0].primary_key,
        std::slice::from_ref(&name)
    );
    assert!(
        folded.description.tables[1]
            .columns
            .iter()
            .any(|c| c.name == name)
    );
    assert_eq!(
        folded.description.links,
        [vec![at("lines", &name), at("offers", &name)]]
    );
    assert_eq!(folded.folds.len(), 2);
}

#[test]
fn changing_the_key_or_removing_a_table_drops_its_links_of_several_columns() {
    let description = SourceDescription {
        inference: Some(ops::SchemaInference {
            composite_links: vec![composite()],
            ..Default::default()
        }),
        tables: shop(Dtype::Int),
        links: Vec::new(),
    };
    let supports = |_: Stype, _: Dtype| true;
    let edited = sdm_schema::edit::edit(
        description.clone(),
        &SchemaEdit::PrimaryKey {
            table: "offers".into(),
            key: Given::Value(Some(vec!["offer_id".into()])),
        },
        &supports,
        &HostTypes::default(),
    )
    .unwrap();
    assert!(fold::composite_links(edited.description.inference.as_ref()).is_empty());
    let removed = sdm_schema::edit::edit(
        description,
        &SchemaEdit::RemoveTable {
            table: "lines".into(),
        },
        &supports,
        &HostTypes::default(),
    )
    .unwrap();
    assert!(fold::composite_links(removed.description.inference.as_ref()).is_empty());
}

#[test]
fn a_column_named_as_a_folded_key_is_refused_as_the_schema_enters_the_core() {
    // A column of `offers` named as the hidden column its key folds into
    // would otherwise stand in for the key; a table named with the prefix
    // would stand in for one of the core's own. Both ways a host's schema
    // enters the core refuse it: read for a run, and read for a query.
    let name = sdm_contract::names::folded_key(&["offer_id".into(), "product_id".into()]);
    let mut tables = shop(Dtype::Int);
    let mut column = tables[0].columns[0].clone();
    column.name = name.clone();
    tables[0].columns.push(column);
    let mut hidden_table = tables[1].clone();
    hidden_table.name = "__kumo_values_74".into();
    tables.push(hidden_table);
    let held = sdm_schema::held::held(
        &SourceDescription {
            inference: None,
            tables: tables.clone(),
            links: Vec::new(),
        },
        &Default::default(),
        &BTreeMap::new(),
    );
    let refused = sdm_schema::held::read(held.clone(), &BTreeMap::new(), true).unwrap_err();
    assert_eq!(sdm_schema::graph::from_held(&held).unwrap_err(), refused);
    assert_eq!(refused.sentence, sdm_contract::Sentence::ReservedNames);
    assert_eq!(
        refused.fields["reserved"],
        sdm_contract::Detail::List(vec![
            sdm_contract::Scalar::Utf8("__kumo_values_74".into()),
            sdm_contract::Scalar::Utf8(format!("{}.{name}", tables[0].name)),
        ])
    );
    assert_eq!(
        refused.fields["reason"],
        sdm_contract::Detail::text("reserved_names")
    );
}

/// A link of pairs the caller gives is kept with its pairs in the order of
/// the key it points at, and no warning says it was read.
///
/// Assumptions:
/// - `offers` is keyed by `(offer_id, product_id)`; `lines` names an offer
///   by both, of the same types.
/// - The pairs are given in the other order than the key's.
#[test]
fn a_link_of_pairs_given_is_kept_in_the_key_order_without_a_word() {
    let assembled = assembled(shop(Dtype::Int), &[shuffled()]).unwrap();
    let description = &assembled.description;
    assert_eq!(
        fold::composite_links(description.inference.as_ref()),
        [composite()]
    );
    assert!(description.links.is_empty());
    assert!(
        assembled
            .warnings
            .iter()
            .all(|w| w.sentence != Sentence::CompositeLinksRead),
        "{:?}",
        assembled.warnings
    );
}

/// A link of pairs the caller gives that does not join is refused, naming
/// the link and why: a pair whose values cannot match, columns other than
/// the target's key, a target with no key, a column the schema does not
/// hold, or an end naming two tables.
///
/// Assumptions:
/// - Each case changes one thing of the `shop` fixture or of the link; all
///   else joins.
#[test]
fn a_link_of_pairs_given_that_does_not_join_is_refused() {
    let link_text = "lines (offer_id, product_id) -> offers (offer_id, product_id)";
    let mut not_the_key = shop(Dtype::Int);
    not_the_key[0].primary_key = vec!["offer_id".into(), "price".into()];
    let mut no_key = shop(Dtype::Int);
    no_key[0].primary_key = Vec::new();
    let mut missing = composite();
    missing[1] = at("lines", "nope");
    let mut two_tables = composite();
    two_tables[1] = at("offers", "product_id");
    for (tables, link, sentence, reason) in [
        (
            shop(Dtype::String),
            composite(),
            Sentence::LinkSeveralTypes,
            Some("types"),
        ),
        (
            not_the_key,
            composite(),
            Sentence::LinkSeveralNotTheKey,
            Some("not_the_key"),
        ),
        (
            no_key,
            composite(),
            Sentence::LinkSeveralNoKey,
            Some("no_key"),
        ),
        (shop(Dtype::Int), missing, Sentence::NoColumn, None),
        (
            shop(Dtype::Int),
            two_tables,
            Sentence::NotARelationship,
            None,
        ),
    ] {
        let refused = assembled(tables, &[link]).unwrap_err();
        assert_eq!(refused.sentence, sentence, "{refused:?}");
        if let Some(reason) = reason {
            assert_eq!(text(&refused, "reason"), &Detail::text(reason));
            assert_eq!(text(&refused, "link"), &Detail::text(link_text));
        }
    }
}

/// A link of pairs whose types cannot match is refused naming the pair
/// and each column's type.
///
/// Assumptions:
/// - `lines.product_id` holds text where `offers.product_id` holds whole
///   numbers.
#[test]
fn a_link_of_pairs_given_whose_types_cannot_match_names_the_pair() {
    let refused = assembled(shop(Dtype::String), &[composite()]).unwrap_err();
    let named: Vec<&Detail> = [
        "source_table",
        "source_column",
        "target_table",
        "target_column",
        "source_dtype",
        "target_dtype",
    ]
    .iter()
    .map(|name| text(&refused, name))
    .collect();
    assert_eq!(
        named,
        [
            &Detail::text("lines"),
            &Detail::text("product_id"),
            &Detail::text("offers"),
            &Detail::text("product_id"),
            &Detail::text("string"),
            &Detail::text("int64"),
        ]
    );
}

/// A link of pairs the source declares that does not join is still
/// dropped with a warning, the schema built.
///
/// Assumptions:
/// - The catalog declares the link; `lines.product_id` holds text where
///   `offers.product_id` holds whole numbers.
#[test]
fn a_link_of_pairs_the_source_declares_that_does_not_join_is_dropped_with_a_warning() {
    let assembled = assemble::assemble_converted(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::String),
            links: vec![composite()],
        },
        vec![Default::default(), Default::default()],
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert!(fold::composite_links(assembled.description.inference.as_ref()).is_empty());
    assert!(
        assembled
            .warnings
            .iter()
            .any(|w| w.sentence == Sentence::CompositeLinkTypes)
    );
}

/// Adding a link of pairs keeps it with its pairs in the key's order.
///
/// Assumptions:
/// - The schema holds no link; the pairs are given in the other order.
#[test]
fn adding_a_link_of_pairs_keeps_it_in_the_key_order() {
    let edited = edited(
        shop(Dtype::Int),
        Vec::new(),
        SchemaEdit::AddLink { link: shuffled() },
    )
    .unwrap();
    assert_eq!(
        fold::composite_links(edited.description.inference.as_ref()),
        [composite()]
    );
    assert!(edited.description.links.is_empty());
}

/// Removing a link of pairs takes the one the schema holds, its pairs
/// given in any order.
///
/// Assumptions:
/// - The schema holds the link in the key's order; the edit gives it in
///   the other order.
#[test]
fn removing_a_link_of_pairs_takes_it_out_in_any_order() {
    let edited = edited(
        shop(Dtype::Int),
        vec![composite()],
        SchemaEdit::RemoveLink { link: shuffled() },
    )
    .unwrap();
    assert!(fold::composite_links(edited.description.inference.as_ref()).is_empty());
}

/// Removing a link of pairs the schema does not hold is refused.
///
/// Assumptions:
/// - The schema holds no link of several columns.
#[test]
fn removing_a_link_of_pairs_not_held_is_refused() {
    let refused = edited(
        shop(Dtype::Int),
        Vec::new(),
        SchemaEdit::RemoveLink { link: composite() },
    )
    .unwrap_err();
    assert_eq!(refused.sentence, Sentence::SchemaRefinement);
    assert_eq!(
        text(&refused, "reason"),
        &Detail::text("the relationship is not present")
    );
}

/// Setting the relationships to a list holding a link of pairs keeps it,
/// in the key's order, apart from the links of one column.
///
/// Assumptions:
/// - The schema holds no link; the pairs are given in the other order.
#[test]
fn setting_relationships_keeps_a_link_of_pairs_given() {
    let edited = edited(
        shop(Dtype::Int),
        Vec::new(),
        SchemaEdit::Relationships {
            links: vec![Given::Value(shuffled())],
        },
    )
    .unwrap();
    assert_eq!(
        fold::composite_links(edited.description.inference.as_ref()),
        [composite()]
    );
    assert!(edited.description.links.is_empty());
}

/// A link of pairs an edit gives that does not join is refused, as it is
/// when the schema is built.
///
/// Assumptions:
/// - Adding: `offers` is keyed by `(offer_id, price)`, so the link points
///   at other columns than its key.
/// - Setting the relationships: `lines.product_id` holds text where
///   `offers.product_id` holds whole numbers.
#[test]
fn an_edit_giving_a_link_of_pairs_that_does_not_join_is_refused() {
    let mut not_the_key = shop(Dtype::Int);
    not_the_key[0].primary_key = vec!["offer_id".into(), "price".into()];
    let added = edited(
        not_the_key,
        Vec::new(),
        SchemaEdit::AddLink { link: composite() },
    )
    .unwrap_err();
    assert_eq!(added.sentence, Sentence::LinkSeveralNotTheKey);
    let set = edited(
        shop(Dtype::String),
        Vec::new(),
        SchemaEdit::Relationships {
            links: vec![Given::Value(composite())],
        },
    )
    .unwrap_err();
    assert_eq!(set.sentence, Sentence::LinkSeveralTypes);
}

/// Tables built from frames get no link of pairs from matching names: a
/// table holding every column of another's key of several columns is not
/// linked to it, and nothing says one was read.
///
/// Assumptions:
/// - `lines` holds `offer_id` and `product_id`, the columns of the key of
///   `offers`; no relationship is given.
#[test]
fn tables_built_from_frames_get_no_link_of_pairs_from_names() {
    let choices = vec![Default::default(); 2];
    let assembled = assemble::assemble_frames(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::Int),
            links: Vec::new(),
        },
        choices,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert!(pairs(&assembled.description).is_empty());
    assert!(assembled.description.links.is_empty());
    assert!(
        !assembled
            .warnings
            .iter()
            .any(|w| w.sentence == Sentence::CompositeLinksRead)
    );
}

/// Setting a key of several columns links no table to it by the names of
/// its columns.
///
/// Assumptions:
/// - `offers` has no key and the schema no link; `lines` holds both
///   columns of the key set.
#[test]
fn setting_a_key_of_two_columns_finds_no_link_of_pairs_by_name() {
    let mut tables = shop(Dtype::Int);
    tables[0].primary_key.clear();
    let edited = edited(
        tables,
        Vec::new(),
        SchemaEdit::PrimaryKey {
            table: "offers".into(),
            key: Given::Value(Some(vec!["offer_id".into(), "product_id".into()])),
        },
    )
    .unwrap();
    assert_eq!(
        edited.description.tables[0].primary_key,
        ["offer_id", "product_id"]
    );
    assert!(pairs(&edited.description).is_empty());
    assert!(edited.warnings.is_empty());
}

/// Setting a key of several columns keeps a link of one column that a name
/// found to one of its columns, so the edit is refused as that link no
/// longer joins a key.
///
/// Assumptions:
/// - `offers` is keyed by `offer_id`; `lines.offer_id -> offers.offer_id`
///   was found by its name.
#[test]
fn setting_a_key_of_two_columns_under_a_link_to_one_of_them_is_refused() {
    let mut tables = shop(Dtype::Int);
    tables[0].primary_key = vec!["offer_id".into()];
    let link = vec![at("lines", "offer_id"), at("offers", "offer_id")];
    let description = SourceDescription {
        inference: Some(ops::SchemaInference {
            links: vec![ops::LinkOrigin {
                link: link.clone(),
                origin: ops::InferenceOrigin::Inferred,
            }],
            ..Default::default()
        }),
        tables,
        links: vec![link],
    };
    let refused = sdm_schema::edit::edit(
        description,
        &SchemaEdit::PrimaryKey {
            table: "offers".into(),
            key: Given::Value(Some(vec!["offer_id".into(), "product_id".into()])),
        },
        &|_: Stype, _: Dtype| true,
        &HostTypes::default(),
    )
    .unwrap_err();
    assert_eq!(refused.sentence, Sentence::LinkCompositeKey);
    assert_eq!(text(&refused, "reason"), &Detail::text("composite_key"));
}

/// The held schema of `tables`, as a host saves it, holding `inference`.
fn saved(tables: Vec<DescribedTable>, inference: Option<ops::SchemaInference>) -> ops::HeldSchema {
    sdm_schema::held::held(
        &SourceDescription {
            inference,
            tables,
            links: Vec::new(),
        },
        &Default::default(),
        &BTreeMap::new(),
    )
}

/// Inferring links finds no link of pairs by names.
///
/// Assumptions:
/// - The schema holds no link; the fresh observations are the same tables,
///   declaring no link.
#[test]
fn inferring_links_finds_no_link_of_pairs_by_name() {
    let edited = edited(
        shop(Dtype::Int),
        Vec::new(),
        SchemaEdit::Infer {
            candidate: Box::new(saved(shop(Dtype::Int), None)),
            links: true,
        },
    )
    .unwrap();
    assert!(pairs(&edited.description).is_empty());
}

/// Inferring links takes a link of pairs the fresh observations' catalog
/// declares, whatever its columns are named, as declared.
///
/// Assumptions:
/// - `lines` names an offer by `o_id` and `p_id`; the catalog declares
///   `lines (o_id, p_id) -> offers (offer_id, product_id)`.
#[test]
fn inferring_links_takes_a_link_of_pairs_the_catalog_declares() {
    let mut tables = shop(Dtype::Int);
    tables[1].columns[1].name = "o_id".into();
    tables[1].columns[2].name = "p_id".into();
    let declared = vec![
        at("lines", "o_id"),
        at("lines", "p_id"),
        at("offers", "offer_id"),
        at("offers", "product_id"),
    ];
    let candidate = saved(
        tables.clone(),
        Some(ops::SchemaInference {
            links: vec![ops::LinkOrigin {
                link: declared.clone(),
                origin: ops::InferenceOrigin::Declared,
            }],
            composite_links: vec![declared.clone()],
            ..Default::default()
        }),
    );
    let edited = edited(
        tables,
        Vec::new(),
        SchemaEdit::Infer {
            candidate: Box::new(candidate),
            links: true,
        },
    )
    .unwrap();
    assert_eq!(pairs(&edited.description), std::slice::from_ref(&declared));
    assert_eq!(
        origin(&edited.description, &declared),
        Some(ops::InferenceOrigin::Declared)
    );
}

/// A relationship of one column to one column of a key of several is
/// refused, naming the key; once that column is declared unique, it is
/// kept as a link of one column.
///
/// Assumptions:
/// - `offers` is keyed by `(offer_id, product_id)`; the relationship is
///   `lines.offer_id -> offers.offer_id`.
#[test]
fn a_relationship_to_one_column_of_a_key_is_refused_until_that_column_is_unique() {
    let link = vec![at("lines", "offer_id"), at("offers", "offer_id")];
    let refused = assembled(shop(Dtype::Int), std::slice::from_ref(&link)).unwrap_err();
    assert_eq!(refused.sentence, Sentence::LinkCompositeKey);
    assert_eq!(text(&refused, "reason"), &Detail::text("composite_key"));
    assert_eq!(
        text(&refused, "key"),
        &Detail::List(vec![
            sdm_contract::Scalar::Utf8("offer_id".into()),
            sdm_contract::Scalar::Utf8("product_id".into()),
        ])
    );
    let mut unique = shop(Dtype::Int);
    unique[0].unique_columns = vec!["offer_id".into()];
    let kept = assembled(unique, std::slice::from_ref(&link)).unwrap();
    assert_eq!(kept.description.links, [link]);
    assert!(pairs(&kept.description).is_empty());
}

/// An edit adding a link of one column to one column of a key of several,
/// or setting the relationships to one, is refused as assembly refuses it.
///
/// Assumptions:
/// - `offers` is keyed by `(offer_id, product_id)` and declares no column
///   unique.
#[test]
fn an_edit_linking_one_column_of_a_key_is_refused() {
    let link = vec![at("lines", "offer_id"), at("offers", "offer_id")];
    for edit in [
        SchemaEdit::AddLink { link: link.clone() },
        SchemaEdit::Relationships {
            links: vec![Given::Value(link.clone())],
        },
    ] {
        let refused = edited(shop(Dtype::Int), Vec::new(), edit).unwrap_err();
        assert_eq!(refused.sentence, Sentence::LinkCompositeKey);
    }
}

/// Relationships given replace the links of pairs the catalog declares, as
/// they replace its links of one column; with none given, the catalog's
/// link is kept.
///
/// Assumptions:
/// - The catalog declares [`composite`].
#[test]
fn given_relationships_replace_the_links_of_pairs_the_catalog_declares() {
    let replaced = declared_by_the_catalog(Some(&[])).unwrap();
    assert!(pairs(&replaced.description).is_empty());
    let kept = declared_by_the_catalog(None).unwrap();
    assert_eq!(pairs(&kept.description), [composite()]);
}

/// Setting the relationships replaces the links of pairs the schema holds.
///
/// Assumptions:
/// - The schema holds [`composite`]; the list set is empty.
#[test]
fn setting_relationships_replaces_the_links_of_pairs_held() {
    let edited = edited(
        shop(Dtype::Int),
        vec![composite()],
        SchemaEdit::Relationships { links: Vec::new() },
    )
    .unwrap();
    assert!(pairs(&edited.description).is_empty());
}

/// A schema saved with links of pairs and no origin for them loads with
/// them; an edit then records each one's origin as unknown.
///
/// Assumptions:
/// - The saved schema holds [`composite`] among its links of pairs and no
///   record of its origin, as one saved before origins of pairs were kept.
#[test]
fn a_schema_saved_with_links_of_pairs_loads_with_them() {
    let held = saved(
        shop(Dtype::Int),
        Some(ops::SchemaInference {
            composite_links: vec![composite()],
            ..Default::default()
        }),
    );
    let text = serde_json::to_string(&held).unwrap();
    let loaded =
        sdm_schema::held::read(serde_json::from_str(&text).unwrap(), &BTreeMap::new(), true)
            .unwrap()
            .description;
    assert_eq!(pairs(&loaded), [composite()]);
    let checked = sdm_schema::edit::edit(
        loaded,
        &SchemaEdit::Check {},
        &|_: Stype, _: Dtype| true,
        &HostTypes::default(),
    )
    .unwrap();
    assert_eq!(pairs(&checked.description), [composite()]);
    assert_eq!(
        origin(&checked.description, &composite()),
        Some(ops::InferenceOrigin::Unknown)
    );
}

/// A link of pairs is recorded as declared, whether the caller gives it,
/// as assembly or an edit takes it, or the catalog declares it; removing
/// it removes its record.
///
/// Assumptions:
/// - The pairs are given in the other order than the key's; the record
///   names them in the key's order.
#[test]
fn a_link_of_pairs_is_declared_whether_the_caller_or_the_catalog_gives_it() {
    let declared = Some(ops::InferenceOrigin::Declared);
    let given = assembled(shop(Dtype::Int), &[shuffled()]).unwrap();
    assert_eq!(origin(&given.description, &composite()), declared);
    let catalog = declared_by_the_catalog(None).unwrap();
    assert_eq!(origin(&catalog.description, &composite()), declared);
    for edit in [
        SchemaEdit::AddLink { link: shuffled() },
        SchemaEdit::Relationships {
            links: vec![Given::Value(shuffled())],
        },
    ] {
        let edited = edited(shop(Dtype::Int), Vec::new(), edit).unwrap();
        assert_eq!(origin(&edited.description, &composite()), declared);
    }
    let removed = sdm_schema::edit::edit(
        given.description,
        &SchemaEdit::RemoveLink { link: shuffled() },
        &|_: Stype, _: Dtype| true,
        &HostTypes::default(),
    )
    .unwrap();
    assert_eq!(origin(&removed.description, &composite()), None);
}

/// Inferring links leaves out a link by name for a column of a link of
/// pairs the catalog declares, as assembly does.
///
/// Assumptions:
/// - `products` is keyed by `product_id`; the catalog declares
///   [`composite`], whose `lines.product_id` a name would link to
///   `products.product_id`.
#[test]
fn inferring_links_finds_no_link_by_name_for_a_column_of_a_link_of_pairs() {
    let mut tables = shop(Dtype::Int);
    tables.push(table(
        "products",
        vec![column("product_id", Dtype::Int)],
        &["product_id"],
    ));
    let candidate = saved(
        tables.clone(),
        Some(ops::SchemaInference {
            links: vec![ops::LinkOrigin {
                link: composite(),
                origin: ops::InferenceOrigin::Declared,
            }],
            composite_links: vec![composite()],
            ..Default::default()
        }),
    );
    let edited = edited(
        tables,
        Vec::new(),
        SchemaEdit::Infer {
            candidate: Box::new(candidate),
            links: true,
        },
    )
    .unwrap();
    assert_eq!(pairs(&edited.description), [composite()]);
    let guessed = vec![at("lines", "product_id"), at("products", "product_id")];
    assert!(
        !edited.description.links.contains(&guessed),
        "{:?}",
        edited.description.links
    );
}

/// A link of one column the catalog declares to one column of a key of
/// several is left out with a warning that says to give the relationship
/// as pairs or declare that column unique, as a given one is refused.
///
/// Assumptions:
/// - The catalog declares `lines.offer_id -> offers.offer_id`; `offers` is
///   keyed by `(offer_id, product_id)` and declares no column unique.
#[test]
fn a_catalog_link_to_one_column_of_a_key_is_left_out_saying_to_give_pairs() {
    let link = vec![at("lines", "offer_id"), at("offers", "offer_id")];
    let assembled = assemble::assemble_converted(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::Int),
            links: vec![link],
        },
        vec![Default::default(), Default::default()],
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
    assert!(assembled.description.links.is_empty());
    let said: Vec<_> = assembled
        .warnings
        .iter()
        .filter(|w| w.code == sdm_contract::WarningCode::LinkCannotJoin.as_str())
        .collect();
    assert_eq!(said.len(), 1, "{:?}", assembled.warnings);
    assert_eq!(said[0].sentence, Sentence::LinkCannotJoinCompositeKey);
    assert_eq!(said[0].fields["variant"], Detail::text("composite_key"));
    assert_eq!(
        said[0].fields["key"],
        Detail::List(vec![
            sdm_contract::Scalar::Utf8("offer_id".into()),
            sdm_contract::Scalar::Utf8("product_id".into()),
        ])
    );
}
