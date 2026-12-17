// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keys of several columns (`docs/development/designs/composite-keys.md`):
//! a schema keeps them whole, keeps each link between them apart from its
//! links of one column, orders each such link's pairs as the referenced
//! key, checks the pairs' types, reads a link to one column of such a key
//! as the whole key where it can, and folds both only for a run. A link of
//! pairs the caller gives is kept, in assembly and in each link edit, or
//! refused where it does not join; one the source declares is dropped with
//! a warning instead.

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

#[test]
fn a_table_holding_every_column_of_a_key_of_two_is_linked_to_it_by_name() {
    assert_eq!(fold::links_by_name(&shop(Dtype::Int)), vec![composite()]);
    // Two tables keyed by the same columns do not refer to each other.
    let mut tables = shop(Dtype::Int);
    tables[1].primary_key = vec!["offer_id".into(), "product_id".into()];
    assert!(fold::links_by_name(&tables).is_empty());
}

#[test]
fn a_link_to_one_column_of_the_key_is_read_as_the_whole_key() {
    let tables = shop(Dtype::Int);
    let (whole, said) = fold::whole_key(
        &tables,
        &[at("lines", "offer_id"), at("offers", "offer_id")],
    )
    .unwrap();
    assert_eq!(whole, composite());
    assert_eq!(said.sentence, Sentence::CompositeLinkWhole);
    // A table missing the other column of the key links to the values.
    let mut lacking = tables.clone();
    lacking[1].columns.retain(|c| c.name != "product_id");
    assert!(
        fold::whole_key(
            &lacking,
            &[at("lines", "offer_id"), at("offers", "offer_id")]
        )
        .is_none()
    );
}

#[test]
fn assembling_keeps_the_link_apart_and_says_it_once() {
    let assembled = assemble::assemble_frames(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::Int),
            links: Vec::new(),
        },
        vec![Default::default(), Default::default()],
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
    .unwrap();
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
fn explicitly_empty_relationships_suppress_compound_name_inference() {
    let assemble = |declared, given| {
        assemble::assemble_frames(
            SourceDescription {
                inference: None,
                tables: shop(Dtype::Int),
                links: declared,
            },
            vec![Default::default(), Default::default()],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            Some(given),
        )
        .unwrap()
        .description
    };
    let empty = assemble(vec![], &[]);
    assert!(empty.links.is_empty());
    assert!(fold::composite_links(empty.inference.as_ref()).is_empty());

    // Explicit scalar relationships cannot express an authoritative
    // compound declaration, so it retains the existing catalog contract.
    let declared = assemble::assemble_converted(
        SourceDescription {
            inference: None,
            tables: shop(Dtype::Int),
            links: vec![composite()],
        },
        vec![Default::default(), Default::default()],
        &BTreeMap::new(),
        &BTreeMap::new(),
        Some(&[]),
    )
    .unwrap()
    .description;
    assert_eq!(
        fold::composite_links(declared.inference.as_ref()),
        [composite()]
    );

    // A deliberate link to one part still translates to the complete key.
    let named = vec![vec![at("lines", "offer_id"), at("offers", "offer_id")]];
    let whole = assemble(vec![], &named);
    assert_eq!(
        fold::composite_links(whole.inference.as_ref()),
        [composite()]
    );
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
    // The graph a query is resolved against, built from the schema a host
    // holds, folds alike.
    let held = sdm_schema::held::held(&description, &Default::default(), &BTreeMap::new());
    let graph = sdm_schema::graph::folded(&sdm_schema::graph::from_held(&held).unwrap());
    assert_eq!(graph.tables[0].key, std::slice::from_ref(&name));
    assert!(graph.tables[1].column(&name).is_some());
    assert_eq!(graph.links.len(), 1);
    assert_eq!(
        graph.links[0].single(),
        Some((name.as_str(), name.as_str()))
    );
    assert_eq!(
        (
            graph.links[0].child.as_str(),
            graph.links[0].parent.as_str()
        ),
        ("lines", "offers")
    );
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
