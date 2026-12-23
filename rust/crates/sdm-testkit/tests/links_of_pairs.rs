// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A link of several columns set by an edit as pairs, run on DuckDB: it
//! reaches the run as the same link the catalog declares, and one that does
//! not join is refused when it is set.

use std::path::PathBuf;

use sdm_testkit::bases;
use sdm_testkit::case::{self, Case, Name};
use sdm_testkit::host::{self, Answer, Observed};

fn repository() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn bases() -> bases::Bases {
    bases::load(&repository().join("contract/bases.yaml")).unwrap()
}

/// `users` keyed by `(user_id, region)`, each order naming its user by
/// both, the catalog declaring that foreign key.
fn catalog() -> Case {
    let path = repository().join("contract/cases/s1/rule.composite-foreign-key-declared.json");
    case::load(&[path]).unwrap().remove(0).case
}

/// [`catalog`] with no foreign key in the catalog, and an edit setting the
/// relationships to the one link of `pairs`, each an order's column and the
/// user's column it names.
fn declared(pairs: &[(&str, &str)]) -> Case {
    let mut given = catalog();
    let declaration = ", FOREIGN KEY (user_id, region) REFERENCES users (user_id, region)";
    let setup = given.input.setup.as_mut().unwrap();
    assert_eq!(setup.iter().filter(|s| s.contains(declaration)).count(), 1);
    for statement in setup.iter_mut() {
        *statement = statement.replace(declaration, "");
    }
    let name = |text: &str| Name(text.to_owned());
    given.input.edits = Some(vec![case::Edit::SetRelationships {
        relationships: vec![case::Relationship {
            source_table: name("orders"),
            target_table: name("users"),
            columns: pairs.iter().map(|(s, t)| (name(s), name(t))).collect(),
        }],
    }]);
    given
}

/// The model input `observed` materialized.
fn payload(observed: &Observed) -> &serde_json::Value {
    &observed.materialized.as_ref().expect("materialized")["payload"]
}

/// A link of pairs set by an edit runs as the same link the catalog
/// declares: the model input is the same, and orders reach their users.
///
/// Assumptions:
/// - The catalog declares the foreign key in one run and nothing in the
///   other, where the edit gives the pairs in the other order than the
///   key's.
/// - The query is the case's own: each user's orders in 30 days.
#[test]
fn a_link_of_pairs_set_by_an_edit_runs_as_the_catalog_s() {
    let bases = bases();
    let declared_by_catalog = host::run(&catalog(), &bases).unwrap();
    let set = host::run(
        &declared(&[("region", "region"), ("user_id", "user_id")]),
        &bases,
    )
    .unwrap();
    for observed in [&declared_by_catalog, &set] {
        assert_eq!(
            observed.answer.outcome().0,
            "success",
            "{:?}",
            observed.answer
        );
    }
    assert_eq!(payload(&set), payload(&declared_by_catalog));
    let relationships = payload(&set)["schema"]["relationships"].as_array().unwrap();
    assert!(
        relationships
            .iter()
            .any(|r| r["source_table"] == "orders" && r["target_table"] == "users"),
        "{relationships:?}"
    );
}

/// A link of pairs set by an edit that points at other columns than the
/// target's key is refused when it is set, naming the link.
///
/// Assumptions:
/// - As [`a_link_of_pairs_set_by_an_edit_runs_as_the_catalog_s`], the pairs
///   naming `users.age` in place of `users.region`.
#[test]
fn a_link_of_pairs_set_by_an_edit_that_does_not_join_is_refused() {
    let observed = host::run(
        &declared(&[("user_id", "user_id"), ("region", "age")]),
        &bases(),
    )
    .unwrap();
    let Answer::Error { code, fields, .. } = &observed.answer else {
        panic!("not refused: {:?}", observed.answer)
    };
    assert_eq!(code, "INVALID_REQUEST");
    assert_eq!(
        (fields["reason"].as_str(), fields["link"].as_str()),
        (
            "not_the_key",
            "orders (user_id, region) -> users (user_id, age)"
        )
    );
    assert_eq!(observed.operations, ["describe_source", "edit_schema"]);
}
