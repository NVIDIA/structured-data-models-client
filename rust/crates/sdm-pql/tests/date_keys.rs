// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A key of one date column marked a value: joins and `FOR EACH` read it as
//! any key, while the checks on keys read it, and the column linked to it,
//! as dates, as they did when such a key was folded into a hidden column.

use sdm_pql::ast::{self, JoinHop};
use sdm_pql::{Mode, Permits, Resolved, ValidatedQuery};

#[path = "fixtures/balances.rs"]
mod balances;
mod fixtures;
#[path = "fixtures/paths.rs"]
mod paths;
use fixtures::{Stated, key};
use paths::{Refusal, hop, join_of, with_values};

/// Training, as the default model permits.
fn training() -> (Mode, Permits) {
    (Mode::Training, Permits::default())
}

/// Inference, as the default model permits.
fn inference() -> (Mode, Permits) {
    (Mode::Inference, Permits::default())
}

/// Inference for a model that refuses filters on keys and references to
/// them.
fn strict() -> (Mode, Permits) {
    let permits = Permits {
        key_columns: false,
        ..Permits::default()
    };
    (Mode::Inference, permits)
}

/// What `text` resolves to against the balances' schema, its key marked a
/// value where `marked`: its warnings' codes where accepted, else its
/// errors'.
fn outcome(
    text: &str,
    marked: bool,
    profile: (Mode, Permits),
) -> Result<Vec<&'static str>, Vec<&'static str>> {
    let schema = balances::schema(marked);
    let resolved = paths::resolved_for(text, &schema, &schema, Vec::new(), &Stated::new(), profile);
    match resolved {
        Resolved::Accepted(validated) => Ok(validated
            .validation_response
            .warnings
            .iter()
            .map(|w| w.code)
            .collect()),
        Resolved::Refused(response) => Err(response.errors.iter().map(|e| e.code).collect()),
    }
}

/// `text`, accepted for training against the balances' schema, its key
/// marked a value where `marked`.
fn accepted(text: &str, marked: bool) -> ValidatedQuery {
    accepted_with(text, marked, Vec::new())
}

/// [`accepted`], the caller listing `candidates` as its routes.
fn accepted_with(text: &str, marked: bool, candidates: Vec<Vec<JoinHop>>) -> ValidatedQuery {
    let schema = balances::schema(marked);
    let routes = Stated { candidates };
    let resolved = paths::resolved(text, &schema, &schema, Vec::new(), &routes);
    paths::accepted(resolved, text)
}

/// What `text` is refused with for training against the balances' schema,
/// its key marked a value where `marked`, the caller listing `candidates`
/// as its routes.
fn refused_with(text: &str, marked: bool, candidates: Vec<Vec<JoinHop>>) -> Vec<Refusal> {
    let schema = balances::schema(marked);
    let mut routes = Stated::new();
    routes.candidates = candidates;
    paths::refusals(
        paths::resolved(text, &schema, &schema, Vec::new(), &routes),
        text,
    )
}

/// A filter on a key marked a value, or on the column linked to it, is a
/// filter on a date: a model that refuses filters on keys accepts it.
/// Unmarked, both are filters on keys, which it refuses.
///
/// Assumptions:
/// - The model refuses filters on key columns and references to keys.
#[test]
fn a_filter_on_a_date_key_or_its_link_is_on_a_date() {
    for text in [
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot \
         WHERE balances.snapshot > 2026-01-01",
        "PREDICT COUNT(events.* WHERE events.snapshot > 2026-01-01, 0, 30, days) \
         FOR EACH balances.snapshot",
    ] {
        assert_eq!(outcome(text, true, strict()), Ok(vec![]), "{text}");
        assert_eq!(
            outcome(text, false, strict()),
            Err(vec!["PQL_MODEL_NO_KEY_COLUMN_REFERENCE"]),
            "{text}"
        );
    }
}

/// The entity may predict a condition on its own key marked a value, as on
/// any date of its row. Unmarked, that is predicting the entity's key.
///
/// Assumptions:
/// - Balances are keyed by `snapshot`, the date compared.
#[test]
fn the_entity_may_predict_about_its_date_key() {
    let text = "PREDICT balances.snapshot > 2026-01-01 FOR EACH balances.snapshot";
    assert_eq!(outcome(text, true, training()), Ok(vec![]));
    assert_eq!(
        outcome(text, false, training()),
        Err(vec!["PQL_TARGET_IS_ENTITY_KEY"])
    );
}

/// A target comparing a key marked a value, or the column linked to it, is
/// read by a model that refuses keys as a date compared. Unmarked, both are
/// references to keys, which it refuses.
///
/// Assumptions:
/// - The model refuses filters on key columns and references to keys.
/// - Each event reaches one balance, by its `snapshot`.
#[test]
fn a_model_reads_a_date_key_in_the_target_as_a_date() {
    for text in [
        "PREDICT balances.snapshot > 2026-01-01 FOR EACH events.event_id",
        "PREDICT events.snapshot > 2026-01-01 FOR EACH events.event_id",
    ] {
        assert_eq!(outcome(text, true, strict()), Ok(vec![]), "{text}");
        assert_eq!(
            outcome(text, false, strict()),
            Err(vec!["PQL_MODEL_NO_KEY_COLUMN_REFERENCE"]),
            "{text}"
        );
    }
}

/// LIST_DISTINCT over a key marked a value, or over the column linked to
/// it, lists dates, with the warning any date's list gets. Unmarked, the
/// first is refused as a primary key, the second as a key pointing back at
/// the entity.
///
/// Assumptions:
/// - Balances link to accounts, events to balances; both are dated.
#[test]
fn list_distinct_of_a_date_key_or_its_link_lists_dates() {
    for (text, unmarked) in [
        (
            "PREDICT LIST_DISTINCT(balances.snapshot, 0, 30, days) RANK TOP 5 \
             FOR EACH accounts.account_id",
            "PQL_TARGET_AGGREGATION_ON_PRIMARY_KEY",
        ),
        (
            "PREDICT LIST_DISTINCT(events.snapshot, 0, 30, days) RANK TOP 5 \
             FOR EACH balances.snapshot",
            "PQL_TARGET_EMPTY",
        ),
    ] {
        assert_eq!(
            outcome(text, true, training()),
            Ok(vec!["PQL_TYPE_AGGREGATION_WANTS_CATEGORICAL"]),
            "{text}"
        );
        assert_eq!(
            outcome(text, false, training()),
            Err(vec![unmarked]),
            "{text}"
        );
    }
}

/// LIST_DISTINCT with no window over the column linked to a key marked a
/// value is a date's, refused for want of a window. Unmarked it is a
/// foreign key's, which needs none, and is refused as pointing back at the
/// entity instead.
///
/// Assumptions:
/// - Events are dated by `happened_at`.
#[test]
fn a_list_distinct_of_the_linked_date_needs_a_window() {
    let text = "PREDICT LIST_DISTINCT(events.snapshot) RANK TOP 5 FOR EACH balances.snapshot";
    assert_eq!(
        outcome(text, true, training()),
        Err(vec!["PQL_TIME_LIST_DISTINCT_NEEDS_RANGE_OR_FOREIGN_KEY"])
    );
    assert_eq!(
        outcome(text, false, training()),
        Err(vec![
            "PQL_TARGET_EMPTY",
            "PQL_TARGET_LIST_DISTINCT_NEEDS_TIME_RANGE",
            "PQL_TARGET_LIST_DISTINCT_TIME_COLUMNS"
        ])
    );
}

/// A key marked a value is a key to joins, as unmarked: `FOR EACH` names
/// it, and a path written over its link, or none, is one hop of real
/// columns.
///
/// Assumptions:
/// - `events.snapshot` is events' one link to balances.
#[test]
fn a_date_key_is_the_entity_and_its_hop_as_any_key() {
    for marked in [true, false] {
        for text in [
            "PREDICT COUNT(events.snapshot -> events.*, 0, 30, days) FOR EACH balances.snapshot",
            "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot",
        ] {
            let validated = accepted(text, marked);
            assert_eq!(validated.query.entity_key, key("balances.snapshot"));
            assert_eq!(
                join_of(&validated.query.target_ast),
                (
                    key("balances.snapshot"),
                    key("events.snapshot"),
                    vec![hop("balances.snapshot", "events.snapshot")],
                ),
                "{text}, marked {marked}"
            );
        }
    }
}

/// Over a link to a key marked a value, as unmarked, an event reaches one
/// balance, and a balance many events, which a column path cannot read.
///
/// Assumptions:
/// - Balances are keyed by `snapshot`; events by `event_id`.
#[test]
fn a_date_key_reaches_one_row_up_and_many_down_as_any_key() {
    for marked in [true, false] {
        let up = accepted(
            "PREDICT balances.balance > 1 FOR EACH events.event_id",
            marked,
        );
        let join = ast::target(&up.query.target_ast).unwrap();
        assert_eq!(
            join_of(&join).2,
            [hop("events.snapshot", "balances.snapshot")]
        );
        let down = refused_with(
            "PREDICT balances.snapshot -> events.snapshot -> events.amount > 1 \
             FOR EACH balances.snapshot",
            marked,
            Vec::new(),
        );
        assert_eq!(down.len(), 1, "{down:?}");
        assert_eq!(down[0].0, "PQL_JOIN_PATH_MANY_ROWS");
    }
}

/// With no link from events to accounts, the one route the caller finds
/// over a key marked a value is followed with no path written, as
/// unmarked: the same join as the path written, of real columns.
///
/// Assumptions:
/// - The route is the test's, as the caller would find it.
#[test]
fn a_route_over_a_date_key_is_followed_as_any() {
    let route = vec![
        hop("accounts.account_id", "balances.account_id"),
        hop("balances.snapshot", "events.snapshot"),
    ];
    let path = "balances.account_id -> balances.snapshot -> events.snapshot -> events.*";
    for marked in [true, false] {
        let followed = accepted_with(
            "PREDICT COUNT(events.*, 0, 30, days) FOR EACH accounts.account_id",
            marked,
            vec![route.clone()],
        );
        let written = accepted(
            &format!("PREDICT COUNT({path}, 0, 30, days) FOR EACH accounts.account_id"),
            marked,
        );
        assert_eq!(
            join_of(&followed.query.target_ast),
            join_of(&written.query.target_ast)
        );
        assert_eq!(join_of(&followed.query.target_ast).2, route);
    }
}

/// For each value of another column of a table keyed by a date, a route
/// leaves that table by its key marked a value, as unmarked.
///
/// Assumptions:
/// - The caller joined the table of `balances.account_id`'s values into the
///   schema and predicts for its values.
#[test]
fn a_value_s_route_leaves_by_the_date_key() {
    for marked in [true, false] {
        let schema = balances::schema(marked);
        let (joined, values) = with_values(&schema, "balances.account_id");
        let values_key = format!("{}.account_id", values.name);
        let text = "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.account_id";
        let resolved = paths::resolved(text, &schema, &joined, vec![values], &Stated::new());
        assert_eq!(
            join_of(&paths::accepted(resolved, text).query.target_ast).2,
            [
                hop(&values_key, "balances.account_id"),
                hop("balances.snapshot", "events.snapshot"),
            ]
        );
    }
}

/// What IDs written `ids` give for the entity, a key marked a value, and
/// unmarked, for inference.
fn named(ids: &str) -> [Result<Vec<&'static str>, Vec<&'static str>>; 2] {
    let text = format!("PREDICT balances.balance FOR balances.snapshot {ids}");
    [true, false].map(|marked| outcome(&text, marked, inference()))
}

/// A list of IDs of the entity, a key marked a value, may be text, as
/// before the key came as its own column. Unmarked, text is refused as the
/// date column's.
///
/// Assumptions:
/// - Entity IDs are named for inference.
/// - Balances are keyed by the date `snapshot`.
#[test]
fn a_list_of_ids_of_a_date_key_may_be_text() {
    assert_eq!(
        named("IN ('2024-01-02', '2024-01-04')"),
        [Ok(vec![]), Err(vec!["PQL_TYPE_ARRAY_ELEMENT_MISMATCH"])]
    );
}

/// One ID of the entity, a key marked a value, may be text, as before the
/// key came as its own column. Unmarked, text is refused as the date
/// column's.
///
/// Assumptions:
/// - Entity IDs are named for inference.
#[test]
fn one_id_of_a_date_key_may_be_text() {
    assert_eq!(
        named("= '2024-01-02'"),
        [Ok(vec![]), Err(vec!["PQL_TYPE_CONSTANT_MISMATCH"])]
    );
}

/// A list of IDs of the entity, a key marked a value, may be text beside
/// an entity filter, as before. Unmarked, text is refused as the date
/// column's.
///
/// Assumptions:
/// - Entity IDs are named for inference.
#[test]
fn ids_of_a_date_key_may_be_text_beside_a_filter() {
    assert_eq!(
        named("IN ('2024-01-02', '2024-01-04') WHERE balances.balance > 1"),
        [Ok(vec![]), Err(vec!["PQL_TYPE_ARRAY_ELEMENT_MISMATCH"])]
    );
}

/// IDs of the entity, a key marked a value, written as dates are refused,
/// as before the key came as its own column: its IDs are text. Unmarked,
/// they are a date column's, which accepts them.
///
/// Assumptions:
/// - Entity IDs are named for inference.
#[test]
fn ids_of_a_date_key_written_as_dates_are_refused() {
    for (ids, marked) in [
        (
            "IN (2024-01-02, 2024-01-04)",
            "PQL_TYPE_ARRAY_ELEMENT_MISMATCH",
        ),
        ("= 2024-01-02", "PQL_TYPE_CONSTANT_MISMATCH"),
    ] {
        assert_eq!(named(ids), [Err(vec![marked]), Ok(vec![])], "{ids}");
    }
}

/// A list of IDs of a key marked a value is read one way: text and dates
/// together are refused, as before the key came as its own column.
///
/// Assumptions:
/// - Entity IDs are named for inference.
#[test]
fn ids_of_a_date_key_mixing_text_and_dates_are_refused() {
    let text = "PREDICT balances.balance FOR balances.snapshot IN ('2024-01-02', 2024-01-04)";
    assert_eq!(
        outcome(text, true, inference()),
        Err(vec!["PQL_TYPE_ARRAY_ELEMENT_MISMATCH"])
    );
}

/// Text names IDs alone: a filter on a key marked a value, or on the column
/// linked to it, compares dates and refuses text, as before.
///
/// Assumptions:
/// - Balances are keyed by the date `snapshot`; events link to it.
#[test]
fn a_filter_on_a_date_key_still_refuses_text() {
    for text in [
        "PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot \
         WHERE balances.snapshot = '2024-01-02'",
        "PREDICT COUNT(events.* WHERE events.snapshot = '2024-01-02', 0, 30, days) \
         FOR EACH balances.snapshot",
    ] {
        assert_eq!(
            outcome(text, true, training()),
            Err(vec!["PQL_TYPE_CONSTANT_MISMATCH"]),
            "{text}"
        );
    }
}
