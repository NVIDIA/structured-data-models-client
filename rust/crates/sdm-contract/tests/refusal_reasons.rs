// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A refusal's reason: the four values as decided, the sentences that
//! carry one, and where it travels on an error, apart from the internal
//! tag `fields.reason`.

use std::collections::BTreeMap;

use sdm_contract::{CoreError, Detail, RefusalReason, Sentence};
use serde_json::json;

/// Each reason is written on the wire as decided, and reads back.
///
/// Assumptions:
/// - The four names are the owner's: `unknown_value`,
///   `too_many_combinations`, `not_enough_history`, `unsupported_theme`.
#[test]
fn each_reason_is_written_as_decided() {
    for (reason, name) in [
        (RefusalReason::UnknownValue, "unknown_value"),
        (RefusalReason::TooManyCombinations, "too_many_combinations"),
        (RefusalReason::NotEnoughHistory, "not_enough_history"),
        (RefusalReason::UnsupportedTheme, "unsupported_theme"),
    ] {
        assert_eq!(serde_json::to_value(reason).unwrap(), json!(name));
        assert_eq!(
            serde_json::from_value::<RefusalReason>(json!(name)).unwrap(),
            reason
        );
    }
}

/// Only these sentences carry a reason: IDs and values not in
/// the data, the anchors the data has no history for, the link prediction
/// no released model serves, and a request for more groups than
/// `max_groups`.
///
/// Assumptions:
/// - The narrow mapping the owner chose; the group cap's two refusals are
///   the only ones that carry `too_many_combinations`.
/// - A refusal of a query part by a rule or a query code takes its reason
///   from its site, not its sentence, so none of those sentences is here.
#[test]
fn the_sentences_that_carry_a_reason_are_the_decided_ones() {
    use RefusalReason::{NotEnoughHistory, TooManyCombinations, UnknownValue, UnsupportedTheme};
    let carried: BTreeMap<&str, RefusalReason> = Sentence::ALL
        .iter()
        .filter_map(|s| s.reason().map(|reason| (s.as_str(), reason)))
        .collect();
    assert_eq!(
        carried,
        BTreeMap::from([
            ("anchor_before_data", NotEnoughHistory),
            ("anchor_too_late", NotEnoughHistory),
            ("anchor_too_late_several", NotEnoughHistory),
            ("context_before_data_refused", NotEnoughHistory),
            ("no_entity_at_anchor", NotEnoughHistory),
            ("no_entity_at_anchor_later", NotEnoughHistory),
            ("not_in_table", UnknownValue),
            ("temporal_link_unserved", UnsupportedTheme),
            ("too_many_groups", TooManyCombinations),
            ("too_many_groups_one", TooManyCombinations),
            ("unknown_filter_value", UnknownValue),
            ("unknown_filter_value_with_matches", UnknownValue),
            ("values_absent", UnknownValue),
            ("values_absent_near", UnknownValue),
        ])
    );
}

/// A refusal carries its sentence's reason as a member of its own, beside
/// its fields, and the internal tag its site writes in `fields.reason`
/// stays as written.
///
/// Assumptions:
/// - `not_in_table` carries `unknown_value`; its site tags it
///   `not_in_table`.
#[test]
fn a_refusal_carries_its_sentence_s_reason_beside_its_fields() {
    let error = CoreError::new(Sentence::NotInTable, "m")
        .with_field("reason", Detail::text("not_in_table"));

    let wire = serde_json::to_value(&error).unwrap();

    assert_eq!(error.refusal_reason, Some(RefusalReason::UnknownValue));
    assert_eq!(wire["refusal_reason"], json!("unknown_value"));
    assert_eq!(
        wire["fields"]["reason"],
        json!({"t": "utf8", "v": "not_in_table"})
    );
    assert_eq!(serde_json::from_value::<CoreError>(wire).unwrap(), error);
}

/// An error no reason fits writes no `refusal_reason`, and an error
/// written without one reads as having none.
///
/// Assumptions:
/// - `context_too_restrictive` fits no reason.
#[test]
fn an_error_no_reason_fits_writes_none_and_reads_none() {
    let error = CoreError::new(Sentence::ContextTooRestrictive, "m");

    let wire = serde_json::to_value(&error).unwrap();

    assert_eq!(error.refusal_reason, None);
    assert!(wire.get("refusal_reason").is_none(), "{wire}");
    let read: CoreError = serde_json::from_value(wire).unwrap();
    assert_eq!(read.refusal_reason, None);
}

/// A refusal said another way takes the new sentence's reason, as it takes
/// its rule.
///
/// Assumptions:
/// - `context_too_restrictive` has no reason and `no_entity_at_anchor`
///   has `not_enough_history`; both are `INVALID_REQUEST`.
#[test]
fn a_refusal_said_another_way_takes_that_sentence_s_reason() {
    let said =
        CoreError::new(Sentence::ContextTooRestrictive, "m").saying(Sentence::NoEntityAtAnchor);

    assert_eq!(said.refusal_reason, Some(RefusalReason::NotEnoughHistory));
}

/// A refusal said of a forecast's step keeps its reason.
///
/// Assumptions:
/// - `anchor_before_data` carries `not_enough_history`.
#[test]
fn a_refusal_said_of_a_part_keeps_its_reason() {
    let error = CoreError::new(Sentence::AnchorBeforeData, "m").in_part(Sentence::PartForecastStep);

    assert_eq!(error.refusal_reason, Some(RefusalReason::NotEnoughHistory));
}
