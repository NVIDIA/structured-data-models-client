// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sampling and label computation over Arrow tables.
//! This crate handles graph traversal, exact keys, row selection, index ordering,
//! random streams, text features and time arithmetic.
//! It contains no SQL or connector-specific dispatch.
//!
//! [`sample`] selects relational examples and neighbors; [`tabular`] selects
//! single-table rows.
//! [`frames`] prepares in-memory graphs, and [`time`] handles instants, civil
//! arithmetic, zones and supported text formats.

#![forbid(unsafe_code)]

pub mod fold;
pub mod frame_identity;
pub mod frame_labels;
pub mod frame_strings;
pub mod frames;
pub mod graph;
pub mod keys;
pub mod labels;
pub mod random;
pub mod sample;
pub mod time;
pub mod words;

use sdm_contract::{CoreError, Detail, RefusalReason, Sentence};

/// The rules not held yet that refuse a well-formed part of a query the
/// model does not serve: refused with the reason `unsupported_theme`. No
/// other rule has a reason.
const UNSUPPORTED_THEME: [&str; 8] = [
    "aggregation",
    "problem_type",
    "open_window",
    "on_date_through_link",
    "count_through_a_table_with_no_single_key",
    "link_prediction_lags",
    "link_labels_only",
    "ranking_labels",
];

/// The reason a refusal of `rule`, a rule not held yet, gives.
pub fn rule_reason(rule: &str) -> Option<RefusalReason> {
    UNSUPPORTED_THEME
        .contains(&rule)
        .then_some(RefusalReason::UnsupportedTheme)
}

/// The refusal of a `materialize` input that takes a rule this build does
/// not port yet, naming the rule, never a value or a name the input holds
///.
pub fn not_yet(rule: &'static str) -> CoreError {
    CoreError::new(
        Sentence::NotYetMaterialize,
        "materializing this request takes a rule this core does not hold yet",
    )
    .with_field("operation", Detail::text("materialize"))
    .with_field("rule", Detail::text(rule))
    .with_refusal_reason(rule_reason(rule))
}

/// In-memory single-table row selection.
pub mod tabular;

/// Sampled-index ordering for verified native producer profiles.
pub mod index_sort;
