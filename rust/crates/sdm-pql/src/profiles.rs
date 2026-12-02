// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What resolution needs of a profile: the mode, and what the model
//! validator permits while it resolves. The other capabilities are asked by
//! `sdm-core` of the resolved query.

/// Whether a query defines a task or asks one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Training,
    Inference,
}

/// What the model validator lets a query ask in inference: each `true`
/// permits what its rule refuses. Training asks none of these rules.
///
/// The default is a pretrained model's: a filter may compare a key column
/// or a time column (`key_columns_in_filters` and
/// `timestamp_columns_in_filters`), and every other rule refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Permits {
    pub key_columns: bool,
    pub timestamp_columns: bool,
    /// `PQL_MODEL_NO_STATIC_MULTILABEL`.
    pub static_multilabel: bool,
    /// `PQL_MODEL_NO_MULTILABEL`.
    pub multilabel: bool,
    /// `PQL_MODEL_NO_STATIC_LINK_PREDICTION`.
    pub static_link_prediction: bool,
    /// `PQL_MODEL_NO_IMPLICIT_JOIN`.
    pub implicit_joins: bool,
    /// `PQL_MODEL_NO_STRING_COMPARISON`.
    pub text_order: bool,
    /// `PQL_MODEL_UNSUPPORTED_COLUMN_OPERATION`.
    pub any_column_in_filters: bool,
    /// `PQL_MODEL_UNSUPPORTED_AGGREGATION`.
    pub first_last_count_distinct: bool,
    /// `PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN`.
    pub non_numeric_aggregation: bool,
    /// `PQL_MODEL_AGGREGATION_NEEDS_FOREIGN_KEY`.
    pub list_distinct_anywhere: bool,
    /// `PQL_MODEL_NO_NESTED_AGGREGATION`.
    pub nested_aggregation: bool,
    /// `PQL_MODEL_NO_KEY_COLUMN_REFERENCE`.
    pub key_references: bool,
    /// `PQL_MODEL_ENTITY_ID_LIST_TOO_LONG`.
    pub long_entity_lists: bool,
}

impl Default for Permits {
    fn default() -> Self {
        Permits {
            key_columns: true,
            timestamp_columns: true,
            static_multilabel: false,
            multilabel: false,
            static_link_prediction: false,
            implicit_joins: false,
            text_order: false,
            any_column_in_filters: false,
            first_last_count_distinct: false,
            non_numeric_aggregation: false,
            list_distinct_anywhere: false,
            nested_aggregation: false,
            key_references: false,
            long_entity_lists: false,
        }
    }
}
