// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit static outcomes over per-entity calendar or timestamp ranges.

use crate::{Scalar, data::AttachmentId, examples::ExampleSource};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaticRangeLabels {
    pub source: ExampleSource,
    pub input: AttachmentId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaticRangeCall {
    pub entity_table: String,
    pub event_table: String,
    pub amount_column: String,
    pub entity_product_key: String,
    pub event_product_key: String,
    pub event_time_column: String,
    pub start_column: String,
    pub end_column: String,
    pub bounds: RangeBounds,
    pub overlap: Overlap,
    /// Zone for calendar dates and timestamps without an offset.
    pub timezone: String,
    /// Inclusive limits of the caller's confirmed complete event history.
    pub observed_start: Scalar,
    pub observed_end: Scalar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RangeBounds {
    Both,
    Left,
    Right,
    Neither,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Overlap {
    Each,
    Reject,
}
