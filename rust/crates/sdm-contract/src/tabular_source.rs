// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rows for a Tabular request, sampled where its single table is held.
use crate::data::{AttachmentId, ProviderChoice};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TabularSource {
    pub provider: ProviderChoice,
    /// A bytes attachment of the held schema as JSON.
    pub schema: AttachmentId,
    /// A bytes attachment of a [`TabularSourceCall`] as JSON.
    pub input: AttachmentId,
    /// Arrow rows: one column of the entities to score, or the ids of
    /// supplied rows, a column for each type they are of.
    pub scored: Option<AttachmentId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TabularSourceCall {
    pub query: String,
    /// The caller supplies the rows to score, which the table need not hold.
    #[serde(default)]
    pub supplied: bool,
    pub num_context_samples: Option<u64>,
}

/// The rows of a request, or the scored keys the table cannot answer for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TabularSourceRows {
    /// Positions of the entities asked for that no row holds.
    Missing { positions: Vec<u64> },
    /// Positions of the scored keys that more than one row holds.
    Repeated { positions: Vec<u64> },
    Rows {
        /// Arrow rows with a known target, none of them scored.
        context: AttachmentId,
        /// Arrow rows of the entities asked for, in the order asked.
        scored: Option<AttachmentId>,
        /// How many rows could be context.
        population: u64,
        /// The context size decided, at most `population`.
        wanted: u64,
        reduced: bool,
        /// The default size, not the caller's, reduced the context.
        default_reduction: bool,
    },
}
