// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the caller's route search finds between a query's tables; the
//! validator never searches the schema itself (`data-model-design.md`, 2.5).

use crate::ast::JoinHop;

/// The routes between a query's tables, as the caller finds them.
pub trait Routes {
    /// The routes the caller's search finds from `home` to `table`, each as
    /// its hops from `home`'s side; read only to list them in a refusal.
    fn candidates(&self, home: &str, table: &str) -> Vec<Vec<JoinHop>>;

    /// The most links a route follows, which a refusal names.
    fn most_links(&self) -> usize;
}
