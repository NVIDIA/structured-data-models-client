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

    /// The event rows a target window filters when its route, `hops`,
    /// counts another table's rows. Otherwise filter the aggregated table.
    fn window_rows(&self, _hops: &[JoinHop]) -> Option<String> {
        None
    }

    /// The most links a route follows, which a refusal names.
    fn most_links(&self) -> usize;
}
