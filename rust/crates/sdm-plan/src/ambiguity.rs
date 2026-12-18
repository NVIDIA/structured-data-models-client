// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parallel relationships need a choice even when one reaches more rows.

use std::collections::BTreeSet;

use sdm_contract::names;
use sdm_contract::plan::JoinPath;

pub(super) fn refusal(paths: &[JoinPath]) -> Option<String> {
    let shortest = paths.iter().map(JoinPath::steps_len).min()?;
    let candidates: Vec<_> = paths.iter().filter(|p| p.steps_len() == shortest).collect();
    for (at, left) in candidates.iter().enumerate() {
        for right in &candidates[at + 1..] {
            if left.tables() != right.tables() || left.up() != right.up() {
                continue;
            }
            for (a, b) in left.steps.iter().zip(&right.steps) {
                if a.link == b.link {
                    continue;
                }
                let choices: BTreeSet<_> = candidates
                    .iter()
                    .flat_map(|p| &p.steps)
                    .filter(|s| s.link.child == a.link.child && s.link.parent == a.link.parent)
                    .map(|s| names::shown(&super::order::column_text(&s.link)))
                    .collect();
                let choices: Vec<_> = choices
                    .iter()
                    .map(|column| format!("via=['{column}']"))
                    .collect();
                return Some(format!(
                    "Multiple relationships join '{}' to '{}'. Choose one for this query with {}.",
                    names::shown_table(&a.link.child),
                    names::shown_table(&a.link.parent),
                    choices.join(" or "),
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdm_contract::graph::GraphLink;

    fn path(columns: &[(&str, &str, &str)]) -> JoinPath {
        JoinPath::new(
            columns[0].0,
            columns.last().unwrap().2,
            columns
                .iter()
                .map(|(child, column, parent)| GraphLink::one(*child, *column, *parent, "id"))
                .collect(),
            vec![true; columns.len()],
            &|_| false,
        )
    }

    #[test]
    fn parallel_choices_apply_inside_paths_but_not_to_other_routes() {
        let order = path(&[
            ("sales", "ordered", "dates"),
            ("dates", "region", "regions"),
        ]);
        let ship = path(&[
            ("sales", "shipped", "dates"),
            ("dates", "region", "regions"),
        ]);
        let refusal = refusal(&[order.clone(), ship]).unwrap();
        assert!(refusal.contains("via=['sales.ordered']"));
        assert!(refusal.contains("via=['sales.shipped']"));
        let store = path(&[
            ("sales", "store", "stores"),
            ("stores", "region", "regions"),
        ]);
        assert!(super::refusal(&[order.clone(), store]).is_none());
        let direct = path(&[("sales", "region", "regions")]);
        assert!(super::refusal(&[direct, order]).is_none());
    }
}
