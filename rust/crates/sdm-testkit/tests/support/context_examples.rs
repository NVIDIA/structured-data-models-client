// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The context examples of a materialized payload, as the tests read them.

use serde_json::Value;

/// Each context example of `materialized`'s payload, as `(entity, anchor,
/// label)`: the entity's cell as the payload writes it, the anchor's text
/// and the label's number.
pub fn context_examples(materialized: &Value) -> Vec<(Value, String, f64)> {
    let examples = &materialized["payload"]["context"]["instance_table"];
    let at = |name: &str| {
        examples["columns"]
            .as_array()
            .unwrap()
            .iter()
            .position(|c| c == name)
            .unwrap()
    };
    let (entity, anchor, target) = (
        at("__kumo_entity_ref_0"),
        at("__kumo_anchor_time"),
        at("TARGET"),
    );
    examples["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            (
                row[entity].clone(),
                row[anchor].as_str().unwrap().to_owned(),
                row[target]["number"]
                    .as_str()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap(),
            )
        })
        .collect()
}
