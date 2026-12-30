// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A warning's words, as a host fills its sentence's template.

use sdm_contract::{Sentence, wording};
use serde_json::Value;

/// `sentence`'s template filled with `fields`, a warning's as the run gave
/// them: each `{name}` as the field's text, each `{name:,}` a whole number
/// with its thousands grouped. Any other placeholder is no test's here.
pub fn said(sentence: Sentence, fields: &Value) -> String {
    let template = wording::template(sentence).text;
    let mut out = String::new();
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let close = rest[open..].find('}').unwrap() + open;
        let placeholder = &rest[open + 1..close];
        let (name, grouped) = match placeholder.strip_suffix(":,") {
            Some(name) => (name, true),
            None => (placeholder, false),
        };
        assert!(
            name.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
            "{{{placeholder}}}"
        );
        let text = fields[name]["v"].as_str().unwrap();
        out.push_str(&if grouped {
            thousands(text)
        } else {
            text.to_owned()
        });
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

/// `digits` with a comma between each three, from the right.
fn thousands(digits: &str) -> String {
    let mut out = String::new();
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}
