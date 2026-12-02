// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The list of unsupported queries is whole: every code the model stages
//! can emit is listed once, and every listed code is still emitted.

use std::collections::BTreeSet;

use sdm_core::profiles::{Code, Stage, UNSUPPORTED};

/// A source, by its path under `rust/crates`.
macro_rules! source {
    ($path:literal) => {
        ($path, include_str!(concat!("../../", $path)))
    };
}

/// Every `codes::NAME` a source names, as the code it stands for.
fn codes_named(text: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut rest = text;
    while let Some(at) = rest.find("codes::") {
        rest = &rest[at + "codes::".len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_')
            .collect();
        if !name.is_empty() {
            found.insert(format!("PQL_{name}"));
        }
    }
    found
}

fn pql_codes(stages: &[Stage]) -> Vec<&'static str> {
    UNSUPPORTED
        .iter()
        .filter(|u| stages.contains(&u.stage))
        .filter_map(|u| match u.code {
            Code::Pql(code) => Some(code),
            _ => None,
        })
        .collect()
}

/// The sources of the stages that refuse a query for what it asks.
const MODEL_STAGES: [(&str, &str); 2] = [
    source!("sdm-pql/src/validator/model.rs"),
    source!("sdm-core/src/profiles.rs"),
];

/// The sources a listed refusal may be made in.
const EMITTERS: [(&str, &str); 11] = [
    source!("sdm-pql/src/validator/model.rs"),
    source!("sdm-pql/src/validator/predictive_query.rs"),
    source!("sdm-pql/src/validator/time_range.rs"),
    source!("sdm-pql/src/validator/type_validator.rs"),
    source!("sdm-core/src/profiles.rs"),
    source!("sdm-core/src/pql.rs"),
    source!("sdm-core/src/ranking.rs"),
    source!("sdm-core/src/materialize.rs"),
    source!("sdm-core/src/materialize/label_query.rs"),
    source!("sdm-request/src/options.rs"),
    source!("sdm-request/src/predict.rs"),
];

#[test]
fn every_rule_has_one_entry_in_stage_order() {
    let rules: BTreeSet<_> = UNSUPPORTED.iter().map(|u| u.rule).collect();
    assert_eq!(rules.len(), UNSUPPORTED.len(), "a rule is listed twice");
    for u in UNSUPPORTED {
        assert_eq!(u.rule.entry(), u);
    }
    assert!(
        UNSUPPORTED.windows(2).all(|w| w[0].stage <= w[1].stage),
        "the list is not in the order of its stages"
    );
}

#[test]
fn every_core_code_is_listed_once() {
    let mut seen = BTreeSet::new();
    for u in UNSUPPORTED {
        if u.stage == Stage::Host {
            continue;
        }
        assert!(seen.insert(u.code), "{:?} is listed twice", u.code);
    }
}

#[test]
fn every_code_the_model_stages_emit_is_listed() {
    let listed: BTreeSet<&str> = pql_codes(&[Stage::Parsed, Stage::Validator, Stage::Capability])
        .into_iter()
        .collect();
    for (path, text) in MODEL_STAGES {
        for code in codes_named(text) {
            assert!(
                listed.contains(code.as_str()),
                "{path} emits {code}, which is not listed"
            );
        }
    }
    // A model code defined and never listed is dead, or missing here.
    let (_, defined) = source!("sdm-pql/src/codes.rs");
    for code in defined
        .split('"')
        .skip(1)
        .step_by(2)
        .filter(|c| c.starts_with("PQL_"))
    {
        if code.starts_with("PQL_MODEL_") {
            assert!(
                listed.contains(code),
                "{code} is a model code and not listed"
            );
        }
    }
}

#[test]
fn every_listed_code_is_still_emitted() {
    let emitters: String = EMITTERS.iter().map(|(_, text)| *text).collect();
    let emitted = codes_named(&emitters);
    for u in UNSUPPORTED {
        let made = match u.code {
            Code::Host(_) => continue,
            Code::Pql(code) => emitted.contains(code),
            Code::Refusal(sentence) => emitters.contains(&format!("Sentence::{sentence:?}")),
            Code::NotYet(rule) => emitters.contains(&format!("not_yet(\"{rule}\")")),
        };
        assert!(made, "{:?} is listed and no longer emitted", u.rule);
    }
}

#[test]
fn every_rule_has_its_own_name_and_a_gathered_refusal_is_named_by_its_code() {
    let names: BTreeSet<&str> = UNSUPPORTED.iter().map(|u| u.rule.name()).collect();
    assert_eq!(names.len(), UNSUPPORTED.len(), "two rules share a name");
    for u in UNSUPPORTED {
        if let Code::NotYet(code) = u.code {
            assert_eq!(u.rule.name(), code);
        }
    }
}

#[test]
fn no_refusal_tells_the_caller_to_train_a_new_model() {
    for u in UNSUPPORTED {
        if let Some(instead) = u.instead {
            assert!(!instead.contains("train"), "{:?}: {instead}", u.rule);
        }
    }
    for (path, text) in EMITTERS {
        assert!(
            !text.contains("train a new model"),
            "{path} says to train a new model"
        );
        assert!(
            !text.contains("train a \\\n"),
            "{path} says to train a new model"
        );
    }
}
