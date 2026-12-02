// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profiles and model capability checks.
//!
//! A profile is a mode and a set of capabilities: the mode is what a query
//! means, the capabilities are what a model will answer, and a capability
//! only ever refuses. The capability checks run on top of a validated query,
//! through the features the PQL adapter reads off it, so they stay the same
//! whatever the parser behind the adapter is.

use std::collections::BTreeSet;

pub mod unsupported;
pub use unsupported::{Answer, Code, Rule, Stage, UNSUPPORTED, Unsupported};

use sdm_contract::ops::{Capability, PqlDiagnostic, ProfileName, ProfileSpec, Severity, Span};

/// Whether a query defines a task or asks one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Training,
    Inference,
}

/// What a model can answer. Every capability defaults to permitting.
///
/// The fields after `timestamp_columns_in_filters` are the query
/// validator's rules for a pretrained model, each `true` permitting what
/// its rule refuses. They are not on the wire: every named inference
/// profile refuses them all ([`Capabilities::pretrained`]), and a host
/// cannot set them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    /// How diagnostics name the model.
    pub model: String,
    pub relationships: bool,
    pub multiple_tables: bool,
    pub temporal: bool,
    pub static_: bool,
    pub entity_filters: bool,
    pub counterfactuals: bool,
    pub derived_targets: bool,
    pub link_prediction: bool,
    pub forecasting: bool,
    pub key_columns_in_filters: bool,
    pub timestamp_columns_in_filters: bool,
    pub static_multilabel: bool,
    pub multilabel: bool,
    pub static_link_prediction: bool,
    pub implicit_joins: bool,
    pub text_order: bool,
    pub any_column_in_filters: bool,
    pub first_last_count_distinct: bool,
    pub non_numeric_aggregation: bool,
    pub list_distinct_anywhere: bool,
    pub nested_aggregation: bool,
    pub key_references: bool,
    pub long_entity_lists: bool,
}

impl Capabilities {
    fn permitting(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            relationships: true,
            multiple_tables: true,
            temporal: true,
            static_: true,
            entity_filters: true,
            counterfactuals: true,
            derived_targets: true,
            link_prediction: true,
            forecasting: true,
            key_columns_in_filters: true,
            timestamp_columns_in_filters: true,
            static_multilabel: true,
            multilabel: true,
            static_link_prediction: true,
            implicit_joins: true,
            text_order: true,
            any_column_in_filters: true,
            first_last_count_distinct: true,
            non_numeric_aggregation: true,
            list_distinct_anywhere: true,
            nested_aggregation: true,
            key_references: true,
            long_entity_lists: true,
        }
    }

    /// A pretrained model's: every capability permitting, and every rule
    /// of the query validator refusing.
    fn pretrained(model: &str) -> Self {
        Self {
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
            ..Self::permitting(model)
        }
    }

    fn flag(&mut self, capability: Capability) -> &mut bool {
        match capability {
            Capability::Relationships => &mut self.relationships,
            Capability::MultipleTables => &mut self.multiple_tables,
            Capability::Temporal => &mut self.temporal,
            Capability::Static => &mut self.static_,
            Capability::EntityFilters => &mut self.entity_filters,
            Capability::Counterfactuals => &mut self.counterfactuals,
            Capability::DerivedTargets => &mut self.derived_targets,
            Capability::LinkPrediction => &mut self.link_prediction,
            Capability::Forecasting => &mut self.forecasting,
            Capability::KeyColumnsInFilters => &mut self.key_columns_in_filters,
            Capability::TimestampColumnsInFilters => &mut self.timestamp_columns_in_filters,
        }
    }
}

/// A mode and a set of capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    pub mode: Mode,
    pub capabilities: Capabilities,
}

impl Profile {
    /// One of the named profiles.
    pub fn named(name: ProfileName) -> Self {
        let inference = |capabilities| Profile {
            mode: Mode::Inference,
            capabilities,
        };
        match name {
            ProfileName::FineTuning => Profile {
                mode: Mode::Training,
                capabilities: Capabilities::permitting("fine-tuning"),
            },
            ProfileName::Relational => inference(Capabilities::pretrained("a relational model")),
            ProfileName::Tabular => inference(Capabilities {
                relationships: false,
                multiple_tables: false,
                temporal: false,
                entity_filters: false,
                counterfactuals: false,
                derived_targets: false,
                link_prediction: false,
                forecasting: false,
                ..Capabilities::pretrained("a tabular model")
            }),
            ProfileName::Timeseries => inference(Capabilities {
                relationships: false,
                multiple_tables: false,
                static_: false,
                link_prediction: false,
                ..Capabilities::pretrained("a time-series model")
            }),
            ProfileName::Anomaly => inference(Capabilities {
                relationships: false,
                multiple_tables: false,
                temporal: false,
                link_prediction: false,
                forecasting: false,
                ..Capabilities::pretrained("an anomaly-detection model")
            }),
        }
    }

    /// The profile a request names: the named profile, naming `model` in
    /// diagnostics if given, with each listed capability set as given.
    pub fn resolve(spec: &ProfileSpec) -> Self {
        let mut profile = Self::named(spec.name);
        if let Some(model) = &spec.model {
            profile.capabilities.model.clone_from(model);
        }
        for (capability, allowed) in &spec.capabilities {
            *profile.capabilities.flag(*capability) = *allowed;
        }
        profile
    }
}

/// What a validated query needs of a model, as the PQL adapter reads it off
/// the query.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QueryFeatures {
    /// Every table the query reads.
    pub tables: BTreeSet<String>,
    /// The table of the entities predicted for.
    pub entity_table: String,
    /// Whether resolution followed a foreign key.
    pub follows_foreign_key: bool,
    /// Whether the target carries a time range.
    pub temporal_target: bool,
    /// Whether the target is computed rather than a stored column.
    pub derived_target: bool,
    pub entity_filter: bool,
    /// Whether the query has an `ASSUMING` clause.
    pub counterfactual: bool,
    /// Whether the target is a `LIST_DISTINCT` over a foreign key.
    pub ranks_foreign_key: bool,
    pub num_forecasts: u32,
    /// Where the target is in the query text.
    pub target_span: Option<Span>,
}

/// The codes of the capability refusals.
pub mod codes {
    pub const MODEL_SINGLE_TABLE_ONLY: &str = "PQL_MODEL_SINGLE_TABLE_ONLY";
    pub const MODEL_NO_RELATIONSHIPS: &str = "PQL_MODEL_NO_RELATIONSHIPS";
    pub const MODEL_NO_TEMPORAL_TARGET: &str = "PQL_MODEL_NO_TEMPORAL_TARGET";
    pub const MODEL_NO_STATIC_TARGET: &str = "PQL_MODEL_NO_STATIC_TARGET";
    pub const MODEL_NO_DERIVED_TARGET: &str = "PQL_MODEL_NO_DERIVED_TARGET";
    pub const MODEL_NO_ENTITY_FILTER: &str = "PQL_MODEL_NO_ENTITY_FILTER";
    pub const MODEL_NO_COUNTERFACTUAL: &str = "PQL_MODEL_NO_COUNTERFACTUAL";
    pub const MODEL_CANNOT_RANK_FOREIGN_KEY: &str = "PQL_MODEL_CANNOT_RANK_FOREIGN_KEY";
    pub const MODEL_NO_FORECASTING: &str = "PQL_MODEL_NO_FORECASTING";
}

/// `'a'`, `'a' and 'b'`, `'a', 'b' and 'c'`.
fn and_list(names: &[&String]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
    match quoted.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// What a model refuses before a query is resolved: a target with a time
/// range, when the model predicts values as they stand. No schema makes such
/// a query answerable, so this is asked first, before resolution can fail
/// for a reason that hides it (`check_parsed_capabilities` in the
/// reference's `validator/capability.py`).
pub fn check_parsed_capabilities(temporal_target: bool, profile: &Profile) -> Vec<PqlDiagnostic> {
    let can = &profile.capabilities;
    let model = &can.model;
    if temporal_target && !can.temporal {
        return vec![PqlDiagnostic {
            code: codes::MODEL_NO_TEMPORAL_TARGET.to_owned(),
            message: format!(
                "The target carries a time range, and {model} predicts a value as it stands. No \
                 schema makes this answerable by {model}; ask for the column itself, or use a \
                 model that reads relationships."
            ),
            severity: Severity::Error,
            span: None,
            remedy: None,
        }];
    }
    Vec::new()
}

/// One refusal per capability the query needs and the profile lacks, in a
/// fixed order. The two filter capabilities are not asked here: resolution
/// consults them, as the reference's model validator does, and the adapter
/// passes them in.
pub fn check_capabilities(query: &QueryFeatures, profile: &Profile) -> Vec<PqlDiagnostic> {
    let can = &profile.capabilities;
    let model = &can.model;
    let entity = &query.entity_table;
    let mut out = Vec::new();
    let mut refuse = |code: &str, message: String| {
        out.push(PqlDiagnostic {
            code: code.to_owned(),
            message,
            severity: Severity::Error,
            span: query.target_span,
            remedy: None,
        });
    };
    if !can.multiple_tables && query.tables.len() > 1 {
        let others: Vec<&String> = query.tables.iter().filter(|t| *t != entity).collect();
        refuse(
            codes::MODEL_SINGLE_TABLE_ONLY,
            format!(
                "This query reads {} as well as '{entity}', and {model} predicts from one table. \
                 Move the columns into '{entity}', or use a model that reads relationships.",
                and_list(&others)
            ),
        );
    } else if !can.relationships && query.follows_foreign_key {
        refuse(
            codes::MODEL_NO_RELATIONSHIPS,
            format!("This query follows a foreign key, and {model} does not read relationships."),
        );
    }
    if query.temporal_target && !can.temporal {
        refuse(
            codes::MODEL_NO_TEMPORAL_TARGET,
            format!("The target carries a time range, and {model} predicts a value as it stands."),
        );
    }
    if !query.temporal_target && !can.static_ {
        refuse(
            codes::MODEL_NO_STATIC_TARGET,
            format!(
                "{model} predicts over a time range, and this target carries none. Add one, for \
                 example (0, 30, days)."
            ),
        );
    }
    if !can.derived_targets && query.derived_target {
        refuse(
            codes::MODEL_NO_DERIVED_TARGET,
            format!(
                "The target is computed from the table rather than stored in it, and {model} \
                 predicts a column as it stands. Add the derived value as a column of \
                 '{entity}' and predict that column."
            ),
        );
    }
    if !can.entity_filters && query.entity_filter {
        refuse(
            codes::MODEL_NO_ENTITY_FILTER,
            format!(
                "This query filters the entities it predicts for, and {model} scores the rows \
                 it is given. Filter the rows before constructing the query."
            ),
        );
    }
    if !can.counterfactuals && query.counterfactual {
        refuse(
            codes::MODEL_NO_COUNTERFACTUAL,
            format!(
                "This query asks what would happen under an ASSUMING clause, and {model} scores \
                 the rows it is given as they stand. Change the values in those rows instead."
            ),
        );
    }
    if !can.link_prediction && query.ranks_foreign_key {
        refuse(
            codes::MODEL_CANNOT_RANK_FOREIGN_KEY,
            format!("This query ranks a foreign key, and {model} does not do link prediction."),
        );
    }
    if !can.forecasting && query.num_forecasts > 1 {
        refuse(
            codes::MODEL_NO_FORECASTING,
            format!(
                "This query asks for {} timeframes, and {model} does not forecast.",
                query.num_forecasts
            ),
        );
    }
    out
}
