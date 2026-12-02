// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every query this client refuses for what it asks, not for how it is
//! written: one entry per refusal, in the order a query meets them.
//!
//! A query is checked in stages, and the first stage that refuses ends the
//! check, so the list's order is the order of its stages; within a stage
//! the codes interleave as the query's nodes are visited, and nothing here
//! sorts them.

use sdm_contract::{ErrorCode, Sentence};

use Answer::{Decide, ModelLimit, NoAnswer, Planned};
use Code::{Host, NotYet, Pql, Refusal};
use Rule as R;
use Stage::{Capability, Gather, Option as Options, Parsed, Validator};

/// One query this client cannot answer, or cannot answer yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsupported {
    pub rule: Rule,
    /// What the caller reads: unchanged by this list.
    pub code: Code,
    /// Where the refusal is made.
    pub stage: Stage,
    /// Why the query is refused, in a line.
    pub why: &'static str,
    /// What to ask instead, where the refusal does not already say it.
    pub instead: Option<&'static str>,
    pub answer: Answer,
}

/// How a refusal reaches the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Code {
    /// A host's own check, before the core is asked.
    Host(ErrorCode),
    /// A query diagnostic's code.
    Pql(&'static str),
    /// An error saying this sentence.
    Refusal(Sentence),
    /// A `not_yet_materialize` error naming this rule.
    NotYet(&'static str),
}

/// Where a refusal is made, in the order a query meets them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// The host, before the core.
    Host,
    /// The parsed query, before its names are resolved.
    Parsed,
    /// The query validator.
    Validator,
    /// The model's capabilities, over the validated query.
    Capability,
    /// The call's options.
    Option,
    /// Gathering the context.
    Gather,
}

/// Whether an answer exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// No answer exists: the query asks what has none.
    NoAnswer,
    /// The model cannot answer it; another model can, or nothing can.
    ModelLimit,
    /// The client can compute the answer, and will at this plan step.
    Planned(u8),
    /// Whether an answer exists waits on a decision.
    Decide,
}

/// One variant per entry of [`UNSUPPORTED`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    TabularManyTables,
    TabularRelationships,
    SampledSource,
    TemporalTarget,
    TimestampAggregation,
    TemporalAggregationInFilter,
    PastWindow,
    MixedStaticAndTemporal,
    StaticListDistinctClassify,
    FirstLastOfForeignKey,
    ForWhenTraining,
    EntitiesWhenTraining,
    StaticMultilabel,
    Multilabel,
    StaticLinkPrediction,
    ImplicitJoin,
    TextOrder,
    KeyColumnFilter,
    ColumnOperation,
    FirstLastCountDistinct,
    NonNumericAggregation,
    ListDistinctOutsideTarget,
    NestedAggregation,
    KeyReference,
    ForWithoutEntities,
    EntityListWithEquals,
    LongEntityList,
    EntityListRequired,
    EntityOperator,
    EntitiesWithForEach,
    SingleTable,
    Relationships,
    StaticTarget,
    DerivedTarget,
    EntityFilter,
    Counterfactual,
    RankForeignKey,
    Forecasting,
    TopK,
    Classes,
    OpenWindow,
    ListTargetAlongChain,
    LabelsAlongChain,
    RankingLabels,
    LinkPredictionStatistic,
    LinkPredictionLags,
    ListDistinctOperand,
    TargetStype,
    ProblemType,
    LinkLabelsOnly,
}

impl Rule {
    /// The rule's name, as a `not_yet_materialize` refusal names it: an
    /// entry refused as gathering meets it is named by its code.
    pub const fn name(self) -> &'static str {
        match self {
            R::TabularManyTables => "tabular_many_tables",
            R::TabularRelationships => "tabular_relationships",
            R::SampledSource => "sampled_source",
            R::TemporalTarget => "temporal_target",
            R::TimestampAggregation => "timestamp_aggregation",
            R::TemporalAggregationInFilter => "temporal_aggregation_in_filter",
            R::PastWindow => "past_window",
            R::MixedStaticAndTemporal => "mixed_static_and_temporal",
            R::StaticListDistinctClassify => "static_list_distinct_classify",
            R::FirstLastOfForeignKey => "first_last_of_foreign_key",
            R::ForWhenTraining => "for_when_training",
            R::EntitiesWhenTraining => "entities_when_training",
            R::StaticMultilabel => "static_multilabel",
            R::Multilabel => "multilabel",
            R::StaticLinkPrediction => "static_link_prediction",
            R::ImplicitJoin => "implicit_join",
            R::TextOrder => "text_order",
            R::KeyColumnFilter => "key_column_filter",
            R::ColumnOperation => "column_operation",
            R::FirstLastCountDistinct => "first_last_count_distinct",
            R::NonNumericAggregation => "non_numeric_aggregation",
            R::ListDistinctOutsideTarget => "list_distinct_outside_target",
            R::NestedAggregation => "nested_aggregation",
            R::KeyReference => "key_reference",
            R::ForWithoutEntities => "for_without_entities",
            R::EntityListWithEquals => "entity_list_with_equals",
            R::LongEntityList => "long_entity_list",
            R::EntityListRequired => "entity_list_required",
            R::EntityOperator => "entity_operator",
            R::EntitiesWithForEach => "entities_with_for_each",
            R::SingleTable => "single_table",
            R::Relationships => "relationships",
            R::StaticTarget => "static_target",
            R::DerivedTarget => "derived_target",
            R::EntityFilter => "entity_filter",
            R::Counterfactual => "counterfactual",
            R::RankForeignKey => "rank_foreign_key",
            R::Forecasting => "forecasting",
            R::TopK => "top_k",
            R::Classes => "classes",
            R::OpenWindow => "open_window",
            R::ListTargetAlongChain => "list_target_along_a_chain",
            R::LabelsAlongChain => "labels_along_a_chain",
            R::RankingLabels => "ranking_labels",
            R::LinkPredictionStatistic => "link_prediction_statistic",
            R::LinkPredictionLags => "link_prediction_lags",
            R::ListDistinctOperand => "aggregation",
            R::TargetStype => "target_stype",
            R::ProblemType => "problem_type",
            R::LinkLabelsOnly => "link_labels_only",
        }
    }

    /// This rule's entry.
    pub fn entry(self) -> &'static Unsupported {
        UNSUPPORTED
            .iter()
            .find(|u| u.rule == self)
            .expect("every rule has an entry")
    }
}

impl Unsupported {
    /// This entry, saying `text` of what to ask instead.
    const fn instead(self, text: &'static str) -> Self {
        Unsupported {
            instead: Some(text),
            ..self
        }
    }
}

const fn entry(
    rule: Rule,
    code: Code,
    stage: Stage,
    why: &'static str,
    answer: Answer,
) -> Unsupported {
    Unsupported {
        rule,
        code,
        stage,
        why,
        instead: None,
        answer,
    }
}

/// Every entry, in the order of its stage.
pub const UNSUPPORTED: &[Unsupported] = &[
    entry(
        R::TabularManyTables,
        Host(ErrorCode::InvalidRequest),
        Stage::Host,
        "a tabular model answers from one table",
        ModelLimit,
    ),
    entry(
        R::TabularRelationships,
        Host(ErrorCode::InvalidRequest),
        Stage::Host,
        "a tabular model reads no relationships",
        ModelLimit,
    ),
    entry(
        R::SampledSource,
        Host(ErrorCode::UnsupportedRequest),
        Stage::Host,
        "a source is sampled with SQL, which only the relational model reads",
        Decide,
    ),
    // Asked again by the capability check of the validated query, where
    // it is reached only if parsing and resolving disagree on the window.
    entry(
        R::TemporalTarget,
        Pql("PQL_MODEL_NO_TEMPORAL_TARGET"),
        Parsed,
        "the model predicts a value as it stands, and the target has a window",
        ModelLimit,
    ),
    entry(
        R::TimestampAggregation,
        Pql("PQL_TYPE_AGGREGATION_ON_TIMESTAMP_UNSUPPORTED"),
        Validator,
        "an aggregation of a timestamp column on one source",
        Decide,
    )
    .instead("Aggregate a column that is not a timestamp."),
    entry(
        R::TemporalAggregationInFilter,
        Pql("PQL_TIME_TEMPORAL_AGGREGATION_NOT_ALLOWED"),
        Validator,
        "a windowed aggregation where the query reads a static value",
        NoAnswer,
    )
    .instead("Filter on a column of the entity table, or give the target a window."),
    entry(
        R::PastWindow,
        Pql("PQL_TIME_PAST_NOT_ALLOWED"),
        Validator,
        "a target that looks back from the prediction time",
        NoAnswer,
    ),
    entry(
        R::MixedStaticAndTemporal,
        Pql("PQL_TIME_MIXED_STATIC_AND_TEMPORAL"),
        Validator,
        "a static column read at past anchors leaks today's value",
        NoAnswer,
    )
    .instead("Move the static condition into the entity filter, as in FOR EACH t.id WHERE t.c = 1."),
    entry(
        R::StaticListDistinctClassify,
        Pql("PQL_TARGET_LIST_DISTINCT_CLASSIFY_STATIC"),
        Validator,
        "LIST_DISTINCT or CLASSIFY with no window",
        Planned(8),
    )
    .instead("Give LIST_DISTINCT a time range, such as (0, 30, days)."),
    entry(
        R::FirstLastOfForeignKey,
        Pql("PQL_TARGET_AGGREGATION_ON_FOREIGN_KEY"),
        Validator,
        "FIRST or LAST of a foreign key",
        Planned(8),
    ),
    entry(
        R::ForWhenTraining,
        Pql("PQL_MODEL_FOR_REQUIRES_PRETRAINED"),
        Validator,
        "training defines a task over every entity",
        NoAnswer,
    ),
    entry(
        R::EntitiesWhenTraining,
        Pql("PQL_MODEL_ENTITY_IDS_REQUIRE_PRETRAINED"),
        Validator,
        "training defines a task over every entity",
        NoAnswer,
    )
    .instead("Train with FOR EACH, and name the entities when you predict."),
    entry(
        R::StaticMultilabel,
        Pql("PQL_MODEL_NO_STATIC_MULTILABEL"),
        Validator,
        "several classes of a column with no window",
        Planned(8),
    )
    .instead("To predict one class, drop CLASSIFY; to predict over time, give the target a window."),
    entry(
        R::Multilabel,
        Pql("PQL_MODEL_NO_MULTILABEL"),
        Validator,
        "several classes at once",
        Planned(8),
    )
    .instead("Or ask about one value at a time, as in COUNT(t.* WHERE t.c = 'v', 0, 30, days) > 0."),
    entry(
        R::StaticLinkPrediction,
        Pql("PQL_MODEL_NO_STATIC_LINK_PREDICTION"),
        Validator,
        "LIST_DISTINCT with no window",
        Planned(8),
    ),
    entry(
        R::ImplicitJoin,
        Pql("PQL_MODEL_NO_IMPLICIT_JOIN"),
        Validator,
        "a column of another table outside an aggregation's filter",
        Planned(5),
    )
    .instead("To filter on another table's column, filter inside an aggregation, as in COUNT(t.* WHERE other.c = 'x', 0, 30, days)."),
    entry(
        R::TextOrder,
        Pql("PQL_MODEL_NO_STRING_COMPARISON"),
        Validator,
        "text compared by order, or by a text operator",
        Planned(8),
    )
    .instead("Compare text with = or IN."),
    entry(
        R::KeyColumnFilter,
        Pql("PQL_MODEL_NO_KEY_COLUMN_FILTER"),
        Validator,
        "a filter on a key column, where a profile refuses it",
        Planned(8),
    )
    .instead("Filter on a column that is not a key."),
    entry(
        R::ColumnOperation,
        Pql("PQL_MODEL_UNSUPPORTED_COLUMN_OPERATION"),
        Validator,
        "a filter on a text or time column",
        Planned(8),
    )
    .instead("Filter on a numerical or categorical column, or declare the column categorical."),
    entry(
        R::FirstLastCountDistinct,
        Pql("PQL_MODEL_UNSUPPORTED_AGGREGATION"),
        Validator,
        "FIRST, LAST or COUNT_DISTINCT",
        Planned(8),
    )
    .instead("Use COUNT, SUM, AVG, MIN or MAX."),
    entry(
        R::NonNumericAggregation,
        Pql("PQL_MODEL_UNSUPPORTED_AGGREGATION_COLUMN"),
        Validator,
        "an aggregation of a column that is not a number",
        Planned(8),
    )
    .instead("Aggregate a numerical column, or count the rows with COUNT(t.*)."),
    entry(
        R::ListDistinctOutsideTarget,
        Pql("PQL_MODEL_AGGREGATION_NEEDS_FOREIGN_KEY"),
        Validator,
        "LIST_DISTINCT anywhere but the target",
        Planned(8),
    )
    .instead("Use LIST_DISTINCT only as the target, over a foreign key."),
    entry(
        R::NestedAggregation,
        Pql("PQL_MODEL_NO_NESTED_AGGREGATION"),
        Validator,
        "an aggregation inside an aggregation",
        Planned(8),
    )
    .instead("Ask the inner aggregation as its own query."),
    entry(
        R::KeyReference,
        Pql("PQL_MODEL_NO_KEY_COLUMN_REFERENCE"),
        Validator,
        "a key column outside COUNT and LIST_DISTINCT",
        Planned(8),
    )
    .instead("Count the rows with COUNT(t.*), or rank the key with LIST_DISTINCT."),
    entry(
        R::ForWithoutEntities,
        Pql("PQL_MODEL_FOR_REQUIRES_ENTITY_IDS"),
        Validator,
        "FOR names no entities",
        NoAnswer,
    ),
    entry(
        R::EntityListWithEquals,
        Pql("PQL_MODEL_ENTITY_ID_LIST_NOT_ALLOWED"),
        Validator,
        "FOR t.c = takes one entity",
        Decide,
    )
    .instead("To name several entities, write FOR t.c IN (1, 2)."),
    entry(
        R::LongEntityList,
        Pql("PQL_MODEL_ENTITY_ID_LIST_TOO_LONG"),
        Validator,
        "more than 1000 entities named",
        Decide,
    ),
    entry(
        R::EntityListRequired,
        Pql("PQL_MODEL_ENTITY_ID_LIST_REQUIRED"),
        Validator,
        "FOR t.c IN takes a list",
        Decide,
    )
    .instead("Write FOR t.c IN (5), or FOR t.c = 5."),
    entry(
        R::EntityOperator,
        Pql("PQL_MODEL_ENTITY_ID_OPERATOR"),
        Validator,
        "FOR names entities with = or IN",
        NoAnswer,
    )
    .instead("To choose entities by a condition, write FOR EACH t.c WHERE t.d = 1."),
    entry(
        R::EntitiesWithForEach,
        Pql("PQL_MODEL_ENTITY_IDS_WITH_FOR_EACH"),
        Validator,
        "FOR EACH names no entities",
        NoAnswer,
    )
    .instead("Write FOR t.c = 1, or FOR EACH t.c WHERE t.c = 1."),
    entry(
        R::SingleTable,
        Pql("PQL_MODEL_SINGLE_TABLE_ONLY"),
        Capability,
        "the model predicts from one table",
        ModelLimit,
    ),
    entry(
        R::Relationships,
        Pql("PQL_MODEL_NO_RELATIONSHIPS"),
        Capability,
        "the model reads no relationships",
        ModelLimit,
    )
    .instead("Use the relational model, which reads relationships."),
    entry(
        R::StaticTarget,
        Pql("PQL_MODEL_NO_STATIC_TARGET"),
        Capability,
        "the model predicts over a window",
        ModelLimit,
    ),
    entry(
        R::DerivedTarget,
        Pql("PQL_MODEL_NO_DERIVED_TARGET"),
        Capability,
        "the model predicts a stored column",
        ModelLimit,
    ),
    entry(
        R::EntityFilter,
        Pql("PQL_MODEL_NO_ENTITY_FILTER"),
        Capability,
        "the model scores the rows it is given",
        ModelLimit,
    ),
    entry(
        R::Counterfactual,
        Pql("PQL_MODEL_NO_COUNTERFACTUAL"),
        Capability,
        "the model scores rows as they stand",
        ModelLimit,
    ),
    entry(
        R::RankForeignKey,
        Pql("PQL_MODEL_CANNOT_RANK_FOREIGN_KEY"),
        Capability,
        "the model does not do link prediction",
        ModelLimit,
    )
    .instead("Use the relational model, which ranks foreign keys."),
    entry(
        R::Forecasting,
        Pql("PQL_MODEL_NO_FORECASTING"),
        Capability,
        "the model does not forecast",
        ModelLimit,
    )
    .instead("Ask for one timeframe, or use the relational model."),
    entry(
        R::TopK,
        Refusal(Sentence::TopKOutOfRange),
        Options,
        "a ranking the model makes keeps at most 20",
        ModelLimit,
    ),
    entry(
        R::Classes,
        Refusal(Sentence::TooManyClasses),
        Options,
        "the model classifies at most 10 classes",
        ModelLimit,
    ),
    entry(
        R::OpenWindow,
        NotYet("open_window"),
        Gather,
        "a ranking over a window with no start, which the validator refuses first",
        NoAnswer,
    ),
    entry(
        R::ListTargetAlongChain,
        NotYet("list_target_along_a_chain"),
        Gather,
        "ranking a key of a table not linked directly to the entity's",
        Planned(5),
    ),
    entry(
        R::LabelsAlongChain,
        NotYet("labels_along_a_chain"),
        Gather,
        "labels alone, along a chain of links",
        Planned(5),
    ),
    entry(
        R::RankingLabels,
        NotYet("ranking_labels"),
        Gather,
        "labels alone, of a ranking",
        Planned(8),
    ),
    entry(
        R::LinkPredictionStatistic,
        NotYet("link_prediction_statistic"),
        Gather,
        "a statistic of a ranked key",
        Decide,
    ),
    entry(
        R::LinkPredictionLags,
        NotYet("link_prediction_lags"),
        Gather,
        "past values of a ranked key",
        Decide,
    ),
    entry(
        R::ListDistinctOperand,
        NotYet("aggregation"),
        Gather,
        "LIST_DISTINCT as an operand, which the validator refuses first",
        Planned(8),
    ),
    entry(
        R::TargetStype,
        NotYet("target_stype"),
        Gather,
        "a target of a semantic type the validator refuses first",
        NoAnswer,
    ),
    entry(
        R::ProblemType,
        NotYet("problem_type"),
        Gather,
        "a forecast or ranking gathered as a single question",
        NoAnswer,
    ),
    entry(
        R::LinkLabelsOnly,
        NotYet("link_labels_only"),
        Gather,
        "labels alone of a ranked key, on the test operations only",
        NoAnswer,
    ),
];
