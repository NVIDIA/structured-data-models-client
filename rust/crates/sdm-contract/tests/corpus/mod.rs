// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A corpus of control messages, shared by the round-trip tests and the
//! byte-mutation fuzz property.

use std::collections::BTreeMap;

use sdm_contract::data::{
    AttachmentId, Bound, DataRequest, DescribePart, Determinism, ExpectedSchema, FetchPlan, Filter,
    KeySet, ProviderCapabilities, ProviderChoice, ProviderError, SeedBound, TableColumn, TableKey,
    TieBreak, TieTerm, Window,
};
use sdm_contract::facts::{LocalZone, PlatformFacts, ZoneRootFact};
use sdm_contract::ops::{
    Capability, ColumnRef, DescribeSource, DescribedSource, EditSchema, Materialize, Materialized,
    Operation, OperationResult, PqlDiagnostic, Predict, Predicted, ProfileName, ProfileSpec,
    QueryValidation, RequestState, SamplerState, SchemaEdited, Seed, Severity, Span, ValidateQuery,
};
use sdm_contract::run::{
    Endpoint, FetchOutcome, FetchReply, FetchStep, ModelCall, ModelOutcome, ModelReply, ReplyId,
    StartRun,
};
use sdm_contract::{
    CONTRACT_VERSION, ColumnType, ControlMessage, CoreError, CoreWarning, Detail, ErrorKind, Field,
    HostFacts, Scalar, Sentence, Step, Unit,
};

pub fn facts() -> HostFacts {
    HostFacts {
        now: Scalar::Timestamp {
            unit: Unit::Us,
            zone: Some("UTC".into()),
            value: 1_790_000_000_000_000,
        },
        local_zone: Some(LocalZone::Iana("Europe/Berlin".into())),
        zone_roots: vec![ZoneRootFact {
            path: "/usr/share/zoneinfo".into(),
            version: Some("2026c".into()),
        }],
        platform: PlatformFacts {
            os: "linux".into(),
            strftime_pads_year: false,
        },
        date_literal_range: None,
        memory: None,
    }
}

pub fn keys() -> KeySet {
    KeySet {
        attachment: AttachmentId(3),
        columns: vec![Field {
            name: "id".into(),
            column_type: ColumnType::Uint64,
            nullable: false,
            metadata: BTreeMap::new(),
        }],
    }
}

/// A seed key set: `key`, `batch`, and the seed time columns named.
pub fn seeds(times: &[&str]) -> KeySet {
    let field = |name: &str, column_type: ColumnType| Field {
        name: name.into(),
        column_type,
        nullable: false,
        metadata: BTreeMap::new(),
    };
    let mut columns = vec![
        field("key", ColumnType::Int64),
        field("batch", ColumnType::Int64),
    ];
    columns.extend(times.iter().map(|name| {
        field(
            name,
            ColumnType::Timestamp {
                unit: Unit::Ns,
                zone: None,
            },
        )
    }));
    KeySet {
        attachment: AttachmentId(4),
        columns,
    }
}

/// One message of every kind, each shape the contract has.
pub fn messages() -> Vec<ControlMessage> {
    let validate = ValidateQuery {
        preview: false,
        query: AttachmentId(1),
        schema: AttachmentId(2),
        profile: ProfileSpec {
            name: ProfileName::Relational,
            model: Some("rfm".into()),
            capabilities: BTreeMap::from([(Capability::Temporal, false)]),
        },
    };
    let start = |operation| {
        let mut facts = facts();
        if matches!(operation, Operation::Materialize(_)) {
            facts.local_zone = Some(LocalZone::Posix("EST5EDT,M3.2.0,M11.1.0".into()));
        }
        ControlMessage::Start(Box::new(StartRun {
            contract: CONTRACT_VERSION,
            facts,
            operation,
        }))
    };
    let state = RequestState {
        version: 1,
        payload: AttachmentId(1),
        query: AttachmentId(2),
        forecast: None,
        batches: None,
        ranking: None,
    };
    vec![
        start(Operation::ValidateQuery(validate)),
        start(Operation::DescribeSource(DescribeSource {
            provider: host(),
            source: AttachmentId(1),
            check_keys: true,
        })),
        start(Operation::EditSchema(EditSchema {
            schema: AttachmentId(1),
            context: None,
            frame: None,
            edit: AttachmentId(3),
        })),
        start(Operation::Materialize(Materialize {
            candidate_prediction: None,
            context_indices: None,
            provider: host(),
            schema: AttachmentId(1),
            query: AttachmentId(2),
            indices: Some(AttachmentId(3)),
            anchor_time: None,
            seed: Some(Seed::from(1_u128 << 70)),
            unseeded: false,
            anchor_entity: false,
            values: None,
            options: vec!["num_neighbors".into()],
            most_parts: None,
            candidates: None,
            sampler_state: Some(SamplerState {
                version: 1,
                memo: AttachmentId(4),
            }),
        })),
        start(Operation::Predict(Predict {
            supports_sessions: false,
            direct: None,
            state: Some(state.clone()),
            held: None,
            model: "kumo-relational".into(),
            request_id: "sdm-000000000000".into(),
            outputs: vec!["prediction".into()],
            default_outputs: false,
            inference_asked: vec![],
            model_endpoint: None,
        })),
        start(Operation::Predict(Predict {
            supports_sessions: false,
            direct: None,
            state: Some(state.clone()),
            held: None,
            model: "kumo-relational".into(),
            request_id: "sdm-000000000001".into(),
            outputs: vec![],
            default_outputs: true,
            inference_asked: vec![],
            model_endpoint: None,
        })),
        ControlMessage::Step(Step::Fetch {
            requests: vec![FetchStep {
                id: ReplyId(1),
                request: DataRequest::Scan {
                    table: "orders".into(),
                    columns: vec!["id".into(), "at".into()],
                    filters: vec![
                        Filter::KeyIn {
                            columns: vec!["id".into()],
                            keys: keys(),
                        },
                        Filter::TimeRange {
                            column: "at".into(),
                            lower: Some(Bound {
                                value: Scalar::Timestamp {
                                    unit: Unit::Us,
                                    zone: None,
                                    value: i64::MIN,
                                },
                                inclusive: true,
                            }),
                            upper: None,
                        },
                    ],
                    limit: None,
                },
                plan: FetchPlan {
                    key_sets: vec![keys().attachment],
                    expect: ExpectedSchema::Discover {},
                },

                continuation: None,
                purpose: None,
            }],
        }),
        ControlMessage::Step(Step::Fetch {
            requests: vec![
                FetchStep {
                    id: ReplyId(2),
                    request: DataRequest::Neighbors {
                        table: "orders".into(),
                        key: vec!["user_id".into()],
                        columns: vec!["order_id".into(), "ts".into()],
                        seeds: seeds(&["anchor"]),
                        window: Some(Window {
                            source_type: None,
                            column: "ts".into(),
                            lower: None,
                            upper: Some(SeedBound {
                                seed_column: "anchor".into(),
                                inclusive: true,
                            }),
                        }),
                        per_seed: Some(32_u64.into()),
                        order: Some(TieBreak(vec![
                            TieTerm {
                                string_like: false,
                                column: "ts".into(),
                                as_timestamp: true,
                                descending: true,
                                nulls_last: true,
                            },
                            TieTerm {
                                string_like: false,
                                column: "order_id".into(),
                                as_timestamp: false,
                                descending: false,
                                nulls_last: true,
                            },
                        ])),
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(3),
                    request: DataRequest::Lookup {
                        table: "users".into(),
                        key: vec!["user_id".into()],
                        columns: vec!["age".into()],
                        seeds: seeds(&[]),
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(4),
                    request: DataRequest::SampleEntities {
                        inference: false,
                        rows: None,
                        table: "users".into(),
                        key: vec!["user_id".into()],
                        n: 10_000,
                        seed: Scalar::UInt64(42),
                        columns: vec!["user_id".into()],
                        filters: vec![Filter::NotNull {
                            column: "user_id".into(),
                        }],
                        key_dtype: None,
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(5),
                    request: DataRequest::TimeBounds {
                        columns: vec![TableColumn {
                            table: "orders".into(),
                            column: "ts".into(),
                        }],
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(6),
                    request: DataRequest::KeyCounts {
                        keys: vec![TableKey {
                            unique: false,
                            table: "orders".into(),
                            columns: vec!["order_id".into()],
                            label: None,
                        }],
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(7),
                    request: DataRequest::Describe {
                        tables: vec![],
                        part: DescribePart::Indexes,
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(8),
                    request: DataRequest::ColumnRanges {
                        table: "orders".into(),
                        columns: vec!["ts".into()],
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
                FetchStep {
                    id: ReplyId(9),
                    request: DataRequest::RepeatedKey {
                        table: "orders".into(),
                        key: vec!["order_id".into()],
                    },
                    plan: FetchPlan {
                        key_sets: Vec::new(),
                        expect: ExpectedSchema::Discover {},
                    },
                    continuation: None,
                    purpose: None,
                },
            ],
        }),
        ControlMessage::FetchReply(FetchReply {
            id: ReplyId(1),
            outcome: FetchOutcome::Data {
                data: AttachmentId(4),
                continuation: None,
            },
        }),
        ControlMessage::FetchReply(FetchReply {
            id: ReplyId(2),
            outcome: FetchOutcome::Error {
                error: ProviderError {
                    error_class: None,
                    driver_message: None,
                    kind: ErrorKind::DataSource,
                    retryable: true,
                    sqlstate: Some("42P01".into()),
                    vendor_code: None,
                    facts: None,
                },
            },
        }),
        ControlMessage::Step(Step::CallModel(ModelCall {
            id: ReplyId(5),
            endpoint: Endpoint::Predict,
            content_type: "application/json".into(),
            body: AttachmentId(6),
        })),
        ControlMessage::ModelReply(ModelReply {
            id: ReplyId(5),
            outcome: ModelOutcome::Response {
                status: 200,
                content_type: "application/json".into(),
                body: AttachmentId(7),
            },
        }),
        ControlMessage::ModelReply(ModelReply {
            id: ReplyId(5),
            outcome: ModelOutcome::TransportError {
                kind: ErrorKind::ModelEndpoint,
                retryable: true,
            },
        }),
        ControlMessage::Step(Step::Done {
            result: OperationResult::ValidateQuery(QueryValidation {
                accepted: false,
                diagnostics: vec![PqlDiagnostic {
                    code: "UNKNOWN_COLUMN".into(),
                    message: "no column".into(),
                    severity: Severity::Error,
                    span: Some(Span {
                        start_row: 1,
                        start_col: 8,
                        end_row: 1,
                        end_col: 17,
                    }),
                    remedy: None,
                    refusal_reason: None,
                }],
                query: None,
            }),
        }),
        ControlMessage::Step(Step::Done {
            result: OperationResult::DescribeSource(DescribedSource {
                description: AttachmentId(9),
                notes: Vec::new(),
            }),
        }),
        ControlMessage::Step(Step::Done {
            result: OperationResult::EditSchema(SchemaEdited {
                schema: AttachmentId(9),
                declared: Some(ColumnRef {
                    table: "users".into(),
                    column: "signup".into(),
                }),
            }),
        }),
        ControlMessage::Step(Step::Done {
            result: OperationResult::Materialize(Materialized {
                selected: None,
                examples: None,
                state,
                query: None,
                context: vec![sdm_contract::ops::ContextReport {
                    prediction_window: Some(Box::new(sdm_contract::ops::PredictionWindow {
                        anchor_ns: 0,
                        start_exclusive_ns: Some(0),
                        end_inclusive_ns: Some(86_400_000_000_000),
                        inferred_from: Some("orders.time".into()),
                    })),
                    draws: 2,
                    rows_drawn: 12_000,
                    candidates: 11_000,
                    kept: 1_000,
                    asked: 1_000,
                    stopped: sdm_contract::ops::ContextStop::Full,
                    filtered_at_source: true,
                }],
            }),
        }),
        ControlMessage::Step(Step::Done {
            result: OperationResult::Predict(Predicted {
                result: AttachmentId(10),
                model: "kumo-relational".into(),
                request_id: "r1".into(),
                metadata: AttachmentId(12),
                outputs: vec!["prediction".into(), "probabilities".into()],
                unscored_candidates: vec![],
            }),
        }),
        ControlMessage::Attached {
            attachment: AttachmentId(11),
        },
        ControlMessage::Cancel {},
        ControlMessage::Error {
            error: CoreError::new(Sentence::Internal, "panicked")
                .with_field("panic", Detail::Scalar(Scalar::Bool(true)))
                .caused_by(CoreError::provider(&ProviderError {
                    error_class: None,
                    driver_message: None,
                    kind: ErrorKind::DataSource,
                    retryable: true,
                    sqlstate: Some("08006".into()),
                    vendor_code: Some("57P01".into()),
                    facts: None,
                })),
        },
        ControlMessage::Warnings {
            warnings: vec![
                CoreWarning::new(Sentence::KeyRepeatsColumns, "repeats").with_field(
                    "columns",
                    Detail::List(vec![Scalar::Utf8("a".into()), Scalar::Utf8("b".into())]),
                ),
            ],
        },
        ControlMessage::SamplerState {
            state: SamplerState {
                version: 1,
                memo: AttachmentId(7),
            },
        },
    ]
}

/// A provider declaring every optional request and the largest seed.
pub fn host() -> ProviderChoice {
    ProviderChoice::new(ProviderCapabilities {
        opaque_vendor: None,
        compares_stored_times: false,
        samples_by_key_dtype: false,
        reads_nan_as_missing: false,
        derived_relations: false,
        grouped_relations: false,
        group_memberships: false,
        group_member_reads: false,
        group_member_paths: false,
        grouped_parts: false,
        derived_times: false,
        stable_inference: false,
        join_paths: false,
        neighbor_lookback: false,
        keys_optional: false,
        key_enforcement: false,
        sample_rows: false,
        optional: Default::default(),
        filters: Default::default(),
        max_keys_per_request: None,
        max_seed: u64::MAX,
        text_times: None,
        null_order: None,
        index_advice: None,
        sampling: Determinism::SeededStable,
        fallback_text_order: None,
        fallback: None,
        database: Some("duckdb".into()),
        column_affinities: false,
        reads_tables_as_they_stand: true,
        namespace: Vec::new(),
        tries_upper_case_names: false,
        namespace_first: false,
        view: None,
    })
}
