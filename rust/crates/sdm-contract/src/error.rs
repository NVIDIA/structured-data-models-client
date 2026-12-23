// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Errors and warnings.
//!
//! An error is `{kind, code, message, fields, cause, retryable,
//! drop_held}` with a closed list of kinds and a closed list of codes; a warning travels on its
//! own channel, in order. No string here names a Python or Java class: each
//! host maps every code to its own classes through one reviewed table,
//! never reading message text. Codes are promised, message text is not.
//!
//! Each code may carry only the kinds [`ErrorCode::kinds`] lists, so a
//! host's mapping keys on the code alone. Every construction
//! is held to that table: [`CoreError::new`] takes its code's kind;
//! [`CoreError::provider`] and [`CoreError::transport`], whose kind comes
//! from the host, give `INTERNAL_ERROR` for a kind outside the code's set;
//! and since the fields are public and the type deserializes, `sdm-host`
//! checks every pair where an error crosses the boundary
//! ([`CoreError::holds_to_table`]).
//!
//! Every diagnostic uses one [`Sentence`] selected by the core,
//! and each host fills its one shared template ([`crate::wording`]) with the
//! values it names, as that host writes them. A sentence gives the public
//! code ([`Sentence::code`]) and, where it has one, the rule a caller
//! branches on (`fields.rule`, [`Sentence::rule`]); no host chooses one.

use std::collections::BTreeMap;
use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::data::ProviderError;
use crate::scalar::Scalar;

/// What kind of problem an error is.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The caller's request is not one the core accepts.
    InvalidRequest,
    /// A valid request the core does not support, such as a type outside
    /// the closed set.
    Unsupported,
    /// Something the request names does not exist.
    NotFound,
    /// The data source or its driver failed.
    DataSource,
    /// The model endpoint or its transport failed.
    ModelEndpoint,
    /// The run was cancelled.
    Cancelled,
    /// The host broke the run protocol: a call in the wrong state, a reply
    /// the run did not ask for, a malformed control message.
    Protocol,
    /// A defect in the core, a contained panic included.
    Internal,
}

impl ErrorKind {
    /// Every kind, in the order the contract lists them.
    pub const ALL: [ErrorKind; 8] = [
        ErrorKind::InvalidRequest,
        ErrorKind::Unsupported,
        ErrorKind::NotFound,
        ErrorKind::DataSource,
        ErrorKind::ModelEndpoint,
        ErrorKind::Cancelled,
        ErrorKind::Protocol,
        ErrorKind::Internal,
    ];

    /// The kind's name, as the contract spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::InvalidRequest => "invalid_request",
            ErrorKind::Unsupported => "unsupported",
            ErrorKind::NotFound => "not_found",
            ErrorKind::DataSource => "data_source",
            ErrorKind::ModelEndpoint => "model_endpoint",
            ErrorKind::Cancelled => "cancelled",
            ErrorKind::Protocol => "protocol",
            ErrorKind::Internal => "internal",
        }
    }
}

/// The codes the core gives: one closed list, so each host's mapping
/// matches every code with no catch-all arm. Host and core
/// ship together, so the list is exhaustive; a new code is a contract
/// version bump. PQL's own diagnostic codes stay strings inside
/// `PqlDiagnostic`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    /// The caller's request is not one the core accepts.
    InvalidRequest,
    /// A valid request this core does not support.
    UnsupportedRequest,
    /// The model endpoint answered with something the core cannot read.
    InvalidResponse,
    /// The host's configuration of a run is not one the core accepts.
    InvalidConfiguration,
    /// The transport to the model endpoint failed: it could not reach the
    /// endpoint, or could not read its answer.
    TransportError,
    /// A defect in the core, a contained panic included.
    InternalError,
    /// The model a request names does not exist.
    UnknownModel,
    /// An optional dependency of the host is not installed.
    MissingExtra,
    /// A schema the core cannot work with.
    InvalidSchema,
    /// The endpoint does not support sessions.
    SessionsUnsupported,
    /// An Arrow type outside the closed set.
    UnsupportedType,
    /// A value the admitted type of its column cannot hold, such as a `timestamp[s]` past the microseconds an int64 counts.
    ValueOutOfRange,
    /// A provider answered with a schema other than the one asked for.
    ProviderSchemaMismatch,
    /// A provider's query failed.
    ProviderError,
    /// A reply for an id the run is not waiting on: unknown, stale or already answered.
    UnknownReply,
    /// `next` was called before every reply the run asked for arrived.
    ReplyMissing,
    /// A reply of the wrong kind: a model answer for a fetch, or the other way round.
    WrongReply,
    /// The run was used after it finished.
    RunFinished,
    /// The run was used after it was cancelled.
    RunCancelled,
    /// The run was used after a panic poisoned it.
    RunPoisoned,
    /// A second call reached a run while one was in progress.
    RunBusy,
    /// A control message the contract cannot read, larger than the control cap, of the wrong direction, or whose attachments do not match the ids it names.
    InvalidMessage,
    /// A model serving endpoint refused the request, with an HTTP status and
    /// perhaps a code of its own (contract v28): the host raises its
    /// endpoint-refusal error with the status ([`REFUSED_STATUS`]) and the
    /// code ([`REFUSED_CODE`], none where there is none), as the old client
    /// raises `NimRequestError(status, code=...)`, the error's other fields
    /// its details.
    EndpointRefused,
}

/// The field of an `ENDPOINT_REFUSED` error holding the endpoint's HTTP
/// status (a `u16`).
pub const REFUSED_STATUS: &str = "status";
/// The field of an `ENDPOINT_REFUSED` error holding the code the refusal is
/// raised under, the endpoint's own or `INVALID_REQUEST` for a refusal the
/// endpoint blamed on the request; absent where there is none.
pub const REFUSED_CODE: &str = "refused_code";

impl ErrorCode {
    /// Every code, in the order the contract lists them.
    pub const ALL: [ErrorCode; 23] = [
        ErrorCode::InvalidRequest,
        ErrorCode::UnsupportedRequest,
        ErrorCode::InvalidResponse,
        ErrorCode::InvalidConfiguration,
        ErrorCode::TransportError,
        ErrorCode::InternalError,
        ErrorCode::UnknownModel,
        ErrorCode::MissingExtra,
        ErrorCode::InvalidSchema,
        ErrorCode::SessionsUnsupported,
        ErrorCode::UnsupportedType,
        ErrorCode::ValueOutOfRange,
        ErrorCode::ProviderSchemaMismatch,
        ErrorCode::ProviderError,
        ErrorCode::UnknownReply,
        ErrorCode::ReplyMissing,
        ErrorCode::WrongReply,
        ErrorCode::RunFinished,
        ErrorCode::RunCancelled,
        ErrorCode::RunPoisoned,
        ErrorCode::RunBusy,
        ErrorCode::InvalidMessage,
        ErrorCode::EndpointRefused,
    ];

    /// The kinds an error of this code may carry: one for
    /// every code but `PROVIDER_ERROR`, whose kind the host's provider
    /// chooses from a closed set.
    ///
    /// `VALUE_OUT_OF_RANGE` stays `unsupported`: the value is the
    /// source's own, valid there; what fails is that the type the core
    /// admits it as cannot hold it, which is the core's limit, not the
    /// source's failure.
    pub fn kinds(self) -> &'static [ErrorKind] {
        use ErrorKind as K;
        match self {
            ErrorCode::InvalidRequest
            | ErrorCode::InvalidConfiguration
            | ErrorCode::InvalidSchema => &[K::InvalidRequest],
            ErrorCode::UnsupportedRequest
            | ErrorCode::MissingExtra
            | ErrorCode::SessionsUnsupported
            | ErrorCode::UnsupportedType
            | ErrorCode::ValueOutOfRange => &[K::Unsupported],
            ErrorCode::UnknownModel => &[K::NotFound],
            ErrorCode::InvalidResponse | ErrorCode::TransportError | ErrorCode::EndpointRefused => {
                &[K::ModelEndpoint]
            }
            ErrorCode::InternalError => &[K::Internal],
            ErrorCode::ProviderSchemaMismatch => &[K::DataSource],
            ErrorCode::ProviderError => &[K::DataSource, K::NotFound],
            ErrorCode::RunCancelled => &[K::Cancelled],
            ErrorCode::UnknownReply
            | ErrorCode::ReplyMissing
            | ErrorCode::WrongReply
            | ErrorCode::RunFinished
            | ErrorCode::RunPoisoned
            | ErrorCode::RunBusy
            | ErrorCode::InvalidMessage => &[K::Protocol],
        }
    }

    /// Whether an error of this code may carry `kind`.
    pub fn allows(self, kind: ErrorKind) -> bool {
        self.kinds().contains(&kind)
    }

    /// The code's name, as the contract spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorCode::InvalidRequest => "INVALID_REQUEST",
            ErrorCode::UnsupportedRequest => "UNSUPPORTED_REQUEST",
            ErrorCode::InvalidResponse => "INVALID_RESPONSE",
            ErrorCode::InvalidConfiguration => "INVALID_CONFIGURATION",
            ErrorCode::TransportError => "TRANSPORT_ERROR",
            ErrorCode::InternalError => "INTERNAL_ERROR",
            ErrorCode::UnknownModel => "UNKNOWN_MODEL",
            ErrorCode::MissingExtra => "MISSING_EXTRA",
            ErrorCode::InvalidSchema => "INVALID_SCHEMA",
            ErrorCode::SessionsUnsupported => "SESSIONS_UNSUPPORTED",
            ErrorCode::UnsupportedType => "UNSUPPORTED_TYPE",
            ErrorCode::ValueOutOfRange => "VALUE_OUT_OF_RANGE",
            ErrorCode::ProviderSchemaMismatch => "PROVIDER_SCHEMA_MISMATCH",
            ErrorCode::ProviderError => "PROVIDER_ERROR",
            ErrorCode::UnknownReply => "UNKNOWN_REPLY",
            ErrorCode::ReplyMissing => "REPLY_MISSING",
            ErrorCode::WrongReply => "WRONG_REPLY",
            ErrorCode::RunFinished => "RUN_FINISHED",
            ErrorCode::RunCancelled => "RUN_CANCELLED",
            ErrorCode::RunPoisoned => "RUN_POISONED",
            ErrorCode::RunBusy => "RUN_BUSY",
            ErrorCode::InvalidMessage => "INVALID_MESSAGE",
            ErrorCode::EndpointRefused => "ENDPOINT_REFUSED",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a request was refused, in one word a program acts on
/// ([`CoreError::refusal_reason`]); a refusal that fits none has none. Not
/// `fields.reason`, an internal tag some refusals carry.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RefusalReason {
    /// An ID or a group's value asked for is not in the data.
    UnknownValue,
    /// More groups than the limit.
    TooManyCombinations,
    /// The data has no history for the time asked: an anchor before the
    /// data starts or too near its end, or no entity at the anchor.
    NotEnoughHistory,
    /// A well-formed part of the query that the model does not serve.
    UnsupportedTheme,
}

/// A value under an error's or a warning's `fields`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Detail {
    Scalar(Scalar),
    List(Vec<Scalar>),
}

impl Detail {
    pub fn text(value: impl Into<String>) -> Self {
        Detail::Scalar(Scalar::Utf8(value.into()))
    }
}

/// A state a host holds between runs and hands back to the core with a
/// later run's start, opaque to it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum HeldState {
    /// The sampler state a materializer's last run left
    /// (`Materialize.sampler_state`).
    SamplerState,
}

/// An error the core reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoreError {
    pub kind: ErrorKind,
    /// Stable across releases and languages.
    pub code: ErrorCode,
    /// What the error says, of [`ErrorCode`]'s sentences: the template each
    /// host fills, read only for wording.
    pub sentence: Sentence,
    /// Where the error happened in a question asked in parts (a forecast's
    /// step, a ranking's candidate), a sentence of [`Code::Part`] said after
    /// the error's own; none for any other error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<Sentence>,
    /// For a person to read; not promised, and never holding an input value.
    pub message: String,
    /// What callers branch on, by name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Detail>,
    /// Why the request was refused, where one of [`RefusalReason`]'s
    /// fits: the sentence's ([`Sentence::reason`]), or the one its site
    /// knows. Absent for any other error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_reason: Option<RefusalReason>,
    /// The error this one was raised from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<Box<CoreError>>,
    /// Whether the same call may succeed if tried again; carried from
    /// provider and transport errors, false otherwise.
    #[serde(default)]
    pub retryable: bool,
    /// The states the host handed this run that it must drop rather than
    /// hand back again: the core refused them, so a later run given them
    /// would be refused the same way. The host follows this
    /// alone, never reading which field an error names; empty for any
    /// other error.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drop_held: Vec<HeldState>,
    /// What a request asked in several model calls had been answered when
    /// a later call failed: the error keeps what was paid for, so the rest can be asked
    /// again. Absent for any other error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answered: Option<AnsweredParts>,
}

/// The answers a failed request had received ([`CoreError::answered`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnsweredParts {
    /// An Arrow attachment of the answers received, laid out as
    /// `Predicted.result`, travelling with the error.
    pub result: crate::data::AttachmentId,
    /// The rows those answers score (`main`'s `rows_answered`).
    pub rows: u64,
}

impl CoreError {
    /// An error saying `sentence`, of its code and that code's kind; the
    /// sentence's rule, where it has one, is the error's `rule` field, and
    /// its reason the error's. A warning's sentence is no error's: a debug
    /// build asserts it, and a release build gives `INTERNAL_ERROR`.
    pub fn new(sentence: Sentence, message: impl Into<String>) -> Self {
        let Code::Error(code) = sentence.code() else {
            debug_assert!(false, "{} is no error's sentence", sentence.as_str());
            return Self::new(
                Sentence::Internal,
                "an error was given another kind's sentence",
            );
        };
        let mut out = Self {
            kind: code.kinds()[0],
            code,
            sentence,
            part: None,
            message: message.into(),
            fields: BTreeMap::new(),
            refusal_reason: sentence.reason(),
            cause: None,
            retryable: false,
            drop_held: Vec::new(),
            answered: None,
        };
        if let Some(rule) = sentence.rule() {
            out = out.with_field("rule", Detail::text(rule));
        }
        out
    }

    /// A protocol error: the host broke the run protocol.
    pub fn protocol(sentence: Sentence, message: impl Into<String>) -> Self {
        let out = Self::new(sentence, message);
        debug_assert_eq!(out.kind, ErrorKind::Protocol, "{}", sentence.as_str());
        out
    }

    /// The error a provider's failure becomes: its kind and retryability,
    /// with the driver's SQLSTATE and vendor code as fields. The driver's
    /// diagnostic remains internal and is omitted from this public error,
    /// since drivers quote values in it.
    ///
    /// A kind `PROVIDER_ERROR` does not carry gives `INTERNAL_ERROR`
    /// instead.
    pub fn provider(error: &ProviderError) -> Self {
        if !ErrorCode::ProviderError.allows(error.kind) {
            return Self::outside_table(error.kind, ErrorCode::ProviderError);
        }
        let mut out = Self::new(Sentence::ProviderFailed, "the data provider failed");
        out.kind = error.kind;
        out.retryable = error.retryable;
        if let Some(sqlstate) = &error.sqlstate {
            out = out.with_field("sqlstate", Detail::text(sqlstate.clone()));
        }
        if let Some(vendor_code) = &error.vendor_code {
            out = out.with_field("vendor_code", Detail::text(vendor_code.clone()));
        }
        out
    }

    /// The error a model transport's failure becomes: its kind and
    /// retryability. A kind `TRANSPORT_ERROR` does not carry gives
    /// `INTERNAL_ERROR` instead.
    pub fn transport(kind: ErrorKind, retryable: bool) -> Self {
        if !ErrorCode::TransportError.allows(kind) {
            return Self::outside_table(kind, ErrorCode::TransportError);
        }
        let mut out = Self::new(
            Sentence::TransportFailed,
            "the transport to the model endpoint failed",
        );
        out.kind = kind;
        out.retryable = retryable;
        out
    }

    /// The `INTERNAL_ERROR` that replaces an error whose kind its code does
    /// not carry, naming the pair as `pair_kind` and `pair_code`.
    pub fn outside_table(kind: ErrorKind, code: ErrorCode) -> Self {
        Self::new(
            Sentence::Internal,
            "an error carried a kind its code does not allow",
        )
        .with_field("pair_kind", Detail::text(kind.as_str()))
        .with_field("pair_code", Detail::text(code.as_str()))
    }

    /// Whether this error, and every error in its cause chain, carries a
    /// kind its code allows and a sentence of its code
    ///.
    pub fn holds_to_table(&self) -> bool {
        self.code.allows(self.kind)
            && self.sentence.code() == Code::Error(self.code)
            && self.part.is_none_or(|part| part.code() == Code::Part)
            && self.cause.as_deref().is_none_or(CoreError::holds_to_table)
    }

    #[must_use]
    pub fn with_field(mut self, name: &str, value: Detail) -> Self {
        self.fields.insert(name.to_owned(), value);
        self
    }

    /// This error, refused for `reason`: a reason its site knows and its
    /// sentence does not, such as a rule's or a query diagnostic's.
    #[must_use]
    pub fn with_refusal_reason(mut self, reason: Option<RefusalReason>) -> Self {
        self.refusal_reason = reason;
        self
    }

    /// A model serving endpoint's refusal saying `sentence`, a sentence of
    /// `ENDPOINT_REFUSED`, under the endpoint's `status` and the code it is
    /// raised under, if any ([`ErrorCode::EndpointRefused`]).
    pub fn refused_by_endpoint(
        sentence: Sentence,
        status: u16,
        code: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        let out = Self::new(sentence, message)
            .with_field(REFUSED_STATUS, Detail::Scalar(Scalar::UInt16(status)));
        match code {
            Some(code) => out.with_field(REFUSED_CODE, Detail::text(code)),
            None => out,
        }
    }

    /// This error saying `sentence` in place of its own, a sentence of the
    /// same code: the core's choice between two ways of saying one refusal
    /// once it knows which applies. The rule and the reason follow the
    /// sentence, where it has them.
    #[must_use]
    pub fn saying(mut self, sentence: Sentence) -> Self {
        debug_assert_eq!(
            sentence.code(),
            Code::Error(self.code),
            "{}",
            sentence.as_str()
        );
        self.sentence = sentence;
        if let Some(reason) = sentence.reason() {
            self.refusal_reason = Some(reason);
        }
        match sentence.rule() {
            Some(rule) => self.with_field("rule", Detail::text(rule)),
            None => self,
        }
    }

    /// This error, said of the part of a question asked in parts it
    /// happened in: `part`, a sentence of [`Code::Part`], said after its own.
    #[must_use]
    pub fn in_part(mut self, part: Sentence) -> Self {
        debug_assert_eq!(part.code(), Code::Part, "{}", part.as_str());
        self.part = Some(part);
        self
    }

    /// This error, telling the host to drop the held state `state` it
    /// handed the run.
    #[must_use]
    pub fn dropping(mut self, state: HeldState) -> Self {
        if !self.drop_held.contains(&state) {
            self.drop_held.push(state);
        }
        self
    }

    /// This error, carrying the answers its request had received before it
    /// ([`CoreError::answered`]).
    #[must_use]
    pub fn answering(mut self, answered: AnsweredParts) -> Self {
        self.answered = Some(answered);
        self
    }

    #[must_use]
    pub fn caused_by(mut self, cause: CoreError) -> Self {
        self.cause = Some(Box::new(cause));
        self
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_deref()
            .map(|c| c as &(dyn std::error::Error + 'static))
    }
}

/// A warning a run gives, kept in the order given.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoreWarning {
    /// The sentence's [`WarningCode`], as the contract spells it.
    #[schemars(regex(pattern = r"^[A-Z][A-Z0-9_]*$"))]
    pub code: String,
    /// What the warning says.
    pub sentence: Sentence,
    pub message: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fields: BTreeMap<String, Detail>,
}

impl CoreWarning {
    /// A warning saying `sentence`, of its code. An error's sentence is no
    /// warning's: a debug build asserts it.
    pub fn new(sentence: Sentence, message: impl Into<String>) -> Self {
        let code = match sentence.code() {
            Code::Warning(code) => code.as_str(),
            other => {
                debug_assert!(false, "{} is no warning's sentence", sentence.as_str());
                other.as_str().unwrap_or_default()
            }
        };
        Self {
            code: code.to_owned(),
            sentence,
            message: message.into(),
            fields: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_field(mut self, name: &str, value: Detail) -> Self {
        self.fields.insert(name.to_owned(), value);
        self
    }

    /// This warning with each of `fields`.
    #[must_use]
    pub fn with_fields<'a>(mut self, fields: impl IntoIterator<Item = (&'a str, Detail)>) -> Self {
        for (name, value) in fields {
            self.fields.insert(name.to_owned(), value);
        }
        self
    }

    /// Whether the warning's code is its sentence's.
    pub fn holds_to_table(&self) -> bool {
        matches!(self.sentence.code(), Code::Warning(code) if code.as_str() == self.code)
    }
}

/// The code a sentence gives: an error's or a warning's; or none, for the
/// sentence of the part of a question asked in parts an error happened in,
/// said after the error's own of any code ([`CoreError::part`]), and for a
/// note of a semantic model's conversion (`ops::ViewNote`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Code {
    Error(ErrorCode),
    Warning(WarningCode),
    Part,
    Note,
}

impl Code {
    /// The code's name, as the contract spells it; none for a part's.
    pub fn as_str(self) -> Option<&'static str> {
        match self {
            Code::Error(code) => Some(code.as_str()),
            Code::Warning(code) => Some(code.as_str()),
            Code::Part | Code::Note => None,
        }
    }
}

macro_rules! warning_codes {
    ($($variant:ident = $name:literal,)*) => {
        /// The codes of the warnings the core gives: one closed list, each
        /// spelled as it always has been on the wire.
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
            JsonSchema,
        )]
        pub enum WarningCode {
            $(
                #[serde(rename = $name)]
                $variant,
            )*
        }

        impl WarningCode {
            /// Every warning code, in the order the contract lists them.
            pub const ALL: &'static [WarningCode] = &[$(WarningCode::$variant,)*];

            /// The code's name, as the contract spells it.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(WarningCode::$variant => $name,)*
                }
            }
        }
    };
}

macro_rules! rule_of {
    () => {
        None
    };
    ($rule:literal) => {
        Some($rule)
    };
}

macro_rules! reason_of {
    () => {
        None
    };
    ($reason:ident) => {
        Some(RefusalReason::$reason)
    };
}

macro_rules! sentences {
    ($($variant:ident = $name:literal, $code:path $(, rule $rule:literal)? $(, reason $reason:ident)?;)*) => {
        /// What an error or a warning says: one variant per distinct
        /// sentence, each with the one template every host fills
        /// ([`crate::wording::template`]). The core picks it; a host only
        /// fills it.
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
            JsonSchema,
        )]
        pub enum Sentence {
            $(
                #[serde(rename = $name)]
                $variant,
            )*
        }

        impl Sentence {
            /// Every sentence, in the order the contract lists them.
            pub const ALL: &'static [Sentence] = &[$(Sentence::$variant,)*];

            /// The sentence's name, as the contract spells it.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Sentence::$variant => $name,)*
                }
            }

            /// The public code of an error or warning that says it.
            pub fn code(self) -> Code {
                use ErrorCode as E;
                use WarningCode as W;
                match self {
                    $(Sentence::$variant => Code::from($code),)*
                }
            }

            /// The rule an error that says it names in its `rule` field,
            /// the public detail a caller branches on; none where the
            /// error's site names its own, or none.
            pub fn rule(self) -> Option<&'static str> {
                match self {
                    $(Sentence::$variant => rule_of!($($rule)?),)*
                }
            }

            /// Why a request refused with it was refused
            /// ([`CoreError::refusal_reason`]); none where the error's
            /// site says, or none fits.
            pub fn reason(self) -> Option<RefusalReason> {
                match self {
                    $(Sentence::$variant => reason_of!($($reason)?),)*
                }
            }
        }
    };
}

impl From<ErrorCode> for Code {
    fn from(code: ErrorCode) -> Self {
        Code::Error(code)
    }
}

impl From<WarningCode> for Code {
    fn from(code: WarningCode) -> Self {
        Code::Warning(code)
    }
}

warning_codes! {
    ColumnAnalysisUnavailable = "COLUMN_ANALYSIS_UNAVAILABLE",
    FrameSchema = "FRAME_SCHEMA",
    BinaryTargetAsQuantity = "BINARY_TARGET_AS_QUANTITY",
    KeyNoValue = "KEY_NO_VALUE",
    KeyRepeats = "KEY_REPEATS",
    KeyDeclined = "KEY_DECLINED",
    TimeColumnsGuessed = "TIME_COLUMNS_GUESSED",
    ColumnsLeftOut = "COLUMNS_LEFT_OUT",
    TimeValuesUnread = "TIME_VALUES_UNREAD",
    DatesReadDayFirst = "DATES_READ_DAY_FIRST",
    KeyCandidatesTied = "KEY_CANDIDATES_TIED",
    LinkCannotJoin = "LINK_CANNOT_JOIN",
    TablesNameEachOther = "TABLES_NAME_EACH_OTHER",
    TwoWaysToATable = "TWO_WAYS_TO_A_TABLE",
    TableUnlinkable = "TABLE_UNLINKABLE",
    KeyNameShared = "KEY_NAME_SHARED",
    CandidatesUnscored = "CANDIDATES_UNSCORED",
    ContextConstant = "CONTEXT_CONSTANT",
    OutputsAbsent = "OUTPUTS_ABSENT",
    StepsUnexplained = "STEPS_UNEXPLAINED",
    ForecastCalls = "FORECAST_CALLS",
    RankingCalls = "RANKING_CALLS",
    GroupCalls = "GROUP_CALLS",
    MissingIndices = "MISSING_INDICES",
    ContextBeforeData = "CONTEXT_BEFORE_DATA",
    AnchorAfterData = "ANCHOR_AFTER_DATA",
    PredictionInPast = "PREDICTION_IN_PAST",
    PredictionInFuture = "PREDICTION_IN_FUTURE",
    Float32Overflow = "FLOAT32_OVERFLOW",
    ContextAfterAnchor = "CONTEXT_AFTER_ANCHOR",
    ContextLeaks = "CONTEXT_LEAKS",
    HopsIgnored = "HOPS_IGNORED",
    ContextCoverage = "CONTEXT_COVERAGE",
    ContextShort = "CONTEXT_SHORT",
    CandidatesWithoutPositives = "CANDIDATES_WITHOUT_POSITIVES",
    ContextCapped = "CONTEXT_CAPPED",
    TablesUnlinked = "TABLES_UNLINKED",
    TablesUnreached = "TABLES_UNREACHED",
    ColumnsUnread = "COLUMNS_UNREAD",
    FilterChoseExamples = "FILTER_CHOSE_EXAMPLES",
    StaticRangeIncomplete = "STATIC_RANGE_INCOMPLETE",
    StaticRangeMissingAmounts = "STATIC_RANGE_MISSING_AMOUNTS",
    DataCoverageUnknown = "DATA_COVERAGE_UNKNOWN",
    ContextCoverageAdjusted = "CONTEXT_COVERAGE_ADJUSTED",
    ContextCoverageShortage = "CONTEXT_COVERAGE_SHORTAGE",
    ContextAnswers = "CONTEXT_ANSWERS",
    TargetHidden = "TARGET_HIDDEN",
    TargetCopy = "TARGET_COPY",
    NullKeysLeftOut = "NULL_KEYS_LEFT_OUT",
    DateLiteralDayFirst = "DATE_LITERAL_DAY_FIRST",
    InvalidStringEscape = "INVALID_STRING_ESCAPE",
    ViewReadInPart = "VIEW_READ_IN_PART",
    SeedIgnored = "SEED_IGNORED",
    SessionCleanup = "SESSION_CLEANUP",
    RouteChosen = "ROUTE_CHOSEN",
    ValueEntity = "VALUE_ENTITY",
    CompositeLinks = "COMPOSITE_LINKS",
    UnlinkedRows = "UNLINKED_ROWS",
}

sentences! {
    SessionCleanup = "session_cleanup", W::SessionCleanup;
    DirectColumnNames = "direct_column_names", E::InvalidRequest;
    DirectConstantClass = "direct_constant_class", W::FrameSchema;
    DirectNativeConstantClass = "direct_native_constant_class", W::FrameSchema;
    DirectConstantRegression = "direct_constant_regression", W::FrameSchema;
    DirectNativeConstantRegression = "direct_native_constant_regression", W::FrameSchema;
    DirectDuplicateColumns = "direct_duplicate_columns", E::InvalidRequest;
    DirectEmpty = "direct_empty", E::InvalidRequest;
    DirectExtra = "direct_extra", E::InvalidRequest;
    DirectFloatPrecision = "direct_float_precision", E::InvalidRequest;
    DirectFrame = "direct_frame", E::InvalidRequest;
    DirectNativeTableEntryName = "direct_native_table_entry_name", E::InvalidRequest;
    DirectNativeNameEmpty = "direct_native_name_empty", E::InvalidRequest;
    DirectNativeNameCharacters = "direct_native_name_characters", E::InvalidRequest;
    DirectNativeSchemaColumns = "direct_native_schema_columns", E::InvalidRequest;
    DirectNativeRelated = "direct_native_related", E::UnsupportedRequest;
    DirectNativeMultilabel = "direct_native_multilabel", E::UnsupportedRequest;
    DirectNativeTargetMissing = "direct_native_target_missing", E::InvalidRequest;
    DirectNativeTargetScored = "direct_native_target_scored", E::InvalidRequest;
    DirectNativeExtra = "direct_native_extra", E::InvalidRequest;
    DirectNativeDuplicateColumns = "direct_native_duplicate_columns", E::InvalidRequest;
    DirectNativeColumnNames = "direct_native_column_names", E::InvalidRequest;
    DirectNativeMissing = "direct_native_missing", E::InvalidRequest;

    DirectKnownTarget = "direct_known_target", E::InvalidRequest;
    DirectMissing = "direct_missing", E::InvalidRequest;
    DirectNativeIdMismatch = "direct_native_id_mismatch", E::InvalidResponse;
    DirectNativeFailure = "direct_native_failure", E::InvalidRequest;
    DirectNullableCast = "direct_nullable_cast", E::InvalidRequest;
    DirectOptionInteger = "direct_option_integer", E::InvalidRequest;
    DirectOptionCycle = "direct_option_cycle", E::InvalidRequest;
    DirectOptionDepth = "direct_option_depth", E::InvalidRequest;
    DirectRelated = "direct_related", E::UnsupportedRequest;
    DirectSchemaColumns = "direct_schema_columns", E::InvalidRequest;
    DirectSchemaMissing = "direct_schema_missing", E::InvalidRequest;
    DirectScored = "direct_scored", E::InvalidRequest;
    DirectTargetMissing = "direct_target_missing", E::InvalidRequest;
    DirectTargetScored = "direct_target_scored", E::InvalidRequest;
    TabularMissingRowIndex = "tabular_missing_row_index", E::InvalidResponse;
    DirectMultilabel = "direct_multilabel", E::UnsupportedRequest;
    DirectRelationalFrames = "direct_relational_frames", E::UnsupportedRequest;
    DirectNameEmpty = "direct_name_empty", E::InvalidRequest;
    DirectNameCharacters = "direct_name_characters", E::InvalidRequest;
    DirectTask = "direct_task", E::InvalidRequest;
    DirectOverlap = "direct_overlap", W::FrameSchema;
    DirectNativeMissingKey = "direct_native_missing_key", W::FrameSchema;
    DirectKeyRepeated = "direct_key_repeated", W::KeyRepeats;
    DirectKeyMissing = "direct_key_missing", E::InvalidRequest;
    DirectKeyMissingPart = "direct_key_missing_part", E::InvalidRequest;
    DirectKeyNotUnique = "direct_key_not_unique", E::InvalidRequest;
    DirectKeyComposite = "direct_key_composite", W::KeyRepeats;
    DirectKeyNoComposite = "direct_key_no_composite", W::KeyRepeats;
    DirectCategoricalPopulation = "direct_categorical_population", W::FrameSchema;
    DirectDatesAsText = "direct_dates_as_text", W::FrameSchema;
    DirectTextCategorical = "direct_text_categorical", W::FrameSchema;
    ArrowTabularInput = "arrow_tabular_input", E::InvalidRequest;
    DirectUnfinished = "direct_unfinished", E::UnsupportedRequest;
    DirectUnknownModel = "direct_unknown_model", E::UnknownModel;
    DirectWireFraction = "direct_wire_fraction", E::InvalidRequest;
    DirectWireNonFinite = "direct_wire_non_finite", E::InvalidRequest;
    DirectWireRange = "direct_wire_range", E::InvalidRequest;
    DirectNativeFraction = "direct_native_fraction", E::InvalidRequest;
    DirectNativeNonFinite = "direct_native_non_finite", E::InvalidRequest;
    DirectNativeRange = "direct_native_range", E::InvalidRequest;
    DirectNativeIntegerRange = "direct_native_integer_range", E::InvalidRequest;
    DirectNativeIntegralPrecision = "direct_native_integral_precision", E::InvalidRequest;
    DirectNativeDecimalMagnitude = "direct_native_decimal_magnitude", E::InvalidRequest;
    DirectNativePrecision = "direct_native_precision", E::InvalidRequest;
    DirectNativeBytes = "direct_native_bytes", E::UnsupportedRequest;
    DirectNativeContainer = "direct_native_container", E::UnsupportedRequest;
    TabularIdMismatch = "tabular_id_mismatch", E::InvalidResponse;
    TabularRowBounds = "tabular_row_bounds", E::InvalidResponse;
    TabularRowRepeated = "tabular_row_repeated", E::InvalidResponse;
    TabularRowsUnanswered = "tabular_rows_unanswered", E::InvalidResponse;
    RequestSplitInvalid = "request_split_invalid", E::InvalidRequest;
    TimeSeriesInput = "time_series_input", E::InvalidRequest;
    LabelsInvalid = "labels_invalid", E::InvalidRequest;
    FeatureImportanceScore = "feature_importance_score", E::InvalidRequest;
    ResultMergeColumns = "result_merge_columns", E::InvalidRequest;
    ResultMergeManualIdentity = "result_merge_manual_identity", E::InvalidRequest;
    ResultMergeEmpty = "result_merge_empty", E::InternalError;
    ResultMergeModels = "result_merge_models", E::InternalError;
    ResultMergeOutputs = "result_merge_outputs", E::InternalError;
    ResultMergeCandidateType = "result_merge_candidate_type", E::InternalError;
    Internal = "internal", E::InternalError;
    ProviderFailed = "provider_failed", E::ProviderError;
    TransportFailed = "transport_failed", E::TransportError;
    UnknownReply = "unknown_reply", E::UnknownReply;
    ReplyMissing = "reply_missing", E::ReplyMissing;
    WrongReply = "wrong_reply", E::WrongReply;
    RunFinished = "run_finished", E::RunFinished;
    RunCancelled = "run_cancelled", E::RunCancelled;
    RunPoisoned = "run_poisoned", E::RunPoisoned;
    RunBusy = "run_busy", E::RunBusy;
    InvalidMessage = "invalid_message", E::InvalidMessage;
    UnknownModel = "unknown_model", E::UnknownModel;
    MissingExtra = "missing_extra", E::MissingExtra;
    FrameSessionInput = "frame_session_input", E::InvalidRequest;
    SessionsUnsupported = "sessions_unsupported", E::SessionsUnsupported;
    RelationNoPart = "relation_no_part", E::InvalidRequest, rule "relation";
    RelationTooManyParts = "relation_too_many_parts", E::UnsupportedRequest, rule "relation";
    DerivedRelationUnread = "derived_relation_unread", E::UnsupportedRequest, rule "derived_relation";
    DerivedRelationMalformed = "derived_relation_malformed", E::InvalidRequest, rule "derived_relation";
    MetricViewAsTable = "metric_view_as_table", E::InvalidRequest, rule "metric_view";
    KeySetTypeUnbound = "key_set_type_unbound", E::UnsupportedRequest;
    KeySetIntegerRange = "key_set_integer_range", E::InvalidRequest;
    DataRequestRefused = "data_request_refused", E::InvalidRequest;
    UnsupportedType = "unsupported_type", E::UnsupportedType;
    NotYetDescribe = "not_yet_describe", E::UnsupportedRequest;
    ColumnTypeUnsupported = "column_type_unsupported", E::UnsupportedRequest, rule "column_type";
    EmptyTable = "empty_table", E::InvalidRequest;
    TableNameEmpty = "table_name_empty", E::InvalidRequest;
    TableNameCharacters = "table_name_characters", E::InvalidRequest;
    TimeOutsideYears = "time_outside_years", E::ValueOutOfRange;
    NoTable = "no_table", E::InvalidRequest;
    KeyNotNames = "key_not_names", E::InvalidRequest, rule "key_not_names";
    KeyNotNamesGiven = "key_not_names_given", E::InvalidRequest, rule "key_not_names";
    TimeColumnNotAName = "time_column_not_a_name", E::InvalidRequest, rule "time_column_not_a_name";
    TimeColumnNotANameGiven = "time_column_not_a_name_given", E::InvalidRequest, rule "time_column_not_a_name";
    ColumnNotAName = "column_not_a_name", E::InvalidRequest;
    ColumnNotANameGiven = "column_not_a_name_given", E::InvalidRequest;
    EmptyKey = "empty_key", E::InvalidRequest;
    NoColumn = "no_column", E::InvalidRequest;
    KeyColumnTwice = "key_column_twice", E::InvalidRequest, rule "key_column_twice";
    KeyCannotIdentify = "key_cannot_identify", E::InvalidRequest;
    MeaningNotCarried = "meaning_not_carried", E::InvalidRequest;
    NotASemanticType = "not_a_semantic_type", E::InvalidRequest;
    NotASemanticTypeGiven = "not_a_semantic_type_given", E::InvalidRequest;
    NotASemanticTypeUnread = "not_a_semantic_type_unread", E::InvalidRequest;
    LeftOutKey = "left_out_key", E::InvalidRequest;
    LeftOutTimeColumn = "left_out_time_column", E::InvalidRequest;
    NotARelationship = "not_a_relationship", E::InvalidRequest;
    NotARelationshipGiven = "not_a_relationship_given", E::InvalidRequest;
    LinkUnheld = "link_unheld", E::InvalidRequest;
    LinkNotTheKey = "link_not_the_key", E::InvalidRequest;
    LinkNoKey = "link_no_key", E::InvalidRequest;
    LinkCompositeKey = "link_composite_key", E::InvalidRequest;
    LinkTypes = "link_types", E::InvalidRequest;
    LinkSeveralNotTheKey = "link_several_not_the_key", E::InvalidRequest;
    LinkSeveralNoKey = "link_several_no_key", E::InvalidRequest;
    LinkSeveralTypes = "link_several_types", E::InvalidRequest;
    PrimaryKeyAsForeignKey = "primary_key_as_foreign_key", E::InvalidRequest;
    EdgeKeyTypes = "edge_key_types", E::InvalidRequest;
    ColumnNotInSource = "column_not_in_source", E::InvalidRequest;
    ColumnTypeUnmatched = "column_type_unmatched", E::InvalidRequest;
    SchemaTableTwice = "schema_table_twice", E::InvalidRequest;
    SchemaColumnTwice = "schema_column_twice", E::InvalidRequest;
    IncompatibleSemanticType = "incompatible_semantic_type", E::InvalidRequest;
    KeyNotUniqueColumn = "key_not_unique_column", E::InvalidRequest, rule "key_not_unique";
    KeyNotUniqueColumns = "key_not_unique_columns", E::InvalidRequest, rule "key_not_unique";
    KeyNotUniqueUnenforced = "key_not_unique_unenforced", E::InvalidRequest, rule "key_not_unique";
    KeyMissingValuesColumn = "key_missing_values_column", E::InvalidRequest, rule "key_missing_values";
    KeyMissingValuesColumns = "key_missing_values_columns", E::InvalidRequest, rule "key_missing_values";
    KeyNoValueColumn = "key_no_value_column", W::KeyNoValue;
    KeyNoValueColumns = "key_no_value_columns", W::KeyNoValue;
    KeyRepeatsColumn = "key_repeats_column", W::KeyRepeats;
    KeyRepeatsColumns = "key_repeats_columns", W::KeyRepeats;
    KeyDeclined = "key_declined", W::KeyDeclined;
    KeyDeclinedFrame = "key_declined_frame", W::KeyDeclined;
    TableUnlinkable = "table_unlinkable", W::TableUnlinkable;
    TableUnlinkableColumns = "table_unlinkable_columns", W::TableUnlinkable;
    TableUnlinkableShared = "table_unlinkable_shared", W::TableUnlinkable;
    TableUnlinkableColumnsShared = "table_unlinkable_columns_shared", W::TableUnlinkable;
    KeyNameShared = "key_name_shared", W::KeyNameShared;
    TimeColumnsTakenEarliest = "time_columns_taken_earliest", W::TimeColumnsGuessed;
    TimeColumnsTakenInsteadOf = "time_columns_taken_instead_of", W::TimeColumnsGuessed;
    TimeThroughLink = "time_through_link", W::TimeColumnsGuessed;
    TimePathsSeveral = "time_paths_several", E::InvalidRequest;
    TimeColumnsTakenInsteadOfMany = "time_columns_taken_instead_of_many", W::TimeColumnsGuessed;
    TimeColumnsTakenUncheckedEmpty = "time_columns_taken_unchecked_empty", W::TimeColumnsGuessed;
    TimeColumnsTakenUncheckedSparse = "time_columns_taken_unchecked_sparse", W::TimeColumnsGuessed;
    TimeColumnsTakenUncheckedConstantWhereHeld = "time_columns_taken_unchecked_constant_where_held", W::TimeColumnsGuessed;
    TimeColumnsTakenUncheckedConstant = "time_columns_taken_unchecked_constant", W::TimeColumnsGuessed;
    TimeColumnsTakenEditStamp = "time_columns_taken_edit_stamp", W::TimeColumnsGuessed;
    TimeColumnsRefusedEmpty = "time_columns_refused_empty", W::TimeColumnsGuessed;
    TimeColumnsRefusedSparse = "time_columns_refused_sparse", W::TimeColumnsGuessed;
    TimeColumnsRefusedConstantWhereHeld = "time_columns_refused_constant_where_held", W::TimeColumnsGuessed;
    TimeColumnsRefusedConstant = "time_columns_refused_constant", W::TimeColumnsGuessed;
    TimeColumnsRefusedLoadStamp = "time_columns_refused_load_stamp", W::TimeColumnsGuessed;
    TimeColumnsRefusedEditStamp = "time_columns_refused_edit_stamp", W::TimeColumnsGuessed;
    TimeColumnsRefusedBirthDate = "time_columns_refused_birth_date", W::TimeColumnsGuessed;
    ColumnsLeftOut = "columns_left_out", W::ColumnsLeftOut;
    TimeValuesUnread = "time_values_unread", W::TimeValuesUnread;
    LinkedTimeValuesMissing = "linked_time_values_missing", W::TimeValuesUnread;
    TimeValuesFar = "time_values_far", W::TimeValuesUnread;
    TimeValuesFarEmptied = "time_values_far_emptied", W::TimeValuesUnread;
    DatesReadDayFirst = "dates_read_day_first", W::DatesReadDayFirst;
    BinaryTargetAsQuantity = "binary_target_as_quantity", W::BinaryTargetAsQuantity;
    KeyCandidatesTied = "key_candidates_tied", W::KeyCandidatesTied;
    LinkCannotJoinNotTheKey = "link_cannot_join_not_the_key", W::LinkCannotJoin;
    LinkCannotJoinNoKey = "link_cannot_join_no_key", W::LinkCannotJoin;
    LinkCannotJoinCompositeKey = "link_cannot_join_composite_key", W::LinkCannotJoin;
    LinkCannotJoinTypes = "link_cannot_join_types", W::LinkCannotJoin;
    TablesNameEachOther = "tables_name_each_other", W::TablesNameEachOther;
    TwoWaysToATable = "two_ways_to_a_table", W::TwoWaysToATable;
    NoTables = "no_tables", E::InvalidRequest, rule "no_tables";
    SourceNoPart = "source_no_part", E::InvalidRequest, rule "relation";
    SourceNameEmpty = "source_name_empty", E::InvalidRequest;
    TableNamedTwice = "table_named_twice", E::InvalidRequest;
    NoSuchTable = "no_such_table", E::InvalidRequest, rule "no_such_table";
    NoSuchTableInSource = "no_such_table_in_source", E::InvalidRequest, rule "no_such_table";
    ProviderSchemaMismatch = "provider_schema_mismatch", E::ProviderSchemaMismatch;
    ProviderTotalInteger = "provider_total_integer", E::ProviderSchemaMismatch;
    ValueNotANumber = "value_not_a_number", E::ProviderSchemaMismatch;
    Undeclared = "undeclared", E::UnsupportedRequest;
    SeedPastRange = "seed_past_range", E::InvalidRequest;
    BigIntegerPastType = "big_integer_past_type", E::ValueOutOfRange;
    DateLiteralPacked = "date_literal_packed", E::InvalidRequest, rule "date_literal_packed";
    LocalZoneUnread = "local_zone_unread", E::InvalidRequest;
    ClockPastYears = "clock_past_years", E::InvalidRequest;
    UnknownZone = "unknown_zone", E::InvalidRequest;
    TestOperationRefused = "test_operation_refused", E::InvalidRequest;
    FallbackLimit = "fallback_limit", E::UnsupportedRequest, rule "fallback_limit";
    StepTooLarge = "step_too_large", E::UnsupportedRequest, rule "step_rows";
    RouteKeyLimit = "route_key_limit", E::UnsupportedRequest, rule "route_keys";
    FallbackUnordered = "fallback_unordered", E::UnsupportedRequest, rule "fallback";
    FallbackTimePast = "fallback_time_past", E::UnsupportedRequest, rule "fallback";
    FallbackTimeType = "fallback_time_type", E::UnsupportedRequest, rule "fallback";
    FallbackNoColumn = "fallback_no_column", E::UnsupportedRequest, rule "fallback";
    FallbackSeedTypes = "fallback_seed_types", E::UnsupportedRequest, rule "fallback";
    FallbackExpression = "fallback_sql_expression", E::UnsupportedRequest, rule "fallback";
    FallbackTextOrder = "fallback_text_order", E::UnsupportedRequest, rule "fallback";
    HostClockNotUtc = "host_clock_not_utc", E::InvalidRequest;
    StateVersion = "state_version", E::InvalidRequest;
    StateUnread = "state_unread", E::InvalidRequest;
    SeedNegative = "seed_negative", E::InvalidRequest;
    SamplerStateVersion = "sampler_state_version", E::InvalidRequest;
    OptionValuesUnread = "option_values_unread", E::InvalidRequest;
    CandidatesNotRanked = "candidates_not_ranked", E::InvalidRequest, rule "candidates_not_ranked";
    RankingStatistic = "ranking_statistic", E::InvalidRequest, rule "ranking_statistic";
    RankingColumn = "ranking_column", E::InvalidRequest, rule "ranking_column";
    CandidatesMissing = "candidates_missing", E::InvalidRequest, rule "candidates_missing";
    CandidatesEmpty = "candidates_empty", E::InvalidRequest, rule "candidates_empty";
    CandidatePredictionInvalid = "candidate_prediction_invalid", E::InvalidRequest;
    CandidatePredictionTimeout = "candidate_prediction_timeout", E::InvalidRequest;
    CandidateScoresInvalid = "candidate_scores_invalid", E::InvalidResponse;
    CandidatesLimit = "candidates_limit", E::InvalidRequest, rule "candidates_limit";
    TooManySteps = "too_many_steps", E::InvalidRequest, rule "too_many_parts";
    RankingOutputsNone = "ranking_outputs_none", E::InvalidRequest, rule "ranking_outputs";
    RankingOutputUnknown = "ranking_output_unknown", E::InvalidRequest, rule "ranking_outputs";
    RankingOutputsUnknown = "ranking_outputs_unknown", E::InvalidRequest, rule "ranking_outputs";
    RankingUnscoredOne = "ranking_unscored_one", E::UnsupportedRequest, rule "ranking_unscored";
    RankingUnscoredSeveral = "ranking_unscored_several", E::UnsupportedRequest, rule "ranking_unscored";
    CandidatesUnscoredOne = "candidates_unscored_one", W::CandidatesUnscored;
    CandidatesUnscoredSeveral = "candidates_unscored_several", W::CandidatesUnscored;
    BatchedPartRanking = "batched_part_ranking", E::UnsupportedRequest, rule "batched_part";
    BatchedPartForecast = "batched_part_forecast", E::UnsupportedRequest, rule "batched_part";
    CandidateMissing = "candidate_missing", E::InvalidRequest, rule "candidate_missing";
    CandidateBool = "candidate_bool", E::InvalidRequest, rule "candidate_bool";
    CandidateUnreadable = "candidate_unreadable", E::InvalidRequest, rule "candidate_unreadable";
    CandidateNotExact = "candidate_not_exact", E::InvalidRequest, rule "candidate_not_exact";
    CandidateNotWhole = "candidate_not_whole", E::InvalidRequest, rule "candidate_not_whole";
    CandidateUnwritable = "candidate_unwritable", E::InvalidRequest, rule "candidate_unwritable";
    CandidateType = "candidate_type", E::UnsupportedRequest, rule "candidate_type";
    ProbabilitiesUnread = "probabilities_unread", E::InternalError;
    ProbabilitiesNone = "probabilities_none", E::InternalError;
    NotYetPredict = "not_yet_predict", E::UnsupportedRequest;
    ResponseUnread = "response_unread", E::InvalidResponse;
    ExplanationNotAMapping = "explanation_not_a_mapping", E::InvalidResponse;
    MetadataNotAMapping = "metadata_not_a_mapping", E::InvalidResponse;
    ModelLacksShape = "model_lacks_shape", E::UnsupportedRequest;
    ModelLacksTask = "model_lacks_task", E::UnsupportedRequest;
    TemporalLinkUnserved = "temporal_link_unserved", E::UnsupportedRequest, rule "temporal_link_prediction", reason UnsupportedTheme;
    ModelLacksOutputs = "model_lacks_outputs", E::UnsupportedRequest;
    NoContextRows = "no_context_rows", E::UnsupportedRequest;
    TooManyClasses = "too_many_classes", E::UnsupportedRequest;
    OneClassColumn = "one_class_column", E::UnsupportedRequest;
    OneClassPredicted = "one_class_predicted", E::UnsupportedRequest;
    OneClassQuestion = "one_class_question", E::UnsupportedRequest;
    OneClassAnswer = "one_class_answer", E::UnsupportedRequest;
    ContextConstantColumn = "context_constant_column", W::ContextConstant;
    ContextConstantPredicted = "context_constant_predicted", W::ContextConstant;
    ContextConstantQuestion = "context_constant_question", W::ContextConstant;
    ContextConstantAnswer = "context_constant_answer", W::ContextConstant;
    ColumnAnalysisUnavailable = "column_analysis_unavailable", W::ColumnAnalysisUnavailable;
    OutputsAbsent = "outputs_absent", W::OutputsAbsent;
    DirectOutputsAbsent = "direct_outputs_absent", W::OutputsAbsent;
    StepsUnexplained = "steps_unexplained", W::StepsUnexplained;
    ExplanationOneEntity = "explanation_one_entity", E::UnsupportedRequest;
    ExplanationFastMode = "explanation_fast_mode", E::UnsupportedRequest;
    OptionsUnread = "options_unread", E::UnsupportedRequest;
    OptionsUnreadStatistic = "options_unread_statistic", E::UnsupportedRequest;
    OutputsNone = "outputs_none", E::InvalidRequest;
    NotFinite = "not_finite", E::InvalidRequest;
    PastInt64 = "past_int64", E::InvalidRequest;
    ColumnTimePastNanoseconds = "column_time_past_nanoseconds", E::ValueOutOfRange;
    PayloadTimePastNanoseconds = "payload_time_past_nanoseconds", E::ValueOutOfRange;
    LagNegative = "lag_negative", E::InvalidRequest;
    LagNotWhole = "lag_not_whole", E::InvalidRequest;
    LagNotANumber = "lag_not_a_number", E::InvalidRequest;
    LagPastTimes = "lag_past_times", E::ValueOutOfRange;
    NumContextSamplesNotWhole = "num_context_samples_not_whole", E::InvalidRequest;
    NumContextSamplesBelowOne = "num_context_samples_below_one", E::InvalidRequest;
    NumHopsNotWhole = "num_hops_not_whole", E::InvalidRequest;
    NumHopsNone = "num_hops_none", E::InvalidRequest;
    RandomSeedNotWhole = "random_seed_not_whole", E::InvalidRequest;
    TopKNotWhole = "top_k_not_whole", E::InvalidRequest;
    TopKOutOfRange = "top_k_out_of_range", E::InvalidRequest;
    RankedTopKOutOfRange = "ranked_top_k_out_of_range", E::InvalidRequest;
    RowsPerCall = "rows_per_call", E::InvalidRequest;
    ContextTimeLimit = "context_time_limit", E::InvalidRequest;
    ContextStep = "context_step", E::InvalidRequest;
    ContextSampling = "context_sampling", E::InvalidRequest;
    MaxPqIterationsNotAWholeNumber = "max_pq_iterations_not_a_whole_number", E::InvalidRequest;
    IterationsBelowOne = "iterations_below_one", E::InvalidRequest;
    OptionNotWhole = "option_not_whole", E::InvalidRequest;
    OptionUnknown = "option_unknown", E::InvalidRequest;
    OptionNotABoolean = "option_not_a_boolean", E::InvalidRequest;
    OptionValueNotFinite = "option_value_not_finite", E::InvalidRequest;
    NeighborsNotASequence = "neighbors_not_a_sequence", E::InvalidRequest;
    HopNotWhole = "hop_not_whole", E::InvalidRequest;
    HopNegative = "hop_negative", E::InvalidRequest;
    NeighborLookbackRange = "neighbor_lookback_range", E::ValueOutOfRange;
    NeighborLookbackNotNumeric = "neighbor_lookback_not_numeric", E::InvalidRequest;
    ContextAnchorNotATime = "context_anchor_not_a_time", E::InvalidRequest;
    ExcludedNotAMapping = "excluded_not_a_mapping", E::InvalidRequest;
    ExcludedNotASequence = "excluded_not_a_sequence", E::InvalidRequest;
    StatisticUnknown = "statistic_unknown", E::InvalidRequest;
    StatisticNotARegression = "statistic_not_a_regression", E::InvalidRequest;
    SamplingHopsLimit = "sampling_hops_limit", E::UnsupportedRequest;
    NoHopNumHops = "no_hop_num_hops", E::InvalidRequest;
    NoHopNumNeighbors = "no_hop_num_neighbors", E::InvalidRequest;
    InferenceRunModeInvalid = "inference_run_mode_invalid", E::InvalidRequest;
    InferenceConfigNotAnObject = "inference_config_not_an_object", E::InvalidRequest;
    InferenceOptionUnknown = "inference_option_unknown", E::InvalidRequest;
    InferenceOptionNotABoolean = "inference_option_not_a_boolean", E::InvalidRequest;
    InferenceOptionNotOneToFour = "inference_option_not_one_to_four", E::InvalidRequest;
    InferenceOptionNotFinite = "inference_option_not_finite", E::InvalidRequest;
    InferenceOptionNotTransforms = "inference_option_not_transforms", E::InvalidRequest;
    InferenceOptionNotAnOutputType = "inference_option_not_an_output_type", E::InvalidRequest;
    SamplerStateUnread = "sampler_state_unread", E::InvalidRequest;
    TimeConstantOffset = "time_constant_offset", E::InvalidRequest;
    TimeConstantPast = "time_constant_past", E::InvalidRequest;
    TimeSeriesIrregular = "time_series_irregular", W::FrameSchema;
    FrameRowsDropped = "frame_rows_dropped", W::FrameSchema;
    UndatedRowsUncounted = "undated_rows_uncounted", W::FrameSchema;
    TimestampFormatUnread = "timestamp_format_unread", E::InvalidRequest;
    TimeNumberNoDate = "time_number_no_date", E::InvalidRequest;
    FrameTimeUnread = "frame_time_unread", E::InvalidRequest;
    FrameTimeEmpty = "frame_time_empty", E::InvalidRequest;
    FrameTimeOrder = "frame_time_order", E::InvalidRequest;
    TimeColumnNotATime = "time_column_not_a_time", E::InvalidRequest;
    OptionsWithoutValues = "options_without_values", E::InvalidRequest;
    CompositeKeyFloat = "composite_key_float", E::InvalidRequest;
    CompositeKeyNameLong = "composite_key_name_long", E::InvalidRequest;
    CompositeKeyNameTaken = "composite_key_name_taken", E::InvalidRequest;
    ReservedName = "reserved_name", E::InvalidRequest;
    ReservedNames = "reserved_names", E::InvalidRequest;
    SchemaObservation = "schema_observation", W::FrameSchema;
    InputExcluded = "input_excluded", W::FrameSchema;
    SchemaRefinement = "schema_refinement", E::InvalidRequest;
    RelationshipTargetRepeated = "relationship_target_repeated", E::InvalidRequest;
    UnlinkedRowsMissingOne = "unlinked_rows_missing_one", W::UnlinkedRows;
    UnlinkedRowsMissingSeveral = "unlinked_rows_missing_several", W::UnlinkedRows;
    UnlinkedRowsUnmatchedOne = "unlinked_rows_unmatched_one", W::UnlinkedRows;
    UnlinkedRowsUnmatchedSeveral = "unlinked_rows_unmatched_several", W::UnlinkedRows;
    UnlinkedRowsMissingOneUnmatchedOne = "unlinked_rows_missing_one_unmatched_one", W::UnlinkedRows;
    UnlinkedRowsMissingOneUnmatchedSeveral = "unlinked_rows_missing_one_unmatched_several", W::UnlinkedRows;
    UnlinkedRowsMissingSeveralUnmatchedOne = "unlinked_rows_missing_several_unmatched_one", W::UnlinkedRows;
    UnlinkedRowsMissingSeveralUnmatchedSeveral = "unlinked_rows_missing_several_unmatched_several", W::UnlinkedRows;
    UnlinkedRowsUncounted = "unlinked_rows_uncounted", W::UnlinkedRows;
    UnlinkedRowsUnmatchedOneGroup = "unlinked_rows_unmatched_one_group", W::UnlinkedRows;
    UnlinkedRowsUnmatchedSeveralGroup = "unlinked_rows_unmatched_several_group", W::UnlinkedRows;
    UnlinkedRowsUncountedGroup = "unlinked_rows_uncounted_group", W::UnlinkedRows;
    UnlinkedRowsReachedOneGroup = "unlinked_rows_reached_one_group", W::UnlinkedRows;
    UnlinkedRowsReachedSeveralGroup = "unlinked_rows_reached_several_group", W::UnlinkedRows;
    SchemaLinkUnread = "schema_link_unread", E::InvalidRequest;
    WireReservedOne = "wire_reserved_one", E::InvalidSchema;
    WireReservedSeveral = "wire_reserved_several", E::InvalidSchema;
    IndicesAbsent = "indices_absent", E::InvalidRequest;
    IndicesNotOneColumn = "indices_not_one_column", E::InvalidRequest;
    IndicesEmpty = "indices_empty", E::InvalidRequest;
    IndexMissing = "index_missing", E::InvalidRequest;
    AnchorEntityNotStatic = "anchor_entity_not_static", E::InvalidRequest;
    AnchorEntityNoTimeColumn = "anchor_entity_no_time_column", E::InvalidRequest;
    AnchorEntityNotShared = "anchor_entity_not_shared", E::InvalidRequest;
    IterationsWholeForWindow = "iterations_whole_for_window", E::InvalidRequest;
    EntityTableEmpty = "entity_table_empty", E::InvalidRequest;
    EntityKeyMissing = "entity_key_missing", E::InvalidRequest;
    TargetNotAFeature = "target_not_a_feature", E::InvalidRequest;
    HeldBySeveralRowsOne = "held_by_several_rows_one", E::InvalidRequest;
    HeldBySeveralRows = "held_by_several_rows", E::InvalidRequest;
    HeldBySeveralRowsMany = "held_by_several_rows_many", E::InvalidRequest;
    FrameNativeCaller = "frame_native_caller", E::InvalidRequest;
    FrameTaskReferences = "frame_task_references", E::InvalidRequest;
    FrameKeyMissingParts = "frame_key_missing_parts", E::InvalidRequest;
    FrameNoValidRows = "frame_no_valid_rows", E::InvalidRequest;
    SampledContextChanged = "sampled_context_changed", E::InvalidRequest;
    UnknownFilterValue = "unknown_filter_value", E::InvalidRequest, reason UnknownValue;
    UnknownFilterValueWithMatches = "unknown_filter_value_with_matches", E::InvalidRequest, reason UnknownValue;
    NotInTable = "not_in_table", E::InvalidRequest, reason UnknownValue;
    Unresolved = "unresolved", E::InvalidRequest;
    AnchorNotATime = "anchor_not_a_time", E::InvalidRequest;
    AnchorBeforeData = "anchor_before_data", E::InvalidRequest, reason NotEnoughHistory;
    ContextBeforeDataRefused = "context_before_data_refused", E::InvalidRequest, reason NotEnoughHistory;
    ExcludedUnknownTable = "excluded_unknown_table", E::InvalidRequest;
    ExcludedNotAFeature = "excluded_not_a_feature", E::InvalidRequest;
    NullComparedNowhere = "null_compared_nowhere", E::InvalidRequest;
    NoUniqueForeignKey = "no_unique_foreign_key", E::InvalidRequest;
    ReferenceReadAsNow = "reference_read_as_now", W::RouteChosen;
    CompositeLinksRead = "composite_links_read", W::CompositeLinks;
    CompositeLinkTypes = "composite_link_types", W::CompositeLinks;
    CompositeLinkNotTheKey = "composite_link_not_the_key", W::CompositeLinks;
    ValuesReadAsNow = "values_read_as_now", W::ValueEntity;
    ValuesReadAsNowChild = "values_read_as_now_child", W::ValueEntity;
    ValuesNullsLeftOut = "values_nulls_left_out", W::ValueEntity;
    ValuesNearDuplicates = "values_near_duplicates", W::ValueEntity;
    ValuesNearUnique = "values_near_unique", W::ValueEntity;
    ValuesHopTaken = "values_hop_taken", W::ValueEntity;
    ValuesNeighborDropped = "values_neighbor_dropped", W::ValueEntity;
    GroupHopsTaken = "group_hops_taken", W::ValueEntity;
    GroupNeighborsDropped = "group_neighbors_dropped", W::ValueEntity;
    ValuesAbsent = "values_absent", E::InvalidRequest, reason UnknownValue;
    ValuesAbsentNear = "values_absent_near", E::InvalidRequest, reason UnknownValue;
    ContextTooRestrictive = "context_too_restrictive", E::InvalidRequest;
    NoEntityAtAnchor = "no_entity_at_anchor", E::InvalidRequest, reason NotEnoughHistory;
    NoEntityAtAnchorLater = "no_entity_at_anchor_later", E::InvalidRequest, reason NotEnoughHistory;
    NoEntityPassed = "no_entity_passed", E::InvalidRequest;
    AnchorTooLate = "anchor_too_late", E::InvalidRequest, reason NotEnoughHistory;
    NoEntityPassedSeveral = "no_entity_passed_several", E::InvalidRequest;
    NoLabel = "no_label", E::InvalidRequest;
    NoLabelFiltered = "no_label_filtered", E::InvalidRequest;
    IndicesNoneListed = "indices_none_listed", E::InvalidRequest;
    IndicesOutsideList = "indices_outside_list", W::FilterChoseExamples;
    AnchorTooLateSeveral = "anchor_too_late_several", E::InvalidRequest, reason NotEnoughHistory;
    ForecastCalls = "forecast_calls", W::ForecastCalls;
    CandidatePredictionCalls = "candidate_prediction_calls", W::RankingCalls;
    RankingCalls = "ranking_calls", W::RankingCalls;
    GroupCallsOne = "group_calls_one", W::GroupCalls;
    GroupCalls = "group_calls", W::GroupCalls;
    TooManyGroupsOne = "too_many_groups_one", E::InvalidRequest, reason TooManyCombinations;
    TooManyGroups = "too_many_groups", E::InvalidRequest, reason TooManyCombinations;
    MaxGroups = "max_groups", E::InvalidRequest;
    ForecastTopK = "forecast_top_k", E::InvalidRequest, rule "forecast_top_k";
    ForecastAssuming = "forecast_assuming", E::InvalidRequest, rule "forecast_assuming";
    NotYetMaterialize = "not_yet_materialize", E::UnsupportedRequest;
    MissingIndexTable = "missing_index_table", W::MissingIndices;
    MissingIndexTables = "missing_index_tables", W::MissingIndices;
    MissingIndicesTable = "missing_indices_table", W::MissingIndices;
    MissingIndicesTables = "missing_indices_tables", W::MissingIndices;
    ContextBeforeData = "context_before_data", W::ContextBeforeData;
    ContextBeforeDataUntimed = "context_before_data_untimed", W::ContextBeforeData;
    AnchorAfterData = "anchor_after_data", W::AnchorAfterData;
    LabelWindowAfterData = "label_window_after_data", W::AnchorAfterData;
    PredictionInPast = "prediction_in_past", W::PredictionInPast;
    PredictionInFuture = "prediction_in_future", W::PredictionInFuture;
    ExplicitPredictionInFuture = "explicit_prediction_in_future", W::PredictionInFuture;
    Float32Overflow = "float32_overflow", W::Float32Overflow;
    ContextAfterAnchor = "context_after_anchor", W::ContextAfterAnchor;
    ContextLeaks = "context_leaks", W::ContextLeaks;
    TargetColumnAsNow = "target_column_as_now", W::ContextLeaks;
    HopsIgnored = "hops_ignored", W::HopsIgnored;
    ContextCoverage = "context_coverage", W::ContextCoverage;
    ContextShortExhausted = "context_short_exhausted", W::ContextShort;
    ContextShortRowBudget = "context_short_row_budget", W::ContextShort;
    ContextShortTimeLimit = "context_short_time_limit", W::ContextShort;
    CandidatesWithoutPositivesOne = "candidates_without_positives_one", W::CandidatesWithoutPositives;
    CandidatesWithoutPositivesSeveral = "candidates_without_positives_several", W::CandidatesWithoutPositives;
    ContextCapped = "context_capped", W::ContextCapped;
    TablesUnlinkedOne = "tables_unlinked_one", W::TablesUnlinked;
    TablesUnreachedOne = "tables_unreached_one", W::TablesUnreached;
    ColumnsUnreadOne = "columns_unread_one", W::ColumnsUnread;
    TablesUnlinkedSeveral = "tables_unlinked_several", W::TablesUnlinked;
    TablesUnreachedSeveral = "tables_unreached_several", W::TablesUnreached;
    ColumnsUnreadSeveral = "columns_unread_several", W::ColumnsUnread;
    FilterChoseExamples = "filter_chose_examples", W::FilterChoseExamples;
    DataCoverageInvalid = "data_coverage_invalid", E::InvalidRequest;
    StaticRangeIncomplete = "static_range_incomplete", W::StaticRangeIncomplete;
    StaticRangeMissingAmounts = "static_range_missing_amounts", W::StaticRangeMissingAmounts;
    DataCoverageUnknown = "data_coverage_unknown", W::DataCoverageUnknown;
    AccuracyCoverageUnknown = "accuracy_coverage_unknown", W::DataCoverageUnknown;
    AccuracyCoverageIncomplete = "accuracy_coverage_incomplete", E::InvalidRequest;
    ContextCoverageAdjusted = "context_coverage_adjusted", W::ContextCoverageAdjusted;
    ContextCoverageShortage = "context_coverage_shortage", W::ContextCoverageShortage;
    ContextCoverageIncomplete = "context_coverage_incomplete", E::InvalidRequest;
    ContextAnswersWindowed = "context_answers_windowed", W::ContextAnswers;
    ContextAnswersStatic = "context_answers_static", W::ContextAnswers;
    TargetHidden = "target_hidden", W::TargetHidden;
    TargetCopy = "target_copy", W::TargetCopy;
    NullKeysLeftOut = "null_keys_left_out", W::NullKeysLeftOut;
    DateLiteralDayFirst = "date_literal_day_first", W::DateLiteralDayFirst;
    InvalidStringEscape = "invalid_string_escape", W::InvalidStringEscape;
    EntityUncast = "entity_uncast", E::InvalidRequest;
    TimePastNanoseconds = "time_past_nanoseconds", E::ValueOutOfRange;
    TimePastUnit = "time_past_unit", E::ValueOutOfRange;
    InListFraction = "in_list_fraction", E::InvalidRequest;
    RenderingRefused = "rendering_refused", E::UnsupportedRequest;
    NoDialect = "no_dialect", E::UnsupportedRequest;
    NoDialectNamed = "no_dialect_named", E::UnsupportedRequest;
    ValueNotJson = "value_not_json", E::ProviderSchemaMismatch;
    ValueNotAtScale = "value_not_at_scale", E::ProviderSchemaMismatch;
    TextNotUtf8 = "text_not_utf8", E::ValueOutOfRange, rule "text_not_utf8";
    UnsupportedTypeUnread = "unsupported_type_unread", E::UnsupportedType;
    LargeTextMaterialize = "large_text_materialize", E::UnsupportedType;
    AdmittedPastType = "admitted_past_type", E::ValueOutOfRange;
    InvalidConfiguration = "invalid_configuration", E::InvalidConfiguration;
    PartForecastStep = "part_forecast_step", Code::Part;
    PartForecastStepOutran = "part_forecast_step_outran", Code::Part;
    PartRankingCandidate = "part_ranking_candidate", Code::Part;
    ViewsUnread = "views_unread", E::UnsupportedRequest, rule "view";
    ViewNameInvalid = "view_name_invalid", E::InvalidRequest;
    ViewNotFound = "view_not_found", E::InvalidRequest;
    ViewNotAMetricView = "view_not_a_metric_view", E::InvalidRequest;
    ViewNoDefinition = "view_no_definition", E::InvalidRequest;
    ViewNotYaml = "view_not_yaml", E::InvalidRequest;
    ViewNotAMapping = "view_not_a_mapping", E::InvalidRequest;
    ViewMissesSource = "view_misses_source", E::InvalidRequest;
    ViewMissesEntry = "view_misses_entry", E::InvalidRequest;
    ViewNotAList = "view_not_a_list", E::InvalidRequest;
    ViewNestsItself = "view_nests_itself", E::InvalidRequest;
    ViewTablesAbsent = "view_tables_absent", E::InvalidRequest;
    ViewEntryUnhashable = "view_entry_unhashable", E::InvalidRequest;
    ViewEntryNotText = "view_entry_not_text", E::InvalidRequest;
    ViewValueTooLarge = "view_value_too_large", E::InvalidRequest;
    ViewSourceUnsupported = "view_source_unsupported", E::InvalidRequest;
    ViewSourceUnqualified = "view_source_unqualified", E::InvalidRequest;
    ViewOnMetricView = "view_on_metric_view", E::InvalidRequest;
    ViewFilterRefused = "view_filter_refused", E::InvalidRequest;
    ViewFilterRefusedNoDefault = "view_filter_refused_no_default", E::InvalidRequest;
    ViewFilterRefusedUntrusted = "view_filter_refused_untrusted", E::InvalidRequest;
    ViewJoinNameCollides = "view_join_name_collides", E::InvalidRequest;
    ViewTableCannotHold = "view_table_cannot_hold", E::InvalidRequest;
    ViewInvalid = "view_invalid", E::InvalidRequest;
    ViewSemanticNotFound = "view_semantic_not_found", E::InvalidRequest;
    ViewSemanticDefinitionUnread = "view_semantic_definition_unread", E::InvalidRequest;
    ViewTableOmitted = "view_table_omitted", E::InvalidRequest;
    ViewColumnOmitted = "view_column_omitted", E::InvalidRequest;
    ViewMaterializationIgnored = "view_materialization_ignored", W::ViewReadInPart;
    ViewFieldsIgnored = "view_fields_ignored", W::ViewReadInPart;
    ViewJoinNotAMapping = "view_join_not_a_mapping", W::ViewReadInPart;
    ViewJoinNameless = "view_join_nameless", W::ViewReadInPart;
    ViewJoinSkipped = "view_join_skipped", W::ViewReadInPart;
    ViewJoinSkippedWithIt = "view_join_skipped_with_it", W::ViewReadInPart;
    ViewDimensionNoTable = "view_dimension_no_table", W::ViewReadInPart;
    ViewDimensionNotAMapping = "view_dimension_not_a_mapping", W::ViewReadInPart;
    ViewDimensionMisses = "view_dimension_misses", W::ViewReadInPart;
    ViewDimensionRefused = "view_dimension_refused", W::ViewReadInPart;
    ViewDimensionMultipleTables = "view_dimension_multiple_tables", W::ViewReadInPart;
    ViewMeasureRefused = "view_measure_refused", W::ViewReadInPart;
    ViewMeasureColumnShadowed = "view_measure_column_shadowed", W::ViewReadInPart;
    ViewColumnRefused = "view_column_refused", W::ViewReadInPart;
    ViewJoinUnchecked = "view_join_unchecked", W::ViewReadInPart;
    ViewDerivedKeyReplaced = "view_derived_key_replaced", W::ViewReadInPart;
    ViewEdgeDropped = "view_edge_dropped", W::ViewReadInPart;
    ViewCompositeKey = "view_composite_key", W::ViewReadInPart;
    ViewColumnCrossTable = "view_column_cross_table", W::ViewReadInPart;
    ViewColumnsCrossTable = "view_columns_cross_table", W::ViewReadInPart;
    ViewExpressionDropped = "view_expression_dropped", W::ViewReadInPart;
    ViewExpressionDroppedUntrusted = "view_expression_dropped_untrusted", W::ViewReadInPart;
    ViewTableExpressionDropped = "view_table_expression_dropped", W::ViewReadInPart;
    ViewTableExpressionDroppedUntrusted = "view_table_expression_dropped_untrusted", W::ViewReadInPart;
    ViewRelationshipRefused = "view_relationship_refused", W::ViewReadInPart;
    QueryCorrection = "query_correction", Code::Note;
    ViewMeasureNote = "view_measure_note", Code::Note;
    ViewTimeColumnNote = "view_time_column_note", Code::Note;
    ViewTimeColumnNoteAdded = "view_time_column_note_added", Code::Note;
    ViewTimeColumnNoteRenamed = "view_time_column_note_renamed", Code::Note;
    ViewParameterNote = "view_parameter_note", Code::Note;
    NoCurrentSchema = "no_current_schema", E::InvalidRequest;
    UnspecifiedSchema = "unspecified_schema", E::InvalidRequest;
    NoCurrentDatabase = "no_current_database", E::InvalidRequest;
    NullAnchor = "null_anchor", E::InvalidRequest;
    TableNoColumns = "table_no_columns", E::InvalidRequest;
    SeedIgnored = "seed_ignored", W::SeedIgnored;
    ServingValueNotJson = "serving_value_not_json", E::InvalidRequest;
    ServingPastLimit = "serving_past_limit", E::InvalidRequest;
    ServingNotJson = "serving_not_json", E::TransportError;
    ServingNotAnObject = "serving_not_an_object", E::TransportError;
    ServingRefused = "serving_refused", E::EndpointRefused;
    ServingCallersFault = "serving_callers_fault", E::EndpointRefused;
    ServingFailed = "serving_failed", E::EndpointRefused;
    ServingFailedCoded = "serving_failed_coded", E::EndpointRefused;
    ServingPredictionRowCount = "serving_prediction_row_count", E::TransportError;
    ServingResponseColumnMissing = "serving_response_column_missing", E::TransportError;
}
