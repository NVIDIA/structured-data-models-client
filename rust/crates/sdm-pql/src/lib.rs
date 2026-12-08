// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PQL parsing, schema resolution and validation.
//! [`parse`] builds the query representation and [`resolve`] resolves it against a
//! schema; the core determines whether the selected model supports the result.
//! Resolution consults [`Permits`] for what the model validator lets a
//! query ask.
//!
//! Compatibility-sensitive literal conversion is limited to the modules listed in
//! `scripts/rust_core/emulation-allowlist.txt`: integer bounds, float formatting,
//! string escapes and semantic-view parameter conversions.

#![forbid(unsafe_code)]

mod api;
pub mod ast;
pub mod codes;
pub mod conversions;
pub mod dates;
pub mod dor;
pub mod escapes;
pub mod exists;
pub mod float_repr;
pub mod lexer;
pub mod literal;
pub mod names;
pub mod parser;
mod printable;
pub mod profiles;
pub mod pyint;
pub mod query;
pub mod response;
pub mod routes;
pub mod schema;
pub mod syntax;
pub mod types;
pub mod validator;
pub mod visitor;

pub use api::{
    DateWarning, LiteralWarning, Parse, Parsed, Resolved, Resolving, Unparsed, parse, parse_held,
    resolve,
};
pub use profiles::{Mode, Permits};
pub use query::{ParsedQuery, ValidatedQuery};
pub use response::{Span, ValidationError, ValidationResponse, ValidationWarning};
pub use routes::{Followed, Reached, Routes};
pub use schema::SchemaDefinition;
