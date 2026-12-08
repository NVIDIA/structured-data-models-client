// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two calls the adapter makes: text to a parsed query, and a parsed
//! query resolved against a schema (`predictive_query.api.validate`, less
//! the capability checks, which the core asks).
//!
//! Both recurse as deep as the query nests ([`crate::parser::MAX_DEPTH`]
//! levels) and run on the caller's stack: the core's adapter grows one
//! stack for a whole call (`sdm_core::pql::on_adapter_stack`), and this
//! crate grows none of its own.

use crate::ast;
use crate::codes;
use crate::dates::{Held, Reader};
use crate::profiles::{Mode, Permits};
use crate::query::{ParsedQuery, ValidatedQuery};
use crate::response::{ValidationError, ValidationResponse};
use crate::routes::Routes;
use crate::schema::{Link, SchemaDefinition};
use crate::validator::links;
use crate::validator::predictive_query::PredictiveQueryValidator;
use crate::validator::values::{self, ValueTable};
use crate::visitor::{ParseError, parse_query_held};

pub use crate::visitor::{DateWarning, LiteralWarning};

/// A query the grammar accepts, not yet resolved against a schema.
#[derive(Debug)]
pub struct Parsed {
    pub query: ParsedQuery,
}

impl Parsed {
    /// Whether the target carries a time range, which a model may refuse
    /// before resolution (`check_parsed_capabilities`).
    pub fn target_has_time_range(&self) -> bool {
        ast::date_offset_range(&self.query.target_ast).is_some()
    }
}

/// What resolving a query gives.
#[derive(Debug)]
pub enum Resolved {
    /// The validated query, and the warnings resolution gave.
    Accepted(ValidatedQuery),
    /// Why the query does not resolve against the schema.
    Refused(ValidationResponse),
}

/// What parsing gives: the parsed query, or why not; and the warnings of
/// the literals read, in order, whether or not the query parses.
#[derive(Debug)]
pub struct Parse {
    pub outcome: Result<Parsed, Unparsed>,
    pub warnings: Vec<LiteralWarning>,
}

/// Why text is no parsed query.
#[derive(Debug)]
pub enum Unparsed {
    /// Refused: one diagnostic without a span.
    Refused(ValidationResponse),
    /// A date literal's two-digit year, with no current year to place it
    /// (`Reader::year` none): never a diagnostic about the query.
    Unplaced,
    /// A date literal with a run of five digits or more (D8), refused by
    /// name, and where it is: never a diagnostic; with the literal as the
    /// caller wrote it (narrowing ).
    Packed(Option<ast::Location>, String),
}

/// `text` parsed for `mode`, date literals read with `reader`.
pub fn parse(text: &str, mode: Mode, reader: Reader) -> Parse {
    parse_held(text, mode, reader, None)
}

/// [`parse`], a date literal the host cannot hold (`held`, the host's
/// `date_literal_range`) refused as one that cannot be read
/// (`PQL_VALUE_INVALID_LITERAL`, no span), where its node is built.
pub fn parse_held(text: &str, mode: Mode, reader: Reader, held: Option<Held>) -> Parse {
    let (parsed, warnings) = parse_query_held(text, mode, reader, held);
    let outcome = match parsed {
        Ok(query) => Ok(Parsed { query }),
        Err(ParseError::Failure(failure)) => Err(Unparsed::Refused(ValidationResponse::error(
            ValidationError::new(failure.title, failure.message, failure.code, None),
        ))),
        Err(ParseError::Unplaced) => Err(Unparsed::Unplaced),
        Err(ParseError::Packed(location, literal)) => Err(Unparsed::Packed(location, literal)),
    };
    Parse { outcome, warnings }
}

/// What a query is resolved with beside its text, which the caller works
/// out first: the schema as it holds it, the schema with the tables of a
/// column's values joined in, the link the entity names, and those tables.
pub struct Resolving<'a> {
    /// The schema as the caller holds it: an entity filter's member part
    /// is checked against it.
    pub schema: &'a SchemaDefinition,
    /// `schema` with its tables of values joined in, each naming the
    /// column it holds the values of ([`crate::schema::TableDefinition::values_of`]),
    /// in place of the links between the columns holding them: the query
    /// is resolved against it.
    pub joined: &'a SchemaDefinition,
    /// The link `FOR EACH T.c` names, where `c` is a link of one column.
    pub link: Option<Link>,
    /// The tables of values, the entity's own, if it is one, naming its
    /// column in [`ValueTable::entity`].
    pub tables: Vec<ValueTable>,
    /// The routes between the joined schema's tables.
    pub routes: &'a dyn Routes,
}

/// `parsed` resolved for `mode`, with what the model validator permits.
/// The entity was resolved and the tables of values joined in by the
/// caller (`resolving`): the query is rewritten onto the key the named
/// link refers to, or onto the entity's table of values, and resolved
/// against the joined schema. Where the reference raises instead of
/// answering (a window that grows past int32 as it is merged into a join),
/// the answer is a `PQL_VALUE_INT_OUT_OF_RANGE` error.
pub fn resolve(parsed: Parsed, resolving: Resolving<'_>, mode: Mode, permits: Permits) -> Resolved {
    let Resolving {
        schema,
        joined,
        link,
        mut tables,
        routes,
    } = resolving;
    let mut asked = None;
    let mut query = parsed.query;
    let mut named = None;
    if let Some(link) = link {
        match links::rewrite(&query, schema, link) {
            Ok((rewritten, link)) => {
                asked = Some(std::mem::replace(&mut query, rewritten));
                named = Some(link);
            }
            Err(response) => return Resolved::Refused(response),
        }
    }
    if let Some(table) = tables.iter_mut().find(|t| t.entity.is_some()) {
        match values::rewrite(&query, schema, table) {
            Ok(rewritten) => asked = Some(std::mem::replace(&mut query, rewritten)),
            Err(response) => return Resolved::Refused(response),
        }
    }
    let validator = PredictiveQueryValidator {
        link: named.as_ref().map(|n| n.link.clone()),
        ..PredictiveQueryValidator::new(joined, routes, mode, permits)
    };
    match validator.validate_predictive_query(query) {
        Err(raised) => Resolved::Refused(ValidationResponse::error(ValidationError::new(
            "Unsupported constant",
            raised.0,
            codes::VALUE_INT_OUT_OF_RANGE,
            None,
        ))),
        Ok((Some(mut resolved), response)) if response.ok() => {
            resolved.values = tables;
            resolved.asked = asked.map(Box::new);
            resolved.link = named.map(Box::new);
            Resolved::Accepted(resolved)
        }
        Ok((_, response)) => Resolved::Refused(response),
    }
}
