// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Text to a parsed query (`PQLParser.to_parsed_predictive_query` and
//! `PQLVisitor`).
//!
//! The parse tree becomes the syntax tree in the order Python's visitor
//! visits it, because the first node that fails decides the diagnostic: a
//! literal that cannot be read is `PQL_VALUE_INVALID_LITERAL`, anything else
//! `PQL_PARSE_SYNTAX`.

use std::cell::RefCell;

use crate::ast::{self, BuildError, ConstValue, HopKey, Location, NodeDtype, NodeRef};
use crate::codes;
use crate::dates::{DayFirst, Held, Reader};
use crate::dor::DateOffsetRange;
use crate::lexer::{self, Kind, Token};
use crate::names;
use crate::parser::{
    self, Aggr, AggrTarget, Cond, CondLhs, Const, Entity, Filtered, Item, Span, Target,
};
use crate::profiles::Mode;
use crate::pyint::PyInt;
use crate::query::{Group, GroupPart, ParsedQuery};
use crate::syntax::{is_plain, is_space};
use crate::types::{AggregationType, BoolOp, Dtype, MemberOp, ProblemType, RelOp, StrOp, TimeUnit};

/// Why text is not a parsed query, as one diagnostic without a span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseFailure {
    pub code: &'static str,
    pub title: &'static str,
    pub message: String,
}

impl ParseFailure {
    fn syntax(message: String) -> Self {
        ParseFailure {
            code: codes::PARSE_SYNTAX,
            title: "Invalid Syntax",
            message,
        }
    }
}

/// Why text is not a parsed query: a diagnostic, a two-digit year with no
/// current year to place it, or a D8 date literal, refused by name where it
/// is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    Failure(ParseFailure),
    Unplaced,
    Packed(Option<crate::ast::Location>, String),
}

impl ParseError {
    fn syntax(message: String) -> Self {
        ParseError::Failure(ParseFailure::syntax(message))
    }
}

impl From<BuildError> for ParseError {
    fn from(error: BuildError) -> Self {
        match error {
            BuildError::Syntax(message) => ParseError::syntax(message),
            BuildError::Literal(message) => ParseError::Failure(ParseFailure {
                code: codes::VALUE_INVALID_LITERAL,
                title: "Invalid constant",
                message,
            }),
            BuildError::Unplaced => ParseError::Unplaced,
            BuildError::Packed(location, literal) => ParseError::Packed(location, literal),
        }
    }
}

type Visited<T> = Result<T, ParseError>;

/// A day-first date literal's warning (D4), and where the literal is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DateWarning {
    pub day_first: DayFirst,
    pub location: Option<crate::ast::Location>,
}

/// A warning from reading a literal, in the order the literals are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiteralWarning {
    DayFirst(DateWarning),
    /// The grammar accepts `\/`, which the reference's decoder deprecates.
    /// Re-reading it keeps only the first warning.
    InvalidStringEscape {
        location: Option<crate::ast::Location>,
    },
}

/// `PQLParser(mode).to_parsed_predictive_query(query)`, reading date
/// literals with `reader`, with the warnings of the literals it read, in
/// the order it read them, whether or not the query parses.
pub fn parse_query(
    query: &str,
    mode: Mode,
    reader: Reader,
) -> (Visited<ParsedQuery>, Vec<LiteralWarning>) {
    parse_query_held(query, mode, reader, None)
}

/// [`parse_query`], refusing a date literal the host cannot hold (`held`)
/// as a literal that cannot be read, where its node is built.
pub fn parse_query_held(
    query: &str,
    mode: Mode,
    reader: Reader,
    held: Option<Held>,
) -> (Visited<ParsedQuery>, Vec<LiteralWarning>) {
    let warned = RefCell::new(Vec::new());
    let parsed = visit(query, mode, reader, held, &warned);
    (parsed, warned.into_inner())
}

/// Flags precede the grammar; every consumer uses the same keyword boundary.
pub fn query_prefix(query: &str) -> (bool, bool, &str) {
    let text = query.trim_start_matches(is_space);
    let end = text
        .char_indices()
        .find(|(_, ch)| is_space(*ch))
        .map_or(text.len(), |(at, _)| at);
    let prefix = &text[..end];
    let (evaluate, explain) = (
        prefix.eq_ignore_ascii_case("EVALUATE"),
        prefix.eq_ignore_ascii_case("EXPLAIN"),
    );
    (
        evaluate,
        explain,
        if evaluate || explain {
            text[end..].trim_start_matches(is_space)
        } else {
            text
        },
    )
}

fn visit(
    query: &str,
    mode: Mode,
    reader: Reader,
    held: Option<Held>,
    warned: &RefCell<Vec<LiteralWarning>>,
) -> Visited<ParsedQuery> {
    // `EXPLAIN` and `EVALUATE` are flags, stripped before the grammar sees
    // the text; locations count from what is left.
    let (evaluate, explain, remainder) = query_prefix(query);
    let prefix = query
        .trim_start_matches(is_space)
        .split(is_space)
        .next()
        .unwrap_or("");
    let text: Vec<char> = remainder.chars().collect();
    if evaluate || explain {
        let after = text.iter().position(|&c| is_space(c)).unwrap_or(text.len());
        let word: String = text[..after].iter().collect();
        if word.to_uppercase() != "PREDICT" {
            let got = if is_plain(&word) {
                format!(", not \"{word}\"")
            } else {
                String::new()
            };
            return Err(ParseError::syntax(format!(
                "\"{prefix}\" must be followed by \"PREDICT\"{got}."
            )));
        }
    }
    let tokens = lexer::tokenize(&text).map_err(|e| {
        let at = format!("row {}, column {}", e.line, e.column);
        ParseError::syntax(match e.found {
            '\'' | '"' => format!("The string that starts at {at} is never closed."),
            '`' => format!("The quoted name that starts at {at} is never closed, or is empty."),
            c if is_plain(&c.to_string()) => format!(
                "Unexpected character {} at {at}; no part of a predictive query starts with it.",
                crate::syntax::quoted(&c.to_string())
            ),
            c => format!(
                "Unexpected character U+{:04X} at {at}; no part of a predictive query starts \
                 with it.",
                c as u32
            ),
        })
    })?;
    let prog = parser::parse(&tokens).map_err(|e| ParseError::syntax(e.0))?;
    let visitor = Visitor {
        tokens: &tokens,
        reader,
        held,
        warned,
    };
    visitor.prog(&prog, mode, evaluate, explain)
}

struct Visitor<'a> {
    tokens: &'a [Token],
    reader: Reader,
    /// The instants the host can hold a date literal as, if it cannot hold
    /// every one the reader reads.
    held: Option<Held>,
    warned: &'a RefCell<Vec<LiteralWarning>>,
}

impl Visitor<'_> {
    fn text(&self, index: usize) -> &str {
        &self.tokens[index].text
    }

    /// `get_interval`: the first token's position and the last token's.
    fn interval(&self, span: Span) -> Option<Location> {
        let (start, stop) = (&self.tokens[span.start], &self.tokens[span.stop]);
        Some(Location::new(
            start.line,
            start.column,
            stop.line,
            stop.column,
        ))
    }

    fn int(&self, index: usize) -> Visited<PyInt> {
        PyInt::parse(self.text(index)).map_err(ParseError::syntax)
    }

    fn prog(
        &self,
        prog: &parser::Prog,
        mode: Mode,
        evaluate: bool,
        explain: bool,
    ) -> Visited<ParsedQuery> {
        let (entity_ast, rfm_entity_ids) = self.entity(&prog.entity)?;
        let target_ast = self.target(&prog.target)?;
        let mut problem_type = prog
            .spec
            .problem_type
            .map(|t| ProblemType::parse(&self.text(t).to_uppercase()).unwrap_or(ProblemType::Rank));
        let top_k = prog.spec.top_k.map(|t| self.int(t)).transpose()?;
        let forecast = prog.spec.forecast.map(|t| self.int(t)).transpose()?;
        let whatif_ast = prog
            .whatif
            .as_ref()
            .map(|c| self.condition(c))
            .transpose()?;
        let for_each = self.text(prog.for_each).to_uppercase();
        if forecast.is_some() && problem_type.is_none() {
            problem_type = Some(ProblemType::Forecast);
        }
        let mut entity_key = self.entity_key(&prog.entity);
        let mut group = self.group(&prog.entity);
        // A bare list on one table is the same entity as t.(a, b).
        // Written paths and parenthesized groups still start at the target.
        if let Entity::Group { span, .. } = &prog.entity
            && self.tokens[span.start].kind != Kind::Open
            && let Some(Group { parts, .. }) = &group
            && parts
                .iter()
                .all(|part| part.path.is_empty() && part.column.table_name == entity_key.table)
        {
            entity_key.columns = parts
                .iter()
                .map(|part| part.column.col_name.clone())
                .collect();
            group = None;
        }
        Ok(ParsedQuery {
            entity_key,
            entity_ast,
            target_ast,
            whatif_ast,
            top_k,
            problem_type,
            rfm_query: mode == Mode::Inference,
            for_each,
            rfm_entity_ids,
            num_forecasts: forecast.unwrap_or_else(|| PyInt::from_i64(1)),
            evaluate,
            explain,
            group,
        })
    }

    /// The group across tables `FOR EACH` writes, if it writes one: each
    /// part's column and path as written, where the part is written.
    fn group(&self, entity: &Entity) -> Option<Group> {
        let Entity::Group { parts, .. } = entity else {
            return None;
        };
        Some(Group {
            summed: String::new(),
            parts: parts
                .iter()
                .map(|(items, column, span)| GroupPart {
                    column: names::split_column(self.text(*column)),
                    path: self.path(items),
                    location: self.interval(*span),
                    hops: Vec::new(),
                })
                .collect(),
        })
    }

    fn target(&self, target: &Target) -> Visited<NodeRef> {
        match target {
            Target::Cond(c) => self.condition(c),
            Target::Aggr(a) => self.aggregation(a),
            Target::Column(path, c) => self.column(path, *c),
        }
    }

    fn column(&self, path: &[Item], index: usize) -> Visited<NodeRef> {
        let name = names::split_column(self.text(index));
        let location = self.interval(Span {
            start: index,
            stop: index,
        });
        Ok(ast::column(name, self.path(path), location)?)
    }

    /// The items of a written path, where each is.
    fn path(&self, path: &[Item]) -> Vec<ast::PathItem> {
        path.iter()
            .map(|item| match item {
                Item::Column(index) => self.item(*index),
                Item::Key(key) => ast::PathItem {
                    key: self.key(key),
                    location: self.interval(Span {
                        start: key.table,
                        stop: key.close,
                    }),
                },
            })
            .collect()
    }

    /// The column at `index` as a path's item.
    fn item(&self, index: usize) -> ast::PathItem {
        ast::PathItem {
            key: HopKey::column(&names::split_column(self.text(index))),
            location: self.interval(Span {
                start: index,
                stop: index,
            }),
        }
    }

    /// `t.(a, b)`, its columns as written.
    fn key(&self, key: &parser::Key) -> HopKey {
        let table = self.text(key.table).strip_suffix(".(").unwrap_or("");
        HopKey {
            table: names::read_name(table).0,
            columns: key
                .parts
                .iter()
                .map(|&part| names::read_name(self.text(part)).0)
                .collect(),
        }
    }

    /// The key `FOR EACH` or `FOR` names, its columns as written.
    fn entity_key(&self, entity: &Entity) -> HopKey {
        let column = match entity {
            Entity::Tuple { key, .. } => return self.key(key),
            Entity::Group { parts, .. } => parts[0].1,
            Entity::Column(column) => *column,
            Entity::Filtered(filtered) => filtered.column,
            Entity::List { column, .. } | Entity::FilteredList { column, .. } => *column,
        };
        HopKey::column(&names::split_column(self.text(column)))
    }

    /// The entity, and the entity IDs when the query names some.
    fn entity(&self, entity: &Entity) -> Visited<(NodeRef, Option<NodeRef>)> {
        match entity {
            Entity::Tuple {
                key,
                condition,
                span,
            } => {
                let written = self.key(key);
                let node = ast::column(
                    crate::schema::ColumnKey::new(&written.table, &written.columns[0]),
                    Vec::new(),
                    self.interval(Span {
                        start: key.table,
                        stop: key.close,
                    }),
                )?;
                Ok((
                    match condition {
                        Some(test) => {
                            ast::filter(node, self.condition(test)?, self.interval(*span))?
                        }
                        None => node,
                    },
                    None,
                ))
            }
            Entity::Group {
                parts,
                condition,
                span,
            } => {
                let (items, column, _) = &parts[0];
                let node = self.column(items, *column)?;
                Ok((
                    match condition {
                        Some(test) => {
                            ast::filter(node, self.condition(test)?, self.interval(*span))?
                        }
                        None => node,
                    },
                    None,
                ))
            }
            Entity::Column(c) => Ok((self.column(&[], *c)?, None)),
            Entity::Filtered(f) => Ok((self.filtered(f)?, None)),
            Entity::List {
                column,
                op,
                constant,
                span,
            } => {
                let entity_col = self.column(&[], *column)?;
                let op = self.entity_op(*op)?;
                let ids = self.constant(constant)?;
                let location = self.interval(*span);
                let condition = ast::condition(entity_col.clone(), &op, ids, location)?;
                Ok((entity_col, Some(condition)))
            }
            Entity::FilteredList {
                column,
                op,
                constant,
                condition,
                span,
            } => {
                let entity_col = self.column(&[], *column)?;
                let op = self.entity_op(*op)?;
                let ids = self.constant(constant)?;
                let condition = self.condition(condition)?;
                let location = self.interval(*span);
                let filter = ast::filter(entity_col.clone(), condition, location)?;
                let ids = ast::condition(entity_col, &op, ids, location)?;
                Ok((filter, Some(ids)))
            }
        }
    }

    /// `_rel_op_cast`: the entity IDs' operator, relational, membership or
    /// string, never `LIKE` or `IS`.
    fn entity_op(&self, index: usize) -> Visited<String> {
        let op = self.text(index).to_uppercase();
        if RelOp::parse(&op).is_some()
            || MemberOp::parse(&op).is_some()
            || StrOp::parse(&op).is_some()
        {
            return Ok(op);
        }
        Err(ParseError::syntax(format!(
            "Entity IDs are named with = or IN, not {op}."
        )))
    }

    fn filtered(&self, filtered: &Filtered) -> Visited<NodeRef> {
        let column = self.column(&[], filtered.column)?;
        let condition = self.condition(&filtered.condition)?;
        let location = self.interval(filtered.span);
        Ok(ast::filter(column, condition, location)?)
    }

    fn condition(&self, cond: &Cond) -> Visited<NodeRef> {
        match cond {
            Cond::Not { inner, span, .. } => {
                let nested = self.condition(inner)?;
                Ok(ast::logical(
                    nested,
                    BoolOp::Not,
                    None,
                    self.interval(*span),
                )?)
            }
            Cond::Binary {
                left,
                op,
                right,
                span,
                ..
            } => {
                let left = self.condition(left)?;
                let right = self.condition(right)?;
                let op = if self.text(*op).to_uppercase() == "AND" {
                    BoolOp::And
                } else {
                    BoolOp::Or
                };
                Ok(ast::logical(left, op, Some(right), self.interval(*span))?)
            }
            Cond::Paren { inner, .. } => self.condition(inner),
            Cond::Rel {
                lhs,
                op,
                constant,
                span,
                ..
            } => {
                let rel_op = self.text(*op).to_uppercase();
                let value = self.constant(constant)?;
                let target = match lhs {
                    CondLhs::Aggr(a) => self.aggregation(a)?,
                    CondLhs::Column(path, c) => self.column(path, *c)?,
                };
                let op = match rel_op.as_str() {
                    "IS" => "=".to_string(),
                    "IS NOT" => "!=".to_string(),
                    other => other.to_string(),
                };
                Ok(ast::condition(target, &op, value, self.interval(*span))?)
            }
        }
    }

    fn aggregation(&self, aggr: &Aggr) -> Visited<NodeRef> {
        let kind = AggregationType::parse(&self.text(aggr.aggr).to_uppercase())
            .unwrap_or(AggregationType::Count);
        let target = match &aggr.target {
            AggrTarget::Column(c) => self.column(&[], *c)?,
            AggrTarget::Filtered(f) => self.filtered(f)?,
        };
        let path = self.path(&aggr.path);
        let on = aggr.on.as_ref().map_or_else(Vec::new, |(path, date)| {
            let mut items = self.path(path);
            items.push(self.item(*date));
            items
        });
        let location = self.interval(aggr.span);
        let Some((start, end, unit)) = aggr.window else {
            return Ok(ast::aggregation(target, kind, None, path, on, location)?);
        };
        let start = if self.tokens[start].kind == Kind::Int {
            Some(self.int(start)?)
        } else {
            None
        };
        let end = self.int(end)?;
        let unit = unit.map_or(TimeUnit::Days, |u| {
            TimeUnit::parse(&self.text(u).to_lowercase()).unwrap_or(TimeUnit::Days)
        });
        let range = DateOffsetRange::new(start.as_ref(), &end, unit).map_err(ParseError::syntax)?;
        Ok(ast::aggregation(
            target,
            kind,
            Some(range),
            path,
            on,
            location,
        )?)
    }

    fn constant(&self, constant: &Const) -> Visited<NodeRef> {
        let location = self.interval(constant.span());
        match constant {
            Const::Token(index) => {
                let token = &self.tokens[*index];
                let dtype = match token.kind {
                    Kind::Bool => Some(Dtype::Bool),
                    Kind::Int => Some(Dtype::Int),
                    Kind::Decimal => Some(Dtype::Float),
                    Kind::Str => {
                        let deprecated = check_escapes(&token.text)?;
                        let mut warned = self.warned.borrow_mut();
                        if deprecated
                            && !warned.iter().any(|warning| {
                                matches!(warning, LiteralWarning::InvalidStringEscape { .. })
                            })
                        {
                            warned.push(LiteralWarning::InvalidStringEscape { location });
                        }
                        Some(Dtype::String)
                    }
                    _ => None,
                };
                Ok(ast::constant(
                    ConstValue::Text(token.text.clone()),
                    dtype.map(NodeDtype::Plain),
                    location,
                    self.reader,
                )?)
            }
            Const::Datetime { date, time, .. } => {
                let mut text = self.text(*date).to_string();
                if let Some(time) = time {
                    text.push(' ');
                    text.push_str(self.text(*time));
                }
                let node = ast::constant(
                    ConstValue::Text(text.clone()),
                    Some(NodeDtype::Plain(Dtype::Time)),
                    location,
                    self.reader,
                )?;
                // A literal the host cannot hold is one it cannot read, as
                // the reference's pandas 2 refuses it: D9's refusal, decided
                // here, where its node is built.
                if let (
                    Some(held),
                    ast::Kind::Constant {
                        time: Some(stamp), ..
                    },
                ) = (self.held, &node.borrow().kind)
                    && !held.holds(stamp)
                {
                    return Err(ast::BuildError::Literal(format!(
                        "{text} is not a valid instance of {}",
                        ast::dtype_text(Some(NodeDtype::Plain(Dtype::Time)))
                    ))
                    .into());
                }
                if let ast::Kind::Constant {
                    day_first: Some(day_first),
                    ..
                } = node.borrow().kind
                {
                    self.warned
                        .borrow_mut()
                        .push(LiteralWarning::DayFirst(DateWarning {
                            day_first,
                            location,
                        }));
                }
                Ok(node)
            }
            Const::Array { items, .. } => {
                let children = items
                    .iter()
                    .map(|c| self.constant(c))
                    .collect::<Visited<Vec<_>>>()?;
                let dtype = match ast::dtype(&children[0]) {
                    Some(NodeDtype::Plain(d)) => NodeDtype::array(d).map_err(ParseError::syntax)?,
                    Some(NodeDtype::Array(_)) => {
                        return Err(ParseError::syntax(
                            "An array cannot begin with an array; arrays hold numbers, \
                             strings, booleans or dates."
                                .to_string(),
                        ));
                    }
                    None => {
                        return Err(ParseError::syntax(
                            "An array cannot begin with NULL; put a value of the array's \
                             type first."
                                .to_string(),
                        ));
                    }
                };
                Ok(ast::constant(
                    ConstValue::List(children),
                    Some(dtype),
                    location,
                    self.reader,
                )?)
            }
        }
    }
}

/// A string's escapes must each be one the grammar names:
/// `\\ \" \' \/ \b \f \n \r \t \u`.
/// The result says whether its decoding uses the deprecated `\/` escape;
/// an escaped backslash followed by a slash does not.
fn check_escapes(text: &str) -> Visited<bool> {
    let chars: Vec<char> = text.chars().collect();
    let inner = if chars.len() >= 2 {
        &chars[1..chars.len() - 1]
    } else {
        &[][..]
    };
    let mut escaped = false;
    let mut deprecated = false;
    for &c in inner {
        if escaped && !"\\\"'/bfnrtu".contains(c) {
            return Err(ParseError::syntax(format!(
                "\\{c} is not a valid escape pattern."
            )));
        }
        deprecated |= escaped && c == '/';
        escaped = !escaped && c == '\\';
    }
    Ok(deprecated)
}

#[cfg(test)]
mod prefix_tests {
    #[test]
    fn explanation_prefix_uses_parser_whitespace_and_exact_keyword() {
        for text in [
            "EXPLAIN PREDICT x FOR EACH y",
            "explain\nPREDICT x FOR EACH y",
            "EXPLAIN\tPREDICT x FOR EACH y",
        ] {
            let (_, explain, rest) = super::query_prefix(text);
            assert!(explain);
            assert_eq!(rest, "PREDICT x FOR EACH y");
        }
        assert!(!super::query_prefix("EXPLAINED PREDICT x").1);
    }
}
