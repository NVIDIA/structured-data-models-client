// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parts of a query that choose its context examples by the entity's
//! own row, as value filters ([`sdm_contract::data::FilterKind`]) on the
//! entity sample, so a provider draws from the rows that may qualify
//! rather than from every row.
//!
//! A value filter narrows the read and never decides an example: the
//! labels check every example by the query's own rules afterwards. So each
//! filter written here holds for every row the query's condition holds
//! for, and may hold for more. Where that is not certain for a column's
//! type, the part is not written:
//!
//! - an integer or a boolean column compares exactly;
//! - a float or decimal column, which the labels compare at float32, is
//!   compared over a range widened past float32's rounding;
//! - a text column is compared for equality and membership only, since a
//!   source's collation may order text otherwise and may not tell case
//!   apart;
//! - a time, or any other type, is not compared.
//!
//! `NOT` is written as its parts negated, a null meeting the negation, as
//! a null meets no comparison; a negated float comparison, which a NaN may
//! meet in the labels and not in SQL, or a negated membership, is not
//! written.
//!
//! A column of a table the entity's row reaches along its join's hops (a
//! reference read, one row each) is written as the entity's row reaching a
//! row of that table meeting the condition, nested along the links
//! ([`Filter::HasRows`]). It is not written negated: an entity whose link
//! is null or names no row reads a null there, which meets the negation,
//! and reaches no row to check.

use sdm_contract::data::{Bound, CompareOp, Filter};

use super::*;

/// What the columns of the entity's row are read from: the tables it
/// reaches along the plan's references, and the tables of values the
/// core builds, which no source holds.
pub(super) struct Reach<'a> {
    pub graph: &'a Graph,
    pub plan: &'a Plan,
    pub values: &'a BTreeSet<String>,
}

impl Reach<'_> {
    /// The column `name` of `home`'s rows, read along a reference up its
    /// links, as `home`'s rows reaching a row of the reference's table
    /// that `inner` writes a filter for (given that table and its
    /// column's name). None for a column of `home`'s own, a reference of
    /// another home or not read up links, or where [`chain`] is none.
    fn along(
        &self,
        home: &Table,
        name: &str,
        inner: impl FnOnce(&Table, &str) -> Option<Filter>,
    ) -> Option<Filter> {
        let Some(names::Hidden::Reference { index, column }) = names::decode(name) else {
            return None;
        };
        let reference = self.plan.references.get(index)?;
        if reference.home != home.name {
            return None;
        }
        let reached = self.graph.table(&reference.table)?;
        let filter = inner(reached, &column)?;
        let hops = sdm_plan::hops(&reference.path, sdm_plan::End::Start)?;
        chain(&hops, self.graph, self.values, vec![filter], 1)
    }
}

/// The value filters choosing the context examples by the entity's row:
/// each of the query's choosing conditions (its entity filter and its
/// assumption, [`Asked::choosing`]) that can be written, and, for a static
/// target, its column holding a value, since an example without one has
/// no label.
pub(super) fn entity_filters(asked: &Asked, entity: &Table, reach: &Reach) -> Vec<Filter> {
    let mut filters: Vec<Filter> = asked
        .choosing
        .iter()
        .filter_map(|shape| written(shape, entity, Some(reach), false))
        .collect();
    if let Shape::Column(column) = &asked.target {
        let not_null = |column: &str| Filter::NotNull {
            column: column.to_owned(),
        };
        if entity.column(column).is_some() {
            filters.push(not_null(column));
        } else {
            filters.extend(reach.along(entity, column, |_, column| Some(not_null(column))));
        }
    }
    filters
}

/// `shape` as a value filter on `table`'s rows holding wherever it does
/// (or, `negated`, wherever it does not), or none where that is not
/// certain; a column read along a reference is written where `reach` is
/// given ([`Reach::along`]).
fn written(shape: &Shape, table: &Table, reach: Option<&Reach>, negated: bool) -> Option<Filter> {
    match shape {
        Shape::Condition { target, test } => {
            let Shape::Column(column) = target.as_ref() else {
                // A condition of an aggregation reads other tables' rows.
                return None;
            };
            if table.column(column).is_some() {
                return tested(table, column, test, negated);
            }
            if negated {
                return None;
            }
            reach?.along(table, column, |reached, column| {
                tested(reached, column, test, false)
            })
        }
        Shape::Not(inner) => written(inner, table, reach, !negated),
        Shape::Both { op, left, right } => {
            // `NOT (a AND b)` is `NOT a OR NOT b`, and `NOT (a OR b)` is
            // `NOT a AND NOT b`.
            let conjunction = matches!(op, labels::BoolOp::And) != negated;
            let left = written(left, table, reach, negated);
            let right = written(right, table, reach, negated);
            if conjunction {
                // Each part kept narrows it; one not written leaves the
                // other.
                let parts: Vec<Filter> = left.into_iter().chain(right).collect();
                match parts.len() {
                    0 => None,
                    1 => parts.into_iter().next(),
                    _ => Some(Filter::AllOf { filters: parts }),
                }
            } else {
                // A disjunction holds only where one of its parts is
                // written for certain.
                Some(Filter::AnyOf {
                    filters: vec![left?, right?],
                })
            }
        }
        Shape::Column(_) | Shape::Aggregated(_) | Shape::Links(_) => None,
    }
}

/// `test` of `table`'s `column`, or of its negation, as a value filter,
/// or none where that is not certain.
fn tested(table: &Table, column: &str, test: &Test, negated: bool) -> Option<Filter> {
    let kind = Kind::of(&table.column(column)?.received)?;
    match test {
        Test::Compare(op, Some(constant)) => compared(column, kind, rel(*op), constant, negated),
        // `= NULL` meets no row in the labels; not written.
        Test::Compare(_, None) => None,
        Test::In(values) if !negated => member(column, kind, values),
        Test::In(_) | Test::Text(..) => None,
    }
}

/// The parts of `filter` a source applying the filter kinds `taken`
/// applies: a conjunction keeps the parts taken, and the rows a check
/// asks of keep the filters taken; a disjunction, or any other filter, is
/// kept whole or not at all, a time range only where `compare` is taken
/// and a key filter only where `in` is, as a scan sends them. What is
/// kept holds wherever `filter` does.
pub(super) fn kept(
    filter: Filter,
    taken: &BTreeSet<sdm_contract::data::FilterKind>,
) -> Option<Filter> {
    if filter.kind().is_some_and(|kind| !taken.contains(&kind)) {
        return None;
    }
    let all = |filters: Vec<Filter>| -> Vec<Filter> {
        filters.into_iter().filter_map(|f| kept(f, taken)).collect()
    };
    match filter {
        Filter::AllOf { filters } => {
            let mut parts = all(filters);
            match parts.len() {
                0 => None,
                1 => parts.pop(),
                _ => Some(Filter::AllOf { filters: parts }),
            }
        }
        Filter::HasRows {
            column,
            table,
            key,
            filters,
            at_least,
        } => Some(Filter::HasRows {
            column,
            table,
            key,
            filters: all(filters),
            at_least,
        }),
        other => match &other {
            Filter::TimeRange { .. } => taken.contains(&sdm_contract::data::FilterKind::Compare),
            Filter::KeyIn { .. } => taken.contains(&sdm_contract::data::FilterKind::In),
            _ => other.taken_by(taken),
        }
        .then_some(other),
    }
}

/// A window of rows of a table reached from the entity's that an example
/// needs at least `at_least` of to qualify: a choosing `COUNT` condition's
/// floor, or the one row with a value an `AVG`, `MIN` or `MAX` needs to
/// have an answer.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct WindowCheck {
    /// The path the checked table's rows follow to the entity's, as the
    /// query's plan holds it.
    pub path: JoinPath,
    /// None for a window open to the past.
    pub start: Option<Offset>,
    pub end: Offset,
    /// Not-null and value filters on the table's rows.
    pub filters: Vec<Filter>,
    pub at_least: u64,
}

/// The window checks an example must pass: each choosing condition's,
/// among the parts of a conjunction, and the target's, where an
/// aggregation of no rows gives it no answer. A part that is not certain
/// to fail with fewer rows (`SUM`, `COUNT <`, `NOT`, `OR`) gives none.
pub(super) fn window_checks(asked: &Asked, graph: &Graph) -> Vec<WindowCheck> {
    let mut checks = Vec::new();
    for shape in &asked.choosing {
        choosing_checks(shape, graph, &mut checks);
    }
    let target = match &asked.target {
        Shape::Condition { target, .. } => target.as_ref(),
        other => other,
    };
    if let Shape::Aggregated(windowed) = target
        && let Some(check) = answered(windowed, graph)
    {
        checks.push(check);
    }
    checks.dedup();
    checks
}

/// Whether `check` is the target's own ([`window_checks`]): an
/// aggregation with no answer over a window of no rows.
pub(super) fn is_target_check(check: &WindowCheck, asked: &Asked, graph: &Graph) -> bool {
    let target = match &asked.target {
        Shape::Condition { target, .. } => target.as_ref(),
        other => other,
    };
    matches!(target, Shape::Aggregated(windowed) if answered(windowed, graph).as_ref() == Some(check))
}

fn choosing_checks(shape: &Shape, graph: &Graph, into: &mut Vec<WindowCheck>) {
    match shape {
        Shape::Both {
            op: labels::BoolOp::And,
            left,
            right,
        } => {
            choosing_checks(left, graph, into);
            choosing_checks(right, graph, into);
        }
        Shape::Condition { target, test } => {
            let Shape::Aggregated(windowed) = target.as_ref() else {
                return;
            };
            let check = match windowed.aggregation {
                Some(labels::Aggregation::Count) => match test {
                    Test::Compare(op, Some(constant)) => {
                        // `COUNT(table.column)` counts the rows holding a
                        // value, as `answered_by` asks.
                        count_floor(*op, constant)
                            .and_then(|at_least| answered_by(windowed, graph, at_least))
                    }
                    _ => None,
                },
                Some(
                    labels::Aggregation::Avg | labels::Aggregation::Min | labels::Aggregation::Max,
                ) => answered(windowed, graph),
                _ => None,
            };
            into.extend(check);
        }
        _ => {}
    }
}

/// The fewest rows a `COUNT op constant` holds with: `> c` one past
/// `c`'s floor, `>= c` its ceiling, `= c` itself; none where no rows may
/// meet it (a bound under one) or more rows do not keep it (`<`, `<=`,
/// `<>`).
fn count_floor(op: labels::RelOp, constant: &labels::Constant) -> Option<u64> {
    let c = match constant {
        labels::Constant::Int(i) => *i as f64,
        labels::Constant::Float(f) if f.is_finite() => *f,
        _ => return None,
    };
    let at_least = match op {
        labels::RelOp::Gt => c.floor() + 1.0,
        labels::RelOp::Ge => c.ceil(),
        labels::RelOp::Eq if c.fract() == 0.0 => c,
        _ => return None,
    };
    (at_least >= 1.0 && at_least < u64::MAX as f64).then_some(at_least as u64)
}

/// The check that `windowed`, an `AVG`, `MIN` or `MAX`, has an answer:
/// one row in its window with a value.
fn answered(windowed: &Windowed, graph: &Graph) -> Option<WindowCheck> {
    match windowed.aggregation {
        Some(labels::Aggregation::Avg | labels::Aggregation::Min | labels::Aggregation::Max) => {
            answered_by(windowed, graph, 1)
        }
        _ => None,
    }
}

/// `at_least` rows of `windowed`'s window: its column holding a value, and
/// its filter's parts written for the aggregated table.
fn answered_by(windowed: &Windowed, graph: &Graph, at_least: u64) -> Option<WindowCheck> {
    if windowed.path.is_empty() {
        return None;
    }
    let table = graph.table(&windowed.table)?;
    // A source is asked by the table's time; a window counting by another
    // date is not checked there.
    if windowed
        .time
        .as_ref()
        .is_some_and(|time| table.time_column.as_ref() != Some(time))
    {
        return None;
    }
    let mut filters = Vec::new();
    if let Some(column) = &windowed.column {
        filters.push(Filter::NotNull {
            column: column.clone(),
        });
    }
    if let Some(filter) = &windowed.filter
        && let Some(written) = written(filter, table, None, false)
    {
        filters.push(written);
    }
    Some(WindowCheck {
        path: windowed.path.clone(),
        start: windowed.start,
        end: windowed.end,
        filters,
        at_least,
    })
}

/// A day, in nanoseconds: how far each bound of a window check is moved
/// out, past any zone a source compares a time in.
const DAY: i64 = 86_400_000_000_000;

/// `check` at `anchor`, as a filter on the entity table: the entity's
/// rows reached along the check's path, one [`Filter::HasRows`] for each
/// table on it ([`sdm_plan::hops`]), the innermost of the checked table's
/// rows in the window meeting its filters. None where the checked table's
/// time is not a time the sources compare with a literal (text a source
/// may store a time as), a table on the way is a table of values
/// (`values`), a link joins a key of several columns (folded into a
/// column only the core holds), a link is not one column, or a bound is past what
/// nanoseconds hold. The window, rows after `anchor + start` and not after
/// `anchor + end` in the labels, is widened by a day each way.
///
/// The check's floor is asked of the checked table's rows only where each
/// table before it holds at most one row for the entity (each hop climbs
/// to a parent), so the rows counted there are the entity's every row.
/// Otherwise the rows may be spread over several rows on the way, and
/// each table is asked for one row: a check that holds for more entities
/// than the query keeps, never for fewer.
pub(super) fn has_rows(
    check: &WindowCheck,
    graph: &Graph,
    entity: &Table,
    values: &BTreeSet<String>,
    anchor: i64,
) -> Option<Filter> {
    if check.path.goal != entity.name {
        return None;
    }
    let hops = sdm_plan::hops(&check.path, sdm_plan::End::Goal)?;
    let (last, before) = hops.split_last()?;
    let table = graph.table(&last.table)?;
    let time = table.time_column.as_ref()?;
    // A time the run derives is computed on the rows read, never the
    // source's column (`sdm_schema::derive`).
    if sdm_contract::names::is_reserved(time) {
        return None;
    }
    if !matches!(
        table.column(time)?.received,
        ColumnType::Timestamp { .. } | ColumnType::Date32
    ) {
        return None;
    }
    let bound = |at: i64| Bound {
        value: Scalar::Timestamp {
            unit: Unit::Ns,
            zone: None,
            value: at,
        },
        inclusive: true,
    };
    let lower = match check.start {
        Some(start) => Some(start.add_to(anchor, "anchor_time").ok()?.checked_sub(DAY)?),
        None => None,
    };
    let upper = check
        .end
        .add_to(anchor, "anchor_time")
        .ok()?
        .checked_add(DAY)?;
    let mut filters = vec![Filter::TimeRange {
        column: time.clone(),
        lower: lower.map(bound),
        upper: Some(bound(upper)),
    }];
    filters.extend(check.filters.iter().cloned());
    let exact = before.iter().all(|hop| !hop.many);
    let at_least = if exact { check.at_least } else { 1 };
    chain(&hops, graph, values, filters, at_least)
}

/// The rows reached along `hops` from the table they start from, as a
/// filter on its rows: one [`Filter::HasRows`] for each hop, each nested
/// in the one before, the innermost asking `at_least` rows of the last
/// table meeting `filters`, each other one row. None where a table on the
/// way is a table of values (`values`) or a link column is a key of
/// several columns folded into one: both are the core's own, and a source
/// holds neither. None too where a table on the way has a time the run
/// derives (`sdm_schema::derive`): no source holds that time, so the
/// check is not sent.
fn chain(
    hops: &[sdm_plan::Hop],
    graph: &Graph,
    values: &BTreeSet<String>,
    filters: Vec<Filter>,
    at_least: u64,
) -> Option<Filter> {
    if hops.iter().any(|hop| {
        values.contains(&hop.table)
            || sdm_contract::names::is_reserved(&hop.column)
            || sdm_contract::names::is_reserved(&hop.key)
            || graph
                .table(&hop.table)
                .and_then(|table| table.time_column.as_deref())
                .is_some_and(sdm_contract::names::is_reserved)
    }) {
        return None;
    }
    let (last, before) = hops.split_last()?;
    let mut filter = Filter::HasRows {
        column: last.column.clone(),
        table: graph.table(&last.table)?.source.clone(),
        key: last.key.clone(),
        filters,
        at_least,
    };
    for hop in before.iter().rev() {
        filter = Filter::HasRows {
            column: hop.column.clone(),
            table: graph.table(&hop.table)?.source.clone(),
            key: hop.key.clone(),
            filters: vec![filter],
            at_least: 1,
        };
    }
    Some(filter)
}

/// What a column's values compare as, by the type the source hands over.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Integer,
    /// Floats and decimals, which the labels compare at float32.
    Float,
    Bool,
    Text,
}

impl Kind {
    fn of(received: &ColumnType) -> Option<Kind> {
        Some(match received {
            ColumnType::Int8
            | ColumnType::Int16
            | ColumnType::Int32
            | ColumnType::Int64
            | ColumnType::Uint8
            | ColumnType::Uint16
            | ColumnType::Uint32
            | ColumnType::Uint64 => Kind::Integer,
            ColumnType::Float32
            | ColumnType::Float64
            | ColumnType::Decimal128 { .. }
            | ColumnType::Decimal256 { .. } => Kind::Float,
            ColumnType::Bool => Kind::Bool,
            ColumnType::Utf8 | ColumnType::LargeUtf8 => Kind::Text,
            _ => return None,
        })
    }
}

fn rel(op: labels::RelOp) -> CompareOp {
    match op {
        labels::RelOp::Eq => CompareOp::Eq,
        labels::RelOp::Ne => CompareOp::Ne,
        labels::RelOp::Lt => CompareOp::Lt,
        labels::RelOp::Le => CompareOp::Le,
        labels::RelOp::Gt => CompareOp::Gt,
        labels::RelOp::Ge => CompareOp::Ge,
    }
}

fn negation(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Eq => CompareOp::Ne,
        CompareOp::Ne => CompareOp::Eq,
        CompareOp::Lt => CompareOp::Ge,
        CompareOp::Le => CompareOp::Gt,
        CompareOp::Gt => CompareOp::Le,
        CompareOp::Ge => CompareOp::Lt,
    }
}

/// `column op constant`, or its negation with a null meeting it.
fn compared(
    column: &str,
    kind: Kind,
    op: CompareOp,
    constant: &labels::Constant,
    negated: bool,
) -> Option<Filter> {
    let op = if negated { negation(op) } else { op };
    let filter = match kind {
        Kind::Integer => Filter::Compare {
            column: column.to_owned(),
            op,
            value: number(constant)?,
        },
        Kind::Float => {
            if negated {
                return None;
            }
            float_range(column, op, float(constant)?)?
        }
        Kind::Bool => match (op, constant) {
            (CompareOp::Eq | CompareOp::Ne, labels::Constant::Bool(b)) => Filter::Compare {
                column: column.to_owned(),
                op,
                value: Scalar::Bool(*b),
            },
            _ => return None,
        },
        Kind::Text => match (op, constant) {
            (CompareOp::Eq, labels::Constant::Text(t)) => Filter::Compare {
                column: column.to_owned(),
                op,
                value: Scalar::Utf8(t.clone()),
            },
            _ => return None,
        },
    };
    Some(if negated {
        Filter::AnyOf {
            filters: vec![
                filter,
                Filter::IsNull {
                    column: column.to_owned(),
                },
            ],
        }
    } else {
        filter
    })
}

/// `column IN (values)`, or none where one value is not written.
fn member(column: &str, kind: Kind, values: &[labels::Constant]) -> Option<Filter> {
    match kind {
        Kind::Integer => Some(Filter::In {
            column: column.to_owned(),
            values: values.iter().map(number).collect::<Option<Vec<_>>>()?,
        }),
        Kind::Text => Some(Filter::In {
            column: column.to_owned(),
            values: values
                .iter()
                .map(|v| match v {
                    labels::Constant::Text(t) => Some(Scalar::Utf8(t.clone())),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
        }),
        Kind::Bool => Some(Filter::In {
            column: column.to_owned(),
            values: values
                .iter()
                .map(|v| match v {
                    labels::Constant::Bool(b) => Some(Scalar::Bool(*b)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
        }),
        Kind::Float => {
            let ranges = values
                .iter()
                .map(|v| float_range(column, CompareOp::Eq, float(v)?))
                .collect::<Option<Vec<_>>>()?;
            Some(Filter::AnyOf { filters: ranges })
        }
    }
}

/// An integer or float constant as a number an integer column compares
/// with as the labels do: exactly, an integer as itself and a float as a
/// double.
fn number(constant: &labels::Constant) -> Option<Scalar> {
    match constant {
        labels::Constant::Int(i) => i64::try_from(*i).ok().map(Scalar::Int64),
        labels::Constant::Float(f) if f.is_finite() => Some(Scalar::Float64(*f)),
        _ => None,
    }
}

fn float(constant: &labels::Constant) -> Option<f64> {
    match constant {
        labels::Constant::Int(i) => Some(*i as f64),
        labels::Constant::Float(f) => Some(*f),
        _ => None,
    }
    .filter(|f| f.is_finite() && f.abs() <= f64::from(f32::MAX))
}

/// `column op value` for a float or decimal column the labels compare at
/// float32: every value that rounds to the same float32 as `value` may
/// compare equal there, so each bound is moved out by more than float32's
/// rounding, a millionth of the value or of one; `<>` needs no widening
/// (only `value` itself fails it in both).
fn float_range(column: &str, op: CompareOp, value: f64) -> Option<Filter> {
    let slack = value.abs().max(1.0) * 1e-6;
    let bound = |op: CompareOp, value: f64| Filter::Compare {
        column: column.to_owned(),
        op,
        value: Scalar::Float64(value),
    };
    Some(match op {
        CompareOp::Ne => bound(CompareOp::Ne, value),
        CompareOp::Gt | CompareOp::Ge => bound(CompareOp::Ge, value - slack),
        CompareOp::Lt | CompareOp::Le => bound(CompareOp::Le, value + slack),
        CompareOp::Eq => Filter::AllOf {
            filters: vec![
                bound(CompareOp::Ge, value - slack),
                bound(CompareOp::Le, value + slack),
            ],
        },
    })
}

#[cfg(test)]
mod tests {
    use sdm_contract::ops::DescribedColumn;

    use super::*;

    fn table(columns: &[(&str, ColumnType)]) -> Table {
        named("users", columns)
    }

    fn named(name: &str, columns: &[(&str, ColumnType)]) -> Table {
        Table {
            name: name.into(),
            source: sdm_contract::data::Relation {
                columns: vec![],
                filter: None,
                found: false,
                group: None,
                mask: None,
                derived_time: None,
                source: vec![name.into()],
            },
            columns: columns
                .iter()
                .map(|(name, received)| DescribedColumn {
                    name: (*name).into(),
                    received: received.clone(),
                    dtype: Dtype::Unsupported,
                    stype: Stype::Numerical,
                    timestamp_format: None,
                    stype_before_key: None,
                    nullable: true,
                    unique: false,
                    declared_type: None,
                    catalog: None,
                    exact_number: None,
                })
                .collect(),
            primary_key: Some("id".into()),
            time_column: None,
            later_time_columns: Vec::new(),
            end_time_column: None,
        }
    }

    fn users() -> Table {
        table(&[
            ("id", ColumnType::Int64),
            ("age", ColumnType::Int64),
            ("score", ColumnType::Float64),
            ("name", ColumnType::Utf8),
            ("active", ColumnType::Bool),
            ("seen", ColumnType::Date32),
        ])
    }

    fn condition(column: &str, op: labels::RelOp, constant: labels::Constant) -> Shape {
        Shape::Condition {
            target: Box::new(Shape::Column(column.into())),
            test: Test::Compare(op, Some(constant)),
        }
    }

    fn compare(column: &str, op: CompareOp, value: Scalar) -> Filter {
        Filter::Compare {
            column: column.into(),
            op,
            value,
        }
    }

    #[test]
    fn an_integer_comparison_is_written_exactly() {
        let shape = condition("age", labels::RelOp::Gt, labels::Constant::Int(76));
        assert_eq!(
            written(&shape, &users(), None, false),
            Some(compare("age", CompareOp::Gt, Scalar::Int64(76)))
        );
    }

    #[test]
    fn a_negation_holds_for_nulls_too() {
        let shape = Shape::Not(Box::new(condition(
            "age",
            labels::RelOp::Gt,
            labels::Constant::Int(76),
        )));
        assert_eq!(
            written(&shape, &users(), None, false),
            Some(Filter::AnyOf {
                filters: vec![
                    compare("age", CompareOp::Le, Scalar::Int64(76)),
                    Filter::IsNull {
                        column: "age".into()
                    },
                ]
            })
        );
    }

    #[test]
    fn a_float_bound_is_widened_past_float32_rounding() {
        let shape = condition("score", labels::RelOp::Gt, labels::Constant::Float(2.0));
        let Some(Filter::Compare {
            op: CompareOp::Ge,
            value: Scalar::Float64(bound),
            ..
        }) = written(&shape, &users(), None, false)
        else {
            panic!()
        };
        // A double just under 2 that float32 rounds to 2 is kept.
        let under = f64::from(2.0f32) - 1e-9;
        assert!(under as f32 == 2.0f32 && under >= bound);
        // A negated float comparison is not written.
        assert_eq!(
            written(&Shape::Not(Box::new(shape)), &users(), None, false),
            None
        );
    }

    #[test]
    fn text_is_written_for_equality_and_membership_only() {
        let text = || labels::Constant::Text("ann".into());
        assert!(
            written(
                &condition("name", labels::RelOp::Eq, text()),
                &users(),
                None,
                false
            )
            .is_some()
        );
        for op in [labels::RelOp::Ne, labels::RelOp::Lt, labels::RelOp::Ge] {
            assert_eq!(
                written(&condition("name", op, text()), &users(), None, false),
                None
            );
        }
        let member = Shape::Condition {
            target: Box::new(Shape::Column("name".into())),
            test: Test::In(vec![text()]),
        };
        assert_eq!(
            written(&member, &users(), None, false),
            Some(Filter::In {
                column: "name".into(),
                values: vec![Scalar::Utf8("ann".into())]
            })
        );
        assert_eq!(
            written(&Shape::Not(Box::new(member)), &users(), None, false),
            None
        );
    }

    #[test]
    fn a_conjunction_keeps_the_parts_written_and_a_disjunction_needs_both() {
        let age = || condition("age", labels::RelOp::Gt, labels::Constant::Int(76));
        let seen = || condition("seen", labels::RelOp::Gt, labels::Constant::Time(0));
        let both = |op| Shape::Both {
            op,
            left: Box::new(age()),
            right: Box::new(seen()),
        };
        assert_eq!(
            written(&both(labels::BoolOp::And), &users(), None, false),
            Some(compare("age", CompareOp::Gt, Scalar::Int64(76)))
        );
        assert_eq!(
            written(&both(labels::BoolOp::Or), &users(), None, false),
            None
        );
        // `NOT (a OR b)` is `NOT a AND NOT b`: the part written stays.
        assert_eq!(
            written(
                &Shape::Not(Box::new(both(labels::BoolOp::Or))),
                &users(),
                None,
                false
            ),
            Some(Filter::AnyOf {
                filters: vec![
                    compare("age", CompareOp::Le, Scalar::Int64(76)),
                    Filter::IsNull {
                        column: "age".into()
                    },
                ]
            })
        );
    }

    #[test]
    fn a_condition_of_an_unknown_column_or_a_null_is_not_written() {
        let missing = condition("nope", labels::RelOp::Gt, labels::Constant::Int(1));
        assert_eq!(written(&missing, &users(), None, false), None);
        let null = Shape::Condition {
            target: Box::new(Shape::Column("age".into())),
            test: Test::Compare(labels::RelOp::Eq, None),
        };
        assert_eq!(written(&null, &users(), None, false), None);
    }

    /// A graph of `tables`, each keyed by `id`, `facts` and `orders` timed
    /// by `at`.
    fn graph(tables: &[(&str, &[&str])]) -> Graph {
        Graph {
            tables: tables
                .iter()
                .map(|(name, columns)| {
                    let mut all = vec![("id", ColumnType::Int64)];
                    all.extend(columns.iter().map(|c| (*c, ColumnType::Int64)));
                    let timed = matches!(*name, "facts" | "orders");
                    if timed {
                        all.push((
                            "at",
                            ColumnType::Timestamp {
                                unit: Unit::Ns,
                                zone: None,
                            },
                        ));
                    }
                    Table {
                        time_column: timed.then(|| "at".to_owned()),
                        ..named(name, &all)
                    }
                })
                .collect(),
            edges: vec![],
        }
    }

    /// The check of at least `at_least` rows of `path`'s first table in
    /// the 30 days to the anchor.
    fn check(path: JoinPath, at_least: u64) -> WindowCheck {
        WindowCheck {
            path,
            start: Some(Offset::of(-30, sdm_contract::pql::TimeUnit::Days)),
            end: Offset::of(0, sdm_contract::pql::TimeUnit::Days),
            filters: vec![],
            at_least,
        }
    }

    /// The tables a nested window check reads, outermost first, each with
    /// the column it is reached by, its own column holding that value and
    /// its floor.
    fn reads(filter: &Filter) -> Vec<(String, String, String, u64)> {
        let mut out = Vec::new();
        let mut at = Some(filter);
        while let Some(Filter::HasRows {
            column,
            table,
            key,
            filters,
            at_least,
        }) = at
        {
            out.push((
                column.clone(),
                table.source[0].clone(),
                key.clone(),
                *at_least,
            ));
            at = filters.iter().find(|f| matches!(f, Filter::HasRows { .. }));
        }
        out
    }

    fn read(column: &str, table: &str, key: &str, at_least: u64) -> (String, String, String, u64) {
        (column.into(), table.into(), key.into(), at_least)
    }

    #[test]
    fn a_shared_parent_is_checked_by_the_column_both_hold_with_the_whole_floor() {
        let graph = graph(&[
            ("accounts", &[]),
            ("cards", &["account_id"]),
            ("facts", &["account_id"]),
        ]);
        let path = JoinPath::new(
            "facts",
            "cards",
            vec![
                GraphLink::one("facts", "account_id", "accounts", "id"),
                GraphLink::one("cards", "account_id", "accounts", "id"),
            ],
            vec![true, false],
            &|_| false,
        );
        let cards = graph.table("cards").unwrap();
        let filter = has_rows(&check(path, 3), &graph, cards, &BTreeSet::new(), 0).unwrap();
        // Every fact of the card's account is the card's: counted whole.
        assert_eq!(
            reads(&filter),
            [read("account_id", "facts", "account_id", 3)]
        );
        let Filter::HasRows { filters, .. } = &filter else {
            panic!()
        };
        assert!(matches!(filters[0], Filter::TimeRange { .. }));
    }

    #[test]
    fn a_bridge_asks_one_row_of_each_table_on_the_way() {
        let graph = graph(&[
            ("orders", &[]),
            ("order_promotions", &["order_id", "promotion_id"]),
            ("promotions", &[]),
        ]);
        let path = JoinPath::new(
            "orders",
            "promotions",
            vec![
                GraphLink::one("order_promotions", "order_id", "orders", "id"),
                GraphLink::one("order_promotions", "promotion_id", "promotions", "id"),
            ],
            vec![false, true],
            &|_| false,
        );
        let promotions = graph.table("promotions").unwrap();
        let filter = has_rows(&check(path, 3), &graph, promotions, &BTreeSet::new(), 0).unwrap();
        // A promotion's orders may be spread over its links: the floor of
        // three is not asked of any one of them.
        assert_eq!(
            reads(&filter),
            [
                read("id", "order_promotions", "promotion_id", 1),
                read("order_id", "orders", "id", 1),
            ]
        );
    }

    #[test]
    fn a_chain_of_parents_keeps_the_floor_on_a_climb_only() {
        // facts -> orders -> users, read from the user: down twice.
        let graph = graph(&[
            ("users", &[]),
            ("orders", &["user_id"]),
            ("facts", &["order_id"]),
        ]);
        let down = JoinPath::new(
            "facts",
            "users",
            vec![
                GraphLink::one("facts", "order_id", "orders", "id"),
                GraphLink::one("orders", "user_id", "users", "id"),
            ],
            vec![true, true],
            &|_| false,
        );
        let users = graph.table("users").unwrap();
        let filter = has_rows(&check(down, 2), &graph, users, &BTreeSet::new(), 0).unwrap();
        assert_eq!(
            reads(&filter),
            [
                read("id", "orders", "user_id", 1),
                read("id", "facts", "order_id", 1),
            ]
        );
        // A table one link below the entity is counted whole.
        let one = JoinPath::new(
            "orders",
            "users",
            vec![GraphLink::one("orders", "user_id", "users", "id")],
            vec![true],
            &|_| false,
        );
        let filter = has_rows(&check(one, 2), &graph, users, &BTreeSet::new(), 0).unwrap();
        assert_eq!(reads(&filter), [read("id", "orders", "user_id", 2)]);
    }

    #[test]
    fn a_path_through_a_table_of_values_left_on_the_way_is_not_checked() {
        let graph = graph(&[("users", &["city"]), ("orders", &["city"]), ("cities", &[])]);
        let path = JoinPath::new(
            "orders",
            "users",
            vec![
                GraphLink::one("orders", "city", "cities", "id"),
                GraphLink::one("users", "city", "cities", "id"),
            ],
            vec![true, false],
            &|t| t == "cities",
        );
        let users = graph.table("users").unwrap();
        // Passed through by its value, the table of values is never read.
        let filter = has_rows(&check(path.clone(), 1), &graph, users, &BTreeSet::new(), 0);
        assert_eq!(reads(&filter.unwrap()), [read("city", "orders", "city", 1)]);
        // A table of values the check would read is not checked.
        let orders = graph.table("orders").unwrap();
        let other = JoinPath::new(
            "cities",
            "orders",
            vec![GraphLink::one("orders", "city", "cities", "id")],
            vec![false],
            &|t| t == "cities",
        );
        let values = BTreeSet::from(["cities".to_owned()]);
        assert_eq!(has_rows(&check(other, 1), &graph, orders, &values, 0), None);
    }

    #[test]
    fn a_link_of_a_key_of_several_columns_is_not_checked() {
        let folded = sdm_contract::names::folded_key(&["id".into(), "part".into()]);
        let graph = graph(&[("users", &[]), ("orders", &["user_id"])]);
        let path = JoinPath::new(
            "orders",
            "users",
            vec![GraphLink::one("orders", &folded, "users", &folded)],
            vec![true],
            &|_| false,
        );
        let users = graph.table("users").unwrap();
        assert_eq!(
            has_rows(&check(path, 1), &graph, users, &BTreeSet::new(), 0),
            None
        );
    }

    #[test]
    fn a_count_condition_needs_as_many_rows_as_its_floor() {
        use labels::{Constant, RelOp};
        assert_eq!(count_floor(RelOp::Gt, &Constant::Int(1)), Some(2));
        assert_eq!(count_floor(RelOp::Gt, &Constant::Float(1.5)), Some(2));
        assert_eq!(count_floor(RelOp::Ge, &Constant::Float(1.5)), Some(2));
        assert_eq!(count_floor(RelOp::Ge, &Constant::Int(3)), Some(3));
        assert_eq!(count_floor(RelOp::Eq, &Constant::Int(2)), Some(2));
        // No rows may meet these, or more rows do not keep them.
        assert_eq!(count_floor(RelOp::Gt, &Constant::Int(-1)), None);
        assert_eq!(count_floor(RelOp::Ge, &Constant::Int(0)), None);
        assert_eq!(count_floor(RelOp::Eq, &Constant::Int(0)), None);
        assert_eq!(count_floor(RelOp::Eq, &Constant::Float(1.5)), None);
        for op in [RelOp::Lt, RelOp::Le, RelOp::Ne] {
            assert_eq!(count_floor(op, &Constant::Int(5)), None);
        }
    }
}
