// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `lag_timesteps`: the target's own past as features of each
//! example, as the reference's engine adds them to a temporal task
//! (`KumoRelational.add_lagged_target`, `Sampler.sample_lagged_target`),
//! once the context is labelled and before it is narrowed.
//!
//! With `n` steps and the target's window `(start, end]`, each example's
//! anchor is moved back by `n` windows' ends (`anchor_time - n * offset`,
//! the offset the window's end, a month's by the calendar as pandas moves
//! one), and the rows of each table the target aggregates from there are
//! read once, from the oldest lag's start through the newest lag's end,
//! for context and prediction examples in that order. The
//! target is the query's as `to_autoregressive_query` leaves it: a `NOT`
//! around the whole target dropped, any other target (a condition, a
//! logical operation, a filtered aggregation) labelled whole. Column `__kumo_arl<k>__` is
//! the target over step `n - 1 - k`'s window, whose anchor is the moved one
//! plus that many windows' ends: `__kumo_arl0__` the window just before
//! each example's own. For a compound target mixing calendar and fixed
//! windows, there is no single offset. See [`Dates`].
//!
//! Each step's target is labelled as the reference's executor labels it
//! there (`execute` with `filter_na=False` over a query whose aggregation
//! is joined, so `execute_join` drops what has no value): an aggregation
//! (a sum or a count of every example; an average, a minimum or a maximum
//! of only the examples whose window holds a value) or its comparison, each
//! value on its own example and an example whose window holds none
//! without one. The reference's engine lines the values up by position
//! instead (`pd.DataFrame`, then `pd.concat` with the examples), so an
//! average's, a minimum's or a maximum's move to the first examples rather
//! than their own; the core puts each on its own row ( fix 1, a
//! registered difference decided under ).

use sdm_contract::{CoreError, Sentence};
use sdm_engine::labels::{self, Labels, Target};
use sdm_engine::sample::out_of_range;
use sdm_engine::time::offset::Offset;
use sdm_request::payload::{LagColumn, LagValues};

/// The field a lag's refusal names.
const FIELD: &str = "lag_timesteps";

/// `offset` taken `times` times, as pandas multiplies a `DateOffset`: a
/// count of its unit `times` as large; past what the count holds, refused
/// as a time out of range naming `lag_timesteps`, as pandas overflows.
fn times(offset: Offset, times: u64) -> Result<Offset, CoreError> {
    i64::try_from(times)
        .ok()
        .and_then(|times| offset.count.checked_mul(times))
        .map(|count| Offset {
            count,
            unit: offset.unit,
        })
        .ok_or_else(|| out_of_range(FIELD))
}

/// Each example's anchor moved back by `steps` windows' ends (`anchor_time
/// - lag_timesteps * offset`), and the window the rows are read in from it:
/// after it plus `start`, not after it plus `steps` times `end`.
#[cfg(test)]
pub(crate) struct Window {
    pub shifted: Vec<i64>,
    pub starts: Vec<i64>,
    pub ends: Vec<i64>,
}

/// The window `steps` lags read for examples anchored at `anchors` over a
/// target window `(start, end]`, a time outside what nanoseconds hold
/// refused naming `lag_timesteps`.
#[cfg(test)]
pub(crate) fn window(
    steps: u64,
    start: Offset,
    end: Offset,
    anchors: &[i64],
) -> Result<Window, CoreError> {
    let shifted = shifted(steps, end, anchors)?;
    let (starts, ends) = reach(steps, end, start, end, &shifted)?;
    Ok(Window {
        shifted,
        starts,
        ends,
    })
}

/// Each of `anchors` moved back by `steps` times `end`, the target's
/// window's end (`anchor_time - lag_timesteps * offset`).
pub(crate) fn shifted(steps: u64, end: Offset, anchors: &[i64]) -> Result<Vec<i64>, CoreError> {
    let back = times(end, steps)?.negated();
    anchors.iter().map(|a| back.add_to(*a, FIELD)).collect()
}

/// A shorter table window still advances by the full target stride.
/// Multiplying its own end by the number of steps cuts off the newest lag.
fn reach(
    steps: u64,
    stride: Offset,
    start: Offset,
    end: Offset,
    shifted: &[i64],
) -> Result<(Vec<i64>, Vec<i64>), CoreError> {
    let starts = shifted
        .iter()
        .map(|a| start.add_to(*a, FIELD))
        .collect::<Result<_, _>>()?;
    let ends = if end == stride {
        // Preserve calendar multiplication, including month-end clamping.
        stepped(steps, stride, shifted)?
    } else {
        let step = times(stride, steps - 1)?;
        shifted
            .iter()
            .map(|a| end.add_to(step.add_to(*a, FIELD)?, FIELD))
            .collect::<Result<_, _>>()?
    };
    Ok((starts, ends))
}

/// The anchors of step `step` from the moved anchors in `shifted`: each
/// plus `step` windows' ends, the target's (`end`).
pub(crate) fn stepped(step: u64, end: Offset, shifted: &[i64]) -> Result<Vec<i64>, CoreError> {
    let step = times(end, step)?;
    shifted.iter().map(|a| step.add_to(*a, FIELD)).collect()
}

/// The target over examples anchored at the times it is given, from the
/// rows the lags read (the materialization's, over every table the target
/// aggregates).
pub(crate) type AtAnchors = dyn Fn(&[i64]) -> Result<Target, CoreError> + Send + Sync;

/// Calendar and fixed offsets can switch order from one example to the next.
/// Keep the established stepping rule for ordinary queries. For mixed units,
/// walk backwards from the example, ending every window at or before the
/// previous cutoff. Retain only the endpoints, not a matrix of lag dates.
pub(crate) struct Dates {
    steps: u64,
    oldest: Vec<i64>,
    rule: Rule,
}

enum Rule {
    Regular(Offset),
    Mixed {
        anchors: Vec<i64>,
        ends: [Offset; 2],
    },
}

fn previous(at: i64, ends: &[Offset]) -> Result<i64, CoreError> {
    ends.iter().try_fold(at, |cutoff, offset| {
        Ok(cutoff.min(offset.negated().add_to(at, FIELD)?))
    })
}

impl Dates {
    pub fn new(steps: u64, ends: &[Offset], anchors: Vec<i64>) -> Result<Self, CoreError> {
        match ends {
            [end] => Ok(Self {
                steps,
                oldest: shifted(steps, *end, &anchors)?,
                rule: Rule::Regular(*end),
            }),
            [fixed, calendar] => {
                // Each step goes back at least this many months. Refuse
                // impossible counts before walking any examples.
                if let Some(&at) = anchors.first() {
                    times(*calendar, steps)?.negated().add_to(at, FIELD)?;
                }
                let mut oldest = anchors.clone();
                for _ in 0..steps {
                    for at in &mut oldest {
                        *at = previous(*at, ends)?;
                    }
                }
                Ok(Self {
                    steps,
                    oldest,
                    rule: Rule::Mixed {
                        anchors,
                        ends: [*fixed, *calendar],
                    },
                })
            }
            _ => Err(crate::run::internal("a lag needs its target's window ends")),
        }
    }

    pub fn bounds(&self, start: Offset, end: Offset) -> Result<(Vec<i64>, Vec<i64>), CoreError> {
        match &self.rule {
            Rule::Regular(stride) => reach(self.steps, *stride, start, end, &self.oldest),
            Rule::Mixed { anchors, ends } => {
                let starts = self
                    .oldest
                    .iter()
                    .map(|t| start.add_to(*t, FIELD))
                    .collect::<Result<_, _>>()?;
                let stops = anchors
                    .iter()
                    .map(|t| {
                        let newest = previous(*t, ends)?;
                        Ok(end.add_to(newest, FIELD)?.min(*t))
                    })
                    .collect::<Result<_, CoreError>>()?;
                Ok((starts, stops))
            }
        }
    }

    /// The same dates drive the nested masks and the actual lag features.
    pub fn newest_first(&self) -> impl Iterator<Item = Result<Vec<i64>, CoreError>> + '_ {
        let mut current = match &self.rule {
            Rule::Regular(_) => Vec::new(),
            Rule::Mixed { anchors, .. } => anchors.clone(),
        };
        (0..self.steps).rev().map(move |k| match &self.rule {
            Rule::Regular(end) => stepped(k, *end, &self.oldest),
            Rule::Mixed { ends, .. } => {
                for at in &mut current {
                    *at = previous(*at, ends)?;
                }
                Ok(current.clone())
            }
        })
    }
}

/// What a request's lags are computed from, read once the context is labelled.
pub(crate) struct Lag {
    pub dates: Dates,
    /// The target, as `to_autoregressive_query` makes it, at given anchors.
    pub target: Box<AtAnchors>,
}

impl Lag {
    /// The lagged columns of the examples at `kept` (positions among the
    /// examples the lags were read for: the whole request's, the gathered
    /// context before narrowing and every entity predicted for),
    /// `__kumo_arl0__` first. A condition's column is [`LagValues::Empty`]
    /// only where no example the lags were read for has a value, kept or
    /// not, as the reference types the complete lagged column before it
    /// narrows the context. A call takes its slice with
    /// [`LagColumn::rows`], so each column's type is the request's.
    pub fn columns(&self, kept: &[usize]) -> Result<Vec<LagColumn>, CoreError> {
        self.dates
            .newest_first()
            .zip(0..)
            .map(|(anchors, k)| {
                let anchors = anchors?;
                let examples = anchors.len();
                let target = (self.target)(&anchors)?;
                // Each value on its own example: the labels are those of the
                // examples `mask` marks, in order (see the module).
                let labelled = labels::label(&target)?;
                let mut at_example = vec![None; examples];
                for (slot, example) in (0..examples).filter(|&e| labelled.mask[e]).enumerate() {
                    at_example[example] = Some(slot);
                }
                let own = |at: usize| at_example.get(at).copied().flatten();
                let values = match labelled.labels {
                    Labels::Float(v) => LagValues::Float(
                        kept.iter()
                            .map(|&at| own(at).and_then(|i| v.get(i).copied()))
                            .collect(),
                    ),
                    Labels::Bool(v) => {
                        let values: Vec<Option<bool>> = kept
                            .iter()
                            .map(|&at| own(at).and_then(|i| v.get(i).copied()))
                            .collect();
                        // Typed by the complete column, before `kept`
                        // narrows it.
                        let complete =
                            (0..examples).any(|e| own(e).and_then(|i| v.get(i).copied()).is_some());
                        if complete {
                            LagValues::Bool(values)
                        } else {
                            LagValues::Empty(values.len())
                        }
                    }
                    Labels::Int(_) | Labels::Text(_) | Labels::Float64(_) => {
                        return Err(CoreError::new(
                            Sentence::Internal,
                            "a lagged target is neither a number nor a condition",
                        ));
                    }
                };
                Ok(LagColumn {
                    name: sdm_contract::names::lag(k),
                    values,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdm_contract::Detail;
    use sdm_contract::ErrorCode;
    use sdm_contract::pql::TimeUnit;
    use sdm_engine::labels::{Aggregation, Constant, RelOp};

    /// The rows read for one aggregation's lags: the example each belongs
    /// to, the aggregated column's values (a table's `*`, one each) and
    /// each row's time.
    struct Rows {
        batches: Vec<usize>,
        values: labels::Values,
        times: Vec<Option<i64>>,
    }

    /// The lags of one aggregation over `rows`, compared as `condition`
    /// asks where it does.
    fn single(
        steps: u64,
        aggregation: Aggregation,
        start: Offset,
        end: Offset,
        condition: Option<(RelOp, Option<Constant>)>,
        shifted: Vec<i64>,
        rows: Rows,
    ) -> Lag {
        let examples = shifted.len();
        Lag {
            dates: Dates {
                steps,
                oldest: shifted,
                rule: Rule::Regular(end),
            },
            target: Box::new(move |anchors: &[i64]| {
                let ends = anchors
                    .iter()
                    .map(|a| end.add_to(*a, FIELD))
                    .collect::<Result<Vec<_>, _>>()?;
                let starts = anchors
                    .iter()
                    .map(|a| start.add_to(*a, FIELD))
                    .collect::<Result<Vec<_>, _>>()?;
                let aggregated = labels::aggregate(
                    aggregation,
                    examples,
                    &rows.batches,
                    &rows.values,
                    &rows.times,
                    labels::Bounds {
                        starts: Some(&starts),
                        ends: &ends,
                    },
                )?;
                Ok(match &condition {
                    None => Target::Aggregated(aggregated),
                    Some((op, constant)) => Target::Condition {
                        target: Box::new(Target::Aggregated(aggregated)),
                        op: *op,
                        constant: constant.clone(),
                    },
                })
            }),
        }
    }

    const DAY: i64 = 86_400_000_000_000;

    fn days(n: i32) -> Offset {
        Offset::of(n, TimeUnit::Days)
    }

    /// Two examples anchored at days 100 and 50, a 10-day sum, two steps:
    /// the rows are read from day 80 (and 30) to day 100 (and 50); step 1's
    /// window, `__kumo_arl0__`, is (90, 100], step 0's (80, 90].
    #[test]
    fn each_step_is_the_window_that_many_ends_back() {
        let anchors = [100 * DAY, 50 * DAY];
        let w = window(2, days(0), days(10), &anchors).unwrap();
        assert_eq!(w.shifted, [80 * DAY, 30 * DAY]);
        assert_eq!(w.starts, [80 * DAY, 30 * DAY]);
        assert_eq!(w.ends, [100 * DAY, 50 * DAY]);
        // Rows of example 0 at days 85 and 95 (1.0, 2.0), of example 1 at
        // day 45 (4.0).
        let lag = single(
            2,
            Aggregation::Sum,
            days(0),
            days(10),
            None,
            w.shifted,
            Rows {
                batches: vec![0, 0, 1],
                values: labels::Values::Float(vec![Some(1.0), Some(2.0), Some(4.0)]),
                times: vec![Some(85 * DAY), Some(95 * DAY), Some(45 * DAY)],
            },
        );
        let columns = lag.columns(&[0, 1]).unwrap();
        assert_eq!(columns[0].name, "__kumo_arl0__");
        assert_eq!(
            columns[0].values,
            LagValues::Float(vec![Some(2.0), Some(4.0)])
        );
        assert_eq!(
            columns[1].values,
            LagValues::Float(vec![Some(1.0), Some(0.0)])
        );
    }

    /// An average has a value only where its window holds one, each on
    /// its own example, the first example's none (the reference's frame
    /// would move the second's value to it; fix 1); a comparison of
    /// it likewise.
    #[test]
    fn an_average_s_value_is_on_its_own_example() {
        let w = window(1, days(0), days(10), &[100 * DAY, 50 * DAY]).unwrap();
        let lag = |condition| {
            single(
                1,
                Aggregation::Avg,
                days(0),
                days(10),
                condition,
                w.shifted.clone(),
                Rows {
                    // Only the second example's window holds a row.
                    batches: vec![1],
                    values: labels::Values::Float(vec![Some(3.0)]),
                    times: vec![Some(45 * DAY)],
                },
            )
        };
        assert_eq!(
            lag(None).columns(&[0, 1]).unwrap()[0].values,
            LagValues::Float(vec![None, Some(3.0)])
        );
        assert_eq!(
            lag(Some((RelOp::Gt, Some(Constant::Int(1)))))
                .columns(&[0, 1])
                .unwrap()[0]
                .values,
            LagValues::Bool(vec![None, Some(true)])
        );
        assert_eq!(
            lag(Some((RelOp::Eq, None))).columns(&[1, 0]).unwrap()[0].values,
            LagValues::Bool(vec![Some(false), None])
        );
    }

    /// Examples whose windows hold a value, none, then a value, over two
    /// steps: a maximum's each on its own row, a gap where a
    /// window is empty, for the context and the entities predicted for
    /// alike; a sum's every row.
    #[test]
    fn a_maximum_s_values_keep_their_rows_across_gaps() {
        let anchors = [100 * DAY, 100 * DAY, 100 * DAY];
        let w = window(2, days(0), days(10), &anchors).unwrap();
        // Example 0: rows at days 85 (5.0) and 95 (7.0); example 1: none;
        // example 2: a row at day 88 (2.0) only.
        let rows = || Rows {
            batches: vec![0, 0, 2],
            values: labels::Values::Float(vec![Some(5.0), Some(7.0), Some(2.0)]),
            times: vec![Some(85 * DAY), Some(95 * DAY), Some(88 * DAY)],
        };
        let lag = |aggregation| {
            single(
                2,
                aggregation,
                days(0),
                days(10),
                None,
                w.shifted.clone(),
                rows(),
            )
        };
        let max = lag(Aggregation::Max).columns(&[0, 1, 2]).unwrap();
        // __kumo_arl0__ is (90, 100], __kumo_arl1__ (80, 90].
        assert_eq!(max[0].values, LagValues::Float(vec![Some(7.0), None, None]));
        assert_eq!(
            max[1].values,
            LagValues::Float(vec![Some(5.0), None, Some(2.0)])
        );
        // The rows a request keeps, in their own order.
        let kept = lag(Aggregation::Max).columns(&[2, 0]).unwrap();
        assert_eq!(kept[1].values, LagValues::Float(vec![Some(2.0), Some(5.0)]));
        let sum = lag(Aggregation::Sum).columns(&[0, 1, 2]).unwrap();
        assert_eq!(
            sum[1].values,
            LagValues::Float(vec![Some(5.0), Some(0.0), Some(2.0)])
        );
    }

    /// A condition's lag column takes its type from the whole request
    ///: `bool` where any example has a value, kept so in a
    /// call whose own rows hold none; `float64` nulls only where no example
    /// of the request has one.
    #[test]
    fn a_condition_s_lag_type_is_the_request_s_in_every_call() {
        // Example 0's window holds a row, example 1's none.
        let w = window(1, days(0), days(10), &[100 * DAY, 100 * DAY]).unwrap();
        let lag = |rows: Rows| {
            single(
                1,
                Aggregation::Avg,
                days(0),
                days(10),
                Some((RelOp::Gt, Some(Constant::Int(1)))),
                w.shifted.clone(),
                rows,
            )
        };
        let some = lag(Rows {
            batches: vec![0],
            values: labels::Values::Float(vec![Some(3.0)]),
            times: vec![Some(95 * DAY)],
        })
        .columns(&[0, 1])
        .unwrap();
        assert_eq!(some[0].values, LagValues::Bool(vec![Some(true), None]));
        // The call holding example 1 alone keeps the column's type.
        assert_eq!(some[0].rows(&[1]).values, LagValues::Bool(vec![None]));
        let none = lag(Rows {
            batches: vec![],
            values: labels::Values::Float(vec![]),
            times: vec![],
        })
        .columns(&[0, 1])
        .unwrap();
        assert_eq!(none[0].values, LagValues::Empty(2));
        assert_eq!(none[0].rows(&[1]).values, LagValues::Empty(1));
    }

    /// Fix 4: every value of a condition's lag belongs to a context example
    /// the narrowing discards; the column the kept examples get is still
    /// `bool`, all null, as the reference types the complete lagged column
    /// before it narrows the context.
    #[test]
    fn a_condition_s_lag_is_typed_before_the_context_is_narrowed() {
        // Example 0 (discarded) has a row in its window, examples 1 and 2
        // (kept) none.
        let w = window(1, days(0), days(10), &[100 * DAY, 100 * DAY, 100 * DAY]).unwrap();
        let lag = single(
            1,
            Aggregation::Avg,
            days(0),
            days(10),
            Some((RelOp::Gt, Some(Constant::Int(1)))),
            w.shifted.clone(),
            Rows {
                batches: vec![0],
                values: labels::Values::Float(vec![Some(3.0)]),
                times: vec![Some(95 * DAY)],
            },
        );
        let kept = lag.columns(&[1, 2]).unwrap();
        assert_eq!(kept[0].values, LagValues::Bool(vec![None, None]));
        assert_eq!(kept[0].rows(&[1]).values, LagValues::Bool(vec![None]));
    }

    /// Orders cover days (80, 110] and (140, 170]. Stopping at day
    /// 140 would lose every order in the newest lag.
    #[test]
    fn a_shorter_table_window_moves_by_the_target_stride() {
        let dates = Dates::new(2, &[days(60)], vec![200 * DAY]).unwrap();
        assert_eq!(dates.oldest, [80 * DAY]);
        let (starts, ends) = dates.bounds(days(0), days(30)).unwrap();
        assert_eq!((starts, ends), (vec![80 * DAY], vec![170 * DAY]));
    }

    /// A month's window is moved by the calendar, as pandas moves it: from
    /// 31 March, two months back is 31 January, and the step after it ends
    /// on the last of February.
    #[test]
    fn months_are_moved_by_the_calendar() {
        let month = Offset::of(1, TimeUnit::Months);
        let march_31 = 1_680_220_800 * 1_000_000_000_i64;
        let january_31 = 1_675_123_200 * 1_000_000_000_i64;
        let w = window(2, Offset::of(0, TimeUnit::Months), month, &[march_31]).unwrap();
        assert_eq!(w.shifted, [january_31]);
        assert_eq!(w.ends, [march_31]);
    }

    /// Steps that reach outside what nanoseconds hold, or past what a count
    /// holds, are refused naming `lag_timesteps`.
    #[test]
    fn too_many_steps_are_refused_by_name() {
        for steps in [100_000, u64::MAX] {
            let e = window(steps, days(0), days(30), &[0]).err().unwrap();
            assert_eq!(e.code, ErrorCode::ValueOutOfRange);
            assert_eq!(e.fields["field"], Detail::text(FIELD));
        }
    }
}
