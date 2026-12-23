// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Confirmed recording intervals, independent of observed event timestamps.

use super::*;
use sdm_contract::pql::TimeUnit;
use sdm_engine::time::{Civil, Instant, days_in_month};
use sdm_wire::json::Value;

#[derive(Default)]
pub(super) struct Coverage {
    tables: BTreeMap<String, Vec<(i64, i64)>>,
}

fn invalid_coverage(reason: &str) -> CoreError {
    invalid(
        Sentence::DataCoverageInvalid,
        "invalid confirmed data coverage",
        "data_coverage",
    )
    .with_field("reason", Detail::text(reason))
}

fn timestamp(text: &str) -> Result<i64, CoreError> {
    let text = if text.len() == 10 {
        format!("{text}T00:00:00Z")
    } else {
        text.to_owned()
    };
    text.parse::<jiff::Timestamp>()
        .ok()
        .and_then(|t| i64::try_from(t.as_nanosecond()).ok())
        .ok_or_else(|| invalid_coverage("interval dates must be ISO dates or timestamps with a UTC offset, within the nanosecond range"))
}

#[derive(Clone)]
struct Required {
    table: String,
    start: Option<Offset>,
    end: Offset,
}

fn required(asked: &Asked) -> Vec<Required> {
    fn append(windows: &[&Windowed], out: &mut Vec<Required>) {
        for w in windows {
            out.push(Required {
                table: w.table.clone(),
                start: w.start,
                end: w.end,
            });
            if let Some(filter) = &w.filter {
                let mut inner = Vec::new();
                filter.windowed(&mut inner);
                append(&inner, out);
            }
        }
    }
    let mut out = Vec::new();
    append(&asked.every_windowed(), &mut out);
    out
}

impl Coverage {
    pub(super) fn read(value: Option<&Value>, graph: &Graph) -> Result<Self, CoreError> {
        let mut result = Self::default();
        let Some(value) = value.filter(|v| !matches!(v, Value::Null)) else {
            return Ok(result);
        };
        let Value::Object(tables) = value else {
            return Err(invalid_coverage(
                "expected a mapping from table names to lists of [start, end] intervals",
            ));
        };
        for (table, value) in tables {
            if graph.table(table).is_none() {
                return Err(
                    invalid_coverage("unknown table").with_field("table", Detail::text(table))
                );
            }
            let Value::Array(intervals) = value else {
                return Err(
                    invalid_coverage("each table needs a list of [start, end] intervals")
                        .with_field("table", Detail::text(table)),
                );
            };
            let mut parsed = Vec::new();
            for interval in intervals {
                let Value::Array(pair) = interval else {
                    return Err(invalid_coverage(
                        "each interval must be a [start, end] pair",
                    ));
                };
                let [Value::Text(start), Value::Text(end)] = pair.as_slice() else {
                    return Err(invalid_coverage(
                        "each interval must contain exactly two ISO date strings",
                    ));
                };
                let (start, end) = (timestamp(start)?, timestamp(end)?);
                if start >= end {
                    return Err(invalid_coverage(
                        "each interval start must precede its exclusive end",
                    )
                    .with_field("table", Detail::text(table)));
                }
                parsed.push((start, end));
            }
            parsed.sort_unstable();
            let mut merged: Vec<(i64, i64)> = Vec::new();
            for (start, end) in parsed {
                match merged.last_mut() {
                    Some(last) if start <= last.1 => last.1 = last.1.max(end),
                    _ => merged.push((start, end)),
                }
            }
            result.tables.insert(table.clone(), merged);
        }
        Ok(result)
    }

    pub(super) fn known(&self, asked: &Asked) -> bool {
        let windows = required(asked);
        !windows.is_empty() && windows.iter().all(|w| self.tables.contains_key(&w.table))
    }

    /// Only confirmed tables can constrain a window. An empty list of
    /// intervals is a confirmation that no period is available.
    fn confirmed(&self, asked: &Asked) -> (Vec<Required>, BTreeSet<String>) {
        let mut windows = required(asked);
        let mut missing = BTreeSet::new();
        windows.retain(|w| {
            let known = self.tables.contains_key(&w.table);
            if !known {
                missing.insert(w.table.clone());
            }
            known
        });
        (windows, missing)
    }

    pub(super) fn for_accuracy(
        value: &serde_json::Value,
        graph: &Graph,
    ) -> Result<Self, CoreError> {
        if value.as_object().is_some_and(|m| m.is_empty()) {
            return Ok(Self::default());
        }
        let bytes = serde_json::to_vec(value).map_err(|_| invalid_coverage("invalid intervals"))?;
        let value =
            sdm_wire::json::read(&bytes).map_err(|_| invalid_coverage("invalid intervals"))?;
        Self::read(Some(&value), graph)
    }

    /// Known intervals constrain the score even when another table lacks coverage.
    pub(super) fn scoring_anchor(
        &self,
        asker: &Asker,
        asked: &Asked,
        ceiling: i64,
        explicit: bool,
    ) -> Result<i64, CoreError> {
        let (windows, missing) = self.confirmed(asked);
        if !missing.is_empty() {
            asker.warn(
                CoreWarning::new(
                    Sentence::AccuracyCoverageUnknown,
                    "coverage is unknown for some scoring windows",
                )
                .with_fields([("tables", names(missing.iter().map(String::as_str)))]),
            );
        }
        let selected = self.latest(&windows, ceiling, i64::MAX)?;
        if explicit && selected != Some(ceiling) {
            return Err(invalid(
                Sentence::AccuracyCoverageIncomplete,
                "the requested scoring window is incomplete",
                "anchor_time",
            )
            .with_field("anchor", at_detail(ceiling))
            .with_field("reason", Detail::text("Choose an anchor_time whose answer and condition windows fall entirely within data_coverage.")));
        }
        selected.ok_or_else(|| {
            invalid(
                Sentence::AccuracyCoverageIncomplete,
                "no complete scoring window is available",
                "data_coverage",
            )
            .with_field(
                "reason",
                Detail::text("No complete answer and condition windows fit within data_coverage."),
            )
        })
    }

    /// Latest joint solution. Each window returns its latest allowed anchor
    /// at or before the candidate; lowering the candidate cannot skip a joint solution.
    fn latest(
        &self,
        windows: &[Required],
        mut ceiling: i64,
        prediction: i64,
    ) -> Result<Option<i64>, CoreError> {
        loop {
            let mut next = ceiling;
            for w in windows {
                let mut best = None;
                for &(start, end) in &self.tables[&w.table] {
                    if let Some(at) = complete_in(w, (start, end), ceiling, prediction)? {
                        best = Some(best.map_or(at, |b: i64| b.max(at)));
                    }
                }
                let Some(best) = best else {
                    return Ok(None);
                };
                next = next.min(best);
            }
            if next == ceiling {
                return Ok(Some(next));
            }
            ceiling = next;
        }
    }
}

fn complete_in(
    w: &Required,
    (start, end): (i64, i64),
    ceiling: i64,
    prediction: i64,
) -> Result<Option<i64>, CoreError> {
    let Some(low) = w.start else {
        // Finite recording coverage cannot confirm an open-lower window's entire past.
        return Ok(None);
    };
    // Labels use (start, end], whereas confirmed coverage uses [start, end).
    let high = (end - 1).min(prediction);
    if let (Some(low), Some(high_offset)) = (low.fixed_nanos(), w.end.fixed_nanos()) {
        let earliest = i128::from(start) - 1 - low;
        let latest = (i128::from(high) - high_offset).min(i128::from(ceiling));
        return Ok((earliest <= latest)
            .then(|| i64::try_from(latest).ok())
            .flatten());
    }
    // Month offsets preserve time of day but clamp dates. On the last days
    // of a month the timestamp mapping is not monotone, so a binary search
    // (or subtracting the month offset) can miss the latest valid anchor.
    // Search the at-most-31 days of the last possible anchor month, solving
    // its time-of-day bounds exactly. Earlier months cannot satisfy a lower
    // bound that no day in this last month can satisfy.
    let upper = w.end.negated().add_to(high, "data_coverage")?;
    let civil = Instant::from_nanos(i128::from(upper)).civil(0);
    let last = Civil::new(
        civil.year,
        civil.month,
        days_in_month(civil.year, civil.month),
        23,
        59,
        59,
        999_999_999,
    )
    .expect("valid month end");
    let last = Instant::from_civil(&last, 0)
        .nanos()
        .min(i128::from(ceiling));
    let civil = Instant::from_nanos(last).civil(0);
    for day in (1..=civil.day).rev() {
        let midnight = Civil::new(civil.year, civil.month, day, 0, 0, 0, 0).expect("valid day");
        let midnight = Instant::from_civil(&midnight, 0).nanos();
        let Ok(midnight_ns) = i64::try_from(midnight) else {
            continue;
        };
        let from = i128::from(low.add_to(midnight_ns, "data_coverage")?);
        let to = i128::from(w.end.add_to(midnight_ns, "data_coverage")?);
        let lower_time = 0.max(i128::from(start) - 1 - from);
        let upper_time = (DAY_NS - 1).min(i128::from(high) - to).min(last - midnight);
        if lower_time <= upper_time {
            return Ok(i64::try_from(midnight + upper_time).ok());
        }
    }
    Ok(None)
}

enum Step {
    Fixed(i128),
    Months(i64),
}

impl Step {
    /// The step a caller gave (`context_step`): months by the calendar,
    /// any other unit a fixed span.
    fn given(step: Offset) -> Self {
        match step.fixed_nanos() {
            Some(span) => Self::Fixed(span),
            None => Self::Months(step.count),
        }
    }

    fn new(start: Offset, end: Offset) -> Result<Self, CoreError> {
        if start.unit == TimeUnit::Months && end.unit == TimeUnit::Months {
            Ok(Self::Months(end.count - start.count))
        } else {
            Ok(Self::Fixed(timeframe(start, end, "anchor_time")?))
        }
    }

    fn at(&self, origin: i64, index: i64) -> Result<i64, CoreError> {
        match self {
            Self::Fixed(step) => sample::shift(origin, -step * i128::from(index), "anchor_time"),
            Self::Months(months) => Offset {
                count: -months
                    .checked_mul(index)
                    .ok_or_else(|| sample::out_of_range("anchor_time"))?,
                unit: TimeUnit::Months,
            }
            .add_to(origin, "anchor_time"),
        }
    }
}

pub(super) struct Schedule<'a> {
    coverage: Option<&'a Coverage>,
    windows: Vec<Required>,
    pub(super) anchor: i64,
    earliest: i64,
    prediction: i64,
    step: Step,
}

fn incomplete(reason: &str, anchor: i64) -> CoreError {
    invalid(
        Sentence::ContextCoverageIncomplete,
        "no complete context window is available",
        "context_anchor_time",
    )
    .with_field("reason", Detail::text(reason))
    .with_field("context_anchor", at_detail(anchor))
}

pub(super) fn at_detail(value: i64) -> Detail {
    Detail::Scalar(Scalar::Timestamp {
        unit: Unit::Ns,
        zone: None,
        value,
    })
}

impl<'a> Schedule<'a> {
    #[allow(
        clippy::too_many_arguments,
        reason = "the resolved query and its two anchors define the context schedule"
    )]
    pub(super) fn new(
        asker: &Asker,
        coverage: &'a Coverage,
        asked: &Asked,
        span: (Offset, Offset),
        prediction: i64,
        anchor: i64,
        explicit: bool,
        earliest: i64,
        given: Option<Offset>,
    ) -> Result<Self, CoreError> {
        let (windows, missing) = coverage.confirmed(asked);
        let known = missing.is_empty();
        if !known {
            asker.warn(
                CoreWarning::new(
                    Sentence::DataCoverageUnknown,
                    "confirmed coverage is unknown for some context windows",
                )
                .with_fields([("tables", names(missing.iter().map(String::as_str)))]),
            );
        }
        let selected = if !windows.is_empty() {
            let selected = coverage.latest(&windows, anchor, prediction)?;
            if explicit && selected != Some(anchor) {
                return Err(incomplete(
                    "the explicit context_anchor_time does not have a fully recorded answer period; choose an earlier anchor or correct data_coverage",
                    anchor,
                ));
            }
            let selected = selected.ok_or_else(|| incomplete("confirmed coverage contains no complete answer period for all target and condition windows", anchor))?;
            if !known && selected < earliest {
                return Err(incomplete(
                    "confirmed coverage ends before the available target history",
                    anchor,
                ));
            }
            if selected != anchor {
                asker.warn(CoreWarning::new(Sentence::ContextCoverageAdjusted, "the context anchor moved to a complete answer period; prediction dates are unchanged")
                    .with_fields([("previous_anchor", at_detail(anchor)), ("context_anchor", at_detail(selected))]));
            }
            selected
        } else {
            anchor
        };
        Ok(Self {
            coverage: (!windows.is_empty()).then_some(coverage),
            windows,
            anchor: selected,
            earliest: if known { i64::MIN } else { earliest },
            prediction,
            step: match given {
                Some(step) => Step::given(step),
                None if known => Step::new(span.0, span.1)?,
                // Unknown coverage retains the existing schedule, including
                // its fixed timeframe for month windows.
                None => Step::Fixed(timeframe(span.0, span.1, "anchor_time")?),
            },
        })
    }

    pub(super) fn walk(&self) -> Walk<'_, 'a> {
        Walk {
            schedule: self,
            origin: self.anchor,
            index: 0,
            skipped: 0,
        }
    }

    pub(super) fn examples(
        &self,
        rng: &mut sdm_engine::random::Pcg64,
        entities: usize,
        validity: sample::Validity<'_>,
        trials: usize,
        expired: impl Fn() -> bool,
    ) -> Result<(sample::Examples, usize, bool), CoreError> {
        let mut index = Vec::new();
        let mut anchors = Vec::new();
        let mut walk = self.walk();
        let mut timed_out = false;
        while let Some(at) = walk.next()? {
            let example = sample::static_examples_with_validity(rng, entities, validity, at)?;
            let empty = example.index.is_empty();
            index.extend(example.index);
            anchors.extend(example.anchors);
            if index.len() >= trials {
                break;
            }
            if expired() {
                timed_out = true;
                break;
            }
            if empty {
                // Every future entity stays ineligible as time moves back.
                // Expired entities can become eligible, so jump to the latest
                // such interval instead of visiting every empty second.
                let latest = (0..entities)
                    .filter_map(|i| {
                        let start = validity.start.map_or(Some(i64::MIN), |v| v[i])?;
                        let end = validity.end.and_then(|v| v[i]);
                        let latest = end.map_or(Some(at), |e| e.checked_sub(1))?.min(at);
                        (start <= latest).then_some(latest)
                    })
                    .max();
                let Some(latest) = latest else {
                    break;
                };
                walk.before(latest)?;
            }
        }
        index.truncate(trials);
        anchors.truncate(trials);
        Ok((sample::Examples { index, anchors }, walk.skipped, timed_out))
    }
}

pub(super) struct Walk<'s, 'c> {
    schedule: &'s Schedule<'c>,
    origin: i64,
    index: i64,
    pub(super) skipped: usize,
}

impl Walk<'_, '_> {
    /// Keep the original cadence while skipping anchors at which no entity
    /// can exist. Calendar stepping retains the origin's day across clamps.
    fn before(&mut self, ceiling: i64) -> Result<(), CoreError> {
        let mut needed = match self.schedule.step {
            Step::Fixed(step) => {
                let distance = (i128::from(self.origin) - i128::from(ceiling)).max(0);
                i64::try_from((distance + step - 1) / step)
                    .map_err(|_| sample::out_of_range("anchor_time"))?
            }
            Step::Months(months) => {
                let from = Instant::from_nanos(i128::from(self.origin)).civil(0);
                let to = Instant::from_nanos(i128::from(ceiling)).civil(0);
                ((from.year - to.year) * 12 + i64::from(from.month) - i64::from(to.month)).max(0)
                    / months
            }
        };
        if self.schedule.step.at(self.origin, needed)? > ceiling {
            needed += 1;
        }
        if let Some(coverage) = self.schedule.coverage {
            let Step::Fixed(step) = self.schedule.step else {
                return Ok(());
            };
            let current = self.schedule.step.at(self.origin, self.index - 1)?;
            let mut earliest = i128::MIN;
            for window in &self.schedule.windows {
                let (Some(start), Some(end)) = (
                    window.start.and_then(Offset::fixed_nanos),
                    window.end.fixed_nanos(),
                ) else {
                    return Ok(());
                };
                let Some(&(covered_start, _)) =
                    coverage.tables[&window.table].iter().find(|&&(s, e)| {
                        i128::from(s) - 1 <= i128::from(current) + start
                            && i128::from(current) + end < i128::from(e)
                    })
                else {
                    return Ok(());
                };
                earliest = earliest.max(i128::from(covered_start) - 1 - start);
            }
            // Stop the jump inside the current coverage intervals. The next
            // ordinary step must still encounter each gap and select its
            // earlier complete period; crossing it here could miss entities.
            let last = (i128::from(self.origin) - earliest) / step;
            needed = needed.min(i64::try_from(last).unwrap_or(i64::MAX));
        }
        self.index = self.index.max(needed);
        Ok(())
    }

    pub(super) fn next(&mut self) -> Result<Option<i64>, CoreError> {
        let at = match self.schedule.step.at(self.origin, self.index) {
            Ok(at) => at,
            Err(_) if self.index > 0 && self.schedule.coverage.is_some() => return Ok(None),
            Err(e) => return Err(e),
        };
        self.index += 1;
        if let Some(coverage) = self.schedule.coverage {
            let next = coverage.latest(&self.schedule.windows, at, self.schedule.prediction)?;
            if next != Some(at) {
                self.skipped += 1;
                if let Some(next) = next {
                    self.origin = next;
                    self.index = 1;
                }
            }
            Ok(next.filter(|&at| at >= self.schedule.earliest))
        } else {
            Ok((self.index == 1 || at >= self.schedule.earliest).then_some(at))
        }
    }
}

/// The places of `rows`, examples at `anchors`, taken a date at a time,
/// newest date first, each date's in their order (`context_sampling`
/// `across_dates`): any first of them are spread over the dates as evenly
/// as their number allows.
pub(super) fn across_dates(rows: &[usize], anchors: &[i64]) -> Vec<usize> {
    let mut dates: BTreeMap<std::cmp::Reverse<i64>, Vec<usize>> = BTreeMap::new();
    for (place, &row) in rows.iter().enumerate() {
        dates
            .entry(std::cmp::Reverse(anchors[row]))
            .or_default()
            .push(place);
    }
    let longest = dates.values().map(Vec::len).max().unwrap_or(0);
    (0..longest)
        .flat_map(|round| {
            dates
                .values()
                .filter_map(move |places| places.get(round).copied())
        })
        .collect()
}

pub(super) fn shortage(asker: &Asker, skipped: usize) {
    if skipped > 0 {
        asker.warn(
            CoreWarning::new(
                Sentence::ContextCoverageShortage,
                "incomplete context windows were skipped outside confirmed coverage",
            )
            .with_fields([("skipped", count(skipped))]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(value: &str) -> i64 {
        timestamp(value).unwrap()
    }

    fn days(start: i32, end: i32) -> Required {
        Required {
            table: "sales".into(),
            start: Some(Offset::of(start, TimeUnit::Days)),
            end: Offset::of(end, TimeUnit::Days),
        }
    }

    fn known(intervals: &[(&str, &str)]) -> Coverage {
        Coverage {
            tables: [(
                "sales".into(),
                intervals.iter().map(|(s, e)| (at(s), at(e))).collect(),
            )]
            .into(),
        }
    }

    #[test]
    fn full_june_window_includes_june_first_and_excludes_july_first() {
        let c = known(&[("2024-01-01", "2024-07-01")]);
        let latest = c
            .latest(&[days(0, 30)], at("2024-06-11"), at("2024-07-11"))
            .unwrap();
        assert_eq!(latest, Some(at("2024-05-31T23:59:59.999999999Z")));
    }

    #[test]
    fn gap_and_all_target_and_condition_windows_must_fit() {
        let c = known(&[("2024-01-01", "2024-03-01"), ("2024-04-01", "2024-07-01")]);
        assert_eq!(
            c.latest(&[days(0, 30)], at("2024-03-15"), at("2024-08-01"))
                .unwrap(),
            Some(at("2024-01-30T23:59:59.999999999Z"))
        );
        assert_eq!(
            c.latest(
                &[days(0, 30), days(-61, -31)],
                at("2024-04-15"),
                at("2024-08-01")
            )
            .unwrap(),
            Some(at("2024-03-31T23:59:59.999999999Z"))
        );
        assert_eq!(
            c.latest(
                &[days(0, 30), days(0, 60)],
                at("2024-06-01"),
                at("2024-06-20")
            )
            .unwrap(),
            Some(at("2024-04-21"))
        );
    }

    #[test]
    fn empty_confirmed_coverage_cannot_supply_a_complete_example() {
        let c = known(&[]);
        assert_eq!(
            c.latest(&[days(0, 30)], at("2024-06-01"), at("2024-07-01"))
                .unwrap(),
            None
        );
    }

    #[test]
    fn calendar_walk_preserves_origin_day_across_leap_and_short_months() {
        let step = Step::new(
            Offset::of(0, TimeUnit::Months),
            Offset::of(1, TimeUnit::Months),
        )
        .unwrap();
        assert_eq!(step.at(at("2024-03-31"), 1).unwrap(), at("2024-02-29"));
        assert_eq!(step.at(at("2024-03-31"), 2).unwrap(), at("2024-01-31"));
        assert_eq!(step.at(at("2025-03-31"), 1).unwrap(), at("2025-02-28"));
    }

    #[test]
    fn month_end_inverse_checks_clamped_days_without_losing_the_latest_one() {
        let c = known(&[("2024-01-01", "2024-03-01")]);
        let w = Required {
            table: "sales".into(),
            start: Some(Offset::of(0, TimeUnit::Months)),
            end: Offset::of(1, TimeUnit::Months),
        };
        assert_eq!(
            c.latest(&[w], at("2024-02-15"), at("2024-04-01")).unwrap(),
            Some(at("2024-01-31T23:59:59.999999999Z"))
        );
    }

    #[test]
    fn timestamps_normalize_offsets_and_dates_but_reject_ambiguous_times() {
        assert_eq!(
            timestamp("2024-07-01T03:00:00+03:00").unwrap(),
            at("2024-07-01")
        );
        for bad in [
            "2024-02-30",
            "2024-01-01T00:00:00",
            "not a date",
            "9999-01-01",
        ] {
            assert!(timestamp(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn unknown_coverage_keeps_fixed_window_dates_and_seeded_example_order() {
        let anchor = at("2024-06-11");
        let earliest = at("2024-01-01");
        let schedule = Schedule {
            coverage: None,
            windows: vec![days(0, 30)],
            anchor,
            earliest,
            prediction: at("2024-07-11"),
            step: Step::Fixed(30 * DAY_NS),
        };
        let starts = [
            Some(at("2024-02-01")),
            Some(at("2024-05-01")),
            Some(at("2024-01-01")),
            None,
        ];
        let ends = [None, None, Some(at("2024-06-01")), None];
        let validity = sample::Validity {
            start: Some(&starts),
            end: Some(&ends),
        };
        let mut old_rng = default_rng(&Entropy::from_u128(42));
        let mut new_rng = default_rng(&Entropy::from_u128(42));
        let old = sample::temporal_examples_with_validity(
            &mut old_rng,
            4,
            validity,
            anchor,
            30 * DAY_NS,
            earliest,
            7,
        )
        .unwrap();
        let (new, skipped, timed_out) = schedule
            .examples(&mut new_rng, 4, validity, 7, || false)
            .unwrap();
        assert_eq!(new.index, old.index);
        assert_eq!(new.anchors, old.anchors);
        assert_eq!(skipped, 0);
        assert!(!timed_out);
    }

    #[test]
    fn overlapping_windows_keep_their_distinct_offsets() {
        let coverage = known(&[("2024-01-01", "2024-07-01")]);
        let selected = coverage
            .latest(
                &[days(0, 30), days(15, 45)],
                at("2024-06-01"),
                at("2024-07-11"),
            )
            .unwrap();
        assert_eq!(selected, Some(at("2024-05-16T23:59:59.999999999Z")));
    }

    #[test]
    fn unknown_coverage_preserves_out_of_range_errors() {
        let schedule = Schedule {
            coverage: None,
            windows: vec![days(0, 30)],
            anchor: i64::MIN + 10,
            earliest: i64::MIN,
            prediction: 0,
            step: Step::Fixed(20),
        };
        let mut walk = schedule.walk();
        assert_eq!(walk.next().unwrap(), Some(i64::MIN + 10));
        assert!(walk.next().is_err());
    }

    #[test]
    fn entities_born_after_confirmed_history_do_not_walk_every_second() {
        let coverage = known(&[("1970-01-01", "2024-07-01")]);
        let schedule = Schedule {
            coverage: Some(&coverage),
            windows: vec![Required {
                table: "sales".into(),
                start: Some(Offset::of(0, TimeUnit::Seconds)),
                end: Offset::of(1, TimeUnit::Seconds),
            }],
            anchor: at("2024-06-30T23:59:58.999999999Z"),
            earliest: 0,
            prediction: at("2024-07-11"),
            step: Step::Fixed(1_000_000_000),
        };
        let starts = [Some(at("2024-07-01")); 24];
        let validity = sample::Validity {
            start: Some(&starts),
            end: None,
        };
        let (examples, _, _) = schedule
            .examples(
                &mut default_rng(&Entropy::from_u128(42)),
                24,
                validity,
                100,
                || false,
            )
            .unwrap();
        assert!(examples.index.is_empty());
    }

    #[test]
    fn an_elapsed_budget_keeps_the_first_anchor_and_stops_the_walk() {
        let schedule = Schedule {
            coverage: None,
            windows: vec![days(0, 30)],
            anchor: at("2024-06-01"),
            earliest: at("2024-01-01"),
            prediction: at("2024-07-01"),
            step: Step::Fixed(30 * DAY_NS),
        };
        let (examples, _, timed_out) = schedule
            .examples(
                &mut default_rng(&Entropy::from_u128(42)),
                2,
                sample::Validity::default(),
                6,
                || true,
            )
            .unwrap();
        assert_eq!(examples.anchors, [at("2024-06-01"); 2]);
        assert!(timed_out);
    }

    #[test]
    fn expired_entities_jump_back_to_the_original_cadence() {
        let coverage = known(&[("1970-01-01", "2024-07-01")]);
        for confirmed in [None, Some(&coverage)] {
            let schedule = Schedule {
                coverage: confirmed,
                windows: vec![Required {
                    table: "sales".into(),
                    start: Some(Offset::of(0, TimeUnit::Seconds)),
                    end: Offset::of(1, TimeUnit::Seconds),
                }],
                anchor: at("2024-06-01"),
                earliest: 0,
                prediction: at("2024-07-01"),
                step: Step::Fixed(1_000_000_000),
            };
            let starts = [Some(0)];
            let ends = [Some(2_000_000_000)];
            let validity = sample::Validity {
                start: Some(&starts),
                end: Some(&ends),
            };
            let (examples, _, timed_out) = schedule
                .examples(
                    &mut default_rng(&Entropy::from_u128(42)),
                    1,
                    validity,
                    2,
                    || false,
                )
                .unwrap();
            assert_eq!(examples.anchors, [1_000_000_000, 0]);
            assert!(!timed_out);
        }
    }

    #[test]
    fn validity_pruning_preserves_a_coverage_gap_rebase() {
        let coverage = known(&[("2024-05-01", "2024-06-15"), ("2024-06-30", "2024-07-31")]);
        let schedule = Schedule {
            coverage: Some(&coverage),
            windows: vec![days(0, 30)],
            anchor: at("2024-06-30T23:59:59.999999999Z"),
            earliest: 0,
            prediction: at("2024-08-01"),
            step: Step::Fixed(30 * DAY_NS),
        };
        let starts = [Some(at("2024-05-10"))];
        let ends = [Some(at("2024-05-20"))];
        let validity = sample::Validity {
            start: Some(&starts),
            end: Some(&ends),
        };
        let (examples, _, _) = schedule
            .examples(
                &mut default_rng(&Entropy::from_u128(42)),
                1,
                validity,
                1,
                || false,
            )
            .unwrap();
        assert_eq!(examples.anchors, [at("2024-05-15T23:59:59.999999999Z")]);
    }
}
