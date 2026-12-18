// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! More of a prediction for each group across tables, `FOR EACH
//! (customers.gender, promotions.promotion_id)`: a forecast over several
//! steps, `ON` naming another date than the summed table's first, and an
//! assumption (`ASSUMING`), on frames, DuckDB (whose source builds the
//! membership rows) and SQLite; and a forecast for a group of several
//! columns of one table, `FOR EACH customers.(city, segment)`.

use sdm_contract::Sentence;
use serde_json::json;

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
#[path = "support/sales.rs"]
#[allow(
    dead_code,
    reason = "the shared sales fixture serves several test files"
)]
mod sales;
#[path = "support/words.rs"]
mod words;

use groups::{ANCHOR_NS, DAY_NS, combination_labels, labelled};
use sales::{Asked, Run};

/// Every source a group is asked on here.
const SOURCES: [&str; 3] = ["frames", "duckdb", "sqlite"];

/// A month after the prediction date, 2024-03-31: asked then, the context
/// holds the labels at the prediction date, 2024-03-01.
const A_MONTH_LATER: i64 = ANCHOR_NS + 30 * DAY_NS;

/// The customer's two groups: female customers with promotion 1, male
/// customers with promotion 2.
const BOTH: [(&str, i64); 2] = [("F", 1), ("M", 2)];

/// The customer's question as a forecast of three steps.
fn forecast() -> Asked {
    let mut asked = Asked::genders_and_promotions(&BOTH);
    asked.query = "PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH \
                   (customers.gender, promotions.promotion_id)"
        .into();
    asked
}

/// `query` asked of the dated shop's two groups ([`Asked::dated`]).
fn dated(query: &str) -> Asked {
    let mut asked = Asked::genders_and_promotions(&BOTH).dated();
    asked.query = query.into();
    asked
}

/// A context example's label, as `(group, anchor day, label)`.
type Label = (String, String, f64);

/// Each step's query and labels.
fn step_labels(asked: &Asked, run: &Run) -> Vec<(String, Vec<Label>)> {
    run.payloads()
        .into_iter()
        .map(|payload| {
            let query = payload["metadata"]["source_query"].as_str().unwrap();
            (query.to_owned(), asked.read(payload).labels())
        })
        .collect()
}

/// Membership rows as [`sales::Read::members`] gives them.
fn members<const N: usize>(rows: [[&str; 5]; N]) -> Vec<(String, String, String, String, String)> {
    rows.iter()
        .map(|[a, b, c, d, e]| {
            let text = |s: &str| s.to_owned();
            (text(a), text(b), text(c), text(d), text(e))
        })
        .collect()
}

/// A forecast of three steps labels each group at each step by its sales
/// in that step's window; each step's query moves the window by 30 days.
///
/// Assumptions:
/// - Asked at 2024-03-31. A step's past dates step back by 30 days from
///   2024-03-31 less the step's window end, down to the first sale,
///   2023-11-22: step 1 (days 0 to 30) at 2024-03-01, 2024-01-31,
///   2024-01-01 and 2023-12-02; step 2 (30 to 60) at the last three; step
///   3 (60 to 90) at the last two.
/// - A group is a past example only from its first sale: (M, 2) from
///   2024-02-10, so in step 1 at 2024-03-01 only, where its window holds
///   none of its sales.
/// - Counted by hand from (F, 1)'s sales 3 (40, 2024-02-20) and 5 (160,
///   2024-03-11): step 1 gives 0, 0, 40 and 160; step 2 gives 0 at
///   2023-12-02, 40 at 2024-01-01 (its window 2024-01-31 to 2024-03-01)
///   and 160 at 2024-01-31; step 3 gives 40 at 2023-12-02 and 160 at
///   2024-01-01.
#[test]
fn each_step_of_a_forecast_labels_each_group_by_its_own_window() {
    let asked = forecast();
    let step = |window: &str| {
        format!(
            "PREDICT SUM(sales.amount, {window}, days) FOR EACH customers.gender, \
             promotions.promotion_id"
        )
    };
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            step_labels(&asked, &run),
            [
                (
                    step("0, 30"),
                    labelled(&[
                        ("F 1", "2023-12-02", 0.0),
                        ("F 1", "2024-01-01", 0.0),
                        ("F 1", "2024-01-31", 40.0),
                        ("F 1", "2024-03-01", 160.0),
                        ("M 2", "2024-03-01", 0.0),
                    ])
                ),
                (
                    step("30, 60"),
                    labelled(&[
                        ("F 1", "2023-12-02", 0.0),
                        ("F 1", "2024-01-01", 40.0),
                        ("F 1", "2024-01-31", 160.0),
                    ])
                ),
                (
                    step("60, 90"),
                    labelled(&[("F 1", "2023-12-02", 40.0), ("F 1", "2024-01-01", 160.0)])
                ),
            ],
            "{}",
            run.source
        );
    }
}

/// Each step's input holds each example's own membership rows dated up to
/// its date, and no sale dated after it: before 2024-03-01, (F, 1) sees
/// sale 1 alone; at 2024-03-01, sales 1 and 3, and (M, 2) sale 2; every
/// step predicts at 2024-03-31 from sales 1, 3 and 5, and sale 2.
///
/// Assumptions:
/// - The steps' past dates as in
///   `each_step_of_a_forecast_labels_each_group_by_its_own_window`.
/// - Each sale reaches one group, so no input holds another group's
///   membership rows.
#[test]
fn no_step_s_input_holds_a_row_dated_after_its_example() {
    let asked = forecast();
    let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];
    let past = [
        members([
            first("2023-12-02"),
            first("2024-01-01"),
            first("2024-01-31"),
            first("2024-03-01"),
            ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
            ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
        ]),
        members([
            first("2023-12-02"),
            first("2024-01-01"),
            first("2024-01-31"),
        ]),
        members([first("2023-12-02"), first("2024-01-01")]),
    ];
    let predicted = members([
        first("2024-03-31"),
        ["2024-03-31", "F 1", "F 1", "160.0", "2024-03-11"],
        ["2024-03-31", "F 1", "F 1", "40.0", "2024-02-20"],
        ["2024-03-31", "M 2", "M 2", "20.0", "2024-02-10"],
    ]);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        for (at, payload) in run.payloads().into_iter().enumerate() {
            let read = asked.read(payload);
            let step = at + 1;
            assert_eq!(
                read.members("context"),
                past[at],
                "{} step {step}",
                run.source
            );
            assert_eq!(
                read.members("predict"),
                predicted,
                "{} step {step}",
                run.source
            );
            for half in ["context", "predict"] {
                for (anchor, _, day) in read.sales(half) {
                    assert!(
                        day <= anchor,
                        "{} step {step} {half}: sale {day} at {anchor}",
                        run.source
                    );
                }
            }
        }
    }
}

/// A forecast for groups across tables says once how many groups it
/// predicts for, in one model call a step, as for one column's groups.
///
/// Assumptions:
/// - Both groups asked over 3 steps: 2 groups in 3 calls, said by the
///   first step only; no `max_groups`, so the limit is 10,000.
#[test]
fn a_forecast_for_groups_says_once_it_takes_a_call_a_step() {
    for run in forecast().runs(A_MONTH_LATER, &SOURCES) {
        let said: Vec<String> = run
            .warnings
            .iter()
            .filter(|w| w["code"] == "GROUP_CALLS")
            .map(|w| words::said(Sentence::GroupCalls, &w["fields"]))
            .collect();
        assert_eq!(
            said,
            ["You are predicting for each value of (customers.gender, \
                 promotions.promotion_id). This request predicts for 2 of these groups in 3 \
                 model calls; the limit is 10,000."],
            "{}",
            run.source
        );
    }
}

/// A forecast for more groups than `max_groups` allows is refused with
/// the reason `too_many_combinations`: the limit counts the groups, not
/// the calls.
///
/// Assumptions:
/// - Both groups asked over 3 steps, `max_groups` 1.
/// - A source's run records a refusal's text fields only: the numbers are
///   read on frames.
#[test]
fn a_forecast_for_more_groups_than_max_groups_allows_is_refused() {
    for (source, reason, fields) in forecast().refusals(&SOURCES, Some("1")) {
        assert_eq!(
            reason.as_deref(),
            Some("too_many_combinations"),
            "{source}: {fields}"
        );
        assert_eq!(
            fields["column"],
            json!("(customers.gender, promotions.promotion_id)"),
            "{source}: {fields}"
        );
        if source == "frames" {
            assert_eq!(
                [&fields["groups"], &fields["calls"], &fields["limit"]],
                [&json!("2"), &json!("3"), &json!("1")],
                "{source}: {fields}"
            );
        }
    }
}

/// A forecast moves the window of an aggregation nested in its target's
/// filter with each step: a sale counts only where it was returned in the
/// same step's window.
///
/// Assumptions:
/// - The dated shop, asked at 2024-03-31. Its sales have two dates, so the
///   window names the day sold, `ON sales.sold_at`.
/// - Counted by hand: sale 3 (40, 2024-02-20) was returned on 2024-03-26,
///   after every window it is in, so it never counts; sale 5 (160,
///   2024-03-11) was returned on 2024-03-21, inside every window it is
///   in: 160 at 2024-03-01 in step 1, at 2024-01-31 in step 2, at
///   2024-01-01 in step 3, and 0 elsewhere.
/// - Were the inner window left at days 0 to 30, steps 2 and 3 would give
///   0 there: 2024-03-21 is after 2024-03-01 and 2024-01-31.
#[test]
fn a_forecast_moves_the_window_of_a_nested_filter_with_each_step() {
    let asked = dated(
        "PREDICT SUM(sales.amount WHERE COUNT(returns.*, 0, 30, days) > 0, 0, 30, days ON \
         sales.sold_at) FORECAST 3 TIMEFRAMES FOR EACH (customers.gender, \
         promotions.promotion_id)",
    );
    let step = |window: &str| {
        format!(
            "PREDICT SUM(sales.amount WHERE COUNT(returns.*, {window}, days) > 0, {window}, \
             days ON sales.sold_at) FOR EACH customers.gender, promotions.promotion_id"
        )
    };
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            step_labels(&asked, &run),
            [
                (
                    step("0, 30"),
                    labelled(&[
                        ("F 1", "2023-12-02", 0.0),
                        ("F 1", "2024-01-01", 0.0),
                        ("F 1", "2024-01-31", 0.0),
                        ("F 1", "2024-03-01", 160.0),
                        ("M 2", "2024-03-01", 0.0),
                    ])
                ),
                (
                    step("30, 60"),
                    labelled(&[
                        ("F 1", "2023-12-02", 0.0),
                        ("F 1", "2024-01-01", 0.0),
                        ("F 1", "2024-01-31", 160.0),
                    ])
                ),
                (
                    step("60, 90"),
                    labelled(&[("F 1", "2023-12-02", 0.0), ("F 1", "2024-01-01", 160.0)])
                ),
            ],
            "{}",
            run.source
        );
    }
}

/// `ON` naming the sales' later date counts the labels by it, while the
/// membership rows and the sales stay dated by the sales' first date, the
/// day sold: (M, 2)'s sale 2, sold on 2024-02-10 and paid on 2024-03-06,
/// labels its example at 2024-03-01, and that example's input holds the
/// sale's membership row, dated 2024-02-10. A label read bounded by the
/// day sold would miss sale 2.
///
/// Assumptions:
/// - The dated shop, asked at 2024-03-31: each sale paid two days after
///   it was sold, but sale 2.
/// - Counted by hand by the day paid: (F, 1) 0, 0, 40 (sale 3, paid
///   2024-02-22) and 160 (sale 5, paid 2024-03-13); (M, 2) 20 at
///   2024-03-01.
#[test]
fn on_a_later_date_of_the_summed_table_counts_the_labels_by_it() {
    let asked = dated(
        "PREDICT SUM(sales.amount, 0, 30, days ON sales.paid_at) FOR EACH (customers.gender, \
         promotions.promotion_id)",
    );
    let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 1", "2024-03-01", 160.0),
                ("M 2", "2024-03-01", 20.0),
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.members("context"),
            members([
                first("2023-12-02"),
                first("2024-01-01"),
                first("2024-01-31"),
                first("2024-03-01"),
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
    }
}

/// `ON` the sales' later date sends the model nothing dated after an
/// example: no sale and no membership row sold after it, no day paid after
/// it (a sale sold before it and paid after it is sent with its day paid
/// blank), and no day paid in the membership table. Moving a day paid that
/// is after an example to another such day leaves the example's input as
/// it was, while its label follows the window.
///
/// Assumptions:
/// - The dated shop, asked at 2024-03-31: each sale paid two days after it
///   was sold, but sale 2 (20), sold on 2024-02-10 and paid on 2024-03-06.
/// - Counted by hand, the past examples' sales: sale 1 (10, paid
///   2023-11-24) at every date; at 2024-03-01, (F, 1) also holds sale 3
///   (40, paid 2024-02-22) and, by customer 1, sale 4 (80, paid
///   2024-02-27), and (M, 2) sale 2, its day paid blank.
/// - Sale 2 then paid on 2024-04-15, after (M, 2)'s window from 2024-03-01:
///   its label goes from 20 to 0, and its day paid is blank at 2024-03-31
///   too.
#[test]
fn on_a_later_date_sends_nothing_dated_after_an_example() {
    let query = "PREDICT SUM(sales.amount, 0, 30, days ON sales.paid_at) FOR EACH \
                 (customers.gender, promotions.promotion_id)";
    let mut asked = Asked::genders_and_promotions(&BOTH).dated();
    asked.query = query.into();
    let mut moved = Asked::genders_and_promotions(&BOTH).paid_on(2, 45);
    moved.query = query.into();
    let paid = |anchor: &str, amount: &str, day: Option<&str>| {
        (anchor.to_owned(), amount.to_owned(), day.map(str::to_owned))
    };
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);
    for (run, later) in runs.iter().zip(moved.runs(A_MONTH_LATER, &SOURCES)) {
        let (read, source) = (asked.read(&run.payload), run.source);
        for half in ["context", "predict"] {
            for (anchor, _, day) in read.sales(half) {
                assert!(
                    day <= anchor,
                    "{source} {half}: sale sold {day} at {anchor}"
                );
            }
            for (anchor, _, _, _, day) in read.members(half) {
                assert!(day <= anchor, "{source} {half}: member {day} at {anchor}");
            }
            for (anchor, _, day) in read.paid(half) {
                assert!(
                    day.as_ref().is_none_or(|day| *day <= anchor),
                    "{source} {half}: sale paid {day:?} at {anchor}"
                );
            }
        }
        assert_eq!(
            read.paid("context"),
            [
                paid("2023-12-02", "10.0", Some("2023-11-24")),
                paid("2024-01-01", "10.0", Some("2023-11-24")),
                paid("2024-01-31", "10.0", Some("2023-11-24")),
                paid("2024-03-01", "10.0", Some("2023-11-24")),
                paid("2024-03-01", "20.0", None),
                paid("2024-03-01", "40.0", Some("2024-02-22")),
                paid("2024-03-01", "80.0", Some("2024-02-27")),
            ],
            "{source}"
        );
        let declared = read.declared("members");
        assert!(
            declared.iter().all(|(name, _, _)| name != "paid_at")
                && declared
                    .iter()
                    .any(|(name, _, stype)| name == "sold_at" && stype == "timestamp"),
            "{source}: {declared:?}"
        );
        let after = moved.read(&later.payload);
        assert_eq!(
            after.input("context", "M 2", "2024-03-01"),
            read.input("context", "M 2", "2024-03-01"),
            "{source}"
        );
        let label = |labels: Vec<(String, String, f64)>| {
            labels
                .into_iter()
                .find(|(group, day, _)| group == "M 2" && day == "2024-03-01")
                .map(|(_, _, label)| label)
        };
        assert_eq!(
            [label(read.labels()), label(after.labels())],
            [Some(20.0), Some(0.0)],
            "{source}"
        );
        assert!(
            after
                .paid("predict")
                .contains(&paid("2024-03-31", "20.0", None)),
            "{source}: {:?}",
            after.paid("predict")
        );
    }
}

/// `ON` naming a date of the promotions a sale links to is refused, as for
/// any entity, because the sales have dates of their own.
///
/// Assumptions:
/// - The dated shop: promotions dated by their start; sales by the day
///   sold and the day paid.
/// - A source's run records a refusal's code only: its words are read on
///   frames.
#[test]
fn on_a_linked_date_is_refused_where_the_summed_rows_have_their_own() {
    let asked = dated(
        "PREDICT SUM(sales.amount, 0, 30, days ON promotions.starts) FOR EACH \
         (customers.gender, promotions.promotion_id)",
    );
    for (source, reason, fields) in asked.refusals(&SOURCES, None) {
        assert_eq!(reason, None, "{source}: {fields}");
        assert_eq!(
            fields["reason"],
            json!("PQL_TIME_WINDOW_ON_NOT_A_CANDIDATE"),
            "{source}: {fields}"
        );
        if source == "frames" {
            let reasons = fields["reasons"].as_str().unwrap();
            assert!(
                reasons.contains(
                    "Table sales has a date of its own, so its windows count by one of its own \
                     dates: sales.sold_at, sales.paid_at."
                ),
                "{reasons}"
            );
        }
    }
}

/// A summed table with no date of its own is counted by a date `ON` reads
/// through its link, and its membership rows take that date: the bridge's
/// rows, counted by their sale's day.
///
/// Assumptions:
/// - The bridge shop asked at 2024-03-31; the customer's path from the
///   bridge is written, as two routes lead there.
/// - Counted by hand: (F, 1) holds bridge rows 1 (sale 1, 2023-11-22), 4
///   and 6 (sale 3, 2024-02-20) and 7 (sale 5, 2024-03-11); (F, 2) rows 2
///   (sale 1) and 5 (sale 3); (M, 2) row 3 (sale 2, 2024-02-10), so it is
///   an example from 2024-02-10 only. Each label counts the rows whose
///   sale is in the window.
/// - The memory provider is asked as well: it builds the rows in memory
///   on a source.
#[test]
fn on_a_linked_date_counts_a_summed_table_with_no_date_of_its_own() {
    let mut asked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    asked.query = "PREDICT COUNT(sale_promotions.*, 0, 30, days ON sales.sold_at) FOR EACH \
                   (sale_promotions.sale_id -> sales.sale_id -> sales.customer_id -> \
                   customers.customer_id -> customers.gender, sale_promotions.promotion_id)"
        .into();
    let rows = |anchor| [(anchor, "F 1", "2023-11-22"), (anchor, "F 2", "2023-11-22")];
    let mut dated: Vec<(&str, &str, &str)> = ["2023-12-02", "2024-01-01", "2024-01-31"]
        .into_iter()
        .flat_map(rows)
        .collect();
    dated.extend([
        ("2024-03-01", "F 1", "2023-11-22"),
        ("2024-03-01", "F 1", "2024-02-20"),
        ("2024-03-01", "F 1", "2024-02-20"),
        ("2024-03-01", "F 2", "2023-11-22"),
        ("2024-03-01", "F 2", "2024-02-20"),
        ("2024-03-01", "M 2", "2024-02-10"),
    ]);
    let dated: Vec<(String, String, String)> = dated
        .into_iter()
        .map(|(a, g, d)| (a.to_owned(), g.to_owned(), d.to_owned()))
        .collect();
    for run in asked.runs(A_MONTH_LATER, &["frames", "duckdb", "sqlite", "memory"]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 2.0),
                ("F 1", "2024-03-01", 1.0),
                ("F 2", "2023-12-02", 0.0),
                ("F 2", "2024-01-01", 0.0),
                ("F 2", "2024-01-31", 1.0),
                ("F 2", "2024-03-01", 0.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
            "{}",
            run.source
        );
        assert_eq!(read.member_days("context"), dated, "{}", run.source);
    }
}

/// An assumption keeps the past examples it holds for, and every group is
/// still predicted: `ASSUMING COUNT(sales.*, 0, 30, days) > 0` keeps the
/// examples whose window holds a sale of their group.
///
/// Assumptions:
/// - Asked at 2024-03-31: (F, 1)'s windows after 2024-01-31 and 2024-03-01
///   hold sales 3 (40) and 5 (160); its earlier windows and (M, 2)'s one
///   hold none.
/// - The kept examples' inputs hold their membership rows up to their
///   dates.
#[test]
fn an_assumption_keeps_the_past_examples_it_holds_for() {
    let mut asked = Asked::genders_and_promotions(&BOTH);
    asked.query = format!("{} ASSUMING COUNT(sales.*, 0, 30, days) > 0", asked.query);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.labels(),
            labelled(&[("F 1", "2024-01-31", 40.0), ("F 1", "2024-03-01", 160.0)]),
            "{}",
            run.source
        );
        assert_eq!(
            read.members("context"),
            members([
                ["2024-01-31", "F 1", "F 1", "10.0", "2023-11-22"],
                ["2024-03-01", "F 1", "F 1", "10.0", "2023-11-22"],
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.groups("predict"),
            [
                ("2024-03-31".to_owned(), "F 1".to_owned()),
                ("2024-03-31".to_owned(), "M 2".to_owned()),
            ],
            "{}",
            run.source
        );
    }
}

/// A forecast for a group of several columns of one table labels each
/// combination at each step by its own customers' transactions in that
/// step's window.
///
/// Assumptions:
/// - The group shop, customers undated, asked at 2024-03-01 for Paris
///   retail: every combination is an example at each step's past dates,
///   2024-01-31, 2024-01-01 and 2023-12-02 in step 1, the last two in
///   step 2, the last in step 3.
/// - Counted by hand from the transactions: Paris retail 4 (day -70) and
///   64 (day -5); Paris corporate 2 (day -80) and 16 (day -20); Lyon
///   retail 8 (day -40) and 32 (day -15); Nice retail none in any window.
#[test]
fn a_forecast_for_one_table_s_columns_labels_each_combination_at_each_step() {
    let mut asked = groups::Asked::cities_and_segments("Paris", "retail");
    asked.query = "PREDICT SUM(transactions.amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH \
                   customers.(city, segment)";
    for (source, steps) in asked.steps(false, &SOURCES) {
        let labels: Vec<_> = steps.iter().map(combination_labels).collect();
        assert_eq!(
            labels,
            [
                labelled(&[
                    ("Lyon retail", "2023-12-02", 0.0),
                    ("Lyon retail", "2024-01-01", 8.0),
                    ("Lyon retail", "2024-01-31", 32.0),
                    ("Nice retail", "2023-12-02", 0.0),
                    ("Nice retail", "2024-01-01", 0.0),
                    ("Nice retail", "2024-01-31", 0.0),
                    ("Paris corporate", "2023-12-02", 2.0),
                    ("Paris corporate", "2024-01-01", 0.0),
                    ("Paris corporate", "2024-01-31", 16.0),
                    ("Paris retail", "2023-12-02", 4.0),
                    ("Paris retail", "2024-01-01", 0.0),
                    ("Paris retail", "2024-01-31", 64.0),
                ]),
                labelled(&[
                    ("Lyon retail", "2023-12-02", 8.0),
                    ("Lyon retail", "2024-01-01", 32.0),
                    ("Nice retail", "2023-12-02", 0.0),
                    ("Nice retail", "2024-01-01", 0.0),
                    ("Paris corporate", "2023-12-02", 0.0),
                    ("Paris corporate", "2024-01-01", 16.0),
                    ("Paris retail", "2023-12-02", 0.0),
                    ("Paris retail", "2024-01-01", 64.0),
                ]),
                labelled(&[
                    ("Lyon retail", "2023-12-02", 32.0),
                    ("Nice retail", "2023-12-02", 0.0),
                    ("Paris corporate", "2023-12-02", 16.0),
                    ("Paris retail", "2023-12-02", 64.0),
                ]),
            ],
            "{source}"
        );
    }
}
