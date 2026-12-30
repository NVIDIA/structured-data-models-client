// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An aggregation in the filter of another: in the entity filter and in a
//! target aggregation's filter, any aggregation in any, at any depth; not
//! in `ASSUMING`. In the target, each inner window is in the unit of the
//! window it is in, and covers it.

use sdm_pql::ast::JoinHop;
use sdm_pql::dates::Reader;
use sdm_pql::{Mode, Permits, Resolved, Resolving, parse, resolve};

mod fixtures;
#[path = "fixtures/orders.rs"]
mod orders;
use fixtures::{Stated, key};

/// How the tests read a date literal.
const READER: Reader = Reader {
    year: Some(2026),
    pads_year: false,
};

/// A pretrained model's mode and permits, then training's.
fn modes() -> [(Mode, Permits); 2] {
    [
        (Mode::Inference, Permits::default()),
        (Mode::Training, Permits::default()),
    ]
}

/// The errors `text` is refused with against the orders' schema in `mode`,
/// with what the model `permits`, where the caller finds `routes`: each code
/// and message; none where accepted.
fn refusals_along(
    text: &str,
    (mode, permits): (Mode, Permits),
    routes: &Stated,
) -> Vec<(&'static str, String)> {
    let schema = orders::schema();
    let parsed = parse(text, mode, READER).outcome.unwrap();
    let resolving = Resolving {
        schema: &schema,
        joined: &schema,
        tables: Vec::new(),
        routes,
    };
    match resolve(parsed, resolving, mode, permits) {
        Resolved::Accepted(_) => Vec::new(),
        Resolved::Refused(response) => response
            .errors
            .into_iter()
            .map(|e| (e.code, e.message))
            .collect(),
    }
}

/// [`refusals_along`] where the caller finds no route.
fn refusals(text: &str, mode: (Mode, Permits)) -> Vec<(&'static str, String)> {
    refusals_along(text, mode, &Stated::new())
}

/// Asserts that `text` is accepted in each of `modes`.
#[track_caller]
fn assert_accepted(text: &str, modes: &[(Mode, Permits)]) {
    for mode in modes {
        assert_eq!(refusals(text, *mode), [], "{:?}: {text}", mode.0);
    }
}

/// The one refusal of `text` in `mode`, which has `code`: its message.
#[track_caller]
fn refused_with(text: &str, mode: (Mode, Permits), code: &str) -> String {
    refused_along(text, mode, &Stated::new(), code)
}

/// [`refused_with`] where the caller finds `routes`.
#[track_caller]
fn refused_along(text: &str, mode: (Mode, Permits), routes: &Stated, code: &str) -> String {
    let got = refusals_along(text, mode, routes);
    let [(got_code, message)] = got.as_slice() else {
        panic!("{:?}: {text}: {got:?}", mode.0);
    };
    assert_eq!(*got_code, code, "{:?}: {text}: {message}", mode.0);
    message.clone()
}

/// The text `message` quotes between `before` and `after`.
#[track_caller]
fn quoted<'a>(message: &'a str, before: &str, after: &str) -> &'a str {
    let start = message.find(before).expect(message) + before.len();
    let end = start + message[start..].find(after).expect(message);
    &message[start..end]
}

/// Inner windows in a target aggregation's filter that cover the outer
/// window are accepted: the same window, an open start, and a wider one.
///
/// Assumptions:
/// - Lines link to orders, orders to customers; both are dated.
#[test]
fn nested_windows_that_cover_the_outer_window_are_accepted() {
    for inner in ["0, 30, days", "-INF, 30, days", "-10, 40, days"] {
        let text = format!(
            "PREDICT SUM(orders.amount WHERE COUNT(lines.*, {inner}) > 0, 0, 30, days) \
             FOR EACH customers.cid"
        );
        assert_accepted(&text, &modes());
    }
}

/// An inner window in a target aggregation's filter that does not cover the
/// outer window is refused in either mode, with the outer window and the
/// window to write; the query written that way is accepted.
///
/// Assumptions:
/// - Lines link to orders, orders to customers; both are dated.
#[test]
fn a_nested_window_that_does_not_cover_is_refused_with_the_window_to_use() {
    for (inner, wrong) in [
        ("0, 10, days", "ends at 10, before 30"),
        ("5, 30, days", "starts at 5, after 0"),
    ] {
        let count = format!("COUNT(lines.*, {inner})");
        let text = format!(
            "PREDICT SUM(orders.amount WHERE {count} > 0, 0, 30, days) FOR EACH customers.cid"
        );
        for mode in modes() {
            let message = refused_with(&text, mode, "PQL_TIME_NESTED_WINDOW_NOT_COVERED");
            assert!(
                message.contains(&format!(
                    "'{count}' is in the filter of an aggregation whose window is (0, 30, days)"
                )) && message.contains(&format!("Its window {wrong}.")),
                "{message}"
            );
            let instead = quoted(&message, "Write '", "' instead.");
            assert_eq!(instead, "COUNT(lines.*, 0, 30, days)");
            assert_accepted(&text.replace(&count, instead), &[mode]);
        }
    }
}

/// An inner window in a target aggregation's filter in another unit than
/// the outer window is refused in either mode, whichever is the longer
/// unit; the message names both units.
///
/// Assumptions:
/// - Lines link to orders, orders to customers; both are dated.
/// - Parsing merges a window with those in its filter, which moves a longer
///   unit into the shorter one in place, as Python does.
#[test]
fn nested_windows_in_other_units_are_refused() {
    for (inner, outer, ending) in [
        (
            "0, 1, months",
            "0, 30, days",
            "Write both windows in days, or both in months.",
        ),
        (
            "0, 30, days",
            "0, 1, months",
            "Write both windows in months, or both in days.",
        ),
        (
            "0, 5, weeks",
            "0, 30, days",
            "Write both windows in days, or both in weeks.",
        ),
    ] {
        let text = format!(
            "PREDICT SUM(orders.amount WHERE COUNT(lines.*, {inner}) > 0, {outer}) \
             FOR EACH customers.cid"
        );
        for mode in modes() {
            let message = refused_with(&text, mode, "PQL_TIME_NESTED_WINDOW_UNITS_DIFFER");
            assert!(
                message.contains(&format!("The window of 'COUNT(lines.*, {inner})' is in"))
                    && message.ends_with(ending),
                "{message}"
            );
        }
    }
}

/// An open start covers any start, and only an open start covers one: at
/// depth two, an innermost window covers a middle window that starts at
/// `-INF` only when it starts at `-INF` too.
///
/// Assumptions:
/// - Marks link to lines, lines to orders, orders to customers; all dated.
#[test]
fn only_an_open_start_covers_an_open_start() {
    let text = |innermost: &str| {
        format!(
            "PREDICT COUNT(orders.* WHERE COUNT(lines.* WHERE COUNT(marks.*, {innermost}) > 0, \
             -INF, 30, days) > 0, 0, 30, days) FOR EACH customers.cid"
        )
    };
    assert_accepted(&text("-INF, 30, days"), &modes());
    let message = refused_with(
        &text("-30, 30, days"),
        modes()[0],
        "PQL_TIME_NESTED_WINDOW_NOT_COVERED",
    );
    assert!(
        message.contains("Its window starts at -30, after -INF.")
            && message.ends_with("Write 'COUNT(marks.*, -INF, 30, days)' instead."),
        "{message}"
    );
}

/// At depth two in the target, each window covers the one it is in: then
/// the query is accepted. An innermost window that does not cover the
/// middle one is refused at the innermost; a middle one that does not
/// cover the outer one is refused at the middle, with a text that widens
/// the innermost too, which is accepted.
///
/// Assumptions:
/// - Marks link to lines, lines to orders, orders to customers; all dated.
#[test]
fn at_depth_two_each_window_covers_the_one_it_is_in() {
    let text = |middle: &str, innermost: &str| {
        format!(
            "PREDICT COUNT(orders.* WHERE COUNT(lines.* WHERE COUNT(marks.*, {innermost}) > 0, \
             {middle}) > 0, 0, 30, days) FOR EACH customers.cid"
        )
    };
    let pretrained = modes()[0];
    assert_accepted(&text("0, 30, days", "-10, 30, days"), &modes());
    let message = refused_with(
        &text("0, 30, days", "0, 10, days"),
        pretrained,
        "PQL_TIME_NESTED_WINDOW_NOT_COVERED",
    );
    assert!(
        message.contains("'COUNT(marks.*, 0, 10, days)' is in the filter")
            && message.ends_with("Write 'COUNT(marks.*, 0, 30, days)' instead."),
        "{message}"
    );
    let narrow = text("0, 10, days", "0, 10, days");
    let message = refused_with(&narrow, pretrained, "PQL_TIME_NESTED_WINDOW_NOT_COVERED");
    let middle = "COUNT(lines.* WHERE COUNT(marks.*, 0, 10, days) > 0, 0, 10, days)";
    let instead = quoted(&message, "Write '", "' instead.");
    assert_eq!(
        instead,
        "COUNT(lines.* WHERE COUNT(marks.*, 0, 30, days) > 0, 0, 30, days)"
    );
    assert_accepted(&narrow.replace(middle, instead), &modes());
}

/// Any aggregation may be the inner one, inside a `COUNT` and inside a
/// `SUM` of the target, for a pretrained model.
///
/// Assumptions:
/// - Lines hold a number, a date, a text category and a text ID.
#[test]
fn any_inner_aggregation_is_accepted_in_a_target_filter() {
    for inner in [
        "SUM(lines.units, 0, 30, days) > 3",
        "AVG(lines.units, 0, 30, days) > 3",
        "MAX(lines.shipped, 0, 30, days) > 2024-01-01",
        "LAST(lines.kind, 0, 30, days) = 'k'",
        "COUNT_DISTINCT(lines.sku, 0, 30, days) > 1",
    ] {
        for outer in ["COUNT(orders.*", "SUM(orders.amount"] {
            let text =
                format!("PREDICT {outer} WHERE {inner}, 0, 30, days) FOR EACH customers.cid");
            assert_accepted(&text, &modes()[..1]);
        }
    }
}

/// `LIST_DISTINCT` inside another aggregation's filter is refused by its own
/// rule, not as a nested aggregation, for a pretrained model.
///
/// Assumptions:
/// - A pretrained model takes `LIST_DISTINCT` as the target only.
#[test]
fn an_inner_list_distinct_is_refused_by_its_own_rule() {
    let text = "PREDICT COUNT(orders.* WHERE LIST_DISTINCT(lines.sku, 0, 30, days) = 'x', \
                0, 30, days) FOR EACH customers.cid";
    let codes: Vec<_> = refusals(text, modes()[0])
        .into_iter()
        .map(|(code, _)| code)
        .collect();
    assert!(
        codes.contains(&"PQL_MODEL_AGGREGATION_NEEDS_FOREIGN_KEY")
            && !codes.contains(&"PQL_MODEL_NO_NESTED_AGGREGATION"),
        "{codes:?}"
    );
}

/// Any aggregation may be the outer one: `SUM`, `AVG`, `MAX` and `LAST` in
/// the target, and `SUM` in the entity filter, for a pretrained model.
///
/// Assumptions:
/// - Orders hold an amount, and their lines a number.
#[test]
fn any_outer_aggregation_may_hold_a_nested_one() {
    let mut texts: Vec<String> = ["SUM", "AVG", "MAX", "LAST"]
        .into_iter()
        .map(|outer| {
            format!(
                "PREDICT {outer}(orders.amount WHERE COUNT(lines.*, 0, 30, days) > 0, \
                 0, 30, days) FOR EACH customers.cid"
            )
        })
        .collect();
    texts.push(
        "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
         WHERE SUM(orders.amount WHERE SUM(lines.units, -30, 0, days) > 3, -30, 0, days) > 10"
            .to_owned(),
    );
    for text in texts {
        assert_accepted(&text, &modes()[..1]);
    }
}

/// In the entity filter, an inner window need not cover the outer one.
///
/// Assumptions:
/// - Lines link to orders, orders to customers; both are dated.
#[test]
fn the_entity_filter_has_no_covering_rule() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                WHERE SUM(orders.amount WHERE COUNT(lines.*, -5, 0, days) > 0, -30, 0, days) > 10";
    assert_accepted(text, &modes());
}

/// An aggregation in another's filter in `ASSUMING` stays refused for a
/// pretrained model, with its code and words that say where nesting is
/// taken.
///
/// Assumptions:
/// - Lines link to orders, orders to customers; both are dated.
#[test]
fn nesting_in_assuming_is_refused() {
    let text = "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
                ASSUMING COUNT(orders.* WHERE COUNT(lines.*, 0, 7, days) > 0, 0, 7, days) > 0";
    let message = refused_with(text, modes()[0], "PQL_MODEL_NO_NESTED_AGGREGATION");
    assert!(
        message.ends_with(
            "'COUNT(lines.*, 0, 7, days)' is in the filter of another aggregation, in \
             ASSUMING. An aggregation can be in another's filter in the entity filter and in \
             the target, not in ASSUMING. Write that filter with conditions on columns only."
        ),
        "{message}"
    );
}

/// An inner aggregation of a table with no link to the outer table is
/// refused.
///
/// Assumptions:
/// - Visits link to customers only, not to orders.
#[test]
fn an_inner_table_with_no_link_to_the_outer_table_is_refused() {
    let text = "PREDICT COUNT(orders.* WHERE COUNT(visits.*, 0, 30, days) > 0, 0, 30, days) \
                FOR EACH customers.cid";
    for mode in modes() {
        refused_with(text, mode, "PQL_JOIN_MISSING_FOREIGN_KEY");
    }
}

/// An aggregation in the filter of an aggregation of a table with no key is
/// refused in either mode, with words that name the primary key it is read
/// through.
///
/// Assumptions:
/// - Visits have no key; lines are dated.
#[test]
fn an_outer_table_with_no_key_is_refused_naming_its_primary_key() {
    let text = "PREDICT COUNT(visits.* WHERE COUNT(lines.*, 0, 30, days) > 0, 0, 30, days) \
                FOR EACH customers.cid";
    for mode in modes() {
        let message = refused_with(text, mode, "PQL_JOIN_AMBIGUOUS_TARGET_VALUE");
        assert!(
            message.ends_with(
                "The filter 'COUNT(lines.*, 0, 30, days) > 0' holds an aggregation, which is \
                 read for each row of table visits through a link to its primary key. Table \
                 visits has no primary key. Declare its primary key, and link the inner \
                 aggregation's table to it."
            ),
            "{message}"
        );
    }
}

/// A filter column that many rows hold for each aggregated row is refused
/// with a count over the outer window to write in its place, written path
/// or not, in the target and in the entity filter; the query written that
/// way is accepted for a pretrained model.
///
/// Assumptions:
/// - Lines link to orders by their key and are dated.
/// - The caller's one route from orders walks down to their lines.
#[test]
fn a_filter_column_of_many_rows_is_refused_with_a_count_that_resolves() {
    let pretrained = modes()[0];
    let down = Stated {
        candidates: vec![vec![JoinHop {
            start: key("orders.order_id"),
            end: key("lines.order_id"),
        }]],
    };
    for (text, condition) in [
        (
            "PREDICT COUNT(orders.* WHERE lines.sku = 'X', 0, 30, days) FOR EACH customers.cid",
            "lines.sku = 'X'",
        ),
        (
            "PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.cid \
             WHERE COUNT(orders.* WHERE lines.sku = 'X', -30, 0, days) > 0",
            "lines.sku = 'X'",
        ),
    ] {
        let message = refused_along(text, pretrained, &down, "PQL_JOIN_MISSING_FOREIGN_KEY");
        let count = quoted(&message, "write '", "' in place of ");
        assert!(
            count.starts_with("COUNT(lines.* WHERE lines.sku = 'X', "),
            "{message}"
        );
        assert_accepted(&text.replace(condition, count), &[pretrained]);
    }
    let condition = "orders.order_id -> lines.order_id -> lines.sku = 'X'";
    let text =
        format!("PREDICT COUNT(orders.* WHERE {condition}, 0, 30, days) FOR EACH customers.cid");
    let message = refused_with(&text, pretrained, "PQL_JOIN_PATH_MANY_ROWS");
    let count = quoted(&message, "for example '", "'.");
    assert_eq!(
        count,
        "COUNT(lines.order_id -> lines.* WHERE lines.sku = 'X', 0, 30, days) > 0"
    );
    assert_accepted(&text.replace(condition, count), &[pretrained]);
}

/// A forecast with a nested target filter is accepted: only the first
/// step's windows are checked.
///
/// Assumptions:
/// - Each later step moves the inner window with the outer one, at run time.
#[test]
fn a_forecast_with_a_nested_target_filter_is_accepted() {
    let text = "PREDICT COUNT(orders.* WHERE COUNT(lines.*, 0, 30, days) > 0, 0, 30, days) \
                FORECAST 3 TIMEFRAMES FOR EACH customers.cid";
    assert_accepted(text, &modes());
}
