// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A custom source serves the membership rows of a group across tables
//! whose summed table is keyed by two columns, is dated through a link, or
//! is reached through a link of two columns: order lines keyed by
//! `(order_id, line_no)`, dated by their order, and returns naming a line
//! by both columns. The source is the minimal non-SQL provider
//! (`sdm_testkit::memory`) answering the group in full. Checked against
//! the same source declaring none of the membership paths, whose run
//! builds the rows from its own reads, and against frames.

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
#[path = "support/order_lines.rs"]
#[allow(
    dead_code,
    reason = "the shared order lines fixture serves several test files"
)]
mod order_lines;
#[path = "support/sales.rs"]
#[allow(
    dead_code,
    reason = "the shared sales fixture serves several test files"
)]
mod sales;

use groups::{ANCHOR_NS, DAY_NS, labelled};
use order_lines::{
    Asked, Route, SOURCES, differs, route, rows_sent_alike, said, sent_alike, whole_scans,
};
use sales::Run;
use serde_json::{Value, json};

/// A month after the prediction date, 2024-03-31: asked then, the context
/// holds the labels at the prediction date, 2024-03-01.
const A_MONTH_LATER: i64 = ANCHOR_NS + 30 * DAY_NS;

/// The order lines' key.
const LINE_KEY: [&str; 2] = ["order_id", "line_no"];

/// The labels of the one part's question, as
/// [`one_part_over_keyed_lines_is_served_by_the_custom_source`] counts them.
fn one_part_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("F", "2023-12-02", 0.0),
        ("F", "2024-01-01", 0.0),
        ("F", "2024-01-31", 3.0),
        ("F", "2024-03-01", 56.0),
        ("M", "2024-03-01", 64.0),
    ])
}

/// The groups the two parts' questions are asked for.
const GROUPS: [(&str, i64); 3] = [("F", 1), ("F", 2), ("M", 2)];

/// The labels of the two parts' question, as
/// [`two_parts_through_the_join_table_are_served_by_the_custom_source`]
/// counts them.
fn two_parts_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("F 1", "2023-12-02", 0.0),
        ("F 1", "2024-01-01", 0.0),
        ("F 1", "2024-01-31", 3.0),
        ("F 1", "2024-03-01", 56.0),
        ("F 2", "2024-03-01", 24.0),
        ("M 2", "2024-03-01", 64.0),
    ])
}

/// Asserts the runs of [`SOURCES`] took their routes: the custom source
/// declaring the paths served, the one declaring none from its own reads;
/// and that only the latter read the summed table's rows whole, the table
/// `summed` keyed by `key`.
fn served_by_the_custom_source(runs: &[Run], summed: &str, key: &[&str], query: &str) {
    let taken: Vec<Route> = runs[1..].iter().map(route).collect();
    assert_eq!(taken, [Route::Served, Route::OwnReads], "{query}");
    assert_eq!(whole_scans(&runs[1], summed, key), 0, "{query}");
    assert!(whole_scans(&runs[2], summed, key) > 0, "{query}");
}

/// A group of one part over lines keyed by two columns and dated through
/// their order is served by the custom source, and sent as on frames and
/// as the source declaring no paths sends it.
///
/// Assumptions:
/// - Asked at 2024-03-31 for F and M.
/// - Counted by hand by each order's date: F's lines of order 10 (1 + 2,
///   2024-02-10) fall in the window after 2024-01-31, of orders 12 (8 +
///   16) and 13 (32) after 2024-03-01; M, an example from order 11
///   (2024-02-20), has order 14 (64) after 2024-03-01.
#[test]
fn one_part_over_keyed_lines_is_served_by_the_custom_source() {
    let asked = Asked::genders(&["F", "M"]);
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            one_part_labels(),
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// A group of two parts, gender and the promotions through the join table
/// of no key, is served by the custom source and sent alike.
///
/// Assumptions:
/// - Asked at 2024-03-31 for (F, 1), (F, 2) and (M, 2).
/// - Counted by hand: (F, 1) holds orders 9, 10, 12, 13 and 15, so order
///   10 (3) after 2024-01-31 and orders 12 and 13 (56) after 2024-03-01;
///   (F, 2), from order 10 (2024-02-10), order 12 (24); (M, 2), from order
///   11, order 14 (64).
#[test]
fn two_parts_through_the_join_table_are_served_by_the_custom_source() {
    let asked = Asked::genders_and_promotions(&GROUPS);
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            two_parts_labels(),
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// A forecast of three steps is served by the custom source and sent
/// alike at every step.
///
/// Assumptions:
/// - The two parts' question asked at 2024-03-31; each step moves the
///   window by 30 days and drops the dates whose window ends after
///   2024-03-31.
/// - Counted by hand from (F, 1)'s order 10 (3, 2024-02-10) and orders 12
///   and 13 (56, after 2024-03-01); (F, 2) and (M, 2) are examples only at
///   2024-03-01.
#[test]
fn a_forecast_over_keyed_lines_is_served_and_sent_alike_at_every_step() {
    let mut asked = Asked::genders_and_promotions(&GROUPS);
    asked.query = asked
        .query
        .replace(") FOR EACH", ") FORECAST 3 TIMEFRAMES FOR EACH");
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        let steps: Vec<_> = run
            .payloads()
            .into_iter()
            .map(|payload| asked.read(payload).labels())
            .collect();
        assert_eq!(
            steps,
            [
                two_parts_labels(),
                labelled(&[
                    ("F 1", "2023-12-02", 0.0),
                    ("F 1", "2024-01-01", 3.0),
                    ("F 1", "2024-01-31", 56.0),
                ]),
                labelled(&[("F 1", "2023-12-02", 3.0), ("F 1", "2024-01-01", 56.0)]),
            ],
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// `ON` the orders' later date, the day shipped, read through the line's
/// link, is served by the custom source and sent alike.
///
/// Assumptions:
/// - The two parts' question asked at 2024-03-31, each line counted by the
///   day its order shipped: two days after it was ordered, but order 11,
///   ordered 2024-02-20 and shipped 2024-03-07.
/// - Counted by hand by the day shipped: (F, 1) and (F, 2) as by the day
///   ordered; (M, 2), first shipped 2024-03-07, is an example at no
///   context date.
#[test]
fn on_a_later_date_through_the_link_is_served_and_sent_alike() {
    let mut asked = Asked::genders_and_promotions(&GROUPS);
    asked.query = asked.query.replace(
        order_lines::ORDERED,
        "order_lines.order_id -> orders.order_id -> orders.shipped_at",
    );
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 3.0),
                ("F 1", "2024-03-01", 56.0),
                ("F 2", "2024-03-01", 24.0),
            ]),
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// An entity filter counting the group's lines in the 60 days before each
/// date is served by the custom source and sent alike.
///
/// Assumptions:
/// - The two parts' question asked at 2024-03-31, its examples those with
///   a line of their group in the 60 days before their date.
/// - Counted by hand: (F, 1) has order 9 (2023-11-22) before 2023-12-02
///   and 2024-01-01, none in the 60 days before 2024-01-31, and order 10
///   before 2024-03-01; (F, 2) and (M, 2) have orders 10 and 11 before
///   2024-03-01.
#[test]
fn an_entity_filter_over_keyed_lines_is_served_and_sent_alike() {
    let mut asked = Asked::genders_and_promotions(&GROUPS);
    asked.query = format!(
        "{} WHERE COUNT(order_lines.*, -60, 0, days ON {}) > 0",
        asked.query,
        order_lines::ORDERED
    );
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-03-01", 56.0),
                ("F 2", "2024-03-01", 24.0),
                ("M 2", "2024-03-01", 64.0),
            ]),
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// No example sees a line ordered after its date, on the served route as
/// on frames, and a line ordered exactly on an example's date is in that
/// example's input and in the label of the example before, as on frames.
///
/// Assumptions:
/// - The one part's question asked at 2024-03-31, with order 16 of
///   customer 1 (F) ordered at 2024-01-01 00:00, a context date, holding
///   line (16, 1) of 256.
/// - Counted by hand: F at 2023-12-02 is labelled 256 (order 16 ends its
///   window) and sees order 9's line; at 2024-01-01 it is labelled 0 and
///   sees the lines of orders 9 and 16; at 2024-03-01 also order 10's two
///   lines. M at 2024-03-01 sees order 11's line.
#[test]
fn no_example_sees_a_line_after_its_date_and_one_on_its_date_is_seen_as_on_frames() {
    let asked = Asked::genders(&["F", "M"])
        .with_order((16, 1, -60, -58))
        .with_line((Some(16), 1, 256.0));
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        let read = asked.read(&run.payload);
        for half in ["context", "predict"] {
            let after = read.after_their_example(half);
            assert!(after.is_empty(), "{} {half}: {after:?}", run.source);
        }
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F", "2023-12-02", 256.0),
                ("F", "2024-01-01", 0.0),
                ("F", "2024-01-31", 3.0),
                ("F", "2024-03-01", 56.0),
                ("M", "2024-03-01", 64.0),
            ]),
            "{}",
            run.source
        );
        let day = |anchor: &str, group: &str, dated: &str| {
            (anchor.to_owned(), group.to_owned(), dated.to_owned())
        };
        assert_eq!(
            read.member_days("context"),
            [
                day("2023-12-02", "F", "2023-11-22"),
                day("2024-01-01", "F", "2023-11-22"),
                day("2024-01-01", "F", "2024-01-01"),
                day("2024-01-31", "F", "2023-11-22"),
                day("2024-01-31", "F", "2024-01-01"),
                day("2024-03-01", "F", "2023-11-22"),
                day("2024-03-01", "F", "2024-01-01"),
                day("2024-03-01", "F", "2024-02-10"),
                day("2024-03-01", "F", "2024-02-10"),
                day("2024-03-01", "M", "2024-02-20"),
            ],
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// A line whose order link matches no order, and one whose link is empty,
/// count for no group and are said as on frames, on the served route too.
///
/// Assumptions:
/// - The one part's question asked at 2024-03-31, with lines (99, 1), of
///   no order, and (none, 2) added.
/// - Counted by hand: neither line reaches a customer or a date, so the
///   labels are the one part's; one line's link is empty and one matches
///   no order. Of the 11 lines a source holds, those two have no date;
///   frames leave the line of an empty key part out before (existing).
#[test]
fn lines_of_no_order_count_for_no_group_and_are_said_as_on_frames() {
    let asked = Asked::genders(&["F", "M"])
        .with_line((Some(99), 1, 0.25))
        .with_line((None, 2, 0.125));
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            one_part_labels(),
            "{}",
            run.source
        );
        let unlinked: Vec<Value> = said(run)
            .into_iter()
            .filter(|w| w["code"] == "UNLINKED_ROWS")
            .map(|w| w["fields"].clone())
            .collect();
        assert_eq!(
            unlinked,
            [json!({
                "source": {"t": "utf8", "v": "order_lines.order_id"},
                "target": {"t": "utf8", "v": "orders.order_id"},
                "missing": {"t": "u64", "v": "1"},
                "unmatched": {"t": "u64", "v": "1"}
            })],
            "{}",
            run.source
        );
    }
    assert_eq!(said(&runs[1]), said(&runs[2]));
    assert_eq!(
        said(&runs[1])
            .iter()
            .find(|w| w["code"] == "TIME_VALUES_UNREAD")
            .map(|w| (&w["fields"]["rows"]["v"], &w["fields"]["unread"]["v"])),
        Some((&json!("11"), &json!("2")))
    );
    sent_alike(&asked, &runs);
}

/// A line key held by two rows is refused where the keys are counted, on
/// the custom source as on one declaring no paths.
///
/// Assumptions:
/// - The one part's question asked at 2024-03-31, with a second row of
///   line (10, 1), of 1000; the keys are counted as the source is
///   described.
/// - Counted by hand: 1 of the 11 lines repeats a key.
#[test]
fn a_repeated_two_column_key_is_refused_as_before() {
    let asked = Asked::genders(&["F", "M"]).with_line((Some(10), 1, 1000.0));

    for source in ["custom", "custom_scan"] {
        assert_eq!(
            asked.refused(source, A_MONTH_LATER),
            (
                "INVALID_REQUEST".to_owned(),
                json!({"field": "primary_keys", "rule": "key_not_unique", "table": "order_lines"})
            ),
            "{source}"
        );
    }
}

/// A line key held by two rows, the keys left uncounted, is read from the
/// run's own reads on the custom source, as on one declaring no paths:
/// the membership relation is never read, and both send alike.
///
/// Assumptions:
/// - The one part's question asked at 2024-03-31, with a second row of
///   line (10, 1), of 1000; the keys are not counted, so no row is left
///   out.
/// - Counted by hand: F's order 10 holds 1 + 2 + 1000 after 2024-01-31.
#[test]
fn a_repeated_two_column_key_left_uncounted_is_read_as_before() {
    let asked = Asked::genders(&["F", "M"])
        .with_line((Some(10), 1, 1000.0))
        .keys_unchecked();
    let runs = asked.runs(A_MONTH_LATER, &SOURCES[1..]);

    let taken: Vec<Route> = runs.iter().map(route).collect();
    assert_eq!(taken, [Route::OwnReads, Route::OwnReads]);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F", "2023-12-02", 0.0),
                ("F", "2024-01-01", 0.0),
                ("F", "2024-01-31", 1003.0),
                ("F", "2024-03-01", 56.0),
                ("M", "2024-03-01", 64.0),
            ]),
            "{}",
            run.source
        );
    }
    let steps = |run: &Run| -> Value { run.payloads().into_iter().cloned().collect() };
    assert_eq!(differs(&steps(&runs[0]), &steps(&runs[1]), "steps"), None);
}

/// A line whose order's date is too far to hold reads as undated, and is
/// said, as the existing rule reads such a date, on the served route too.
///
/// Assumptions:
/// - The one part's question asked at 2024-03-31, with order 17 of
///   customer 1 (F) ordered and shipped on 9999-01-01, holding line
///   (17, 1) of 512.
/// - Counted by hand: line (17, 1) has no date, so the labels are the one
///   part's, and one line is said as dated too far through its link.
#[test]
fn a_line_dated_too_far_reads_as_undated_as_before() {
    let asked = Asked::genders(&["F", "M"])
        .with_order((17, 1, order_lines::FAR, order_lines::FAR))
        .with_line((Some(17), 1, 512.0));
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "order_lines", &LINE_KEY, &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            one_part_labels(),
            "{}",
            run.source
        );
        assert_eq!(
            said(run),
            [json!({"code": "TIME_VALUES_UNREAD", "fields": {
                "column": {"t": "utf8", "v": order_lines::ORDERED},
                "rows": {"t": "u64", "v": "1"},
                "table": {"t": "utf8", "v": "order_lines"}
            }})],
            "{}",
            run.source
        );
    }
    sent_alike(&asked, &runs);
}

/// A group whose path goes up a link of two columns, from each return to
/// the line it names, is served by the custom source and sent alike.
///
/// Assumptions:
/// - Each gender's refunds, asked at 2024-03-31; returns have a date and a
///   key of their own.
/// - Frames and a source infer the types of the returns' few values apart
///   (existing), so frames are compared by the rows each example sees.
/// - Counted by hand: F's return 102 (9, 2024-02-05) falls in the window
///   after 2024-01-31 and 103 (11, 2024-03-16) after 2024-03-01; M, an
///   example from return 101 (2024-02-25), has 104 (13) after 2024-03-01.
#[test]
fn a_part_up_a_link_of_two_columns_is_served_by_the_custom_source() {
    let asked = Asked::returned_genders(&["F", "M"]);
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);

    served_by_the_custom_source(&runs, "returns", &["return_id"], &asked.query);
    for run in &runs {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F", "2023-12-02", 0.0),
                ("F", "2024-01-01", 0.0),
                ("F", "2024-01-31", 9.0),
                ("F", "2024-03-01", 11.0),
                ("M", "2024-03-01", 13.0),
            ]),
            "{}",
            run.source
        );
    }
    rows_sent_alike(&asked, &runs);
}

/// The labels operation over keyed lines is served by the custom source
/// and gives each group the labels frames give.
///
/// Assumptions:
/// - The two parts' question at 2024-03-01.
/// - Counted by hand over the 30 days after it: (F, 1) orders 12 (24) and
///   13 (32); (F, 2) order 12 (24); (M, 2) order 14 (64).
#[test]
fn the_labels_over_keyed_lines_are_served_by_the_custom_source() {
    let asked = Asked::genders_and_promotions(&GROUPS);
    let expected: Vec<(String, f64)> = [("F 1", 56.0), ("F 2", 24.0), ("M 2", 64.0)]
        .iter()
        .map(|(group, label)| ((*group).to_owned(), *label))
        .collect();
    let mut runs = Vec::new();
    for source in SOURCES {
        let (labels, run) = asked.labels(source, ANCHOR_NS);
        assert_eq!(labels, expected, "{source}");
        runs.push(run);
    }

    let taken: Vec<Route> = runs[1..].iter().map(route).collect();
    assert_eq!(taken, [Route::Served, Route::OwnReads]);
    assert_eq!(whole_scans(&runs[1], "order_lines", &LINE_KEY), 0);
}

/// A membership relation of one key column and links of one column is
/// sent as before the key and the links could name several, each a name;
/// several are sent as a list.
///
/// Assumptions:
/// - The relation sums `sales` by its key `sale_id` and its customer's
///   gender, one step up `customer_id`.
#[test]
fn a_membership_of_one_key_column_is_sent_as_before() {
    use sdm_contract::data::{Columns, Membership, MembershipPart, MembershipStep, Relation};
    let membership = |key: Columns, from: Columns| Membership {
        summed: Relation::named("sales"),
        key,
        time: None,
        parts: vec![MembershipPart {
            steps: vec![MembershipStep {
                from: from.clone(),
                table: Relation::named("customers"),
                to: from,
            }],
            column: "gender".into(),
        }],
        columns: vec!["__kumo_member_row".into(), "gender".into()],
    };
    let one = serde_json::to_string(&membership("sale_id".into(), "customer_id".into())).unwrap();
    let several = serde_json::to_value(membership(
        Columns::of(vec!["order_id".into(), "line_no".into()]),
        Columns::of(vec!["a".into(), "b".into()]),
    ))
    .unwrap();

    assert_eq!(
        one,
        "{\"summed\":{\"source\":[\"sales\"]},\"key\":\"sale_id\",\"parts\":[{\"steps\":[{\
         \"from\":\"customer_id\",\"table\":{\"source\":[\"customers\"]},\"to\":\
         \"customer_id\"}],\"column\":\"gender\"}],\"columns\":[\"__kumo_member_row\",\
         \"gender\"]}"
    );
    assert_eq!(several["key"], serde_json::json!(["order_id", "line_no"]));
    assert_eq!(
        several["parts"][0]["steps"][0]["from"],
        serde_json::json!(["a", "b"])
    );
}
