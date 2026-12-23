// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables on the served route, checked against the other
//! routes and against frames. On the served route a source groups the
//! membership relation itself and is sent its rows only seeded. The other
//! routes hold the membership rows in the run: read by one scan of the
//! relation (the keys left uncounted), or built from the run's own reads
//! (DuckDB declaring no membership relation). Checked here: what the model
//! is sent, what an example sees of later dates, and which membership rows
//! a walk keeps when a group has more than it keeps.

use serde_json::Value;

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

use groups::{ANCHOR_NS, DAY_NS, labelled};
use sales::{Asked, Run, base_labels, members};

/// A month after the prediction date, 2024-03-31: asked then, the context
/// holds the labels at the prediction date, 2024-03-01.
const A_MONTH_LATER: i64 = ANCHOR_NS + 30 * DAY_NS;

/// The customer's two groups: female customers with promotion 1, male
/// customers with promotion 2.
const BOTH: [(&str, i64); 2] = [("F", 1), ("M", 2)];

/// The source runs compared: the two served, then the two holding the
/// rows from one scan of the relation, then DuckDB from its own reads.
const SOURCES: [&str; 5] = [
    "duckdb",
    "sqlite",
    "duckdb_stage1",
    "sqlite_stage1",
    "duckdb_own_reads",
];

/// How a run read a group's membership rows.
#[derive(Debug, PartialEq)]
enum Route {
    /// Seeded reads of the membership relation only.
    Served,
    /// One scan of the whole relation, held in the run.
    OneScan,
    /// No read of the relation: built from the run's own reads.
    OwnReads,
}

/// The route `run` took, read from the requests it sent.
fn route(run: &Run) -> Route {
    let reads: Vec<&Value> = run
        .fetches
        .iter()
        .map(|fetch| &fetch["request"])
        .filter(|request| !request["table"]["membership"].is_null())
        .collect();
    // A scan of the whole relation: no seeds, no limit (the one-row
    // probe of a stored time has a limit).
    let whole = reads
        .iter()
        .any(|r| r["seeds"].is_null() && r["limit"].is_null());
    let seeded = reads.iter().any(|r| !r["seeds"].is_null());
    match (whole, seeded) {
        (true, _) => Route::OneScan,
        (false, true) => Route::Served,
        (false, false) => Route::OwnReads,
    }
}

/// One query's runs on frames and on each of [`SOURCES`].
struct Routes<'a> {
    asked: &'a Asked,
    frames: Run,
    sources: Vec<Run>,
}

impl<'a> Routes<'a> {
    fn of(asked: &'a Asked, anchor_ns: i64) -> Routes<'a> {
        let mut runs = asked.runs(anchor_ns, &["frames"]);
        Routes {
            asked,
            frames: runs.remove(0),
            sources: asked.runs(anchor_ns, &SOURCES),
        }
    }

    /// The route each source run took, in [`SOURCES`]' order.
    fn taken(&self) -> Vec<Route> {
        self.sources.iter().map(route).collect()
    }

    /// Asserts every source run sends, at every step, exactly the payload
    /// the served DuckDB run sends.
    fn sent_alike(&self) {
        sent_alike(&self.sources, &self.asked.query);
    }

    /// Asserts each served run sends, at every step, what frames send, as
    /// both send it alike ([`sales::Read::alike`]).
    fn as_on_frames(&self) {
        let alike = |run: &Run| -> Value {
            run.payloads()
                .into_iter()
                .map(|payload| self.asked.read(payload).alike())
                .collect()
        };
        let frames = alike(&self.frames);
        for run in &self.sources[..2] {
            assert_eq!(
                differs(&alike(run), &frames, "steps"),
                None,
                "{} against frames: {}",
                run.source,
                self.asked.query
            );
        }
    }

    /// The context labels of each step on the served DuckDB run.
    fn labels(&self) -> Vec<Vec<(String, String, f64)>> {
        self.sources[0]
            .payloads()
            .into_iter()
            .map(|payload| self.asked.read(payload).labels())
            .collect()
    }
}

/// Asserts each of `runs` sends, at every step, exactly the payload the
/// first sends.
fn sent_alike(runs: &[Run], query: &str) {
    let steps = |run: &Run| -> Value { run.payloads().into_iter().cloned().collect() };
    for run in &runs[1..] {
        assert_eq!(
            differs(&steps(run), &steps(&runs[0]), "steps"),
            None,
            "{} against {}: {query}",
            run.source,
            runs[0].source
        );
    }
}

/// The first place where `sent` and `expected` differ, as its path and
/// both values; none where they are equal.
fn differs(sent: &Value, expected: &Value, path: &str) -> Option<String> {
    match (sent, expected) {
        (Value::Object(a), Value::Object(b)) => {
            let mut names: Vec<&String> = a.keys().chain(b.keys()).collect();
            names.sort();
            names.dedup();
            names.into_iter().find_map(|name| {
                let null = Value::Null;
                let (x, y) = (a.get(name).unwrap_or(&null), b.get(name).unwrap_or(&null));
                differs(x, y, &format!("{path}.{name}"))
            })
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .enumerate()
            .find_map(|(at, (x, y))| differs(x, y, &format!("{path}[{at}]"))),
        _ if sent == expected => None,
        _ => Some(format!("{path}: {sent} where {expected}")),
    }
}

/// The routes every query here takes where the source serves the group.
fn served_routes() -> Vec<Route> {
    vec![
        Route::Served,
        Route::Served,
        Route::OneScan,
        Route::OneScan,
        Route::OwnReads,
    ]
}

/// A group of one part, written with its path, is sent alike on every
/// route: every source run sends the same payload, and the served runs
/// send what frames send.
///
/// Assumptions:
/// - Asked at 2024-03-31 for F and M.
/// - Counted by hand, the labels: F's sales 3 (40) and 4 (80) fall in the
///   window after 2024-01-31, sale 5 (160) after 2024-03-01; M's one sale,
///   2024-02-10, in none of its windows.
#[test]
fn one_part_is_sent_alike_on_every_route() {
    let asked = Asked::genders(&["F", "M"]);
    let routes = Routes::of(&asked, A_MONTH_LATER);

    assert_eq!(routes.taken(), served_routes());
    assert_eq!(
        routes.labels(),
        [labelled(&[
            ("F", "2023-12-02", 0.0),
            ("F", "2024-01-01", 0.0),
            ("F", "2024-01-31", 120.0),
            ("F", "2024-03-01", 160.0),
            ("M", "2024-03-01", 0.0),
        ])]
    );
    routes.sent_alike();
    routes.as_on_frames();
}

/// A group of two parts, gender and promotion, is sent alike on every
/// route, with the sale's own promotion and through the bridge of the
/// promotions each sale had.
///
/// Assumptions:
/// - Asked at 2024-03-31.
/// - Counted by hand through the bridge: (F, 1) holds sales 1, 3 and 5,
///   (F, 2) sales 1 and 3, (M, 2) sale 2; sale 3 counts once for (F, 1)
///   though two bridge rows reach it.
#[test]
fn two_parts_are_sent_alike_on_every_route() {
    let bridged = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    let shops = [
        (Asked::genders_and_promotions(&BOTH), base_labels()),
        (
            bridged,
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 1", "2024-03-01", 160.0),
                ("F 2", "2023-12-02", 0.0),
                ("F 2", "2024-01-01", 0.0),
                ("F 2", "2024-01-31", 40.0),
                ("F 2", "2024-03-01", 0.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
        ),
    ];
    for (asked, labels) in &shops {
        let routes = Routes::of(asked, A_MONTH_LATER);

        assert_eq!(routes.taken(), served_routes(), "{}", asked.query);
        assert_eq!(
            routes.labels(),
            std::slice::from_ref(labels),
            "{}",
            asked.query
        );
        routes.sent_alike();
        routes.as_on_frames();
    }
}

/// A group whose parts share the bridge step, `(promotion, channel)` read
/// on the same bridge row, is sent alike on every route.
///
/// Assumptions:
/// - The channels' bridge ([`sales::CHANNELS`]), asked at 2024-03-31.
/// - Counted by hand: (1, web) holds sales 1 and 3, (2, app) sale 1,
///   (2, web) sales 2 and 3, (1, app) sales 3 and 5. Only sale 3 (40,
///   after 2024-01-31) and sale 5 (160, after 2024-03-01) fall in a window
///   of a group that is an example then.
#[test]
fn paired_parts_are_sent_alike_on_every_route() {
    let asked = Asked::promotions_and_channels(1, "web");
    let routes = Routes::of(&asked, A_MONTH_LATER);

    assert_eq!(routes.taken(), served_routes());
    assert_eq!(
        routes.labels(),
        [labelled(&[
            ("1 app", "2024-03-01", 160.0),
            ("1 web", "2023-12-02", 0.0),
            ("1 web", "2024-01-01", 0.0),
            ("1 web", "2024-01-31", 40.0),
            ("1 web", "2024-03-01", 0.0),
            ("2 app", "2023-12-02", 0.0),
            ("2 app", "2024-01-01", 0.0),
            ("2 app", "2024-01-31", 0.0),
            ("2 app", "2024-03-01", 0.0),
            ("2 web", "2024-03-01", 0.0),
        ])]
    );
    routes.sent_alike();
    routes.as_on_frames();
}

/// A forecast of three steps is sent alike on every route at every step.
///
/// Assumptions:
/// - Asked at 2024-03-31; each step moves the window by 30 days and drops
///   the past dates whose window ends after 2024-03-31.
/// - Counted by hand from (F, 1)'s sales 3 (40, 2024-02-20) and 5 (160,
///   2024-03-11).
#[test]
fn a_forecast_is_sent_alike_on_every_route_at_every_step() {
    let mut asked = Asked::genders_and_promotions(&BOTH);
    asked.query = "PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES FOR EACH \
                   (customers.gender, promotions.promotion_id)"
        .into();
    let routes = Routes::of(&asked, A_MONTH_LATER);

    assert_eq!(routes.taken(), served_routes());
    assert_eq!(
        routes.labels(),
        [
            base_labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 40.0),
                ("F 1", "2024-01-31", 160.0),
            ]),
            labelled(&[("F 1", "2023-12-02", 40.0), ("F 1", "2024-01-01", 160.0)]),
        ]
    );
    routes.sent_alike();
    routes.as_on_frames();
}

/// `ON` the sales' later date, the day paid, is sent alike on every route.
///
/// Assumptions:
/// - The dated shop ([`Asked::dated`]), asked at 2024-03-31: each sale
///   paid two days after it was sold, but sale 2, sold on 2024-02-10 and
///   paid on 2024-03-06.
/// - Counted by hand by the day paid: (F, 1) 40 (sale 3, paid 2024-02-22)
///   after 2024-01-31 and 160 (sale 5) after 2024-03-01; (M, 2) 20 after
///   2024-03-01.
#[test]
fn on_a_later_date_is_sent_alike_on_every_route() {
    let mut asked = Asked::genders_and_promotions(&BOTH).dated();
    asked.query = "PREDICT SUM(sales.amount, 0, 30, days ON sales.paid_at) FOR EACH \
                   (customers.gender, promotions.promotion_id)"
        .into();
    let routes = Routes::of(&asked, A_MONTH_LATER);

    assert_eq!(routes.taken(), served_routes());
    assert_eq!(
        routes.labels(),
        [labelled(&[
            ("F 1", "2023-12-02", 0.0),
            ("F 1", "2024-01-01", 0.0),
            ("F 1", "2024-01-31", 40.0),
            ("F 1", "2024-03-01", 160.0),
            ("M 2", "2024-03-01", 20.0),
        ])]
    );
    routes.sent_alike();
    routes.as_on_frames();
}

/// No example sees a sale after its date, on the served route as on
/// frames: no membership row, sale, day paid or return dated after it. A
/// sale dated exactly on an example's date is in that example's input and
/// in the label of the example before, as on frames.
///
/// Assumptions:
/// - The dated shop asked at 2024-03-31 by the day sold, with sale 6 (F,
///   1, 320) sold and paid at 2024-01-01 00:00, the date of a past
///   example.
/// - Counted by hand: (F, 1) at 2023-12-02 is labelled 320 (sale 6 ends
///   its window) and sees sale 1 alone; at 2024-01-01 it is labelled 0
///   and sees sales 1 and 6, sale 6 paid that day; at 2024-03-01, sale 2,
///   paid on 2024-03-06, is sent with its day paid blank.
#[test]
fn no_example_sees_a_sale_after_its_date_and_one_on_its_date_is_seen_as_on_frames() {
    let mut asked = Asked::genders_and_promotions(&BOTH).dated().with_row((
        Some(6),
        3,
        Some(1),
        320.0,
        Some(-60),
    ));
    asked.query = "PREDICT SUM(sales.amount, 0, 30, days ON sales.sold_at) FOR EACH \
                   (customers.gender, promotions.promotion_id)"
        .into();
    let paid = |anchor: &str, amount: &str, day: Option<&str>| {
        (anchor.to_owned(), amount.to_owned(), day.map(str::to_owned))
    };
    let routes = Routes::of(&asked, A_MONTH_LATER);

    assert_eq!(routes.taken(), served_routes());
    for run in std::iter::once(&routes.frames).chain(&routes.sources[..2]) {
        let read = asked.read(&run.payload);
        for half in ["context", "predict"] {
            let after = read.after_their_example(half);
            assert!(after.is_empty(), "{} {half}: {after:?}", run.source);
        }
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F 1", "2023-12-02", 320.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 1", "2024-03-01", 160.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
            "{}",
            run.source
        );
        let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];
        let on_its_date = |anchor| [anchor, "F 1", "F 1", "320.0", "2024-01-01"];
        assert_eq!(
            read.members("context"),
            members([
                first("2023-12-02"),
                first("2024-01-01"),
                on_its_date("2024-01-01"),
                first("2024-01-31"),
                on_its_date("2024-01-31"),
                first("2024-03-01"),
                on_its_date("2024-03-01"),
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.paid("context"),
            [
                paid("2023-12-02", "10.0", Some("2023-11-24")),
                paid("2024-01-01", "10.0", Some("2023-11-24")),
                paid("2024-01-01", "320.0", Some("2024-01-01")),
                paid("2024-01-31", "10.0", Some("2023-11-24")),
                paid("2024-01-31", "320.0", Some("2024-01-01")),
                paid("2024-03-01", "10.0", Some("2023-11-24")),
                paid("2024-03-01", "20.0", None),
                paid("2024-03-01", "320.0", Some("2024-01-01")),
                paid("2024-03-01", "40.0", Some("2024-02-22")),
                paid("2024-03-01", "80.0", Some("2024-02-27")),
            ],
            "{}",
            run.source
        );
    }
    routes.as_on_frames();
}

/// (F, 1) with three more sales, 7 (1), 8 (2) and 9 (4), and two neighbors
/// a hop: sold on the days `days` before 2024-03-01.
fn more_sales(days: [i64; 3]) -> Asked {
    Asked::genders_and_promotions(&BOTH)
        .with_row((Some(7), 3, Some(1), 1.0, Some(days[0])))
        .with_row((Some(8), 3, Some(1), 2.0, Some(days[1])))
        .with_row((Some(9), 3, Some(1), 4.0, Some(days[2])))
        .with_neighbors("[2]")
}

/// With more membership rows up to a date than a walk keeps, the served
/// route keeps the newest, as frames do.
///
/// Assumptions:
/// - Sales 7, 8 and 9 sold on 2024-01-16, 2024-01-17 and 2024-01-18;
///   `num_neighbors` 2; asked at 2024-03-01.
/// - Counted by hand: at 2024-01-31, (F, 1) holds sales 1, 7, 8 and 9 and
///   keeps 9 and 8; at 2024-03-01, sales 1, 7, 8, 9 and 3, and keeps 3 and
///   9.
#[test]
fn with_more_rows_than_it_keeps_the_served_route_keeps_the_newest_as_frames() {
    let asked = more_sales([-45, -44, -43]);
    let routes = Routes::of(&asked, ANCHOR_NS);
    let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];

    assert_eq!(routes.taken(), served_routes());
    for run in std::iter::once(&routes.frames).chain(&routes.sources[..2]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.members("context"),
            members([
                first("2023-12-02"),
                first("2024-01-01"),
                ["2024-01-31", "F 1", "F 1", "2.0", "2024-01-17"],
                ["2024-01-31", "F 1", "F 1", "4.0", "2024-01-18"],
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.members("predict"),
            members([
                ["2024-03-01", "F 1", "F 1", "4.0", "2024-01-18"],
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
    }
    routes.as_on_frames();
}

/// On a tie of dates at the cut, the served route keeps the membership
/// rows frames keep.
///
/// Assumptions:
/// - Sales 7, 8 and 9 all sold on 2024-01-16; `num_neighbors` 2; asked at
///   2024-03-01.
/// - Counted by hand by the sources' rule, which frames follow: of rows
///   tied on their time, the smaller key, here the smaller sale, first. At
///   2024-01-31 (F, 1) keeps 7 and 8; at 2024-03-01, 3 and 7.
#[test]
fn on_a_tie_at_the_cut_the_served_route_keeps_the_rows_frames_keep() {
    let asked = more_sales([-45, -45, -45]);
    let routes = Routes::of(&asked, ANCHOR_NS);
    let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];

    assert_eq!(routes.taken(), served_routes());
    for run in std::iter::once(&routes.frames).chain(&routes.sources[..2]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.members("context"),
            members([
                first("2023-12-02"),
                first("2024-01-01"),
                ["2024-01-31", "F 1", "F 1", "1.0", "2024-01-16"],
                ["2024-01-31", "F 1", "F 1", "2.0", "2024-01-16"],
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.members("predict"),
            members([
                ["2024-03-01", "F 1", "F 1", "1.0", "2024-01-16"],
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
    }
}

/// A sale in two groups has two membership rows of one date: walking back
/// from the sale with one neighbor a hop, the served route keeps the row
/// frames keep.
///
/// Assumptions:
/// - The bridge shop asked at 2024-03-31, `num_neighbors` 1: a walk goes
///   from a group to its newest sale, then back to one of that sale's
///   membership rows.
/// - Counted by hand by the sources' rule, which frames follow, the
///   smaller key, (F, 1)'s row, first: sales 1 and 3 are in (F, 1) and
///   (F, 2), so (F, 2)'s examples also hold the sale's (F, 1) row, sent
///   with its group blank (`-`), and (F, 1)'s examples none more.
#[test]
fn a_sale_in_two_groups_keeps_the_membership_row_frames_keep() {
    let asked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)])
        .with_neighbors("[1]");
    let routes = Routes::of(&asked, A_MONTH_LATER);
    let sale_1 = |anchor, group, row| [anchor, group, row, "10.0", "2023-11-22"];
    let sale_3 = |group, row| ["2024-03-01", group, row, "40.0", "2024-02-20"];

    assert_eq!(routes.taken(), served_routes());
    for run in std::iter::once(&routes.frames).chain(&routes.sources[..2]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.members("context"),
            members([
                sale_1("2023-12-02", "F 1", "F 1"),
                sale_1("2023-12-02", "F 2", "-"),
                sale_1("2023-12-02", "F 2", "F 2"),
                sale_1("2024-01-01", "F 1", "F 1"),
                sale_1("2024-01-01", "F 2", "-"),
                sale_1("2024-01-01", "F 2", "F 2"),
                sale_1("2024-01-31", "F 1", "F 1"),
                sale_1("2024-01-31", "F 2", "-"),
                sale_1("2024-01-31", "F 2", "F 2"),
                sale_3("F 1", "F 1"),
                sale_3("F 2", "-"),
                sale_3("F 2", "F 2"),
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
    }
}

/// On a tie of dates at the cut, every source route keeps the same rows:
/// the served route keeps what the routes holding the rows keep.
///
/// Assumptions:
/// - Two ties: sales 7, 8 and 9 on one day with two neighbors, and a
///   sale's two groups with one.
/// - Counted by hand by the sources' rule, the smaller key first: at
///   2024-01-31 (F, 1) keeps sales 7 and 8; at 2024-03-01, 3 and 7. Back
///   from a sale in two groups, (F, 1)'s row first: (F, 2)'s examples also
///   hold the sale's (F, 1) row, its group blank, and (F, 1)'s none more.
#[test]
fn on_a_tie_every_source_route_keeps_the_same_rows() {
    let tied = more_sales([-45, -45, -45]);
    let bridged = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)])
        .with_neighbors("[1]");
    let first = |anchor| [anchor, "F 1", "F 1", "10.0", "2023-11-22"];

    let routes = Routes::of(&tied, ANCHOR_NS);
    assert_eq!(routes.taken(), served_routes());
    routes.sent_alike();
    assert_eq!(
        tied.read(&routes.sources[0].payload).members("context"),
        members([
            first("2023-12-02"),
            first("2024-01-01"),
            ["2024-01-31", "F 1", "F 1", "1.0", "2024-01-16"],
            ["2024-01-31", "F 1", "F 1", "2.0", "2024-01-16"],
        ])
    );
    assert_eq!(
        tied.read(&routes.sources[0].payload).members("predict"),
        members([
            ["2024-03-01", "F 1", "F 1", "1.0", "2024-01-16"],
            ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
            ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
        ])
    );
    let routes = Routes::of(&bridged, A_MONTH_LATER);
    assert_eq!(routes.taken(), served_routes());
    routes.sent_alike();
    let sale_1 = |anchor, group, row| [anchor, group, row, "10.0", "2023-11-22"];
    let sale_3 = |group, row| ["2024-03-01", group, row, "40.0", "2024-02-20"];
    assert_eq!(
        bridged.read(&routes.sources[0].payload).members("context"),
        members([
            sale_1("2023-12-02", "F 1", "F 1"),
            sale_1("2023-12-02", "F 2", "-"),
            sale_1("2023-12-02", "F 2", "F 2"),
            sale_1("2024-01-01", "F 1", "F 1"),
            sale_1("2024-01-01", "F 2", "-"),
            sale_1("2024-01-01", "F 2", "F 2"),
            sale_1("2024-01-31", "F 1", "F 1"),
            sale_1("2024-01-31", "F 2", "-"),
            sale_1("2024-01-31", "F 2", "F 2"),
            sale_3("F 1", "F 1"),
            sale_3("F 2", "-"),
            sale_3("F 2", "F 2"),
            ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
        ])
    );
}

/// More queries are sent alike on every route: an entity filter, an
/// assumption, the day sold stored as a date, and the bridge summed and
/// dated through its link to the sales, which SQLite builds in the run.
///
/// Assumptions:
/// - Asked at 2024-03-31.
/// - Counted by hand: the filter keeps the examples with a sale of their
///   group in the 60 days before, so not (F, 1) at 2024-01-31; the
///   assumption keeps those with a sale in their window; through the
///   bridge, each label counts the bridge rows of sales in its window.
/// - SQLite cannot serve a date the run makes itself through a link.
#[test]
fn more_queries_are_sent_alike_on_every_route() {
    let mut assuming = Asked::genders_and_promotions(&BOTH);
    assuming.query = format!(
        "{} ASSUMING COUNT(sales.*, 0, 30, days) > 0",
        assuming.query
    );
    let mut linked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    linked.query = "PREDICT COUNT(sale_promotions.*, 0, 30, days ON sales.sold_at) FOR EACH \
                    (sale_promotions.sale_id -> sales.sale_id -> sales.customer_id -> \
                    customers.customer_id -> customers.gender, sale_promotions.promotion_id)"
        .into();
    let queries = [
        (
            Asked::filtered("COUNT(sales.*, -60, 0, days) > 0", &BOTH),
            served_routes(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-03-01", 160.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
        ),
        (
            assuming,
            served_routes(),
            labelled(&[("F 1", "2024-01-31", 40.0), ("F 1", "2024-03-01", 160.0)]),
        ),
        (
            Asked::genders_and_promotions(&BOTH).sold_as("DATE"),
            served_routes(),
            base_labels(),
        ),
        (
            linked,
            vec![
                Route::Served,
                Route::OwnReads,
                Route::OneScan,
                Route::OwnReads,
                Route::OwnReads,
            ],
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
        ),
    ];
    for (asked, taken, labels) in &queries {
        let routes = Routes::of(asked, A_MONTH_LATER);

        assert_eq!(&routes.taken(), taken, "{}", asked.query);
        assert_eq!(
            routes.labels(),
            std::slice::from_ref(labels),
            "{}",
            asked.query
        );
        routes.sent_alike();
        routes.as_on_frames();
    }
}

/// The day sold stored as text, read as a time, is sent alike on every
/// source route.
///
/// Assumptions:
/// - `sold_at` a `VARCHAR` of `2024-02-20 00:00:00` and so on, asked at
///   2024-03-31; frames hold no such column.
/// - Counted by hand: the customer's labels ([`base_labels`]).
#[test]
fn a_day_sold_stored_as_text_is_sent_alike_on_every_source_route() {
    let asked = Asked::genders_and_promotions(&BOTH).sold_as("VARCHAR");
    let sources = asked.runs(A_MONTH_LATER, &SOURCES);
    let routes: Vec<Route> = sources.iter().map(route).collect();

    assert_eq!(routes, served_routes());
    assert_eq!(asked.read(&sources[0].payload).labels(), base_labels());
    sent_alike(&sources, &asked.query);
}

/// A negative neighbor bound, `num_neighbors=[-1]`, is refused alike on
/// every route, before anything is read: one refusal, naming the option
/// and the value.
///
/// Assumptions:
/// - The customer's question, asked at 2024-03-01 for (F, 1) and (M, 2).
/// - A source's run describes the source first; refused, it reads no more
///   than a run describing the source alone. Frames read nothing.
/// - A source's run records a refusal's text fields only; frames record
///   the hop's place too.
#[test]
fn a_negative_neighbor_bound_is_refused_alike_on_every_route() {
    let asked = Asked::genders_and_promotions(&BOTH).with_neighbors("[-1]");
    let said = serde_json::json!({"field": "num_neighbors", "reason": "negative", "given": "-1"});

    let frames = asked.refusals(&["frames"], None).remove(0);
    let mut shown = said.clone();
    shown["hop"] = serde_json::json!("0");
    assert_eq!((frames.1, frames.2), (None, shown));
    for source in ["duckdb", "sqlite", "memory", "memory_full"] {
        let refused = asked.refused_on(source);
        assert_eq!(
            (refused.code.as_str(), &refused.fields),
            ("INVALID_REQUEST", &said),
            "{source}"
        );
        assert_eq!(refused.reads, refused.described, "{source}");
    }
}
