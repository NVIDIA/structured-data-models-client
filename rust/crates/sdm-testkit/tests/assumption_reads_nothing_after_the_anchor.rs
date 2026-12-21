// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `ASSUMING` window longer than the target's reads no row after the
//! prediction's anchor when the context's examples are chosen: the newest
//! context date is the anchor less the assumption's window too. The same
//! on frames, DuckDB, SQLite and the minimal non-SQL provider.

use std::collections::BTreeSet;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, TimestampNanosecondArray};
use sdm_contract::{Detail, Scalar};
use sdm_testkit::case::Case;
use sdm_testkit::host::{self, Answer};
use sdm_testkit::layer;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;

const DAY: i64 = 86_400_000_000_000;
/// 2024-01-01, in nanoseconds since the epoch.
const JANUARY_1: i64 = 1_704_067_200_000_000_000;
/// 2024-06-01, the prediction's anchor.
const ANCHOR: i64 = JANUARY_1 + 152 * DAY;

/// Frames, DuckDB, SQLite and the minimal non-SQL provider.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// Each user's orders in the 7 days after an anchor, assuming a coupon in
/// the 30 days after it.
const MONTH: &str = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id ASSUMING \
                     COUNT(coupons.*, 0, 30, days) > 0";

/// The same, assuming a coupon in the 7 days after it.
const WEEK: &str = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id ASSUMING \
                    COUNT(coupons.*, 0, 7, days) > 0";

/// Users 0 to 2, with no date; each with an order on 2024-01-01 and one on
/// 2024-06-30; and coupons, each `(user, days after 2024-01-01)`.
struct Shop {
    coupons: Vec<(i64, i64)>,
}

/// What a materialize gave: its payload and warnings' codes, or the
/// sentence and reason it was refused with.
enum Outcome {
    Payload(Value, Vec<String>),
    Refused(String, String),
}

impl Shop {
    /// Coupons only after the anchor: each user's on 2024-06-02 and 06-03.
    fn late() -> Shop {
        Shop {
            coupons: (0..3).flat_map(|user| [(user, 153), (user, 154)]).collect(),
        }
    }

    /// User 0's coupon on 2024-04-10, user 1's on 05-20, user 2's on
    /// 02-15; and each user's on 06-05, after the anchor.
    fn mixed() -> Shop {
        let mut coupons = vec![(0, 100), (1, 140), (2, 45)];
        coupons.extend((0..3).map(|user| (user, 156)));
        Shop { coupons }
    }

    /// The users, orders and coupons as frames: their graph.
    fn graph(&self) -> sdm_host::Attachment {
        let column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let times = |values: Vec<i64>| Arc::new(TimestampNanosecondArray::from(values)) as ArrayRef;
        let users = RecordBatch::try_from_iter([("user_id", column(vec![0, 1, 2]))]).unwrap();
        let orders = RecordBatch::try_from_iter([
            ("order_id", column((0..6).collect())),
            ("user_id", column((0..6).map(|i| i / 2).collect())),
            (
                "ordered_at",
                times((0..6).map(|i| JANUARY_1 + (i % 2) * 181 * DAY).collect()),
            ),
        ])
        .unwrap();
        let coupons = RecordBatch::try_from_iter([
            (
                "coupon_id",
                column((0..self.coupons.len() as i64).collect()),
            ),
            (
                "user_id",
                column(self.coupons.iter().map(|c| c.0).collect()),
            ),
            (
                "sent_at",
                times(self.coupons.iter().map(|c| JANUARY_1 + c.1 * DAY).collect()),
            ),
        ])
        .unwrap();
        Frames::new(vec![
            ("users", users),
            ("orders", orders),
            ("coupons", coupons),
        ])
        .graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = match table["name"].as_str().unwrap() {
                    "users" => ("user_id", Value::Null),
                    "orders" => ("order_id", json!("ordered_at")),
                    _ => ("coupon_id", json!("sent_at")),
                };
                table["primary_key"] = json!([key]);
                table["time_column"] = time;
            }
            schema["links"] = links();
            if let Some(inference) = schema.get_mut("inference") {
                inference["links"] = json!([]);
            }
        })
    }

    /// The shop asked `pql` for user 0 at the anchor, its tables replaced
    /// by these, the call's option `values` given.
    fn case(&self, pql: &str, values: &Value) -> Case {
        let mut given = asked(
            pql,
            vec![json!({"t": "i64", "v": "0"})],
            &ANCHOR.to_string(),
        );
        let coupons: Vec<String> = self
            .coupons
            .iter()
            .enumerate()
            .map(|(id, (user, day))| {
                format!("({id}, {user}, TIMESTAMP '2024-01-01' + INTERVAL ({day}) DAY)")
            })
            .collect();
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            "CREATE TABLE users AS SELECT i::BIGINT AS user_id FROM range(0, 3) t(i)".into(),
            "CREATE TABLE orders AS SELECT (u * 2 + k)::BIGINT AS order_id, u::BIGINT AS \
             user_id, TIMESTAMP '2024-01-01' + INTERVAL (k * 181) DAY AS ordered_at FROM \
             range(0, 3) a(u), range(0, 2) b(k)"
                .into(),
            "CREATE TABLE coupons (coupon_id BIGINT, user_id BIGINT, sent_at TIMESTAMP)".into(),
            format!("INSERT INTO coupons VALUES {}", coupons.join(", ")),
        ]);
        given.input.materialize.values = values.as_object().cloned().unwrap();
        given
            .core
            .as_mut()
            .unwrap()
            .describe_source
            .as_mut()
            .unwrap()
            .source = json!({
            "tables": [],
            "primary_keys": {"users": {"value": ["user_id"]}, "orders": {"value": ["order_id"]},
                "coupons": {"value": ["coupon_id"]}},
            "time_columns": {"users": {"value": null}, "orders": {"value": ["ordered_at"]},
                "coupons": {"value": ["sent_at"]}},
            "relationships": links()
        });
        given
    }

    /// `pql` materialized for user 0 at the anchor on `on`, one of
    /// [`SOURCES`], the call's option `values` given.
    fn materialized(&self, on: &str, pql: &str, values: &Value) -> Outcome {
        if on == "frames" {
            let call = json!({"candidate_prediction": null, "query": pql, "candidates": null,
                "anchor_time": {"t": "ts", "v": ANCHOR.to_string(), "unit": "ns", "zone": null},
                "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
                "most_parts": null});
            let user = RecordBatch::try_from_iter([(
                "user_id",
                Arc::new(Int64Array::from(vec![0])) as ArrayRef,
            )])
            .unwrap();
            return match frames::materialized_given(self.graph(), &call, &user, Some(values)) {
                Ok(()) => {
                    let (payload, warnings) =
                        frames::payload_given(self.graph(), &call, &user, Some(values));
                    Outcome::Payload(payload, codes(&warnings))
                }
                Err(error) => {
                    let Some(Detail::Scalar(Scalar::Utf8(reason))) = error.fields.get("reason")
                    else {
                        panic!("{on}: refused with no reason: {error:?}")
                    };
                    Outcome::Refused(error.sentence.as_str().to_owned(), reason.clone())
                }
            };
        }
        let given = self.case(pql, values);
        let observed = match on {
            "sqlite" => host::run_sqlite(&given, &shop(), &repository()),
            "memory" => host::run_memory(&given, &shop(), &layer::root()),
            _ => host::run(&given, &shop()),
        }
        .unwrap();
        match &observed.answer {
            Answer::Error {
                sentence, fields, ..
            } => Outcome::Refused(
                sentence.clone().unwrap_or_default(),
                fields.get("reason").cloned().unwrap_or_default(),
            ),
            _ => {
                let materialized = observed
                    .materialized
                    .as_ref()
                    .unwrap_or_else(|| panic!("{on}: {:?}", observed.answer));
                Outcome::Payload(materialized["payload"].clone(), codes(&observed.warnings))
            }
        }
    }

    /// [`Shop::materialized`]'s payload and warnings' codes, which it must
    /// give.
    fn payload(&self, on: &str, pql: &str, values: &Value) -> (Value, Vec<String>) {
        match self.materialized(on, pql, values) {
            Outcome::Payload(payload, codes) => (payload, codes),
            Outcome::Refused(sentence, reason) => panic!("{on}: refused: {sentence} {reason}"),
        }
    }
}

/// The orders' and the coupons' links to their user.
fn links() -> Value {
    json!([
        [{"table": "orders", "column": "user_id"}, {"table": "users", "column": "user_id"}],
        [{"table": "coupons", "column": "user_id"}, {"table": "users", "column": "user_id"}]
    ])
}

/// The codes of `warnings`, in order.
fn codes(warnings: &[Value]) -> Vec<String> {
    warnings
        .iter()
        .map(|w| w["code"].as_str().unwrap().to_owned())
        .collect()
}

/// A cell's value as text, a number's by its digits.
fn text(cell: &Value) -> String {
    match cell {
        Value::String(text) => text.clone(),
        Value::Object(number) if number.contains_key("number") => {
            number["number"].as_str().unwrap().to_owned()
        }
        other => other.to_string(),
    }
}

/// The context's examples of `payload`, each its user and its day
/// (`YYYY-MM-DD`).
fn examples(payload: &Value) -> BTreeSet<(String, String)> {
    let table = &payload["context"]["instance_table"];
    let columns: Vec<&str> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    let at = |name: &str| columns.iter().position(|c| *c == name).unwrap();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let day: String = text(&row[at("__kumo_anchor_time")])
                .chars()
                .take(10)
                .collect();
            (text(&row[at("__kumo_entity_ref_0")]), day)
        })
        .collect()
}

/// Each `(user, day)` as [`examples`] gives them.
fn kept(written: &[(i64, &str)]) -> BTreeSet<(String, String)> {
    written
        .iter()
        .map(|(user, day)| (user.to_string(), (*day).to_owned()))
        .collect()
}

/// The examples [`Shop::mixed`] keeps for [`MONTH`]: the dates are 30
/// days and more before the anchor, a week apart from 2024-05-02, each
/// kept where its user has a coupon in the 30 days after it.
fn mixed_month() -> BTreeSet<(String, String)> {
    kept(&[
        (0, "2024-03-14"),
        (0, "2024-03-21"),
        (0, "2024-03-28"),
        (0, "2024-04-04"),
        (1, "2024-04-25"),
        (1, "2024-05-02"),
        (2, "2024-01-18"),
        (2, "2024-01-25"),
        (2, "2024-02-01"),
        (2, "2024-02-08"),
    ])
}

/// Where every coupon is after the anchor, no example holds the
/// assumption before it, and the request is refused as too restrictive.
///
/// Assumptions:
/// - [`Shop::late`]: coupons only on 2024-06-02 and 06-03; [`MONTH`] at
///   2024-06-01. The newest date is 2024-05-02, whose 30 days end on the
///   anchor; no coupon falls in any example's 30 days.
/// - The users have no date; the orders span 2024-01-01 to 06-30, so the
///   anchor leaves room for the target's window.
#[test]
fn coupons_only_after_the_anchor_leave_no_example_on_every_source() {
    for on in SOURCES {
        match Shop::late().materialized(on, MONTH, &json!({})) {
            Outcome::Refused(sentence, reason) => {
                assert_eq!(
                    (sentence.as_str(), reason.as_str()),
                    ("context_too_restrictive", "too_restrictive"),
                    "{on}"
                );
            }
            Outcome::Payload(payload, _) => {
                panic!("{on}: examples {:?}", examples(&payload))
            }
        }
    }
}

/// Where coupons fall before the anchor, every example kept is dated 30
/// days or more before it, each kept where its user's coupon falls in its
/// 30 days; coupons after the anchor keep none.
///
/// Assumptions:
/// - [`Shop::mixed`], [`MONTH`] at 2024-06-01; dates step back a week
///   (the target's window) from 2024-05-02 to 2024-01-04.
/// - By hand ([`mixed_month`]): user 0's coupon of 04-10 falls in the 30
///   days after 03-14, 03-21, 03-28 and 04-04; user 1's of 05-20 after
///   04-25 and 05-02; user 2's of 02-15 after 01-18, 01-25, 02-01 and
///   02-08. The coupons of 06-05 fall in no date's 30 days.
#[test]
fn coupons_before_the_anchor_keep_examples_dated_a_month_before_it_on_every_source() {
    for on in SOURCES {
        let (payload, _) = Shop::mixed().payload(on, MONTH, &json!({}));
        let examples = examples(&payload);
        assert!(
            examples.iter().all(|(_, day)| day.as_str() <= "2024-05-02"),
            "{on}: {examples:?}"
        );
        assert_eq!(examples, mixed_month(), "{on}");
    }
}

/// An assumption no longer than the target's window chooses the examples
/// as before: the newest date is the anchor less the target's window, and
/// the request is the one the build before this change gave.
///
/// Assumptions:
/// - [`Shop::mixed`], [`WEEK`] at 2024-06-01; dates a week apart from
///   2024-05-25 to 2024-01-06.
/// - By hand: user 0's coupon of 04-10 falls in the 7 days after 04-06,
///   user 1's of 05-20 after 05-18, user 2's of 02-15 after 02-10.
/// - Each source's payload hash was taken on `267438ad0`.
#[test]
fn an_assumption_no_longer_than_the_target_window_changes_nothing_on_every_source() {
    let mut hashes = Vec::new();
    for on in SOURCES {
        let (payload, _) = Shop::mixed().payload(on, WEEK, &json!({}));
        assert_eq!(
            examples(&payload),
            kept(&[(0, "2024-04-06"), (1, "2024-05-18"), (2, "2024-02-10")]),
            "{on}"
        );
        let digest = Sha256::digest(serde_json::to_vec(&payload).unwrap());
        let written: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        hashes.push((on, written));
    }
    let source = "a1df5963afdda706a353d54dcd6f41ce38ed0dbeb1a45907e20d33da6c224393";
    let taken = [
        (
            "frames",
            "300001bfcd2fe25931bf4ce11ad3d2c174908b654eaa5691358629da28aea218",
        ),
        ("duckdb", source),
        ("sqlite", source),
        ("memory", source),
    ];
    assert_eq!(hashes, taken.map(|(on, hash)| (on, hash.to_owned())));
}

/// With confirmed coverage, the newest date is already the anchor less the
/// assumption's window, so it is no longer said to move; the examples are
/// the same.
///
/// Assumptions:
/// - [`Shop::mixed`], [`MONTH`] at 2024-06-01, over frames; orders and
///   coupons covered from 2024-01-01 to 2024-07-01, so every date from
///   2024-05-02 back to 01-04 is complete.
#[test]
fn with_coverage_the_newest_date_is_not_said_to_move() {
    let values = json!({"data_coverage": {
        "orders": [["2024-01-01", "2024-07-01"]],
        "coupons": [["2024-01-01", "2024-07-01"]]}});
    let (payload, codes) = Shop::mixed().payload("frames", MONTH, &values);
    assert_eq!(examples(&payload), mixed_month());
    assert!(
        !codes.contains(&"CONTEXT_COVERAGE_ADJUSTED".to_owned()),
        "{codes:?}"
    );
}

/// An explicit context anchor whose assumption reads past the prediction's
/// anchor is said to leak, as one whose target window does; with
/// confirmed coverage it is refused, as before.
///
/// Assumptions:
/// - [`Shop::mixed`], [`MONTH`] at 2024-06-01, over frames, the context
///   anchored at 2024-05-25: its 30 days end on 06-24.
#[test]
fn an_explicit_context_anchor_whose_assumption_passes_the_anchor_is_said_to_leak() {
    let at = json!({"t": "ts", "v": (ANCHOR - 7 * DAY).to_string(), "unit": "ns", "zone": null});
    let (payload, codes) =
        Shop::mixed().payload("frames", MONTH, &json!({"context_anchor_time": at}));
    assert!(codes.contains(&"CONTEXT_LEAKS".to_owned()), "{codes:?}");
    assert!(
        examples(&payload)
            .iter()
            .any(|(_, day)| day.as_str() == "2024-05-25"),
        "the explicit date's examples are kept"
    );
    let covered = json!({"context_anchor_time": at, "data_coverage": {
        "orders": [["2024-01-01", "2024-07-01"]],
        "coupons": [["2024-01-01", "2024-07-01"]]}});
    match Shop::mixed().materialized("frames", MONTH, &covered) {
        Outcome::Refused(sentence, _) => assert_eq!(sentence, "context_coverage_incomplete"),
        Outcome::Payload(..) => panic!("an incomplete explicit context anchor was kept"),
    }
}
