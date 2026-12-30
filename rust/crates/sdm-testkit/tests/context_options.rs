// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a query over a window chooses its past (context) examples: the time
//! between their dates (`context_step`), and which are kept past the cap
//! (`context_sampling`). The same on frames, DuckDB, SQLite and the minimal
//! non-SQL provider; with neither option, the request is as before.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, TimestampNanosecondArray};
use sdm_contract::Detail;
use sdm_testkit::case::Case;
use sdm_testkit::{host, layer};
use serde_json::{Value, json};

#[path = "support/shop_case.rs"]
mod shop_case;
use shop_case::{asked, repository, shop};

#[path = "support/frame_graph.rs"]
#[allow(dead_code, reason = "the frame helper serves several test files")]
mod frames;
use frames::Frames;

const DAY: i64 = 86_400_000_000_000;
/// 2023-12-01, in nanoseconds since the epoch.
const DECEMBER_1: i64 = 1_701_388_800_000_000_000;
/// 2024-02-05.
const FEBRUARY_5: i64 = DECEMBER_1 + 66 * DAY;
/// 2024-03-01.
const MARCH_1: i64 = DECEMBER_1 + 91 * DAY;
/// 2024-07-01.
const JULY_1: i64 = DECEMBER_1 + 213 * DAY;

/// Frames, DuckDB, SQLite and the minimal non-SQL provider.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// Each user's orders in the 90 days after an anchor.
const QUARTER: &str = "PREDICT COUNT(orders.*, 0, 90, days) FOR EACH users.user_id";

/// Each product's orders in the 90 days after an anchor.
const PRODUCTS: &str = "PREDICT COUNT(orders.*, 0, 90, days) FOR EACH orders.product";

/// Each user's orders in the month after an anchor, for 2 months.
const MONTHS: &str =
    "PREDICT COUNT(orders.*, 0, 1, months) FORECAST 2 TIMEFRAMES FOR EACH users.user_id";

/// Each user's orders in the 7 days after an anchor.
const WEEK: &str = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id";

/// Users `0..users` and orders `0..orders`: order `i` of user `i % users`
/// on `first` plus `i` days, of product `young` where `i` is odd and at
/// least `young_from`, else `old`.
struct Shop {
    users: i64,
    orders: i64,
    /// The first order's day, as SQL writes it and in nanoseconds.
    first: (&'static str, i64),
    young_from: i64,
}

/// The entity a request predicts for.
enum Entity {
    User(i64),
    Product(&'static str),
}

impl Entity {
    /// As frames take it.
    fn frame(&self) -> RecordBatch {
        let (name, column): (&str, ArrayRef) = match self {
            Entity::User(user) => ("user_id", Arc::new(Int64Array::from(vec![*user]))),
            Entity::Product(product) => ("product", Arc::new(StringArray::from(vec![*product]))),
        };
        RecordBatch::try_from_iter([(name, column)]).unwrap()
    }

    /// As a case writes it.
    fn case(&self) -> Value {
        match self {
            Entity::User(user) => json!({"t": "i64", "v": user.to_string()}),
            Entity::Product(product) => json!({"t": "utf8", "v": product}),
        }
    }
}

impl Shop {
    /// 5 users and 213 orders from 2023-12-01 to 2024-06-30; product
    /// `young` first ordered on 2024-03-03 (order 93).
    fn stepped() -> Shop {
        Shop {
            users: 5,
            orders: 213,
            first: ("2023-12-01", DECEMBER_1),
            young_from: 93,
        }
    }

    /// 600 users and 10 orders from 2024-02-05 to 2024-02-14.
    fn crowded() -> Shop {
        Shop {
            users: 600,
            orders: 10,
            first: ("2024-02-05", FEBRUARY_5),
            young_from: 10,
        }
    }

    fn product(&self, order: i64) -> &'static str {
        if order >= self.young_from && order % 2 == 1 {
            "young"
        } else {
            "old"
        }
    }

    /// The users and orders as frames: their graph.
    fn graph(&self) -> sdm_host::Attachment {
        let users = RecordBatch::try_from_iter([(
            "user_id",
            Arc::new(Int64Array::from_iter_values(0..self.users)) as ArrayRef,
        )])
        .unwrap();
        let orders = RecordBatch::try_from_iter([
            (
                "order_id",
                Arc::new(Int64Array::from_iter_values(0..self.orders)) as ArrayRef,
            ),
            (
                "user_id",
                Arc::new(Int64Array::from_iter_values(
                    (0..self.orders).map(|i| i % self.users),
                )) as ArrayRef,
            ),
            (
                "product",
                Arc::new(StringArray::from_iter_values(
                    (0..self.orders).map(|i| self.product(i)),
                )) as ArrayRef,
            ),
            (
                "ordered_at",
                Arc::new(TimestampNanosecondArray::from_iter_values(
                    (0..self.orders).map(|i| self.first.1 + i * DAY),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        Frames::new(vec![("users", users), ("orders", orders)]).graph(|schema| {
            for table in schema["tables"].as_array_mut().unwrap() {
                let (key, time) = if table["name"] == "users" {
                    ("user_id", Value::Null)
                } else {
                    ("order_id", json!("ordered_at"))
                };
                table["primary_key"] = json!([key]);
                table["time_column"] = time;
            }
            schema["links"] = json!([[
                {"table": "orders", "column": "user_id"},
                {"table": "users", "column": "user_id"}
            ]]);
            if let Some(inference) = schema.get_mut("inference") {
                inference["links"] = json!([]);
            }
        })
    }

    /// The shop asked `pql` for `entity` at `anchor`, its tables replaced
    /// by these users and orders, the call's option `values` given.
    fn case(&self, pql: &str, entity: &Entity, anchor: i64, values: &Value) -> Case {
        let mut given = asked(pql, vec![entity.case()], &anchor.to_string());
        given.input.setup = Some(vec![
            "DROP TABLE orders".into(),
            "DROP TABLE users".into(),
            format!(
                "CREATE TABLE users AS SELECT i::BIGINT AS user_id FROM range(0, {}) t(i)",
                self.users
            ),
            format!(
                "CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % {})::BIGINT AS \
                 user_id, CASE WHEN i >= {} AND i % 2 = 1 THEN 'young' ELSE 'old' END AS \
                 product, TIMESTAMP '{}' + INTERVAL (i) DAY AS ordered_at FROM range(0, {}) t(i)",
                self.users, self.young_from, self.first.0, self.orders
            ),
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
            "primary_keys": {"users": {"value": ["user_id"]}, "orders": {"value": ["order_id"]}},
            "time_columns": {"users": {"value": null}, "orders": {"value": ["ordered_at"]}},
            "relationships": [[
                {"table": "orders", "column": "user_id"},
                {"table": "users", "column": "user_id"}
            ]]
        });
        given
    }

    /// `pql` materialized for `entity` at `anchor` on `on`, one of
    /// [`SOURCES`], the call's option `values` given: each step's payload,
    /// in order, and the codes of the warnings the run gave.
    fn materialized(
        &self,
        on: &str,
        pql: &str,
        entity: &Entity,
        anchor: i64,
        values: &Value,
    ) -> (Vec<Value>, Vec<String>) {
        let (payloads, warnings) = if on == "frames" {
            frames::steps_given(
                self.graph(),
                &call(pql, anchor),
                &entity.frame(),
                Some(values),
            )
        } else {
            let given = self.case(pql, entity, anchor, values);
            let observed = match on {
                "sqlite" => host::run_sqlite(&given, &shop(), &repository()),
                "memory" => host::run_memory(&given, &shop(), &layer::root()),
                _ => host::run(&given, &shop()),
            }
            .unwrap();
            let first = observed
                .materialized
                .as_ref()
                .unwrap_or_else(|| panic!("{on}: not materialized: {:?}", observed.answer))
                .get("payload")
                .cloned()
                .unwrap();
            let mut payloads = vec![first];
            payloads.extend(observed.forecast.iter().cloned());
            (payloads, observed.warnings)
        };
        let codes = warnings
            .iter()
            .map(|w| w["code"].as_str().unwrap().to_owned())
            .collect();
        (payloads, codes)
    }

    /// The kind of each read `pql` asks DuckDB for `entity` at `anchor`,
    /// in order, the call's option `values` given.
    fn reads(&self, pql: &str, entity: &Entity, anchor: i64, values: &Value) -> Vec<String> {
        let observed = host::run(&self.case(pql, entity, anchor, values), &shop()).unwrap();
        observed
            .fetches
            .iter()
            .map(|f| f["request"]["request"].as_str().unwrap().to_owned())
            .collect()
    }

    /// The error a materialize of [`QUARTER`] over the frames ends with,
    /// the call's option `values` given.
    fn refused(&self, values: &Value) -> sdm_contract::CoreError {
        frames::refusal_given(
            self.graph(),
            &call(QUARTER, JULY_1),
            &Entity::User(0).frame(),
            Some(values),
        )
    }
}

/// The materialize call of `pql` at `anchor` over frames.
fn call(pql: &str, anchor: i64) -> Value {
    json!({"candidate_prediction": null, "query": pql, "candidates": null,
        "anchor_time": {"t": "ts", "v": anchor.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null})
}

/// `ns` nanoseconds since the epoch as its day, `YYYY-MM-DD`, by H.
/// Hinnant's `civil_from_days`.
fn day(ns: i64) -> String {
    let z = ns.div_euclid(DAY) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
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

/// A time cell as `YYYY-MM-DDTHH:MM:SS`, comparable as text.
fn time(cell: &Value) -> String {
    text(cell)
        .chars()
        .take(19)
        .collect::<String>()
        .replace(' ', "T")
}

/// The rows of a payload's table, each its column values by name.
fn rows_in(table: &Value) -> Vec<BTreeMap<String, Value>> {
    let columns: Vec<&str> = table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    table["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| (*c).to_owned())
                .zip(row.as_array().unwrap().iter().cloned())
                .collect()
        })
        .collect()
}

/// The context's examples of `payload`, in order, each its entity and its
/// day.
fn examples(payload: &Value) -> Vec<(String, String)> {
    rows_in(&payload["context"]["instance_table"])
        .iter()
        .map(|row| {
            let at = time(&row["__kumo_anchor_time"]);
            (text(&row["__kumo_entity_ref_0"]), at[..10].to_owned())
        })
        .collect()
}

/// How many context examples of `payload` each day holds, newest first.
fn per_day(payload: &Value) -> Vec<(String, usize)> {
    let mut counted: BTreeMap<String, usize> = BTreeMap::new();
    for (_, at) in examples(payload) {
        *counted.entry(at).or_default() += 1;
    }
    counted.into_iter().rev().collect()
}

/// The entities of `payload`'s context examples on `on_day`, in order.
fn on_day(payload: &Value, on_day: &str) -> Vec<String> {
    examples(payload)
        .into_iter()
        .filter(|(_, at)| at == on_day)
        .map(|(entity, _)| entity)
        .collect()
}

/// `count` examples on each day `step` days apart from `newest` back, as
/// [`per_day`] gives them.
fn every(newest: i64, step: i64, days: i64, count: usize) -> Vec<(String, usize)> {
    (0..days)
        .map(|k| (day(newest - k * step * DAY), count))
        .collect()
}

/// A step 7 days long.
fn weekly() -> Value {
    json!({"context_step": {"days": 7}})
}

/// A step shorter than the window takes context dates that much apart,
/// from the same newest date (the anchor less the window) back to the
/// orders' first day; without it, dates are one window apart.
///
/// Assumptions:
/// - [`Shop::stepped`]: 5 users, all of them at every date; orders from
///   2023-12-01. Asked [`QUARTER`] at 2024-07-01, so the newest date is
///   2024-04-02.
/// - By hand: one window back, 2024-01-03, then 2023-10-05, before the
///   first order: 2 dates. A week back from 2024-04-02 down to 2023-12-05
///   (119 days back), 2023-11-28 being before it: 18 dates.
#[test]
fn a_step_shorter_than_the_window_takes_denser_dates_on_every_source() {
    let shop = Shop::stepped();
    let newest = JULY_1 - 90 * DAY;
    for on in SOURCES {
        let (default, _) = shop.materialized(on, QUARTER, &Entity::User(0), JULY_1, &json!({}));
        assert_eq!(per_day(&default[0]), every(newest, 90, 2, 5), "{on}");
        let (stepped, _) = shop.materialized(on, QUARTER, &Entity::User(0), JULY_1, &weekly());
        assert_eq!(per_day(&stepped[0]), every(newest, 7, 18, 5), "{on}");
    }
}

/// With a step shorter than the window, no context example's label reads
/// past the prediction's anchor, and no row it is given is dated after
/// its own date, though neighbouring dates' windows overlap.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] at 2024-07-01 with a 7-day step: a
///   label's window ends 90 days after its date, so a date at or before
///   2024-04-02 ends it at or before the anchor.
#[test]
fn no_context_example_reads_past_its_date_or_labels_past_the_anchor_on_every_source() {
    let shop = Shop::stepped();
    let newest = day(JULY_1 - 90 * DAY);
    for on in SOURCES {
        let (stepped, _) = shop.materialized(on, QUARTER, &Entity::User(0), JULY_1, &weekly());
        let context = &stepped[0]["context"];
        let mut dated = BTreeMap::new();
        for row in rows_in(&context["instance_table"]) {
            let at = time(&row["__kumo_anchor_time"]);
            assert!(at[..10] <= *newest, "{on}: an example on {at}");
            dated.insert(text(&row["instance_id"]), at);
        }
        let orders = rows_in(&context["related_tables"]["orders"]);
        assert!(!orders.is_empty(), "{on}: no order given");
        for order in orders {
            let at = &dated[&text(&order["instance_id"])];
            assert!(
                time(&order["ordered_at"]) <= *at,
                "{on}: {order:?} after {at}"
            );
        }
    }
}

/// A product first ordered less than one window before the newest date is
/// an example only at that date without a step; with a 7-day step, also at
/// each older date back to its first order.
///
/// Assumptions:
/// - [`Shop::stepped`], [`PRODUCTS`] at 2024-07-01, so the newest date is
///   2024-04-02: product `young` is first ordered on 2024-03-03, product
///   `old` on 2023-12-01.
/// - By hand: without a step, `old` on 2024-04-02 and 2024-01-03, `young`
///   on 2024-04-02 only. With it, `old` on 18 dates (as in
///   [`a_step_shorter_than_the_window_takes_denser_dates_on_every_source`]),
///   `young` on 2024-04-02, 03-26, 03-19, 03-12 and 03-05.
#[test]
fn a_young_product_gets_older_examples_with_a_step_on_every_source() {
    let shop = Shop::stepped();
    let newest = JULY_1 - 90 * DAY;
    let dates = |payload: &Value, product: &str| -> Vec<String> {
        examples(payload)
            .into_iter()
            .filter(|(entity, _)| entity == product)
            .map(|(_, at)| at)
            .collect()
    };
    let back = |step: i64, days: i64| -> Vec<String> {
        (0..days).map(|k| day(newest - k * step * DAY)).collect()
    };
    for on in SOURCES {
        let old = Entity::Product("old");
        let (default, _) = shop.materialized(on, PRODUCTS, &old, JULY_1, &json!({}));
        assert_eq!(dates(&default[0], "old"), back(90, 2), "{on}");
        assert_eq!(dates(&default[0], "young"), back(90, 1), "{on}");
        let (stepped, _) = shop.materialized(on, PRODUCTS, &old, JULY_1, &weekly());
        assert_eq!(dates(&stepped[0], "old"), back(7, 18), "{on}");
        assert_eq!(dates(&stepped[0], "young"), back(7, 5), "{on}");
    }
}

/// A step of months moves the context dates by the calendar, the same
/// step in every step of a forecast; without it, a month window steps by
/// the fixed days of its first months from 1970.
///
/// Assumptions:
/// - [`Shop::stepped`], [`MONTHS`] at 2024-07-01: the first step's newest
///   date is 2024-06-01, the second step's 2024-05-01; dates stop before
///   the first order, 2023-12-01.
/// - By hand: by months, 06-01 back to 12-01 (7 dates), and 05-01 back to
///   12-01 (6). Without the step, by 31 days: 06-01, 05-01, 03-31, 02-29,
///   01-29, 12-29; and by 28 days: 05-01, 04-03, 03-06, 02-07, 01-10,
///   12-13.
#[test]
fn a_month_step_moves_by_calendar_months_in_every_forecast_step() {
    let shop = Shop::stepped();
    let dates = |payload: &Value| -> Vec<String> {
        per_day(payload).into_iter().map(|(at, _)| at).collect()
    };
    let days =
        |written: &[&str]| -> Vec<String> { written.iter().map(|at| (*at).to_owned()).collect() };
    for on in ["frames", "duckdb"] {
        let (default, _) = shop.materialized(on, MONTHS, &Entity::User(0), JULY_1, &json!({}));
        assert_eq!(
            dates(&default[0]),
            days(&[
                "2024-06-01",
                "2024-05-01",
                "2024-03-31",
                "2024-02-29",
                "2024-01-29",
                "2023-12-29"
            ]),
            "{on}"
        );
        assert_eq!(
            dates(&default[1]),
            days(&[
                "2024-05-01",
                "2024-04-03",
                "2024-03-06",
                "2024-02-07",
                "2024-01-10",
                "2023-12-13"
            ]),
            "{on}"
        );
        let monthly = json!({"context_step": {"months": 1}});
        let (stepped, _) = shop.materialized(on, MONTHS, &Entity::User(0), JULY_1, &monthly);
        let firsts = [
            "2024-06-01",
            "2024-05-01",
            "2024-04-01",
            "2024-03-01",
            "2024-02-01",
            "2024-01-01",
            "2023-12-01",
        ];
        assert_eq!(dates(&stepped[0]), days(&firsts), "{on}");
        assert_eq!(dates(&stepped[1]), days(&firsts[1..]), "{on}");
    }
}

/// Confirmed coverage still moves or ends the dates a step takes: with
/// coverage from 2024-01-01, a 7-day step stops at the last date whose
/// window it covers, and says it skipped one.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] at 2024-07-01, orders covered from
///   2024-01-01 to 2024-07-02.
/// - By hand: dates a week apart from 2024-04-02 back to 2024-01-02 (91
///   days back): 14; the next, 2023-12-26, has no covered window.
#[test]
fn confirmed_coverage_still_ends_the_dates_a_step_takes() {
    let shop = Shop::stepped();
    let values = json!({"context_step": {"days": 7},
        "data_coverage": {"orders": [["2024-01-01", "2024-07-02"]]}});
    let (stepped, codes) = shop.materialized("frames", QUARTER, &Entity::User(0), JULY_1, &values);
    assert_eq!(per_day(&stepped[0]), every(JULY_1 - 90 * DAY, 7, 14, 5));
    assert!(
        codes.contains(&"CONTEXT_COVERAGE_SHORTAGE".to_owned()),
        "{codes:?}"
    );
}

/// A step walks back from the context's anchor where the call gives one.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] at 2024-07-01, the context anchored at
///   2024-03-01.
/// - By hand: a week apart from 2024-03-01 back to 2023-12-01 (91 days
///   back), the first order's day: 14 dates.
#[test]
fn a_step_walks_back_from_the_context_anchor_given() {
    let shop = Shop::stepped();
    let values = json!({"context_step": {"days": 7},
        "context_anchor_time": {"t": "ts", "v": MARCH_1.to_string(), "unit": "ns", "zone": null}});
    let (stepped, _) = shop.materialized("frames", QUARTER, &Entity::User(0), JULY_1, &values);
    assert_eq!(per_day(&stepped[0]), every(MARCH_1, 7, 14, 5));
}

/// A step as long as the window, or none, asks the same as no step.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] at 2024-07-01, over frames.
#[test]
fn a_step_as_long_as_the_window_changes_nothing() {
    let shop = Shop::stepped();
    let asked = |values: Value| {
        shop.materialized("frames", QUARTER, &Entity::User(0), JULY_1, &values)
            .0
    };
    let default = asked(json!({}));
    assert_eq!(asked(json!({"context_step": {"days": 90}})), default);
    assert_eq!(asked(json!({"context_step": null})), default);
}

/// A step that is no positive whole number of one unit a window takes is
/// refused, naming the option and why.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] over frames; refused before anything
///   is read.
#[test]
fn a_step_that_is_no_positive_length_is_refused() {
    let shop = Shop::stepped();
    for (given, reason) in [
        (json!({"days": 0}), "not_positive"),
        (json!({"weeks": -1}), "not_positive"),
        (json!({"days": 7.5}), "not_a_length"),
        (json!({"days": "7"}), "not_a_length"),
        (json!({"fortnights": 1}), "not_a_length"),
        (json!({"Days": 7}), "not_a_length"),
        (json!({"days": 7, "hours": 1}), "not_a_length"),
        (json!({}), "not_a_length"),
        (json!("7 days"), "not_a_length"),
        (json!(7), "not_a_length"),
    ] {
        let error = shop.refused(&json!({"context_step": given}));
        assert_eq!(error.sentence.as_str(), "context_step", "{given}");
        assert_eq!(
            error.fields["field"],
            Detail::text("context_step"),
            "{given}"
        );
        assert_eq!(error.fields["reason"], Detail::text(reason), "{given}");
    }
}

/// Past the cap, `across_dates` keeps the examples evenly over the context
/// dates, a date at a time, newest first, each date's in the order the
/// newest-first context keeps them; the cap is still said.
///
/// Assumptions:
/// - [`Shop::crowded`]: 600 users, all of them at every date; orders from
///   2024-02-05. Asked [`WEEK`] at 2024-03-01: dates 2024-02-23, 02-16 and
///   02-09, 1,800 examples; the default context keeps 1,000.
/// - By hand: newest first keeps 600, 400 and none; a date at a time keeps
///   334, 333 and 333.
#[test]
fn across_dates_keeps_examples_evenly_over_the_dates_on_every_source() {
    let shop = Shop::crowded();
    let dates = [day(MARCH_1 - 7 * DAY), day(MARCH_1 - 14 * DAY)];
    for on in SOURCES {
        let (newest, codes) = shop.materialized(on, WEEK, &Entity::User(0), MARCH_1, &json!({}));
        assert_eq!(
            per_day(&newest[0]),
            [(dates[0].clone(), 600), (dates[1].clone(), 400)],
            "{on}"
        );
        assert!(codes.contains(&"CONTEXT_CAPPED".to_owned()), "{on}");
        let across = json!({"context_sampling": "across_dates"});
        let (even, codes) = shop.materialized(on, WEEK, &Entity::User(0), MARCH_1, &across);
        assert_eq!(
            per_day(&even[0]),
            [
                (dates[0].clone(), 334),
                (dates[1].clone(), 333),
                (day(MARCH_1 - 21 * DAY), 333)
            ],
            "{on}"
        );
        assert!(codes.contains(&"CONTEXT_CAPPED".to_owned()), "{on}");
        for (date, kept) in dates.iter().zip([334, 333]) {
            assert_eq!(
                on_day(&even[0], date),
                on_day(&newest[0], date)[..kept].to_vec(),
                "{on} {date}"
            );
        }
    }
}

/// `across_dates` holds for the context size asked too.
///
/// Assumptions:
/// - [`Shop::crowded`], [`WEEK`] at 2024-03-01, 300 context examples
///   asked.
/// - By hand: newest first keeps 300 of 2024-02-23; a date at a time 100
///   of each date.
#[test]
fn across_dates_holds_for_the_context_size_asked_on_every_source() {
    let shop = Shop::crowded();
    for on in SOURCES {
        let (newest, _) = shop.materialized(
            on,
            WEEK,
            &Entity::User(0),
            MARCH_1,
            &json!({"num_context_samples": 300}),
        );
        assert_eq!(
            per_day(&newest[0]),
            every(MARCH_1 - 7 * DAY, 7, 1, 300),
            "{on}"
        );
        let across = json!({"num_context_samples": 300, "context_sampling": "across_dates"});
        let (even, _) = shop.materialized(on, WEEK, &Entity::User(0), MARCH_1, &across);
        assert_eq!(
            per_day(&even[0]),
            every(MARCH_1 - 7 * DAY, 7, 3, 100),
            "{on}"
        );
    }
}

/// Neither option asks the source for more: the same reads, in the same
/// order, with a step or a date at a time as without.
///
/// Assumptions:
/// - On DuckDB; [`QUARTER`] over [`Shop::stepped`] and [`WEEK`] over
///   [`Shop::crowded`]. A count has an answer over an empty window, so the
///   entities are drawn once for every date.
#[test]
fn neither_option_asks_the_source_for_more() {
    let stepped = Shop::stepped();
    let user = Entity::User(0);
    let default = stepped.reads(QUARTER, &user, JULY_1, &json!({}));
    assert_eq!(stepped.reads(QUARTER, &user, JULY_1, &weekly()), default);
    let crowded = Shop::crowded();
    let across = json!({"context_sampling": "across_dates"});
    assert_eq!(
        crowded.reads(WEEK, &user, MARCH_1, &across),
        crowded.reads(WEEK, &user, MARCH_1, &json!({}))
    );
}

/// `newest`, or none, asks the same as no sampling.
///
/// Assumptions:
/// - [`Shop::crowded`], [`WEEK`] at 2024-03-01, over frames.
#[test]
fn newest_is_the_default_sampling() {
    let shop = Shop::crowded();
    let asked = |values: Value| {
        shop.materialized("frames", WEEK, &Entity::User(0), MARCH_1, &values)
            .0
    };
    let default = asked(json!({}));
    assert_eq!(asked(json!({"context_sampling": "newest"})), default);
    assert_eq!(asked(json!({"context_sampling": null})), default);
}

/// A sampling other than `newest` or `across_dates` is refused, naming
/// the option.
///
/// Assumptions:
/// - [`Shop::stepped`], [`QUARTER`] over frames; refused before anything
///   is read.
#[test]
fn a_sampling_other_than_newest_or_across_dates_is_refused() {
    let shop = Shop::stepped();
    for given in [
        json!("oldest"),
        json!("Across_Dates"),
        json!(""),
        json!(7),
        json!(true),
        json!(["across_dates"]),
    ] {
        let error = shop.refused(&json!({"context_sampling": given}));
        assert_eq!(error.sentence.as_str(), "context_sampling", "{given}");
        assert_eq!(
            error.fields["field"],
            Detail::text("context_sampling"),
            "{given}"
        );
        assert_eq!(
            error.fields["reason"],
            Detail::text("not_a_sampling"),
            "{given}"
        );
    }
}
