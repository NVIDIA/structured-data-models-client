// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each value of a column, `FOR EACH customers.city`, on
//! frames, DuckDB, which builds the table of values itself, SQLite and the
//! minimal non-SQL provider (`sdm_testkit::memory`), whose values the run
//! groups: the table of the values holds only the value, sent as its key
//! and as a feature; a city is a past example at an anchor only where one
//! of its customers joined by then, read from the customers' own time
//! column, and at every anchor where customers have no time column; no
//! customer who joined after an example's anchor is in its model input.

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type, TimestampNanosecondType};
use arrow_schema::DataType;
use sdm_contract::names;
use sdm_testkit::{bases, host};
use serde_json::{Value, json};

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{
    ANCHOR_NS, Asked, DAY_NS, FAR_JOIN, context_labels, dated_rows, frames, frames_of, graph_of,
    grouped_requests, repository, scans_only, shop,
};

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// The context examples where customers are dated by `joined`, as `(city,
/// anchor's day, label)`, worked out by hand from the shop's transactions:
/// Paris 6.0 at 2023-12-02 (transactions 2 and 3), 0.0 at 2024-01-01, 80.0
/// at 2024-01-31 (5 and 7, customer 5's included: a city's customers are
/// read as they are now); Nice 0.0 at each, its one transaction, day -95,
/// in no window; Lyon only at 2024-01-31, 32.0 (transaction 6), as its
/// customer joined on day -45, after 2023-12-02 and 2024-01-01.
fn dated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon", "2024-01-31", 32.0),
        ("Nice", "2023-12-02", 0.0),
        ("Nice", "2024-01-01", 0.0),
        ("Nice", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 6.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 80.0),
    ])
}

/// [`dated_labels`] where customers have no time column: Lyon is an
/// example at every anchor too, 0.0 at 2023-12-02 and 8.0 at 2024-01-01
/// (transaction 4, day -40).
fn undated_labels() -> Vec<(String, String, f64)> {
    labelled(&[
        ("Lyon", "2023-12-02", 0.0),
        ("Lyon", "2024-01-01", 8.0),
        ("Lyon", "2024-01-31", 32.0),
        ("Nice", "2023-12-02", 0.0),
        ("Nice", "2024-01-01", 0.0),
        ("Nice", "2024-01-31", 0.0),
        ("Paris", "2023-12-02", 6.0),
        ("Paris", "2024-01-01", 0.0),
        ("Paris", "2024-01-31", 80.0),
    ])
}

fn labelled(rows: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    rows.iter()
        .map(|(city, day, label)| ((*city).to_owned(), (*day).to_owned(), *label))
        .collect()
}

/// Each city's past examples and their labels are the same on every
/// source: a city is an example at an anchor only where one of its
/// customers joined by then, and each label sums its customers'
/// transactions in the 30 days after the anchor.
///
/// Assumptions:
/// - Customers are dated by `joined`; Lyon's one customer joined on day
///   -45, between the context anchors of days -60 and -30.
/// - Each label is counted by hand ([`dated_labels`]).
#[test]
fn a_city_is_an_example_only_once_one_of_its_customers_joined() {
    for (source, payload) in Asked::cities().payloads(true, &SOURCES) {
        assert_eq!(context_labels(&payload), dated_labels(), "{source}");
    }
}

/// Where customers have no time column, every city is an example at every
/// anchor, labelled as where they are dated.
///
/// Assumptions:
/// - The same rows as [`a_city_is_an_example_only_once_one_of_its_customers_joined`],
///   customers given no time column.
/// - Each label is counted by hand ([`undated_labels`]).
#[test]
fn every_city_is_an_example_at_every_anchor_where_customers_are_undated() {
    for (source, payload) in Asked::cities().payloads(false, &SOURCES) {
        assert_eq!(context_labels(&payload), undated_labels(), "{source}");
    }
}

/// The table of the cities sent to the model holds the city, its key, and
/// the city once more as a feature: no count of its customers and no time
/// of its own.
///
/// Assumptions:
/// - Customers are dated by `joined`, the case in which the table of
///   values had a time column before.
#[test]
fn the_table_of_cities_sent_to_the_model_holds_the_city_alone() {
    let name = names::value_table("customers", "city");
    for (source, payload) in Asked::cities().payloads(true, &SOURCES) {
        for half in ["context", "predict"] {
            let table = &payload[half]["related_tables"][&name];
            assert_eq!(
                table["columns"],
                json!(["instance_id", "city", "__kumo_group_city"]),
                "{source} {half}: {table}"
            );
        }
    }
}

/// No customer who joined after an example's anchor, and no transaction
/// after it, is in its model input: Paris's customer who joined on day
/// -10 is in the prediction's input only, and Lyon's, who joined on day
/// -45, in Lyon's example of 2024-01-31 only.
///
/// Assumptions:
/// - Customers are dated by `joined`; the context's anchors are days -90,
///   -60 and -30 (2023-12-02, 2024-01-01, 2024-01-31), the prediction's day
///   0 (2024-03-01).
/// - The payload sends each customer's city and join date, not its key.
#[test]
fn no_customer_who_joined_after_an_anchor_is_in_that_example_s_input() {
    for (source, payload) in Asked::cities().payloads(true, &SOURCES) {
        let context = dated_rows(&payload, "context", "customers", &["city", "joined"]);
        assert!(!context.is_empty(), "{source}");
        for (row, anchor) in &context {
            assert!(row[1] <= *anchor, "{source}: {row:?} at {anchor}");
        }
        assert!(
            context.iter().all(|(row, _)| row[1] != "2024-02-20"),
            "{source}: {context:?}"
        );
        let lyon: Vec<&String> = context
            .iter()
            .filter(|(row, _)| row[0] == "Lyon")
            .map(|(_, anchor)| anchor)
            .collect();
        assert!(!lyon.is_empty(), "{source}");
        assert!(
            lyon.iter().all(|anchor| *anchor == "2024-01-31"),
            "{source}: {lyon:?}"
        );
        let predicted = dated_rows(&payload, "predict", "customers", &["city", "joined"]);
        let paris = |joined: &str| {
            (
                vec![String::from("Paris"), String::from(joined)],
                String::from("2024-03-01"),
            )
        };
        assert_eq!(
            predicted,
            [
                paris("2023-08-14"),
                paris("2023-08-14"),
                paris("2024-02-20")
            ],
            "{source}"
        );
        for half in ["context", "predict"] {
            for (row, anchor) in dated_rows(&payload, half, "transactions", &["paid"]) {
                assert!(row[0] <= anchor, "{source} {half}: {row:?} at {anchor}");
            }
        }
    }
}

/// The grouped tables of values a run's requests name, and the text of
/// each statement reading one.
fn grouped_reads(observed: &host::Observed) -> (Vec<Value>, Vec<String>) {
    let fetches: Vec<&Value> = observed
        .fetches
        .iter()
        .filter(|f| f["request"]["table"].get("group").is_some())
        .collect();
    let groups = fetches
        .iter()
        .map(|f| f["request"]["table"]["group"].clone())
        .collect();
    let texts = fetches
        .iter()
        .flat_map(|f| {
            f["plan"]["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .map(|statement| statement["text"].as_str().unwrap_or_default().to_owned())
        .collect();
    (groups, texts)
}

/// How many reads of the customers' join dates alone a run sends.
fn join_reads(observed: &host::Observed) -> usize {
    observed
        .fetches
        .iter()
        .map(|f| &f["request"])
        .filter(|r| {
            r["request"] == "neighbors"
                && r["table"]["source"].as_array().unwrap().last() == Some(&json!("customers"))
                && r["columns"] == json!(["joined"])
        })
        .count()
}

/// A source that groups the values itself gives, in the statement that
/// builds the table, how many customers hold each city and the earliest of
/// their joins: no other read of the customers' join dates.
///
/// Assumptions:
/// - DuckDB builds the table of values itself; customers are dated by
///   `joined`.
#[test]
fn a_source_grouping_the_values_gives_each_city_s_count_and_first_join() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&Asked::cities().case(true), &bases).unwrap();
    let (groups, texts) = grouped_reads(&observed);
    assert!(!groups.is_empty(), "{:?}", observed.fetches);
    for group in &groups {
        assert_eq!(
            group["columns"],
            json!(["city", "__kumo_rows", "__kumo_first"]),
            "{group}"
        );
        let [side] = group["sides"].as_array().unwrap().as_slice() else {
            panic!("{group}")
        };
        assert_eq!(side["columns"], json!(["city", "joined"]), "{group}");
        assert_eq!(side["members"], json!(true), "{group}");
        assert!(group.get("cutoff").is_none(), "{group}");
        // One column's grouping names no parts: its wire as before.
        assert!(group.get("parts").is_none(), "{group}");
    }
    assert!(
        texts
            .iter()
            .any(|t| t.contains("SUM(CASE WHEN") && t.contains("MIN(")),
        "{texts:?}"
    );
    assert_eq!(join_reads(&observed), 0, "{:?}", observed.fetches);
}

/// SQLite groups the values itself where customers have no time column,
/// giving each city's count, and no earliest time; where they are dated,
/// their time is read from its text by the run, which builds the table
/// itself: no grouped read, and no read of the join dates alone either.
///
/// Assumptions:
/// - SQLite stores `joined` as text, which the run reads as times.
#[test]
fn sqlite_groups_the_values_of_undated_customers_with_their_count() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let undated = host::run_sqlite(&Asked::cities().case(false), &bases, &repository()).unwrap();
    let (groups, _) = grouped_reads(&undated);
    assert!(!groups.is_empty(), "{:?}", undated.fetches);
    for group in &groups {
        assert_eq!(group["columns"], json!(["city", "__kumo_rows"]), "{group}");
        assert_eq!(group["sides"][0]["columns"], json!(["city"]), "{group}");
        assert_eq!(group["sides"][0]["members"], json!(true), "{group}");
    }
    let dated = host::run_sqlite(&Asked::cities().case(true), &bases, &repository()).unwrap();
    assert!(grouped_reads(&dated).0.is_empty(), "{:?}", dated.fetches);
    assert_eq!(join_reads(&dated), 0, "{:?}", dated.fetches);
}

/// Where most cities are held by one customer each, the warning that a
/// prediction per city is nearly one per customer is given, by DuckDB's
/// count of each city's customers as by SQLite's rows the run grouped.
///
/// Assumptions:
/// - Paris has three customers, Lyon and Nice one each: the middle count
///   is 1.
/// - The warning is a `VALUE_ENTITY` naming the customers' key `cid`.
#[test]
fn most_cities_held_by_one_customer_are_said_on_every_source() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let given = Asked::cities().case(true);
    for (source, observed) in [
        ("duckdb", host::run(&given, &bases).unwrap()),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository()).unwrap(),
        ),
    ] {
        let near_unique = observed.warnings.iter().any(|w| {
            w["code"] == "VALUE_ENTITY"
                && w["fields"]["column"]["v"] == "customers.city"
                && w["fields"]["key"]["v"] == "cid"
        });
        assert!(near_unique, "{source}: {:?}", observed.warnings);
    }
}

/// The labels of each city at one anchor, on frames, take a city only
/// where one of its customers joined by then.
///
/// Assumptions:
/// - Customers are dated by `joined`; Lyon's customer joined on day -45.
/// - The labels are those of [`dated_labels`] at each anchor.
#[test]
fn the_labels_at_an_anchor_take_a_city_only_once_one_of_its_customers_joined() {
    let shop = shop();
    let graph = || graph_of(&shop, true);
    let at = |day: i64| {
        let call = json!({"query": Asked::cities().query, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": (ANCHOR_NS + day * DAY_NS).to_string(),
                "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let rows = frames::labels(graph(), &call);
        let cities = rows.column(0).as_string::<i32>();
        let (anchors, labels) = (rows.column(1), rows.column(2));
        let mut found: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| {
                let anchor = match anchors.data_type() {
                    DataType::Int64 => anchors.as_primitive::<Int64Type>().value(row),
                    _ => anchors.as_primitive::<TimestampNanosecondType>().value(row),
                };
                assert_eq!(anchor, ANCHOR_NS + day * DAY_NS);
                let label = match labels.data_type() {
                    DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
                    _ => labels.as_primitive::<Float64Type>().value(row),
                };
                (cities.value(row).to_owned(), label)
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    };
    assert_eq!(
        at(-60),
        [("Nice".to_owned(), 0.0), ("Paris".to_owned(), 0.0)]
    );
    assert_eq!(
        at(-30),
        [
            ("Lyon".to_owned(), 32.0),
            ("Nice".to_owned(), 0.0),
            ("Paris".to_owned(), 80.0)
        ]
    );
}

/// A source that builds the table of cities itself and answers nothing
/// but scans is asked each read of the table once in a run: the read with
/// each city's count and first join, on both routes, and on the
/// materialize route the cities the examples name. The run draws the
/// cities itself, so the source is asked for no sample of them. The labels
/// are those of every other source.
///
/// Assumptions:
/// - The source is DuckDB declaring no optional request and the in-memory
///   fallback ([`scans_only`]), which reads the cities by scans; it was
///   asked for the cities alone three times on each route before.
/// - Customers are dated by `joined`; the labels are [`dated_labels`], and
///   at day -90 (2023-12-02) Nice's 0.0 and Paris's 6.0, Lyon's one
///   customer not yet joined.
#[test]
fn a_source_building_the_cities_is_asked_each_read_of_them_once() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let cities = Asked::cities();
    let counted = json!({"request": "scan", "columns": ["city", "__kumo_rows", "__kumo_first"],
        "filters": [], "limit": null});
    let observed = host::run_declaring(&cities.case(true), &bases, &scans_only()).unwrap();
    let materialized = observed
        .materialized
        .as_ref()
        .unwrap_or_else(|| panic!("not materialized: {:?}", observed.answer));
    assert_eq!(context_labels(&materialized["payload"]), dated_labels());
    assert_eq!(
        grouped_requests(&observed.fetches),
        [
            counted.clone(),
            json!({"request": "scan", "columns": ["city"], "filters": ["key_in"],
                "limit": 1_000_001}),
        ]
    );
    let call = json!({"query": cities.query, "size": 10, "max_iterations": 1,
        "anchor_time": {"t": "ts", "v": (ANCHOR_NS - 90 * DAY_NS).to_string(), "unit": "ns",
            "zone": null},
        "anchor_entity": false, "seed": null, "unseeded": false});
    let (fetches, labels) =
        host::labels_fetched(&cities.case(true), &bases, Some(&scans_only()), &call).unwrap();
    let rows = labels.unwrap_or_else(|answer| panic!("not labelled: {answer:?}"));
    let names = rows.column(0).as_string::<i32>();
    let values = rows.column(2);
    let mut found: Vec<(String, f64)> = (0..rows.num_rows())
        .map(|row| {
            let label = match values.data_type() {
                DataType::Float32 => f64::from(values.as_primitive::<Float32Type>().value(row)),
                _ => values.as_primitive::<Float64Type>().value(row),
            };
            (names.value(row).to_owned(), label)
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(found, [("Nice".to_owned(), 0.0), ("Paris".to_owned(), 6.0)]);
    assert_eq!(grouped_requests(&fetches), [counted]);
}

/// A city whose earliest customer joined on a day too far to hold, beside
/// a customer who joined later, is still a city: an example from that
/// later join on, labelled as frames label it, on DuckDB, which gives each
/// city's earliest join in the statement that builds the table, on SQLite
/// and on frames, on both routes.
///
/// Assumptions:
/// - Customer 6 of Lyon joined on 1600-01-01 ([`FAR_JOIN`]) and has no
///   transaction; Lyon's other customer, 3, joined on day -45.
/// - Customer 6's row is left out, so the labels are [`dated_labels`]:
///   Lyon is an example at 2024-01-31 only, labelled 32.0; the labels at
///   day -30 (2024-01-31) are Lyon 32.0, Nice 0.0 and Paris 80.0, and at
///   day -60 Lyon has none.
#[test]
fn a_city_whose_earliest_join_is_too_far_to_hold_is_an_example_from_the_next() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let cities = Asked::cities();
    let mut given = cities.case(true);
    given
        .input
        .setup
        .as_mut()
        .unwrap()
        .push(FAR_JOIN.to_owned());
    let index = RecordBatch::try_new(
        std::sync::Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "city",
            DataType::Utf8,
            true,
        )])),
        vec![std::sync::Arc::clone(cities.frame_index())],
    )
    .unwrap();
    let held = frames_of(&given);
    let payloads = [
        (
            "frames",
            frames::payload(graph_of(&held, true), &cities.call(), &index),
        ),
        (
            "duckdb",
            host::run(&given, &bases).unwrap().materialized.unwrap()["payload"].clone(),
        ),
        (
            "sqlite",
            host::run_sqlite(&given, &bases, &repository())
                .unwrap()
                .materialized
                .unwrap()["payload"]
                .clone(),
        ),
    ];
    for (source, payload) in &payloads {
        assert_eq!(context_labels(payload), dated_labels(), "{source}");
    }
    let at = |day: i64, labels: &RecordBatch| {
        let names = labels.column(0).as_string::<i32>();
        let values = labels.column(2);
        let mut found: Vec<(String, f64)> = (0..labels.num_rows())
            .map(|row| {
                let label = match values.data_type() {
                    DataType::Float32 => f64::from(values.as_primitive::<Float32Type>().value(row)),
                    _ => values.as_primitive::<Float64Type>().value(row),
                };
                (names.value(row).to_owned(), label)
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        (day, found)
    };
    for day in [-60, -30] {
        let call = json!({"query": cities.query, "size": 10, "max_iterations": 1,
            "anchor_time": {"t": "ts", "v": (ANCHOR_NS + day * DAY_NS).to_string(),
                "unit": "ns", "zone": null},
            "anchor_entity": false, "seed": null, "unseeded": false});
        let expected = if day == -60 {
            vec![("Nice".to_owned(), 0.0), ("Paris".to_owned(), 0.0)]
        } else {
            vec![
                ("Lyon".to_owned(), 32.0),
                ("Nice".to_owned(), 0.0),
                ("Paris".to_owned(), 80.0),
            ]
        };
        assert_eq!(
            at(day, &frames::labels(graph_of(&held, true), &call)),
            (day, expected.clone()),
            "frames"
        );
        let on_duckdb = host::labels_on(&given, &bases, None, &call)
            .unwrap()
            .unwrap_or_else(|answer| panic!("duckdb: not labelled: {answer:?}"));
        assert_eq!(at(day, &on_duckdb), (day, expected), "duckdb");
    }
}

/// The warning that a city is read as it is now advises a column of the
/// table the query counts, whose rows could each hold their own city; where
/// the query counts the customers themselves, it advises no other table,
/// though the transactions link to the customers.
///
/// Assumptions:
/// - Customers are dated by `joined`; the transactions are the one table
///   linked to the customers.
/// - The warning gives its advice as the field `child`, on code
///   `VALUE_ENTITY`.
#[test]
fn reading_a_city_as_now_advises_a_column_of_the_table_the_query_counts() {
    let bases = bases::load(&repository().join("contract/bases.yaml")).unwrap();
    let advice = |query: &str| {
        let mut given = Asked::cities().case(true);
        given.input.pql = query.into();
        let observed = host::run(&given, &bases).unwrap();
        let read_as_now: Vec<Value> = observed
            .warnings
            .iter()
            .filter(|w| w["code"] == "VALUE_ENTITY" && w["fields"].get("column").is_some())
            .filter(|w| w["fields"]["column"]["v"] == "customers.city")
            .filter(|w| w["fields"].get("rows").is_none() && w["fields"].get("key").is_none())
            .map(|w| {
                w["fields"]
                    .get("child")
                    .map_or(Value::Null, |c| c["v"].clone())
            })
            .collect();
        assert_eq!(read_as_now.len(), 1, "{:?}", observed.warnings);
        read_as_now[0].clone()
    };
    assert_eq!(
        advice("PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.city"),
        json!("transactions")
    );
    assert_eq!(
        advice("PREDICT COUNT(customers.*, 0, 30, days) FOR EACH customers.city"),
        Value::Null
    );
}
