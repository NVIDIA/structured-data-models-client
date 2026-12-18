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
    ANCHOR_NS, Asked, DAY_NS, context_labels, dated_rows, frames, graph_of, repository, shop,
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

/// A source that groups the values itself is asked for the values alone,
/// and, for when each city drawn first has a customer, one more read: the
/// earliest join of each city's customers, by their own time column, one
/// row a city.
///
/// Assumptions:
/// - DuckDB builds the table of values itself; the three cities are drawn
///   in one draw.
#[test]
fn a_source_grouping_the_values_reads_each_city_s_first_customer_once() {
    let bases = bases::load(&groups::repository().join("contract/bases.yaml")).unwrap();
    let observed = host::run(&Asked::cities().case(true), &bases).unwrap();
    let requests: Vec<&Value> = observed.fetches.iter().map(|f| &f["request"]).collect();
    let grouped: Vec<&Value> = requests
        .iter()
        .filter_map(|r| r["table"].get("group"))
        .collect();
    assert!(!grouped.is_empty(), "{requests:?}");
    for group in grouped {
        assert_eq!(group["columns"], json!(["city"]), "{group}");
        let [side] = group["sides"].as_array().unwrap().as_slice() else {
            panic!("{group}")
        };
        assert_eq!(side["columns"], json!(["city"]), "{group}");
        assert_eq!(side.as_object().unwrap().len(), 2, "{group}");
    }
    let firsts: Vec<&&Value> = requests
        .iter()
        .filter(|r| {
            r["request"] == "neighbors"
                && r["table"]["source"].as_array().unwrap().last() == Some(&json!("customers"))
                && r["columns"] == json!(["joined"])
        })
        .collect();
    assert_eq!(firsts.len(), 1, "{requests:?}");
    assert_eq!(firsts[0]["per_seed"], json!(1));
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
