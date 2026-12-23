// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The table of a column's values carries the column's values twice: as
//! its key, which the model reads as an identifier, and once more as a
//! feature of the column's own semantic type and data type. A date is such
//! a feature, never the table's time: a value is still a past example only
//! once one of its member rows exists. On frames and on DuckDB, which
//! builds the table of values itself.

use sdm_contract::names;
use serde_json::Value;

#[path = "support/groups.rs"]
#[allow(
    dead_code,
    reason = "the shared group fixture serves several test files"
)]
mod groups;
use groups::{Asked, at, context_labels, text};

/// The sources the values' features are checked on.
const SOURCES: [&str; 2] = ["frames", "duckdb"];

/// The table of values of `table.column` in the payload's `half`.
fn values_table<'p>(payload: &'p Value, half: &str, table: &str, column: &str) -> &'p Value {
    &payload[half]["related_tables"][names::value_table(table, column)]
}

/// Each column of the table of values of `table.column` as the payload's
/// schema declares it: `(name, dtype, stype)`, the stype `-` where none is
/// declared.
fn declared(payload: &Value, table: &str, column: &str) -> Vec<(String, String, String)> {
    let columns = payload["schema"]["related_tables"][names::value_table(table, column)]["columns"]
        .as_object()
        .unwrap_or_else(|| panic!("no schema of the values of {table}.{column}"));
    let mut found: Vec<(String, String, String)> = columns
        .iter()
        .map(|(name, spec)| {
            (
                name.clone(),
                spec["dtype"].as_str().unwrap().to_owned(),
                spec["stype"].as_str().unwrap_or("-").to_owned(),
            )
        })
        .collect();
    found.sort();
    found
}

/// Whether every row of the table of values of `table.column`, in both
/// halves of the payload, holds the key's value in its feature, and whether
/// both halves hold rows.
fn feature_holds_the_key(payload: &Value, table: &str, column: &str) -> bool {
    ["context", "predict"].iter().all(|half| {
        let values = values_table(payload, half, table, column);
        let rows = values["rows"].as_array().unwrap();
        let (key, feature) = (
            at(values, column),
            at(values, &names::group_attribute(column)),
        );
        !rows.is_empty()
            && rows
                .iter()
                .all(|row| text(&row[key]) == text(&row[feature]))
    })
}

fn declared_as(rows: &[(&str, &str, &str)]) -> Vec<(String, String, String)> {
    rows.iter()
        .map(|(name, dtype, stype)| ((*name).to_owned(), (*dtype).to_owned(), (*stype).to_owned()))
        .collect()
}

/// A category's values are its table of values' key, sent with no semantic
/// type as a key is, and a categorical feature of the same text, each
/// row's the key's.
///
/// Assumptions:
/// - `customers.city` is text, typed categorical by inference.
#[test]
fn a_category_is_sent_once_more_as_a_category() {
    for (source, payload) in Asked::cities().payloads(true, &SOURCES) {
        assert_eq!(
            declared(&payload, "customers", "city"),
            declared_as(&[
                ("__kumo_group_city", "string", "categorical"),
                ("city", "string", "-"),
                ("instance_id", "int64", "ID"),
            ]),
            "{source}"
        );
        assert!(
            feature_holds_the_key(&payload, "customers", "city"),
            "{source}"
        );
    }
}

/// An ID's values, here the transactions' link to their customer, are
/// sent once more as an ID feature of the same whole numbers.
///
/// Assumptions:
/// - `transactions.cid` is an integer typed ID, as a link column is.
#[test]
fn an_id_is_sent_once_more_as_an_id() {
    for (source, payload) in Asked::transaction_customers().payloads(true, &SOURCES) {
        assert_eq!(
            declared(&payload, "transactions", "cid"),
            declared_as(&[
                ("__kumo_group_cid", "int64", "ID"),
                ("cid", "int64", "-"),
                ("instance_id", "int64", "ID"),
            ]),
            "{source}"
        );
        assert!(
            feature_holds_the_key(&payload, "transactions", "cid"),
            "{source}"
        );
    }
}

/// A date's values are sent once more as a timestamp feature, and are not
/// the table's time: a cohort is a past example only once one of its
/// customers joined, whatever its date.
///
/// Assumptions:
/// - `customers.cohort` is a timestamp at midnight, typed timestamp;
///   customers are dated by `joined`.
/// - The labels are counted by hand from the shop's transactions: cohort
///   2023-08-01 (customers 1, 2 and 4) 6.0 at 2023-12-02 (transactions 2
///   and 3), 0.0 at 2024-01-01, 16.0 at 2024-01-31 (transaction 5);
///   cohort 2024-01-01 (customer 3, joined 2024-01-16) only at 2024-01-31,
///   32.0 (transaction 6), though its date is not after 2024-01-01; cohort
///   2024-02-01 (customer 5, joined 2024-02-20) at no past date.
#[test]
fn a_date_is_sent_once_more_as_a_date_and_is_not_the_table_s_time() {
    for (source, payload) in Asked::cohorts().payloads(true, &SOURCES) {
        let declared = declared(&payload, "customers", "cohort");
        let feature: Vec<&(String, String, String)> = declared
            .iter()
            .filter(|(name, ..)| *name == "__kumo_group_cohort")
            .collect();
        assert_eq!(feature.len(), 1, "{source}: {declared:?}");
        assert_eq!(feature[0].2, "timestamp", "{source}: {declared:?}");
        assert_eq!(
            declared.len(),
            3,
            "{source}: the key, the feature and the instance id: {declared:?}"
        );
        assert!(
            feature_holds_the_key(&payload, "customers", "cohort"),
            "{source}"
        );
        let labels: Vec<(String, String, f64)> = context_labels(&payload)
            .into_iter()
            .map(|(cohort, day, label)| (cohort.chars().take(10).collect(), day, label))
            .collect();
        assert_eq!(
            labels,
            [
                ("2023-08-01".to_owned(), "2023-12-02".to_owned(), 6.0),
                ("2023-08-01".to_owned(), "2024-01-01".to_owned(), 0.0),
                ("2023-08-01".to_owned(), "2024-01-31".to_owned(), 16.0),
                ("2024-01-01".to_owned(), "2024-01-31".to_owned(), 32.0),
            ],
            "{source}"
        );
    }
}
