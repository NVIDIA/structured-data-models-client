// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A prediction for each group across tables, the customer's question
//! `PREDICT SUM(sales.amount, 0, 30, days) FOR EACH (customers.gender,
//! promotions.promotion_id)`, on frames, DuckDB, SQLite and the minimal
//! non-SQL provider (`sdm_testkit::memory`). Each combination some sale
//! reaches along the parts' paths is a group. The model is sent the table
//! of groups and a membership table, one row for each sale and group it
//! counts for, dated by the sale. A group is labelled by its own sales, is
//! a past example only once its first sale exists, and sees no row dated
//! after its example.

use std::collections::BTreeSet;

use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int64Type};
use arrow_schema::DataType;
use sdm_contract::data::DataRequest;
use sdm_contract::names;
use sdm_host::kit::{Dialect, SqlChoice};
use sdm_testkit::sql_source::SqlSource;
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

use groups::{ANCHOR_NS, DAY_NS};
use sales::{Asked, Run, SPEND, base_labels};

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// A month after the prediction date, 2024-03-31: asked then, the context
/// holds the labels at the prediction date, 2024-03-01.
const A_MONTH_LATER: i64 = ANCHOR_NS + 30 * DAY_NS;

/// The customer's two groups: female customers with promotion 1, male
/// customers with promotion 2.
const BOTH: [(&str, i64); 2] = [("F", 1), ("M", 2)];

fn labelled(rows: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    rows.iter()
        .map(|(group, day, label)| ((*group).to_owned(), (*day).to_owned(), *label))
        .collect()
}

fn texts<const N: usize>(rows: [[&str; N]; 3]) -> Vec<[String; N]> {
    rows.iter().map(|row| row.map(str::to_owned)).collect()
}

/// Each group is labelled by the sales it reaches, at the prediction date
/// and at each past date; a sale with no promotion counts for none.
///
/// Assumptions:
/// - Asked at 2024-03-31, so the context's anchors are 2024-03-01 (the
///   prediction date), 2024-01-31, 2024-01-01 and 2023-12-02; a label sums
///   the sales in the 30 days after its anchor.
/// - Counted by hand: (F, 1) holds sales 1 (10, 2023-11-22), 3 (40,
///   2024-02-20) and 5 (160, 2024-03-11): 0, 0, 40 at the past dates and
///   160 at the prediction date. (M, 2) holds sale 2 (20, 2024-02-10): an
///   example at 2024-03-01 only, labelled 0. Sale 4 (80, 2024-02-25), a
///   female customer's with no promotion, adds to no label.
#[test]
fn each_group_is_labelled_by_the_sales_it_reaches() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 1", "2024-03-01", 160.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
            "{}",
            run.source
        );
    }
}

/// The membership table holds one row for each sale and the group it
/// reaches, dated by the sale; the prediction input of each group holds
/// its own sales' rows up to the prediction date.
///
/// Assumptions:
/// - Asked at 2024-03-01 for both groups.
/// - Counted by hand: (F, 1) reaches sales 1 (10, 2023-11-22) and 3 (40,
///   2024-02-20) by then, sale 5 only later; (M, 2) reaches sale 2 (20,
///   2024-02-10). Each sale reaches one group, so no input holds another
///   group's rows.
#[test]
fn the_membership_rows_hold_each_sale_and_its_group_dated_by_the_sale() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let members: Vec<[String; 5]> = asked
            .read(&run.payload)
            .members("predict")
            .into_iter()
            .map(|(anchor, example, group, amount, day)| [anchor, example, group, amount, day])
            .collect();
        assert_eq!(
            members,
            texts([
                ["2024-03-01", "F 1", "F 1", "10.0", "2023-11-22"],
                ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
                ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
            ]),
            "{}",
            run.source
        );
    }
}

/// A group is a past example only once its first sale exists: (M, 2),
/// whose one sale is on 2024-02-10, is no example at any past date before
/// it.
///
/// Assumptions:
/// - Asked at 2024-03-01: the past dates are 2023-12-02, 2024-01-01 and
///   2024-01-31, all before 2024-02-10; (F, 1)'s first sale is on
///   2023-11-22.
#[test]
fn a_group_is_no_past_example_before_its_first_sale() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let examples: Vec<(String, String)> = asked
            .read(&run.payload)
            .labels()
            .into_iter()
            .map(|(group, day, _)| (group, day))
            .collect();
        assert_eq!(
            examples,
            [
                ("F 1".to_owned(), "2023-12-02".to_owned()),
                ("F 1".to_owned(), "2024-01-01".to_owned()),
                ("F 1".to_owned(), "2024-01-31".to_owned()),
            ],
            "{}",
            run.source
        );
    }
}

/// A sale with no value on a part's path belongs to no group: sale 4, with
/// no promotion, is in no membership row, though the model is sent it as
/// its customer's sale, and the run says its row reaches no entity.
///
/// Assumptions:
/// - Asked at 2024-03-01; sale 4 (80, 2024-02-25) is customer 1's, who is
///   female, and names no promotion.
/// - The report of rows a followed link leaves unlinked names the column,
///   `sales.promotion_id`, and counts one row with no value.
#[test]
fn a_sale_with_no_value_on_a_path_is_in_no_group() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let read = asked.read(&run.payload);
        let counted: BTreeSet<String> = read
            .members("predict")
            .into_iter()
            .map(|(_, _, _, amount, _)| amount)
            .collect();
        let sent: BTreeSet<String> = read
            .sales("predict")
            .into_iter()
            .map(|(_, amount, _)| amount)
            .collect();
        assert!(!counted.contains("80.0"), "{}: {counted:?}", run.source);
        assert!(sent.contains("80.0"), "{}: {sent:?}", run.source);
        let unlinked: Vec<(String, String)> = run
            .warnings
            .iter()
            .filter(|w| w["fields"].get("unmatched").is_some())
            .map(|w| {
                (
                    w["fields"]["source"]["v"].as_str().unwrap_or("").to_owned(),
                    w["fields"]["missing"]["v"].to_string(),
                )
            })
            .collect();
        assert_eq!(
            unlinked,
            [("sales.promotion_id".to_owned(), "\"1\"".to_owned())],
            "{}: {:?}",
            run.source,
            run.warnings
        );
    }
}

/// A sale reaching two groups through the bridge counts once in each, and
/// a group it reaches by two bridge rows counts it once: sale 3 adds 40 to
/// both (F, 1) and (F, 2), and each group's input holds one membership row
/// of it.
///
/// Assumptions:
/// - The parts are the customer's gender and the promotions of the sale
///   through the bridge `sale_promotions`, written as a path.
/// - Counted by hand: sale 1 (10, 2023-11-22) had promotions 1 and 2; sale
///   3 (40, 2024-02-20) promotion 1 twice and promotion 2; sale 2 (20,
///   2024-02-10), a male customer's, promotion 2. In the 30 days after
///   2024-01-31: sale 3 alone of a female customer's.
/// - A group's input also holds the other groups' rows of its own sales,
///   reached through them; only its own rows are counted here.
#[test]
fn a_sale_counts_once_for_each_group_it_reaches() {
    let asked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 2", "2023-12-02", 0.0),
                ("F 2", "2024-01-01", 0.0),
                ("F 2", "2024-01-31", 40.0),
            ]),
            "{}",
            run.source
        );
        let members: Vec<(String, String)> = read
            .members("predict")
            .into_iter()
            .filter(|(_, example, group, _, _)| example == group)
            .map(|(_, _, group, amount, _)| (group, amount))
            .collect();
        assert_eq!(
            members,
            [
                ("F 1", "10.0"),
                ("F 1", "40.0"),
                ("F 2", "10.0"),
                ("F 2", "40.0"),
                ("M 2", "20.0"),
            ]
            .map(|(g, a)| (g.to_owned(), a.to_owned())),
            "{}",
            run.source
        );
    }
}

/// No example's input holds a membership row or a sale dated after the
/// example's date: sale 5, on 2024-03-11, is in the prediction input at
/// 2024-03-31 and in no input of the past example at 2024-03-01.
///
/// Assumptions:
/// - Asked at 2024-03-31: (F, 1) is a past example at 2024-03-01 and
///   predicted at 2024-03-31.
#[test]
fn no_input_holds_a_row_dated_after_its_example() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        for half in ["context", "predict"] {
            for (anchor, _, _, _, day) in read.members(half) {
                assert!(
                    day <= anchor,
                    "{} {half}: member {day} at {anchor}",
                    run.source
                );
            }
            for (anchor, _, day) in read.sales(half) {
                assert!(
                    day <= anchor,
                    "{} {half}: sale {day} at {anchor}",
                    run.source
                );
            }
        }
        let later: Vec<(String, String)> = ["context", "predict"]
            .into_iter()
            .flat_map(|half| read.members(half))
            .filter(|(_, _, _, amount, _)| amount == "160.0")
            .map(|(anchor, example, _, _, _)| (anchor, example))
            .collect();
        assert_eq!(
            later,
            [("2024-03-31".to_owned(), "F 1".to_owned())],
            "{}",
            run.source
        );
    }
}

/// The model is sent the table of groups, keyed by the combination with no
/// semantic type and holding each part as a feature of its column's own
/// types, and the membership table, linked to it and to the sales, its
/// date a timestamp.
///
/// Assumptions:
/// - `customers.gender` is text typed categorical; `promotions.promotion_id`
///   is an integer key, typed ID.
/// - The membership table's key is sent as the payload keys a table: its
///   own on frames, a generated one on a source.
#[test]
fn the_request_sends_the_group_and_membership_tables() {
    let asked = Asked::genders_and_promotions(&BOTH);
    let key = names::folded_key(&["gender".to_owned(), "promotion_id".to_owned()]);
    let declared = |rows: &[(&str, &str, &str)]| -> Vec<(String, String, String)> {
        rows.iter()
            .map(|(n, d, s)| ((*n).to_owned(), (*d).to_owned(), (*s).to_owned()))
            .collect()
    };
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.declared("groups"),
            declared(&[
                ("__kumo_group_gender", "string", "categorical"),
                ("__kumo_group_promotion_id", "int64", "ID"),
                (&key, "string", "-"),
                ("instance_id", "int64", "ID"),
            ]),
            "{}",
            run.source
        );
        let members_key = run.payload["schema"]["related_tables"][names::member_table(&[
            ("customers".to_owned(), "gender".to_owned()),
            ("promotions".to_owned(), "promotion_id".to_owned()),
        ])]["primary_key"][1]
            .clone();
        let members: Vec<(String, String, String)> = read
            .declared("members")
            .into_iter()
            .filter(|(name, ..)| *name != members_key)
            .collect();
        assert_eq!(
            members,
            declared(&[
                ("__kumo_member_group", "string", "ID"),
                ("__kumo_member_row", "int64", "ID"),
                ("instance_id", "int64", "ID"),
                ("sold_at", "timestamp[us]", "timestamp"),
            ]),
            "{}",
            run.source
        );
        let targets: Vec<(String, String)> = read
            .links_from("members")
            .into_iter()
            .map(|(column, table, _)| (column, table))
            .collect();
        assert_eq!(
            targets,
            [
                ("__kumo_member_group".to_owned(), "groups".to_owned()),
                ("__kumo_member_row".to_owned(), "sales".to_owned()),
            ],
            "{}",
            run.source
        );
    }
}

/// The walk from a group takes two hops more than the model's own, one to
/// the membership rows and one to their sales: by default four, so sale 4
/// reaches (F, 1)'s prediction input through its customer, three links
/// beyond the group.
///
/// Assumptions:
/// - The run mode's default is two hops.
/// - Sale 4 (80, 2024-02-25) is in no group; its customer, 1, bought sale
///   1, which (F, 1) holds.
#[test]
fn the_walk_from_a_group_takes_two_hops_more() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let sales: Vec<(String, String, String)> = asked.read(&run.payload).sales("predict");
        assert!(
            sales.contains(&(
                "2024-03-01".to_owned(),
                "80.0".to_owned(),
                "2024-02-25".to_owned()
            )),
            "{}: {sales:?}",
            run.source
        );
    }
}

/// The check of the indexes a source's reads would use asks only of the
/// source's own tables: the membership table the run makes is no table of
/// the database, so its links count among no missing index.
///
/// Assumptions:
/// - The shop's tables declare no index and no unique column: each table's
///   key and each of the sales' two links want one, five reads on three
///   tables, on DuckDB (one column each) and SQLite (each read's first
///   column).
#[test]
fn the_index_check_counts_only_the_source_s_tables() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &["duckdb", "sqlite"]) {
        let missing: Vec<(String, String)> = run
            .warnings
            .iter()
            .filter(|w| w["code"] == "MISSING_INDICES")
            .map(|w| {
                (
                    w["fields"]["indices"]["v"].as_str().unwrap().to_owned(),
                    w["fields"]["tables"]["v"].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(
            missing,
            [("5".to_owned(), "3".to_owned())],
            "{}: {:?}",
            run.source,
            run.warnings
        );
    }
}

/// More groups asked than `max_groups` allows are refused with the reason
/// `too_many_combinations`, naming the group, the groups and the limit.
///
/// Assumptions:
/// - Both groups asked, `max_groups` 1.
/// - A source's run records a refusal's text fields only: the numbers are
///   read on frames.
#[test]
fn more_groups_than_max_groups_allows_are_refused() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for (source, reason, fields) in asked.refusals(&SOURCES, Some("1")) {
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
                [&fields["groups"], &fields["limit"]],
                [&json!("2"), &json!("1")],
                "{source}: {fields}"
            );
        }
    }
}

/// A combination no sale reaches is refused as absent, with the reason
/// `unknown_value`, naming the group, though each of its values is held:
/// no female customer's sale had promotion 2.
///
/// Assumptions:
/// - (F, 2) asked beside (F, 1).
#[test]
fn a_combination_no_sale_reaches_is_refused_as_absent() {
    let asked = Asked::genders_and_promotions(&[("F", 1), ("F", 2)]);
    for (source, reason, fields) in asked.refusals(&SOURCES, None) {
        assert_eq!(
            reason.as_deref(),
            Some("unknown_value"),
            "{source}: {fields}"
        );
        assert_eq!(
            fields["column"],
            json!("(customers.gender, promotions.promotion_id)"),
            "{source}: {fields}"
        );
    }
}

/// The entity filter reads a part on the group itself: `WHERE
/// customers.gender = 'F'` keeps the female group's examples and leaves
/// out (M, 2)'s.
///
/// Assumptions:
/// - Asked at 2024-03-31: unfiltered, (M, 2) is an example at 2024-03-01
///   ([`each_group_is_labelled_by_the_sales_it_reaches`]).
#[test]
fn the_entity_filter_reads_a_part_on_the_group() {
    let asked = Asked::filtered("customers.gender = 'F'", &BOTH);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-01-31", 40.0),
                ("F 1", "2024-03-01", 160.0),
            ]),
            "{}",
            run.source
        );
    }
}

/// An aggregation in the entity filter counts each group's own sales, as
/// the target does: `COUNT(sales.*, -60, 0, days) > 0` keeps an example
/// only where its group had a sale in the 60 days up to its date.
///
/// Assumptions:
/// - Asked at 2024-03-31. Counted by hand: (F, 1)'s sales are on
///   2023-11-22, 2024-02-20 and 2024-03-11, so it had a sale in the 60 days
///   up to 2023-12-02, 2024-01-01 and 2024-03-01, none up to 2024-01-31;
///   (M, 2)'s one sale, on 2024-02-10, is in the 60 days up to 2024-03-01.
#[test]
fn an_aggregation_in_the_entity_filter_counts_each_group_s_sales() {
    let asked = Asked::filtered("COUNT(sales.*, -60, 0, days) > 0", &BOTH);
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F 1", "2023-12-02", 0.0),
                ("F 1", "2024-01-01", 0.0),
                ("F 1", "2024-03-01", 160.0),
                ("M 2", "2024-03-01", 0.0),
            ]),
            "{}",
            run.source
        );
    }
}

/// One part written with its path is a group of its plain values: each
/// gender's ID is the gender itself, and a sale with no promotion counts
/// for its customer's gender.
///
/// Assumptions:
/// - Asked at 2024-03-01 for `F` and `M`.
/// - Counted by hand: female customers' sales in the 30 days after
///   2024-01-31 are 3 (40) and 4 (80); `M`'s first sale is on 2024-02-10.
#[test]
fn one_part_written_with_its_path_is_a_group_of_its_values() {
    let asked = Asked::genders(&["F", "M"]);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.entities("predict"),
            [json!("F"), json!("M")],
            "{}",
            run.source
        );
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F", "2023-12-02", 0.0),
                ("F", "2024-01-01", 0.0),
                ("F", "2024-01-31", 120.0),
            ]),
            "{}",
            run.source
        );
    }
}

/// The labels operation at an anchor gives each group as a tuple of its
/// parts in the order the query writes them, with its label.
///
/// Assumptions:
/// - On frames, at the prediction date 2024-03-01: (F, 1) is labelled by
///   sale 5 (160, 2024-03-11), (M, 2) by none.
/// - The parts written in the other order give the same groups, swapped.
#[test]
fn the_labels_at_an_anchor_give_each_group_as_a_tuple_in_the_order_written() {
    for (written, names, expected) in [
        (
            "(customers.gender, promotions.promotion_id)",
            ["gender", "promotion_id"],
            [("F 1", 160.0), ("M 2", 0.0)],
        ),
        (
            "(promotions.promotion_id, customers.gender)",
            ["promotion_id", "gender"],
            [("1 F", 160.0), ("2 M", 0.0)],
        ),
    ] {
        let rows = sales::labels(&format!("{SPEND} FOR EACH {written}"), false, ANCHOR_NS);
        let tuples = rows.column(0).as_struct();
        let fields: Vec<&str> = tuples.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(fields, names, "{written}");
        let part = |at: usize, row: usize| {
            let column = tuples.column(at);
            match column.data_type() {
                DataType::Int64 => column.as_primitive::<Int64Type>().value(row).to_string(),
                _ => column.as_string::<i32>().value(row).to_owned(),
            }
        };
        let labels = rows.column(2);
        let mut found: Vec<(String, f64)> = (0..rows.num_rows())
            .map(|row| {
                let label = match labels.data_type() {
                    DataType::Float32 => f64::from(labels.as_primitive::<Float32Type>().value(row)),
                    _ => labels.as_primitive::<Float64Type>().value(row),
                };
                assert!(labels.is_valid(row), "{written}");
                (format!("{} {}", part(0, row), part(1, row)), label)
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(found, expected.map(|(g, l)| (g.to_owned(), l)), "{written}");
    }
}

/// A source serving membership relations leaves the membership rows with
/// itself: DuckDB and SQLite are sent no scan of the relation but SQLite's
/// one probe of a stored date (a scan of one row), every other read of it
/// seeded, and never a scan of the sales' keys or a part's values, which a
/// run building the rows in memory reads; the memory provider, which reads
/// no membership relation, is sent none and scans them.
///
/// Assumptions:
/// - DuckDB and SQLite declare `group_member_reads`, and count every key
///   once; the memory provider declares neither membership capability.
/// - Only building the rows scans `sales.sale_id` beside other columns,
///   `customers.gender` or `sale_promotions.promotion_id`; SQLite's other
///   scans read dates, and one link column each, counted for unlinked rows.
#[test]
fn a_source_reading_membership_relations_builds_the_group_s_rows() {
    let built_here = |requests: &[(String, String, bool, Vec<String>)]| {
        requests.iter().any(|(kind, table, _, columns)| {
            let reads = |column: &str| columns.iter().any(|c| c == column);
            kind == "scan"
                && match table.as_str() {
                    "sales" => reads("sale_id") && columns.len() > 1,
                    "customers" => reads("gender"),
                    "sale_promotions" => reads("promotion_id"),
                    _ => false,
                }
        })
    };
    let shops = [
        Asked::genders_and_promotions(&BOTH),
        Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]),
    ];
    for asked in &shops {
        for run in asked.runs(ANCHOR_NS, &["duckdb", "sqlite", "memory"]) {
            let requests = run.requests();
            let unseeded: Vec<&serde_json::Value> = run
                .fetches
                .iter()
                .map(|fetch| &fetch["request"])
                .filter(|request| {
                    !request["table"]["membership"].is_null()
                        && request["seeds"].is_null()
                        && request["limit"] != json!(1)
                })
                .collect();
            let served = run.source != "memory";
            assert_eq!(
                (unseeded.len(), built_here(&requests)),
                (0, !served),
                "{} {}: {requests:?}",
                run.source,
                asked.query
            );
            let seeded = run
                .fetches
                .iter()
                .filter(|fetch| {
                    !fetch["request"]["table"]["membership"].is_null()
                        && !fetch["request"]["seeds"].is_null()
                })
                .count();
            assert_eq!(seeded > 0, served, "{} {}", run.source, asked.query);
        }
    }
}

/// The labels read a group's membership rows only within the widest
/// window of the group's examples: on a source, the label read of the
/// sales is seeded with the sales those windows can hold, not with every
/// sale of each labelled group.
///
/// Assumptions:
/// - Asked at 2024-03-31 on both shops, so the context's anchors are
///   2023-12-02, 2024-01-01, 2024-01-31 and 2024-03-01; a label sums the 30
///   days after its anchor.
/// - Counted by hand: (F, 1), and (F, 2) on the bridge shop, are examples
///   at all four anchors. Their widest window, 2023-12-02 to 2024-03-31,
///   holds sales 3 (2024-02-20) and 5 (2024-03-11), not sale 1
///   (2023-11-22). (M, 2) is an example at 2024-03-01 only; its one sale,
///   2 (2024-02-10), is before that window. So each label read is seeded
///   with 2 sales, where reading every membership row seeds 4.
/// - The membership rows are held in memory, so the source sees only the
///   label read of the sales. Frames and the memory provider record no
///   seeds; the core's own test shows the bound on frames.
#[test]
fn the_label_read_is_seeded_only_with_the_sales_in_the_examples_widest_window() {
    let shops = [
        Asked::genders_and_promotions(&BOTH),
        Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]),
    ];
    for asked in &shops {
        for run in asked.runs(A_MONTH_LATER, &["duckdb", "sqlite"]) {
            let seeds = run.windowed_seeds("sales");
            assert!(
                !seeds.is_empty() && seeds.iter().all(|&keys| keys == 2),
                "{} {}: {seeds:?}",
                run.source,
                asked.query
            );
        }
    }
}

/// A source reading every read of a membership relation groups it into
/// the group's table itself: one `scan` of the grouping, each group with
/// how many membership rows it has and the earliest of their dates; the
/// memory provider, reading none, sends none.
///
/// Assumptions:
/// - DuckDB and SQLite declare `group_member_reads`; the memory provider
///   does not.
/// - The groups of two parts, on the shop and through the bridge, and of
///   one part, written with its path.
#[test]
fn a_source_groups_the_membership_relation_into_the_group_s_table() {
    let shops = [
        Asked::genders_and_promotions(&BOTH),
        Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]),
        Asked::genders(&["F", "M"]),
    ];
    for asked in &shops {
        let parts: Vec<&str> = if asked.query.contains("promotion_id") {
            vec!["gender", "promotion_id"]
        } else {
            vec!["gender"]
        };
        let mut read: Vec<String> = parts.iter().map(|p| (*p).to_owned()).collect();
        read.extend(["__kumo_rows".to_owned(), "__kumo_first".to_owned()]);
        for run in asked.runs(ANCHOR_NS, &["duckdb", "sqlite", "memory"]) {
            let expected = match run.source {
                "memory" => vec![],
                _ => vec![read.clone()],
            };
            assert_eq!(run.groupings(), expected, "{} {}", run.source, asked.query);
        }
    }
}

/// Both routes give the same rows: on the bridge shop, whose sale 4 has no
/// promotion, the sources that build the group's rows (DuckDB, SQLite)
/// send the same groups, membership rows, sales and labels as the runs
/// that build them in memory (frames, the memory provider), row by row,
/// and say the same of the parts.
///
/// Assumptions:
/// - Asked at 2024-03-31, so sale 5 is in the inputs too.
/// - Frames build the rows in memory, as the memory provider does.
#[test]
fn both_routes_give_the_same_rows_row_by_row() {
    let asked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    type Rows = (
        Vec<(String, String, f64)>,
        Vec<Vec<(String, String)>>,
        Vec<Vec<(String, String, String, String, String)>>,
        Vec<Vec<(String, String, String)>>,
        BTreeSet<String>,
    );
    let rows = |run: &Run| -> Rows {
        let read = asked.read(&run.payload);
        let halves = ["context", "predict"];
        let said = run
            .warnings
            .iter()
            .filter(|w| w["code"] == "VALUE_ENTITY" || w["code"] == "UNLINKED_ROWS")
            .map(|w| w.to_string())
            .collect();
        (
            read.labels(),
            halves.iter().map(|h| read.groups(h)).collect(),
            halves.iter().map(|h| read.members(h)).collect(),
            halves.iter().map(|h| read.sales(h)).collect(),
            said,
        )
    };
    let runs = asked.runs(A_MONTH_LATER, &SOURCES);
    let expected = rows(&runs[0]);
    assert!(!expected.2[1].is_empty(), "no membership row sent");
    for run in &runs[1..] {
        assert_eq!(
            rows(run),
            expected,
            "{} against {}",
            run.source,
            runs[0].source
        );
    }
}

/// The membership rows of the customer's two groups at 2024-03-31, as
/// [`sales::Read::members`] gives them: each past example's own sales up to
/// its date.
fn base_members() -> Vec<(String, String, String, String, String)> {
    [
        ["2023-12-02", "F 1", "F 1", "10.0", "2023-11-22"],
        ["2024-01-01", "F 1", "F 1", "10.0", "2023-11-22"],
        ["2024-01-31", "F 1", "F 1", "10.0", "2023-11-22"],
        ["2024-03-01", "F 1", "F 1", "10.0", "2023-11-22"],
        ["2024-03-01", "F 1", "F 1", "40.0", "2024-02-20"],
        ["2024-03-01", "M 2", "M 2", "20.0", "2024-02-10"],
    ]
    .into_iter()
    .map(|[a, b, c, d, e]| {
        let text = |s: &str| s.to_owned();
        (text(a), text(b), text(c), text(d), text(e))
    })
    .collect()
}

/// A sale with no date makes no membership row on any route, as frames
/// leave an undated row of a dated table out: (M, 2), whose one sale is
/// undated, is refused as absent.
///
/// Assumptions:
/// - Sale 2, the only sale of (M, 2), holds no day; both groups asked.
#[test]
fn a_sale_with_no_date_makes_no_membership_row() {
    let asked = Asked::genders_and_promotions(&BOTH).undated(2);
    for (source, reason, fields) in asked.refusals(&SOURCES, None) {
        assert_eq!(
            reason.as_deref(),
            Some("unknown_value"),
            "{source}: {fields}"
        );
    }
}

/// A sale key held by two rows makes one membership row for each group,
/// from the first row, on every route: sale 3's second row (999, dated
/// 2024-01-21) makes none, and no example's input holds a membership row
/// naming no sale.
///
/// Assumptions:
/// - Sale 3 repeated after the other sales, keys left unchecked; asked at
///   2024-03-31.
/// - Counted by hand: the membership rows are those of the shop without
///   the repeat ([`base_members`]).
#[test]
fn a_repeated_sale_key_makes_one_membership_row_from_its_first_row() {
    let asked =
        Asked::genders_and_promotions(&BOTH).with_row((Some(3), 3, Some(1), 999.0, Some(-40)));
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(read.members("context"), base_members(), "{}", run.source);
    }
}

/// A sale whose link names no customer, and a sale with no key, are in no
/// group: the labels and membership rows are the shop's own, on every
/// route.
///
/// Assumptions:
/// - Sale 6 (500, 2024-02-15) of customer 9, who does not exist, and a sale
///   with no key (700, 2024-02-15) of customer 3, both of promotion 1.
#[test]
fn a_sale_linking_no_customer_or_with_no_key_is_in_no_group() {
    let asked = Asked::genders_and_promotions(&BOTH)
        .with_row((Some(6), 9, Some(1), 500.0, Some(-15)))
        .with_row((None, 3, Some(1), 700.0, Some(-15)));
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(read.labels(), base_labels(), "{}", run.source);
        assert_eq!(read.members("context"), base_members(), "{}", run.source);
    }
}

/// A table on a part's path dated after a sale plays no part in the labels
/// or in the membership rows' dates: promotion 1 started on 2024-02-25,
/// after its sales 1 and 3, and (F, 1) is still an example from sale 1's
/// day.
///
/// Assumptions:
/// - The dated shop: promotions dated by their start; the window names the
///   day sold, as sales have two dates.
#[test]
fn a_path_table_dated_after_a_sale_plays_no_part() {
    let mut asked = Asked::genders_and_promotions(&BOTH).started_on(1, -5);
    asked.query = "PREDICT SUM(sales.amount, 0, 30, days ON sales.sold_at) FOR EACH \
                   (customers.gender, promotions.promotion_id)"
        .into();
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        let read = asked.read(&run.payload);
        assert_eq!(read.labels(), base_labels(), "{}", run.source);
        assert_eq!(read.members("context"), base_members(), "{}", run.source);
    }
}

/// An exact label of a group of one part is totalled by the source in one
/// statement through the membership relation; the labels are the same on
/// every route.
///
/// Assumptions:
/// - Each gender's sales counted in the 30 days after each anchor, asked at
///   2024-03-31: sales 1, 3, 4 and 5 are female customers', sale 2 a male
///   customer's.
/// - Counted by hand: F 0, 0, 2 (sales 3 and 4), 1 (sale 5); M 0 at
///   2024-03-01, its one sale on 2024-02-10.
/// - DuckDB reads join paths in one statement; SQLite and the memory
///   provider declare no such reads, and frames read none.
#[test]
fn an_exact_label_of_one_part_is_totalled_through_the_membership_relation() {
    let mut asked = Asked::genders(&["F", "M"]);
    asked.query = "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH sales.customer_id -> \
                   customers.customer_id -> customers.gender"
        .into();
    for run in asked.runs(A_MONTH_LATER, &SOURCES) {
        assert_eq!(
            asked.read(&run.payload).labels(),
            labelled(&[
                ("F", "2023-12-02", 0.0),
                ("F", "2024-01-01", 0.0),
                ("F", "2024-01-31", 2.0),
                ("F", "2024-03-01", 1.0),
                ("M", "2024-03-01", 0.0),
            ]),
            "{}",
            run.source
        );
        let totalled = run.fetches.iter().any(|fetch| {
            fetch["request"]["request"] == "path_totals"
                && fetch["request"]["path"]["hops"]
                    .as_array()
                    .is_some_and(|hops| {
                        hops.iter().any(|hop| !hop["table"]["membership"].is_null())
                    })
        });
        assert_eq!(totalled, run.source == "duckdb", "{}", run.source);
    }
}

/// The served route returns membership rows by its seeds alone: with 3,000
/// more sales of (F, 1), each after every example's window and input,
/// DuckDB and SQLite return at most 2 membership rows for each seed and 2
/// for each read with none (the grouping, SQLite's one-row probe), far below
/// the 3,005 sales; the memory provider, building the rows itself, scans
/// every sale.
///
/// Assumptions:
/// - Asked at 2024-03-01; the added sales are of customer 3 and promotion
///   1, dated 2024-04-10, so they make membership rows that no read seeded
///   by an example returns.
/// - Counted by hand: a group holds at most 2 sales up to 2024-03-01 ((F,
///   1): sales 1 and 3), a sale at most 1 group, and there are 2 groups.
#[test]
fn the_served_route_returns_membership_rows_bounded_by_its_seeds() {
    let mut asked = Asked::genders_and_promotions(&BOTH);
    for sale in 100..3100 {
        asked = asked.with_row((Some(sale), 3, Some(1), 1.0, Some(40)));
    }
    for run in asked.runs(ANCHOR_NS, &["duckdb", "sqlite", "memory"]) {
        match run.membership_reads() {
            Some((rows, seeds, unseeded)) => {
                assert!(
                    rows <= 2 * seeds + 2 * unseeded && rows < 100,
                    "{}: {rows} rows, {seeds} seeds, {unseeded} unseeded",
                    run.source
                );
                assert!(seeds > 0, "{}", run.source);
            }
            None => assert!(
                run.requests()
                    .iter()
                    .any(|(kind, table, _, columns)| kind == "scan"
                        && table == "sales"
                        && columns.iter().any(|c| c == "sale_id")
                        && columns.len() > 1),
                "{}",
                run.source
            ),
        }
    }
}

/// A warehouse a read is planned for, given its namespace, as a source
/// given its schema is: its dialect, the namespace's parts and the quote its
/// identifiers are written in.
struct Warehouse {
    dialect: &'static str,
    namespace: &'static [&'static str],
    quote: char,
}

impl Warehouse {
    /// Postgres given the schema `shop`, Snowflake `DB.SHOP` and Databricks
    /// `cat.shop`.
    const ALL: [Warehouse; 3] = [
        Warehouse {
            dialect: "postgres",
            namespace: &["shop"],
            quote: '"',
        },
        Warehouse {
            dialect: "snowflake",
            namespace: &["DB", "SHOP"],
            quote: '"',
        },
        Warehouse {
            dialect: "databricks",
            namespace: &["cat", "shop"],
            quote: '`',
        },
    ];

    /// `name` as the warehouse quotes it.
    fn quoted(&self, name: &str) -> String {
        format!("{q}{name}{q}", q = self.quote)
    }

    /// The namespace's parts, quoted, each followed by a dot.
    fn under(&self) -> String {
        self.namespace
            .iter()
            .map(|p| self.quoted(p) + ".")
            .collect()
    }

    /// Each of `tables` that `text` names outside the namespace.
    fn outside<'t>(&self, text: &str, tables: &[&'t str]) -> Vec<&'t str> {
        let under = self.under();
        tables
            .iter()
            .copied()
            .filter(|table| {
                let table = self.quoted(table);
                text.matches(&table).count() != text.matches(&format!("{under}{table}")).count()
            })
            .collect()
    }

    /// The text of the statements `read` is planned as, or the refusal's
    /// message.
    fn planned(&self, read: &DataRequest) -> Result<String, String> {
        let source = SqlSource::new(SqlChoice {
            timestamp_encoding: None,
            dialect: Dialect::new(self.dialect),
            namespace: self
                .namespace
                .iter()
                .map(|p| Some((*p).to_owned()))
                .collect(),
            view: None,
        })
        .unwrap();
        source
            .plan(read)
            .map(|plan| plan.statements.iter().map(|s| s.text.clone()).collect())
            .map_err(|error| error.message)
    }
}

/// The reads of a group's membership relation DuckDB is sent for `asked`
/// at `anchor_ns`: the grouping, the seeded reads and the join path, each
/// naming the shop's tables by one part, as a schema read from a source
/// names them. DuckDB declares every capability of the served route and of
/// join paths, as the three warehouses do.
fn membership_reads(asked: &Asked, anchor_ns: i64) -> Vec<DataRequest> {
    asked
        .runs(anchor_ns, &["duckdb"])
        .iter()
        .flat_map(|run| &run.fetches)
        .filter(|fetch| fetch["request"].to_string().contains("\"membership\""))
        .map(|fetch| serde_json::from_value(fetch["request"].clone()).unwrap())
        .collect()
}

/// Every read of a group's membership relation that the served route sends
/// plans for Postgres, Snowflake and Databricks given their namespace, and
/// names each table of the shop only under it, inside the grouping and the
/// join path too. On Postgres no seed is typed by a subquery: the join
/// path's seeds, genders, are typed by a customer's row.
///
/// Assumptions:
/// - The reads are DuckDB's ([`membership_reads`]), for the two parts and
///   for the exact count of one part.
/// - The warehouses are given their namespaces ([`Warehouse::ALL`]).
#[test]
fn every_read_of_the_served_route_names_the_shop_s_tables_under_the_namespace_given() {
    let mut counted = Asked::genders(&["F", "M"]);
    counted.query = "PREDICT COUNT(sales.*, 0, 30, days) FOR EACH sales.customer_id -> \
                     customers.customer_id -> customers.gender"
        .into();
    let mut reads = membership_reads(&Asked::genders_and_promotions(&BOTH), A_MONTH_LATER);
    reads.extend(membership_reads(&counted, A_MONTH_LATER));
    let kinds: BTreeSet<&str> = reads.iter().map(DataRequest::name).collect();
    assert_eq!(
        kinds,
        BTreeSet::from(["neighbors", "path_totals", "scan"]),
        "the grouping, the seeded reads and the join path"
    );
    let mut wrong: Vec<String> = Vec::new();
    for warehouse in &Warehouse::ALL {
        let (dialect, under) = (warehouse.dialect, warehouse.under());
        for read in &reads {
            let at = format!("{dialect} {}", read.name());
            let text = match warehouse.planned(read) {
                Ok(text) => text,
                Err(message) => {
                    wrong.push(format!("{at}: refused, {message}"));
                    continue;
                }
            };
            if !text.contains(&format!("{under}{}", warehouse.quoted("sales"))) {
                wrong.push(format!("{at}: reads no sale under {under}"));
            }
            for table in warehouse.outside(&text, &["sales", "customers", "promotions"]) {
                wrong.push(format!(
                    "{at}: names {} outside {under}",
                    warehouse.quoted(table)
                ));
            }
            if dialect == "postgres" && text.contains("ROW(t.*)::(") {
                wrong.push(format!("{at}: types a seed by a subquery"));
            }
            // The join path's seeds are genders, typed by a customer's row.
            if dialect == "postgres"
                && read.name() == "path_totals"
                && !text.contains("jsonb_build_object('gender', ")
            {
                wrong.push(format!("{at}: types its seeds by no customer's gender"));
            }
        }
    }
    let wrong: BTreeSet<String> = wrong.into_iter().collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A group whose summed table has no date of its own, counted `ON` a date
/// read through its link, has its membership rows read by seeds on
/// Postgres, Snowflake and Databricks, each table, the linked one too,
/// named under the namespace; on Postgres each bound of such a read is read
/// as a time, never put in the summed table's row, which holds no column of
/// that date.
///
/// Assumptions:
/// - The bridge shop's question of
///   `on_a_linked_date_counts_a_summed_table_with_no_date_of_its_own`:
///   `sale_promotions` counted `ON sales.sold_at`, asked at 2024-03-31.
/// - The reads are DuckDB's ([`membership_reads`]); the warehouses are given
///   their namespaces ([`Warehouse::ALL`]).
#[test]
fn a_linked_date_bounds_the_seeded_membership_reads_on_every_warehouse() {
    let mut asked = Asked::genders_and_bridged_promotions(&[("F", 1), ("F", 2), ("M", 2)]);
    asked.query = "PREDICT COUNT(sale_promotions.*, 0, 30, days ON sales.sold_at) FOR EACH \
                   (sale_promotions.sale_id -> sales.sale_id -> sales.customer_id -> \
                   customers.customer_id -> customers.gender, sale_promotions.promotion_id)"
        .into();
    let reads = membership_reads(&asked, A_MONTH_LATER);
    let bounded: Vec<&DataRequest> = reads
        .iter()
        .filter(|read| {
            matches!(
                read,
                DataRequest::Neighbors {
                    window: Some(_),
                    ..
                }
            )
        })
        .collect();
    assert!(!bounded.is_empty(), "no seeded read is bounded by the date");
    let mut wrong: BTreeSet<String> = BTreeSet::new();
    for warehouse in &Warehouse::ALL {
        for read in &reads {
            let at = format!("{} {}", warehouse.dialect, read.name());
            let text = match warehouse.planned(read) {
                Ok(text) => text,
                Err(message) => {
                    wrong.insert(format!("{at}: refused, {message}"));
                    continue;
                }
            };
            for table in warehouse.outside(&text, &["sale_promotions", "sales", "customers"]) {
                wrong.insert(format!("{at}: names {table} outside its namespace"));
            }
            // No table holds a column the core names.
            if text.contains("jsonb_build_object('__kumo") {
                wrong.insert(format!("{at}: puts the linked date in a table's row"));
            }
        }
    }
    for read in bounded {
        let DataRequest::Neighbors {
            window: Some(window),
            ..
        } = read
        else {
            continue;
        };
        let text = Warehouse::ALL[0].planned(read).unwrap_or_default();
        for bound in window.lower.iter().chain(&window.upper) {
            if !text.contains(&format!(")::timestamp AS \"{}\"", bound.seed_column)) {
                wrong.insert(format!(
                    "postgres neighbors: reads the bound {} as no time",
                    bound.seed_column
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Every route: frames and the memory provider build the membership rows;
/// DuckDB, SQLite and the memory provider answering the group in full serve
/// them.
const ROUTES: [&str; 5] = ["frames", "duckdb", "sqlite", "memory", "memory_full"];

/// A neighbor bound written as an expression, `num_neighbors=["1+1"]`, is
/// refused on every route: a source serving the membership rows refuses
/// it as the in-memory fallback refuses it where the run builds them, so
/// the caller's text is never written into a statement reading them.
///
/// Assumptions:
/// - The customer's question, asked at 2024-03-01 for (F, 1) and (M, 2);
///   the walk's one hop reads the membership rows of each group.
/// - Frames refuse an expression by their own rule.
#[test]
fn a_neighbor_bound_written_as_an_expression_is_refused_on_every_route() {
    let asked = Asked::genders_and_promotions(&BOTH).with_neighbors(r#"["1+1"]"#);
    for (source, reason, fields) in asked.refusals(&ROUTES, None) {
        let expected = match source {
            "frames" => json!({"operation": "materialize", "rule": "frame_neighbor_expression"}),
            _ => json!({"field": "per_seed", "request": "neighbors", "rule": "fallback"}),
        };
        assert_eq!((reason, fields), (None, expected), "{source}");
    }
}

/// A negative neighbor bound, `num_neighbors=[-1]`, keeps no membership
/// row on any source, as the in-memory fallback keeps none where the run
/// builds them; SQLite's `LIMIT -1`, which keeps every row, is not written
/// for them.
///
/// Assumptions:
/// - The customer's question, asked at 2024-03-01 for (F, 1) and (M, 2);
///   the walk's one hop reads the membership rows of each group.
/// - Frames read -1 as every neighbor, as their sampler does, and are left
///   out.
#[test]
fn a_negative_neighbor_bound_keeps_no_membership_row_on_any_source() {
    let asked = Asked::genders_and_promotions(&BOTH).with_neighbors("[-1]");
    for run in asked.runs(ANCHOR_NS, &["duckdb", "sqlite", "memory", "memory_full"]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            (read.member_count("context"), read.member_count("predict")),
            (0, 0),
            "{}",
            run.source
        );
    }
}

/// A part of floats holding -0.0 and 0.0 names one group, written 0.0, on
/// every route: the same group rows, labels and membership rows.
///
/// Assumptions:
/// - Sale 6 (customer 1, F, -0.0) sold 2023-12-17 and sale 7 (customer 3,
///   F, 0.0) sold 2024-02-10 are added; `sales.amount` is declared
///   categorical, so its values name groups.
/// - Asked at 2024-03-01 for (F, 0.0), counting sales in the 30 days
///   after each date; the context's dates are 2023-12-02, 2024-01-01 and
///   2024-01-31.
/// - Counted by hand: (F, 0.0) is an example from its first sale, sale 6,
///   so at 2024-01-01 (no sale: 0) and 2024-01-31 (sale 7: 1); (F, 10.0),
///   sale 1's, at each date (0). The prediction's rows hold sales 6
///   and 7.
/// - SQLite stores -0.0 as 0.0, and the case loader refuses the row, so
///   SQLite is left out.
#[test]
fn a_float_part_holding_minus_zero_and_zero_is_one_group_on_every_route() {
    let asked = Asked::genders_and_amounts(&[("F", 0.0)])
        .with_row((Some(6), 1, Some(1), -0.0, Some(-75)))
        .with_row((Some(7), 3, Some(1), 0.0, Some(-20)));
    for run in asked.runs(ANCHOR_NS, &["frames", "duckdb", "memory", "memory_full"]) {
        let read = asked.read(&run.payload);
        assert_eq!(
            read.labels(),
            labelled(&[
                ("F 0.0", "2024-01-01", 0.0),
                ("F 0.0", "2024-01-31", 1.0),
                ("F 10.0", "2023-12-02", 0.0),
                ("F 10.0", "2024-01-01", 0.0),
                ("F 10.0", "2024-01-31", 0.0),
            ]),
            "{}",
            run.source
        );
        assert_eq!(
            read.groups("predict"),
            vec![("2024-03-01".to_owned(), "F 0.0".to_owned())],
            "{}",
            run.source
        );
        assert_eq!(
            read.member_days("predict"),
            vec![
                (
                    "2024-03-01".to_owned(),
                    "F 0.0".to_owned(),
                    "2023-12-17".to_owned()
                ),
                (
                    "2024-03-01".to_owned(),
                    "F 0.0".to_owned(),
                    "2024-02-10".to_owned()
                ),
            ],
            "{}",
            run.source
        );
    }
}
