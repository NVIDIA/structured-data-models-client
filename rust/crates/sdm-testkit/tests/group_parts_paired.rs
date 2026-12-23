// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A group across tables whose parts are read on one row of a table both
//! of their paths reach: `FOR EACH (sales.sale_id -> sale_promotions.sale_id
//! -> sale_promotions.promotion_id, sales.sale_id -> sale_promotions.sale_id
//! -> sale_promotions.channel)` pairs the promotion of each bridge row with
//! the channel of that same row, never with another row's, on frames,
//! DuckDB, which builds the membership rows itself, SQLite and the minimal
//! non-SQL provider (`sdm_testkit::memory`). A sale counts once for each
//! pair its bridge rows hold; a bridge row missing a part puts its own pair
//! in no group.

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

use groups::ANCHOR_NS;
use sales::Asked;

/// Every source a group is asked on.
const SOURCES: [&str; 4] = ["frames", "duckdb", "sqlite", "memory"];

/// Context examples, as `(group, anchor's day, label)`.
type Labels = Vec<(String, String, f64)>;

fn labelled(rows: &[(&str, &str, f64)]) -> Labels {
    rows.iter()
        .map(|(group, day, label)| ((*group).to_owned(), (*day).to_owned(), *label))
        .collect()
}

/// The context examples of the pairs `(promotion, channel)`, written as
/// `promotion` names them, worked out by hand from the bridge
/// ([`sales::CHANNELS`]): sale 1 holds (1, web) and (2, app); sale 2 (2,
/// web); sale 3 (1, app), (2, web) and (1, web); sale 5 (1, app). A pair is
/// an example from its first sale on: (1, web) and (2, app) from sale 1 on
/// 2023-11-22, so at 2023-12-02, 2024-01-01 and 2024-01-31; (2, web) and
/// (1, app) first on 2024-02-10 and 2024-02-20, after every past date.
/// Labelled by the pair's sales in the 30 days after: (1, web) 40.0 at
/// 2024-01-31 (sale 3), else 0.0; (2, app) 0.0 at each.
fn paired_labels(promotion: [&str; 2]) -> Labels {
    let (one, two) = (
        format!("{} web", promotion[0]),
        format!("{} app", promotion[1]),
    );
    labelled(&[
        (&one, "2023-12-02", 0.0),
        (&one, "2024-01-01", 0.0),
        (&one, "2024-01-31", 40.0),
        (&two, "2023-12-02", 0.0),
        (&two, "2024-01-01", 0.0),
        (&two, "2024-01-31", 0.0),
    ])
}

/// The context examples of `asked` on every source, by source; DuckDB
/// reading the membership relation it builds itself.
fn labels_everywhere(asked: &Asked) -> Vec<(&'static str, Labels)> {
    asked
        .runs(ANCHOR_NS, &SOURCES)
        .into_iter()
        .map(|run| {
            if run.source == "duckdb" {
                assert!(
                    run.requests()
                        .iter()
                        .any(|(_, _, membership, _)| *membership),
                    "duckdb read no membership relation: {:?}",
                    run.fetches
                );
            }
            (run.source, asked.read(&run.payload).labels())
        })
        .collect()
}

/// Each promotion is paired with the channel of its own bridge row: two
/// pairs are past examples, (1, web) and (2, app), not the four every
/// promotion with every channel of a sale would make.
///
/// Assumptions:
/// - Both parts are written along the bridge, so both read the same bridge
///   rows; sale 1's are (1, web) and (2, app).
/// - Each label is counted by hand ([`paired_labels`]).
#[test]
fn each_promotion_is_paired_with_the_channel_of_its_own_bridge_row() {
    let asked = Asked::promotions_and_channels(1, "web");
    for (source, labels) in labels_everywhere(&asked) {
        assert_eq!(labels, paired_labels(["1", "2"]), "{source}");
    }
}

/// A promotion's name, read one step past the bridge row, is paired with
/// the channel of that same bridge row.
///
/// Assumptions:
/// - Promotion 1 is named spring and 2 summer; the name's path shares the
///   bridge step with the channel's, then goes on to the promotion.
/// - Each label is counted by hand ([`paired_labels`]).
#[test]
fn a_promotion_s_name_is_paired_with_the_channel_of_its_bridge_row() {
    let asked = Asked::names_and_channels("spring", "web");
    for (source, labels) in labels_everywhere(&asked) {
        assert_eq!(labels, paired_labels(["spring", "summer"]), "{source}");
    }
}

/// A bridge row with no channel puts its own pair in no group: its
/// promotion is not paired with another row's channel.
///
/// Assumptions:
/// - Bridge row 8 holds sale 2's promotion 1 with no channel; sale 2's one
///   other row is (2, web). Paired with that row's channel, sale 2 would
///   join (1, web) and its label at 2024-01-31 would be 60.0.
/// - Each label is counted by hand ([`paired_labels`]), unchanged by row 8.
#[test]
fn a_bridge_row_with_no_channel_puts_only_its_own_pair_in_no_group() {
    let asked = Asked::promotions_and_channels(1, "web").with_link((8, 2, 1, None));
    for (source, labels) in labels_everywhere(&asked) {
        assert_eq!(labels, paired_labels(["1", "2"]), "{source}");
    }
}
