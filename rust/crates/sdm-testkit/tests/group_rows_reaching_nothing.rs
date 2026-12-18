// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sales a group across tables counts that reach no row on a step of a
//! part's path going down into a table, a sale with no row in the bridge,
//! are said with a count, `UNLINKED_ROWS`: they count for no group. The
//! same on frames, DuckDB, which builds the membership rows itself and
//! counts them, SQLite and the minimal non-SQL provider. A sale already
//! said by the report of a link going up, one naming no promotion, is not
//! said again.

use serde_json::{Value, json};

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
const SOURCES: [&str; 5] = ["frames", "duckdb", "sqlite", "memory", "memory_full"];

/// The customer's two groups: female customers with promotion 1, male
/// customers with promotion 2.
const BOTH: [(&str, i64); 2] = [("F", 1), ("M", 2)];

/// The fields of each `UNLINKED_ROWS` warning among `warnings`, in the
/// order given.
fn unlinked(warnings: &[Value]) -> Vec<Value> {
    warnings
        .iter()
        .filter(|w| w["code"] == "UNLINKED_ROWS")
        .map(|w| w["fields"].clone())
        .collect()
}

/// The fields of the warning that `rows` rows of `source` match no row of
/// `target`.
fn unmatched(source: &str, target: &str, rows: u64) -> Value {
    json!({
        "source": {"t": "utf8", "v": source},
        "target": {"t": "utf8", "v": target},
        "unmatched": {"t": "u64", "v": rows.to_string()},
    })
}

/// A sale with no row in the bridge is said with a count: one row of
/// `sales.sale_id` matches no row of `sale_promotions.sale_id` and counts
/// for no group, on every source alike.
///
/// Assumptions:
/// - The promotion is read through the bridge; sale 4 alone has no bridge
///   row (sales 1, 2, 3 and 5 each have one or more).
/// - No bridge row names a sale that does not exist, so the link's own
///   report says nothing.
#[test]
fn a_sale_with_no_bridge_row_is_said_to_count_for_no_group() {
    let asked = Asked::genders_and_bridged_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        assert_eq!(
            unlinked(&run.warnings),
            [unmatched("sales.sale_id", "sale_promotions.sale_id", 1)],
            "{}",
            run.source
        );
    }
}

/// A sale naming no promotion, through a link going up, is said once, by
/// the report of that link, and not again as reaching no row.
///
/// Assumptions:
/// - The promotion is the sale's own link; sale 4 names none.
/// - The link's report counts one row with no value and none unmatched.
#[test]
fn a_sale_naming_no_promotion_is_said_once_by_its_link() {
    let asked = Asked::genders_and_promotions(&BOTH);
    for run in asked.runs(ANCHOR_NS, &SOURCES) {
        assert_eq!(
            unlinked(&run.warnings),
            [json!({
                "source": {"t": "utf8", "v": "sales.promotion_id"},
                "target": {"t": "utf8", "v": "promotions.promotion_id"},
                "missing": {"t": "u64", "v": "1"},
                "unmatched": {"t": "u64", "v": "0"},
            })],
            "{}",
            run.source
        );
    }
}
