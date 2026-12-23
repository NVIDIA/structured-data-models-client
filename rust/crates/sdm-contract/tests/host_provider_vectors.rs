// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared host-provider vectors (`contract/host-provider-vectors.json`),
//! which the Java and Python hosts read into their public request types,
//! held to the contract: each request's wire is a `DataRequest` the core
//! writes back unchanged, each expected schema an `ExpectedSchema`, and
//! each declared capabilities' wire a `ProviderCapabilities`.
#![allow(
    clippy::disallowed_methods,
    reason = "a test reads its vectors from the contract directory"
)]

use std::path::Path;

use sdm_contract::data::{DataRequest, ExpectedSchema, FailureFacts, ProviderCapabilities};
use serde_json::Value;

fn vectors() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../contract/host-provider-vectors.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn cases<'a>(vectors: &'a Value, part: &str) -> &'a Vec<Value> {
    vectors[part].as_array().unwrap()
}

#[test]
fn each_request_is_one_the_core_writes_as_the_vectors_do() {
    let vectors = vectors();
    for case in cases(&vectors, "requests") {
        let wire = &case["wire"];
        let read: DataRequest = serde_json::from_value(wire.clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            &serde_json::to_value(&read).unwrap(),
            wire,
            "{}",
            case["name"]
        );
    }
}

#[test]
fn each_key_set_a_request_names_is_in_the_vectors() {
    let vectors = vectors();
    for case in cases(&vectors, "requests") {
        let read: DataRequest = serde_json::from_value(case["wire"].clone()).unwrap();
        for id in read.key_sets() {
            assert!(
                vectors["key_sets"].get(id.0.to_string()).is_some(),
                "{}: key set {}",
                case["name"],
                id.0
            );
        }
    }
}

#[test]
fn each_expected_schema_and_capabilities_is_the_contract_s() {
    let vectors = vectors();
    for case in cases(&vectors, "expected") {
        let read: ExpectedSchema = serde_json::from_value(case["wire"].clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            &serde_json::to_value(&read).unwrap(),
            &case["wire"],
            "{}",
            case["name"]
        );
    }
    for case in cases(&vectors, "capabilities") {
        let _: ProviderCapabilities = serde_json::from_value(case["wire"].clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
    }
}

/// Each round trip the hosts' tests read into their public types and write
/// back is the contract's own: a request, the capabilities and a failure's
/// facts the core writes exactly so.
#[test]
fn each_round_trip_is_written_as_the_core_writes_it() {
    let vectors = vectors();
    let trips = &vectors["round_trips"];
    for case in cases(trips, "requests") {
        let wire = &case["wire"];
        let read: DataRequest = serde_json::from_value(wire.clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            &serde_json::to_value(&read).unwrap(),
            wire,
            "{}",
            case["name"]
        );
        for id in read.key_sets() {
            assert!(vectors["key_sets"].get(id.0.to_string()).is_some());
        }
    }
    // The hosts write a set of names sorted, which the core reads in any
    // order; every field is written as the core writes it.
    let sorted = |mut wire: Value| {
        for set in ["optional", "filters"] {
            if let Some(names) = wire.get_mut(set).and_then(Value::as_array_mut) {
                names.sort_by_key(|name| name.as_str().unwrap_or_default().to_owned());
            }
        }
        wire
    };
    for case in cases(trips, "capabilities") {
        let wire = &case["wire"];
        let read: ProviderCapabilities = serde_json::from_value(wire.clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            sorted(serde_json::to_value(&read).unwrap()),
            sorted(wire.clone()),
            "{}",
            case["name"]
        );
    }
    for case in cases(trips, "failures") {
        let facts = &case["wire"]["facts"];
        if facts.is_null() {
            continue;
        }
        let read: FailureFacts = serde_json::from_value(facts.clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(
            &serde_json::to_value(&read).unwrap(),
            facts,
            "{}",
            case["name"]
        );
    }
}

/// The grouped relation of the round trip `optimized-relations` reads back
/// each field a provider building a table of values is given: the count
/// and earliest time columns, the member side and its time column, the
/// cutoff and the stored time, and its member side's mask, each as
/// written.
///
/// Assumptions:
/// - The vector groups `events.category` by its members' `day`, masked by
///   a key set, cut off at 1700000000000000000 ns, stored as `2023-11-14`.
#[test]
fn a_grouped_relation_reads_back_each_field_a_provider_is_given() {
    use sdm_contract::Scalar;
    use sdm_contract::data::{Filter, StoredTime};
    let vectors = vectors();
    let case = cases(&vectors["round_trips"], "requests")
        .iter()
        .find(|c| c["name"] == "optimized-relations")
        .expect("the optimized-relations round trip");
    let read: DataRequest = serde_json::from_value(case["wire"].clone()).unwrap();
    let DataRequest::Scan { table, .. } = read else {
        panic!("not a scan: {read:?}")
    };
    let group = table.group.expect("a grouped relation");
    assert_eq!(group.columns, ["value", "count", "first"]);
    assert_eq!(group.cutoff, Some(1_700_000_000_000_000_000));
    assert_eq!(
        group.stored,
        Some(StoredTime(Scalar::Utf8("2023-11-14".into())))
    );
    let [side] = group.sides.as_slice() else {
        panic!("{:?}", group.sides)
    };
    assert!(side.members);
    assert_eq!(side.columns, ["category", "day"]);
    let mask = side.table.mask.as_ref().expect("a masked member side");
    assert_eq!(mask.column, "category");
    assert_eq!(mask.columns, ["category", "day"]);
    assert!(
        matches!(&mask.filter.0, Filter::KeyIn { columns, .. } if columns == &["category"]),
        "{:?}",
        mask.filter
    );
}

/// A grouping of several columns names one entry for each part, in the
/// key's order, and a source declares that it reads one; a grouping of
/// one column names none, its wire as before.
///
/// Assumptions:
/// - The round trip `grouped-combinations` groups `events.(category, tier)`,
///   the category text and the tier a float; `optimized-relations` groups
///   one column; `optimized-non-sql` declares every optimized read.
#[test]
fn a_grouping_of_several_columns_names_each_part_and_one_column_none() {
    use sdm_contract::data::GroupedPart;
    let vectors = vectors();
    let trips = &vectors["round_trips"];
    let group = |name: &str| {
        let case = cases(trips, "requests")
            .iter()
            .find(|c| c["name"] == name)
            .unwrap_or_else(|| panic!("no round trip {name}"));
        let read: DataRequest = serde_json::from_value(case["wire"].clone()).unwrap();
        let DataRequest::Scan { table, .. } = read else {
            panic!("not a scan: {read:?}")
        };
        (
            *table.group.expect("a grouped relation"),
            case["wire"].clone(),
        )
    };
    let (several, _) = group("grouped-combinations");
    assert_eq!(several.columns, ["category", "tier", "count", "first"]);
    assert_eq!(several.sides[0].columns, ["category", "tier", "day"]);
    assert_eq!(
        several.parts,
        [
            GroupedPart {
                binary_order: true,
                floats: false,
            },
            GroupedPart {
                binary_order: false,
                floats: true,
            },
        ]
    );
    let (one, wire) = group("optimized-relations");
    assert!(one.parts.is_empty());
    assert!(wire["table"]["group"].get("parts").is_none(), "{wire}");
    let declared = cases(trips, "capabilities")
        .iter()
        .find(|c| c["name"] == "optimized-non-sql")
        .expect("the optimized-non-sql capabilities");
    let read: ProviderCapabilities = serde_json::from_value(declared["wire"].clone()).unwrap();
    assert!(read.grouped_parts);
}

/// A group's membership rows read back each field a provider building them
/// is given: the summed table, its key and time, each part's steps and
/// column, and the columns in order; and a source declares that it builds
/// them.
///
/// Assumptions:
/// - The round trip `membership-rows` reads `sales` by `sale_id`, dated by
///   `sold_at`, its parts `gender`, reached through `customer_id` to
///   `customers.customer_id`, and its own `promotion_id`.
/// - `optimized-non-sql` declares every optimized read.
#[test]
fn a_membership_relation_reads_back_each_field_a_provider_is_given() {
    use sdm_contract::data::{MembershipPart, MembershipStep, Relation};
    let vectors = vectors();
    let trips = &vectors["round_trips"];
    let case = cases(trips, "requests")
        .iter()
        .find(|c| c["name"] == "membership-rows")
        .expect("the membership-rows round trip");
    let read: DataRequest = serde_json::from_value(case["wire"].clone()).unwrap();
    let DataRequest::Scan { table, columns, .. } = read else {
        panic!("not a scan: {read:?}")
    };
    assert_eq!(table.source, ["__kumo_members"]);
    let membership = table.membership.expect("a membership relation");
    assert_eq!(membership.summed, Relation::named("sales"));
    assert_eq!(membership.key, "sale_id");
    assert_eq!(membership.time.as_deref(), Some("sold_at"));
    assert_eq!(
        membership.parts,
        [
            MembershipPart {
                steps: vec![MembershipStep {
                    from: "customer_id".into(),
                    table: Relation::named("customers"),
                    to: "customer_id".into(),
                }],
                column: "gender".into(),
            },
            MembershipPart {
                steps: Vec::new(),
                column: "promotion_id".into(),
            },
        ]
    );
    assert_eq!(
        membership.columns,
        ["sale_id", "gender", "promotion_id", "sold_at"]
    );
    assert_eq!(columns, membership.columns);
    let declared = cases(trips, "capabilities")
        .iter()
        .find(|c| c["name"] == "optimized-non-sql")
        .expect("the optimized-non-sql capabilities");
    let read: ProviderCapabilities = serde_json::from_value(declared["wire"].clone()).unwrap();
    assert!(read.group_memberships);
}
