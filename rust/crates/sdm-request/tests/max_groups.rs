// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `max_groups`, the most groups a request for each value of a column
//! predicts for, read from the call's option values as `rows_per_call` is.

use sdm_contract::{Detail, ErrorCode, Sentence};
use sdm_request::options::{MAX_GROUPS, max_groups, values};
use sdm_wire::json::{Value, read};

fn written(text: &str) -> Value {
    read(text.as_bytes()).unwrap()
}

/// A whole number of at least one is the limit; one past `u64` stands as
/// `u64::MAX`; none keeps the default, 10,000.
///
/// Assumptions:
/// - 10**23 is past `u64::MAX` (about 1.8 * 10**19).
#[test]
fn a_whole_number_of_at_least_one_is_the_limit() {
    for (given, limit) in [
        ("1", Some(1)),
        ("3", Some(3)),
        ("10000", Some(10_000)),
        ("100000000000000000000000", Some(u64::MAX)),
        ("null", None),
    ] {
        assert_eq!(max_groups(&written(given)).unwrap(), limit, "{given}");
    }
    assert_eq!(MAX_GROUPS, 10_000);
}

/// Zero, a negative number, a fraction, text and a boolean are refused,
/// naming `max_groups`, with no refusal reason.
///
/// Assumptions:
/// - Below one is `below_one`; anything not a whole number is
///   `not_a_whole_number`, as `rows_per_call` says them.
#[test]
fn any_other_value_is_refused_naming_max_groups() {
    for (given, why) in [
        ("0", "below_one"),
        ("-1", "below_one"),
        ("2.5", "not_a_whole_number"),
        (r#""3""#, "not_a_whole_number"),
        ("true", "not_a_whole_number"),
    ] {
        let error = max_groups(&written(given)).unwrap_err();
        assert_eq!(error.sentence, Sentence::MaxGroups, "{given}");
        assert_eq!(error.code, ErrorCode::InvalidRequest, "{given}");
        assert_eq!(error.fields["field"], Detail::text("max_groups"), "{given}");
        assert_eq!(error.fields["reason"], Detail::text(why), "{given}");
        assert_eq!(error.refusal_reason, None, "{given}");
    }
}

/// The call's option values carry `max_groups` beside the others, and
/// refuse a value it does not take.
///
/// Assumptions:
/// - The values name `rows_per_call` too, read as before.
#[test]
fn the_call_s_values_carry_max_groups() {
    let given = values(Some(&written(r#"{"max_groups": 3, "rows_per_call": 2}"#))).unwrap();
    assert_eq!((given.max_groups, given.rows_per_call), (Some(3), Some(2)));
    let absent = values(Some(&written(r#"{"rows_per_call": 2}"#))).unwrap();
    assert_eq!(absent.max_groups, None);
    let refused = values(Some(&written(r#"{"max_groups": 0}"#))).unwrap_err();
    assert_eq!(refused.sentence, Sentence::MaxGroups);
}
