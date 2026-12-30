// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A date as a key: read as the key of its midnight, as frames hold a date
//! as a timestamp; and the entities a date key takes.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Date32Type;
use arrow_array::{ArrayRef, Date32Array, Int64Array, TimestampSecondArray};
use arrow_schema::DataType;
use sdm_contract::{Detail, ErrorCode, Scalar};
use sdm_engine::keys::{cast, read, supported};

/// 2023-03-01, in days since 1970-01-01, counted by hand.
const DAY: i32 = 19_417;

/// 2023-03-01's midnight, in seconds since 1970-01-01.
const MIDNIGHT: i64 = DAY as i64 * 86_400;

/// A date is a key, the same key as its midnight's timestamp.
#[test]
fn a_date_is_the_key_of_its_midnight() {
    let dates: ArrayRef = Arc::new(Date32Array::from(vec![Some(DAY), None]));
    let midnights: ArrayRef = Arc::new(TimestampSecondArray::from(vec![Some(MIDNIGHT), None]));

    assert!(supported(&DataType::Date32));
    assert_eq!(read(&dates).unwrap(), read(&midnights).unwrap());
}

/// A date key takes a date, or a time at a midnight, as that date.
#[test]
fn a_date_key_takes_a_date_or_a_midnight() {
    let taken = |entities: ArrayRef| {
        cast(&entities, &DataType::Date32)
            .unwrap()
            .as_primitive::<Date32Type>()
            .value(0)
    };

    assert_eq!(taken(Arc::new(Date32Array::from(vec![DAY]))), DAY);
    assert_eq!(
        taken(Arc::new(TimestampSecondArray::from(vec![MIDNIGHT]))),
        DAY
    );
}

/// A date key refuses a time of day, which names no date (`inexact`), and
/// a number (`type`).
#[test]
fn a_date_key_refuses_a_time_of_day_and_a_number() {
    let reason = |entities: ArrayRef| {
        let refused = cast(&entities, &DataType::Date32).unwrap_err();
        assert_eq!(refused.code, ErrorCode::InvalidRequest);
        refused.fields["reason"].clone()
    };
    let noon: ArrayRef = Arc::new(TimestampSecondArray::from(vec![MIDNIGHT + 43_200]));
    let number: ArrayRef = Arc::new(Int64Array::from(vec![i64::from(DAY)]));

    assert_eq!(reason(noon), Detail::Scalar(Scalar::Utf8("inexact".into())));
    assert_eq!(reason(number), Detail::Scalar(Scalar::Utf8("type".into())));
}
