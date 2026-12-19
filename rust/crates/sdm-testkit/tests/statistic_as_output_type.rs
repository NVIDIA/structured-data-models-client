// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A regression's statistic chosen by `prediction_statistic` is the output
//! type its inference config sends too, where the config sets none.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use serde_json::{Value, json};

#[path = "support/store_orders.rs"]
#[allow(dead_code, reason = "the store helper serves several test files")]
mod store_orders;
use store_orders::{LATEST, frames};

/// Each store's orders in the 7 days after an anchor: a regression.
const ORDERS: &str = "PREDICT COUNT(orders.*, 0, 7, days) FOR EACH stores.store_id";

/// [`ORDERS`] materialized over [`store_orders`]' frames for stores 1 and
/// 2 at the latest order's day, the call's option `values` given: the
/// payload's `output`, and its inference config's `output_type`.
fn materialized(values: &Value) -> (Value, Value) {
    let call = json!({"candidate_prediction": null, "query": ORDERS, "candidates": null,
        "anchor_time": {"t": "ts", "v": LATEST.to_string(), "unit": "ns", "zone": null},
        "seed": null, "unseeded": false, "anchor_entity": false, "options": [],
        "most_parts": null});
    let stores = RecordBatch::try_from_iter([(
        "store_id",
        Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
    )])
    .unwrap();
    let (payload, _) = frames::payload_given(store_orders::graph(), &call, &stores, Some(values));
    (
        payload["output"].clone(),
        payload["inference"]["inference_config"]["output_type"].clone(),
    )
}

/// A statistic chosen where the inference config sets no output type is
/// the output type too.
///
/// Assumptions:
/// - [`ORDERS`] is a regression, whose output type is `median` unless set.
#[test]
fn a_statistic_chosen_is_the_output_type_too() {
    let (output, output_type) = materialized(&json!({"prediction_statistic": "mean"}));
    assert_eq!(
        output,
        json!({"fields": ["prediction"], "prediction_statistic": "mean"})
    );
    assert_eq!(output_type, "mean");
}

/// An output type the inference config sets is kept beside a statistic
/// chosen otherwise.
///
/// Assumptions:
/// - [`ORDERS`] is a regression; the config sets `median`, the statistic
///   chosen is `mean`.
#[test]
fn an_output_type_set_beside_a_statistic_is_kept() {
    let (output, output_type) = materialized(&json!({"prediction_statistic": "mean",
        "inference_config": {"output_type": "median"}}));
    assert_eq!(output["prediction_statistic"], "mean");
    assert_eq!(output_type, "median");
}
