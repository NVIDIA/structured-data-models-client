# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A forecast refused for a limit on the whole request names no step.

The groups past `max_groups`, and more entities than one call scores, are
checked once, before any step runs. The refusal says so for the whole
forecast: it does not end "This is forecast step 1 of 2", and its details
hold no `forecast_step`.
"""

from __future__ import annotations

import warnings

import pytest
from customer_journeys import PREDICT_AT, described, purchases
from test_per_value_entities import ALL_CITIES, CITY, materialize, schema

from sdm_client import KumoRelational, PredictiveQuery, StructuredDataError


def assert_names_no_step(error: StructuredDataError) -> None:
    """`error` names no forecast step, in its words or its details."""
    assert 'forecast step' not in str(error), str(error)
    assert 'forecast_step' not in error.details, error.details


def test_a_forecast_for_groups_past_the_limit_names_no_step():
    """A forecast for seven cities over two steps, with `max_groups` 6, is
    refused as too many combinations for the whole request.

    Assumptions:
    - Frames, seven cities asked, one model call a step.
    """
    query = (
        'PREDICT SUM(transactions.amount, 0, 7, days) FORECAST 2 TIMEFRAMES '
        f'FOR EACH {CITY}'
    )
    with pytest.raises(StructuredDataError) as refused:
        materialize(query, schema(), ALL_CITIES, max_groups=6)
    assert refused.value.reason == 'too_many_combinations'
    assert refused.value.details['calls'] == 2
    assert_names_no_step(refused.value)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_a_forecast_past_one_call_for_the_keys_it_names_names_no_step(
    route, tmp_path
):
    """A forecast for three customers the query names, two a call, is
    refused for the whole request.

    Assumptions:
    - `rows_per_call` 2, so three customers are more than one call scores.
    """
    query = (
        'PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES '
        'FOR Customers.CustomerKey IN (0, 1, 2)'
    )
    with described(route, purchases(), tmp_path) as held:
        with (
            warnings.catch_warnings(),
            pytest.raises(StructuredDataError) as refused,
        ):
            warnings.simplefilter('ignore')
            PredictiveQuery(query, held).materialize(
                indices=[0, 1, 2],
                model=KumoRelational(),
                anchor_time=PREDICT_AT,
                rows_per_call=2,
            )
    assert refused.value.code == 'UNSUPPORTED_REQUEST'
    assert refused.value.details['entities'] == 3
    assert_names_no_step(refused.value)
