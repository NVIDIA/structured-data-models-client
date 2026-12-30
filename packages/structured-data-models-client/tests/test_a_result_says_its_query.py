# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A result says what its query was: `result.metadata['query']`.

It is a plain dict, as the core writes it: the query's `text`, its
`entity`, its `filters`, the `window` and the date (`on`) of each
aggregation, and the `anchor_time` the predictions are made at.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from customer_journeys import ANCHOR, PREDICT_AT, described, purchases
from test_accuracy_report import URL, Endpoint

from sdm_client import KumoRelational, PredictiveQuery, SDMClient

#: `PREDICT_AT`, 2024-03-01 plus 60 days, as the core writes a time.
AT = '2024-04-30T00:00:00'
ROUTES = ['frames', 'duckdb']


def predicted(
    query: str, schema: Any, requests_mock: Any, answer: Any = 1.5
) -> Any:
    """`query`'s result for two customers, from a model that answers
    `answer`."""
    Endpoint(requests_mock, lambda _: answer)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema).materialize(
            indices=[0, 1],
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
        )
        with SDMClient(URL, max_retries=0) as client:
            return client.predict(request, model='kumo-relational')


@pytest.mark.parametrize('route', ROUTES)
def test_a_result_says_its_query_its_filters_window_and_anchor(
    route, tmp_path, requests_mock
):
    """A sum filtered twice says its text, entity, both filters (the
    entity's first), its window, the date it counts by, and the anchor.

    Assumptions:
    - Sales are dated by `PurchasedAt`, their only date.
    """
    query = (
        'PREDICT SUM(Sales.Amount WHERE Sales.ProductKey = 101, 0, 30, days) '
        'FOR EACH Customers.CustomerKey WHERE COUNT(Sales.*, -30, 0, days) > 0'
    )
    with described(route, purchases(), tmp_path) as schema:
        result = predicted(query, schema, requests_mock)
    assert result.metadata['query'] == {
        'text': query,
        'entity': 'Customers.CustomerKey',
        'filters': [
            'COUNT(Sales.*, -30, 0, days) > 0',
            'Sales.ProductKey = 101',
        ],
        'window': [{'start': 0, 'end': 30, 'unit': 'days'}],
        'on': ['Sales.PurchasedAt'],
        'anchor_time': AT,
    }


@pytest.mark.parametrize('route', ROUTES)
def test_a_forecast_says_its_query_and_its_first_step_s_anchor(
    route, tmp_path, requests_mock
):
    """A forecast of two steps says the query asked, its window, and the
    anchor of its first step.

    Assumptions:
    - The first step is asked at `PREDICT_AT`.
    """
    query = (
        'PREDICT SUM(Sales.Amount, 0, 7, days) FORECAST 2 TIMEFRAMES '
        'FOR EACH Customers.CustomerKey'
    )
    with described(route, purchases(), tmp_path) as schema:
        said = predicted(query, schema, requests_mock).metadata['query']
    assert said['text'] == query
    assert said['window'] == [{'start': 0, 'end': 7, 'unit': 'days'}]
    assert said['anchor_time'] == AT


def test_a_static_question_says_no_window(requests_mock):
    """A question of a column's value says no window, no date and no
    filter.

    Assumptions:
    - `Customers.Preference` is a column of the entity's own table.
    """
    query = 'PREDICT Customers.Preference FOR EACH Customers.CustomerKey'
    with described('frames', purchases(), None) as schema:
        said = predicted(query, schema, requests_mock, 'a').metadata['query']
    assert said['text'] == query
    assert said['window'] == []
    assert said['on'] == []
    assert said['filters'] == []
