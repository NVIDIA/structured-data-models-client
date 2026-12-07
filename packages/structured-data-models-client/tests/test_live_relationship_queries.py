# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in predictions for related answers, large IDs and explicit role links."""

import os

import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, materialized
from customer_journeys import described as purchases_schema
from test_linked_dates import described
from test_nullable_integer_ids import BIG, tables
from test_nullable_integer_ids import QUERY as SALES
from test_parallel_link_choice import QUERY as DATES
from test_parallel_link_choice import dated_sales
from test_related_value_lookups import TARGET, world

from sdm_client import KumoRelational, PredictiveQuery, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'scenario', ['related-answer', 'large-id', 'OrderDateKey', 'ShipDateKey']
)
def test_relationship_request_returns_each_scored_id(
    source, scenario, tmp_path
):
    if scenario == 'large-id':
        asked = [BIG + 1, BIG]
        with purchases_schema(source, tables(BIG), tmp_path) as schema:
            request = materialized(SALES, schema, asked)
    elif scenario == 'related-answer':
        data, options = world()
        asked = [23, 18, 19]
        with described(source, data, options, tmp_path) as schema:
            request = PredictiveQuery(TARGET, schema).materialize(
                indices=asked,
                model=KumoRelational(),
                num_context_samples=24,
            )
    else:
        data, options = dated_sales()
        asked = [23, 0, 12]
        with described(source, data, options, tmp_path) as schema:
            request = PredictiveQuery(
                DATES, schema, via=[f'Sales.{scenario}']
            ).materialize(
                indices=asked,
                model=KumoRelational(),
                anchor_time=PREDICT_AT,
                context_anchor_time=ANCHOR,
            )
    with SDMClient(URL, timeout=600.0) as client:
        result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == asked
    assert all(pd.notna(item.prediction) for item in result.items)
    if scenario == 'related-answer':
        for item in result.items:
            assert item.prediction in {'north', 'south', 'west'}
            assert set(item.probabilities) == {'north', 'south', 'west'}
            assert sum(item.probabilities.values()) == pytest.approx(
                1.0, abs=1e-5
            )
