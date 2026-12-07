# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in predictions for related answers, large IDs and explicit role links."""

import os

import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, materialized, purchases
from customer_journeys import described as purchases_schema
from test_chain_aggregation_integrity import described as category_schema
from test_chain_aggregation_integrity import materialized as category_request
from test_chain_aggregation_integrity import tables as category_tables
from test_linked_dates import described
from test_nested_count_filters import QUERY as NESTED
from test_nested_count_filters import shop
from test_nullable_integer_ids import BIG, tables
from test_nullable_integer_ids import QUERY as SALES
from test_parallel_link_choice import QUERY as DATES
from test_parallel_link_choice import dated_sales
from test_parent_time_availability import item_rows
from test_parent_time_availability import materialize as available_request
from test_related_value_lookups import TARGET, world

from sdm_client import KumoRelational, PredictiveQuery, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'scenario',
    [
        'related-answer',
        'large-id',
        'OrderDateKey',
        'ShipDateKey',
        'category-total',
        'open-filter',
        'nested-filter',
        'parent-availability',
        'text-filter',
        'formatted-clock',
    ],
)
def test_relationship_request_returns_each_scored_id(
    source, scenario, tmp_path
):
    if scenario in ('text-filter', 'formatted-clock'):
        data = purchases()
        asked = [0, 1]
        text = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
        if scenario == 'text-filter':
            data['Products']['Name'] = ['shoe', 'SHOE', '雪靴']
            text = (
                "PREDICT SUM(Sales.Amount WHERE Products.Name CONTAINS 'shoe', 0, 30, days) "
                'FOR EACH Customers.CustomerKey'
            )
        else:
            data['Sales']['PurchasedAt'] = data[
                'Sales'
            ].PurchasedAt.dt.strftime('%d/%m/%Y')
        with purchases_schema(
            source,
            data,
            tmp_path,
            timestamp_formats={'Sales': {'PurchasedAt': '%d/%m/%Y'}}
            if scenario == 'formatted-clock'
            else None,
        ) as schema:
            request = materialized(text, schema, asked)
        expected = {
            customer: (customer + 1) * 13.0
            if scenario == 'formatted-clock' or customer % 3 == 0
            else 0.0
            for customer in range(24)
        }
        assert (
            request.context.instance_table.set_index(
                '__kumo_entity_ref_0'
            ).TARGET.to_dict()
            == expected
        )
    elif scenario == 'parent-availability':
        asked = [0, 1]
        request = available_request(source, tmp_path)
        for half in ('context', 'predict'):
            assert set(item_rows(request, half).marker) == {1, 4}
    elif scenario == 'category-total':
        asked = [10, 20]
        with category_schema(source, category_tables(), tmp_path) as schema:
            request = category_request(schema, [1, 1])
    elif scenario in ('open-filter', 'nested-filter'):
        data, options = shop()
        asked = [1, 2]
        text = (
            NESTED
            if scenario == 'nested-filter'
            else (
                'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey '
                "WHERE COUNT(Orders.* WHERE Orders.Status = 'paid', -INF, 0) > 0"
            )
        )
        with described(source, data, options, tmp_path) as schema:
            request = PredictiveQuery(text, schema).materialize(
                indices=asked,
                model=KumoRelational(),
                anchor_time=PREDICT_AT,
                context_anchor_time=ANCHOR,
                num_context_samples=24,
            )
        context = request.context.instance_table
        expected = (
            {1: 26.0, 2: 39.0}
            if scenario == 'nested-filter'
            else {0: 13.0, 1: 26.0, 2: 39.0, 3: 52.0}
        )
        assert (
            context.set_index('__kumo_entity_ref_0').TARGET.to_dict()
            == expected
        )
    elif scenario == 'large-id':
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
