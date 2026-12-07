# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in predictions after explicit preparation of stable event rows."""

import os
import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, purchases
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'scenario', ['saved-ids', 'country', 'shipment', 'item-prices']
)
def test_prepared_events_return_predictions_for_the_requested_ids(
    source, scenario, tmp_path
):
    prepare = runpy.run_path(
        Path(__file__).resolve().parents[3]
        / 'examples/local/prepared_event_history.py'
    )
    data = purchases()
    data.pop('CustomerDetails')
    data['Sales'] = data['Sales'].dropna(subset=['CustomerKey']).copy()
    options = dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Products': 'ProductKey',
            'Sales': 'SaleKey',
        },
        time_columns={'Sales': 'PurchasedAt'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
        ],
    )
    asked = [1, 0]
    clock = None
    expected = None
    if scenario == 'saved-ids':
        data['Sales'] = prepare['fixed_snapshot_ids'](
            data['Sales'].drop(columns='SaleKey'), key='SaleKey'
        ).iloc[::-1]
        text = 'PREDICT Sales.Amount FOR EACH Sales.SaleKey'
        asked = [2, 0, 1]
    elif scenario == 'country':
        data['Customers']['Country'] = ['US', 'CA'] * 12
        text = (
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.Country'
        )
        asked = ['CA', 'US']
        expected = {'US': 1872.0, 'CA': 2028.0}
    elif scenario == 'shipment':
        data['Sales']['ShipDate'] = data['Sales'].PurchasedAt + pd.Timedelta(
            days=10
        )
        options['time_columns'] = {'Sales': 'ShipDate'}
        text = (
            'PREDICT COUNT(Sales.*, 0, 30, days) FOR EACH Customers.CustomerKey'
        )
        expected = {customer: 4.0 for customer in range(24)}
    else:
        data['Products']['Price'] = [10.0, 20.0, 30.0]
        orders = data.pop('Sales').rename(columns={'SaleKey': 'OrderKey'})
        orders['ProductKeys'] = [
            [product, None, product] for product in orders.pop('ProductKey')
        ]
        snapshots, items = prepare['expand_item_lists'](
            orders, availability_column='PurchasedAt'
        )
        data['Orders'] = orders.drop(columns='ProductKeys')
        data['ItemLists'] = snapshots
        data['Items'] = prepare['attach_purchase_prices'](
            items, data['Products']
        )
        options = dict(
            primary_keys={
                'Customers': 'CustomerKey',
                'Products': 'ProductKey',
                'Orders': 'OrderKey',
                'ItemLists': 'OrderKey',
                'Items': ['OrderKey', 'Position'],
            },
            time_columns={
                'Orders': 'PurchasedAt',
                'ItemLists': 'AvailableAt',
                'Items': 'AvailableAt',
            },
            relationships=[
                Relationship(
                    'Orders', 'CustomerKey', 'Customers', 'CustomerKey'
                ),
                Relationship('Items', 'OrderKey', 'Orders', 'OrderKey'),
                Relationship('ItemLists', 'OrderKey', 'Orders', 'OrderKey'),
                Relationship('Items', 'ProductKey', 'Products', 'ProductKey'),
            ],
        )
        text = 'PREDICT SUM(Items.Price, 0, 30, days) FOR EACH Customers.CustomerKey'
        clock = 'Items'
        expected = {
            customer: [80.0, 160.0, 240.0][customer % 3]
            for customer in range(24)
        }
    with described(source, data, options, tmp_path) as schema:
        request = PredictiveQuery(text, schema, window_on=clock).materialize(
            indices=asked,
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    if expected is not None:
        assert (
            request.context.instance_table.set_index(
                '__kumo_entity_ref_0'
            ).TARGET.to_dict()
            == expected
        )
    with SDMClient(URL, timeout=600.0) as client:
        result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == asked
    assert all(pd.notna(item.prediction) for item in result.items)
