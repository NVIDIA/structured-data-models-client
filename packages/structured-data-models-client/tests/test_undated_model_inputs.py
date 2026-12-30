# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only configured table clocks constrain model-input history."""

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship


@pytest.mark.parametrize('source', SOURCES)
def test_undated_rows_do_not_inherit_parent_clocks(source, tmp_path):
    data = {
        'products': pd.DataFrame({'product_id': range(40), 'score': range(40)}),
        'orders': pd.DataFrame(
            {
                'order_id': range(4),
                'cost': [100, 200, 300, 400],
                'placed': pd.to_datetime(
                    ['2024-07-01', '2024-05-01', None, '2024-04-01']
                ),
            }
        ),
        'items': pd.DataFrame(
            [
                (product * 5 + marker, product, order, marker)
                for product in range(40)
                for marker, order in enumerate([0, 1, 2, 99, 3])
            ],
            columns=['item_id', 'product_id', 'order_id', 'marker'],
        ),
    }
    options = {
        'primary_keys': {
            'products': 'product_id',
            'orders': 'order_id',
            'items': 'item_id',
        },
        'time_columns': {'orders': 'placed'},
        'relationships': [
            Relationship('items', 'product_id', 'products', 'product_id'),
            Relationship('items', 'order_id', 'orders', 'order_id'),
        ],
    }
    with described(source, data, options, tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT products.score FOR EACH products.product_id', schema
        ).materialize(
            model=KumoRelational(),
            indices=[0, 1],
            anchor_time=pd.Timestamp('2024-06-01'),
            num_context_samples=8,
            random_seed=7,
            num_neighbors=[5, 5],
        )
    for half in ('context', 'predict'):
        tables = request.payloads[0][half]['related_tables']
        items = frame(tables['items'])
        assert (
            items.groupby('instance_id').marker.apply(sorted).tolist()
            == [[0, 1, 2, 3, 4]] * items.instance_id.nunique()
        )
        # A table with its own clock still observes each example's cutoff.
        assert set(frame(tables['orders']).cost) == {200, 400}
