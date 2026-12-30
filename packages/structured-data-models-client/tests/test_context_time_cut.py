# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""No context row from after its example's anchor (B36).

A row reached by going up to a parent is cut at the anchor like a row
reached by going down: `FOR EACH products` walks products to their order
items, then up to the items' orders, and no order dated after an example's
anchor reaches that example's context. Checked on every source.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened
from test_window_on import SOURCES, _partner

from sdm_client import KumoRelational, PredictiveQuery, Schema

ANCHOR = pd.Timestamp('2024-06-01')
#: Each product's orders, along the written route through its items.
QUERY = (
    'PREDICT COUNT(order_items.product_id -> order_items.order_id -> '
    'orders.order_id -> orders.*, 0, 30, days) FOR EACH products.product_id'
)


def world() -> dict[str, pd.DataFrame]:
    rng = random.Random(0)
    orders = pd.DataFrame(
        {
            'order_id': range(600),
            'customer_id': [rng.randrange(0, 30) for _ in range(600)],
            'order_date': [
                pd.Timestamp('2023-06-01')
                + pd.Timedelta(days=rng.randrange(0, 600))
                for _ in range(600)
            ],
        }
    )
    items = [
        (i, o, rng.randrange(0, 8))
        for i, o in enumerate(rng.choices(range(600), k=1500))
    ]
    # The target counts orders through their items. Orders with no item
    # never contributed to this context-cut fixture; required multi-hop
    # targets now refuse those absent bridges, which separate tests cover.
    orders = orders.loc[orders.order_id.isin({order for _, order, _ in items})]
    return {
        'customers': pd.DataFrame({'customer_id': range(30)}),
        'products': pd.DataFrame({'product_id': range(8)}),
        'orders': orders,
        'order_items': pd.DataFrame(
            items, columns=['item_id', 'order_id', 'product_id']
        ),
    }


@pytest.mark.parametrize('source', SOURCES)
def test_no_parent_row_reaches_a_context_after_its_anchor(
    source: str, tmp_path: Path
) -> None:
    data = world()
    given: dict[str, Any] = {
        'primary_keys': {
            'customers': 'customer_id',
            'products': 'product_id',
            'orders': 'order_id',
            'order_items': 'item_id',
        },
        'time_columns': {'orders': 'order_date'},
    }
    ctx: Any = (
        _partner(data)
        if source == 'partner'
        else opened(source, data, tmp_path)
    )
    with ctx as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[0, 1],
            model=KumoRelational(),
            anchor_time=ANCHOR,
            num_context_samples=40,
            random_seed=3,
        )
    for half in ('context', 'predict'):
        part = request.payloads[0][half]
        instances = pd.DataFrame(
            part['instance_table']['rows'],
            columns=part['instance_table']['columns'],
        )
        anchor = dict(
            zip(
                instances['instance_id'],
                pd.to_datetime(instances['__kumo_anchor_time']).dt.tz_localize(
                    None
                ),
                strict=True,
            )
        )
        related = part['related_tables']['orders']
        orders = pd.DataFrame(related['rows'], columns=related['columns'])
        assert len(orders) > 0
        times = pd.to_datetime(orders['order_date']).dt.tz_localize(None)
        after = times > orders['instance_id'].map(anchor)
        assert not after.any(), (half, orders[after].head())
