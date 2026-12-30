# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schemas shared by grouping, composite key and validation tests."""

from typing import Any

import pandas as pd
from customer_journeys import ANCHOR

from sdm_client import PredictiveQuery, Relationship, Schema

SPEND = 'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH '
SWAPPED = SPEND + '(promotions.promotion_id, customers.gender)'

#: Customers, as `(customer_id, gender)`.
CUSTOMERS = [(1, 'F'), (2, 'M'), (3, 'F')]
#: Promotions, as `(promotion_id, name)`.
PROMOTIONS = [(1, 'spring'), (2, 'summer')]
#: Sales, as `(sale_id, customer_id, promotion_id, amount, days from
#: ANCHOR)`: sale 1 on 2023-11-22, 2 on 2024-02-10, 3 on 2024-02-20, 4 on
#: 2024-02-25 with no promotion, 5 on 2024-03-11.
SALES = [
    (1, 1, 1, 10.0, -100),
    (2, 2, 2, 20.0, -20),
    (3, 3, 1, 40.0, -10),
    (4, 1, None, 80.0, -5),
    (5, 3, 1, 160.0, 10),
]
#: The bridge of the promotions each sale had, as `(link_id, sale_id,
#: promotion_id)`: sale 1 had both, sale 3 promotion 1 twice and
#: promotion 2, sale 4 none.
SALE_PROMOTIONS = [
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 2),
    (4, 3, 1),
    (5, 3, 2),
    (6, 3, 1),
    (7, 5, 1),
]
#: Where the shop is dated: the day each sale was paid, in the order of
#: `SALES`, as days from ANCHOR. Each is two days after the sale, but sale
#: 2, sold on 2024-02-10 and paid on 2024-03-06, after ANCHOR.
PAID = [-98, 5, -8, -3, 12]
#: Where the shop is dated: the day each promotion started, with the first
#: sale, before every anchor.
STARTS = [-100, -100]
#: Where the shop is dated: returns, as `(return_id, sale_id, days from
#: ANCHOR)`. Sale 3 is returned on 2024-03-26, sale 5 on 2024-03-21.
RETURNS = [(1, 3, 25), (2, 5, 20)]


def customers() -> pd.DataFrame:
    return pd.DataFrame(CUSTOMERS, columns=['customer_id', 'gender'])


def sales() -> pd.DataFrame:
    frame = pd.DataFrame(
        SALES,
        columns=['sale_id', 'customer_id', 'promotion_id', 'amount', 'day'],
    )
    frame['promotion_id'] = frame.promotion_id.astype('Int64')
    frame['sold_at'] = ANCHOR + pd.to_timedelta(frame.pop('day'), unit='D')
    return frame


def days(offsets: Any) -> pd.DatetimeIndex:
    """`offsets`, days from ANCHOR, as timestamps."""
    return ANCHOR + pd.to_timedelta(list(offsets), unit='D')


def tables(bridge: bool, dated: bool = False) -> dict[str, pd.DataFrame]:
    """The shop's tables, the bridge among them where asked. Where dated,
    sales hold the day each was paid (`PAID`), promotions the day each
    started (`STARTS`), and the returns (`RETURNS`) are a table."""
    data = {
        'customers': customers(),
        'promotions': pd.DataFrame(
            PROMOTIONS, columns=['promotion_id', 'name']
        ),
        'sales': sales(),
    }
    if bridge:
        data['sale_promotions'] = pd.DataFrame(
            SALE_PROMOTIONS, columns=['link_id', 'sale_id', 'promotion_id']
        )
    if dated:
        data['sales']['paid_at'] = days(PAID)
        data['promotions']['starts'] = days(STARTS)
        returns = pd.DataFrame(RETURNS, columns=['return_id', 'sale_id', 'day'])
        returns['returned_at'] = days(returns.pop('day'))
        data['returns'] = returns
    return data


def options(bridge: bool, dated: bool = False) -> dict[str, Any]:
    """The shop's keys, links and dates, the bridge's where asked. Where
    dated, a sale's dates are the day sold, then the day paid."""
    keys = {
        'customers': 'customer_id',
        'promotions': 'promotion_id',
        'sales': 'sale_id',
    }
    links = [
        Relationship('sales', 'customer_id', 'customers', 'customer_id'),
        Relationship('sales', 'promotion_id', 'promotions', 'promotion_id'),
    ]
    times: dict[str, str | list[str]] = {'sales': 'sold_at'}
    if bridge:
        keys['sale_promotions'] = 'link_id'
        links += [
            Relationship('sale_promotions', 'sale_id', 'sales', 'sale_id'),
            Relationship(
                'sale_promotions', 'promotion_id', 'promotions', 'promotion_id'
            ),
        ]
    if dated:
        keys['returns'] = 'return_id'
        links.append(Relationship('returns', 'sale_id', 'sales', 'sale_id'))
        times = {
            'sales': ['sold_at', 'paid_at'],
            'promotions': 'starts',
            'returns': 'returned_at',
        }
    return {
        'relationships': links,
        'primary_keys': keys,
        'time_columns': times,
    }


def labels_at(
    query: str, held: Schema, at: pd.Timestamp = ANCHOR
) -> dict[Any, float]:
    """Each entity's label at `at`, by its ID."""
    got = PredictiveQuery(query, held).labels(100, anchor_time=at)
    assert len(set(got.ENTITY)) == len(got), got
    return dict(zip(got.ENTITY, got.TARGET, strict=True))


def budgets():
    return pd.DataFrame(
        [(f'S{i}', j, float(i * 3 + j)) for i in range(20) for j in range(3)],
        columns=['StoreKey', 'Month', 'Target'],
    )
