# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small shop asked on frames, a source of the caller's own that answers
only `describe` and `scan`, and DuckDB, so a test can say the three answer
alike.

`users` have an age and a segment; each user's `orders` fall on a `dates`
row, keyed by its `YYYYMMDD` integer, and also hold that integer and a
timestamp of their own; `items` (no key, built by `with_items`) belong
to orders.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from generated_sources import opened, own_clock

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

SOURCES = ['frames', 'custom', 'duckdb']
START = pd.Timestamp('2024-01-01')
ANCHOR = pd.Timestamp('2024-06-01')
USERS = 30


def tables() -> dict[str, pd.DataFrame]:
    days = pd.date_range(START, periods=200, freq='D')
    dates = pd.DataFrame(
        {
            'date_id': [int(d.strftime('%Y%m%d')) for d in days],
            'date': days,
        }
    )
    users = pd.DataFrame(
        {
            'user_id': range(USERS),
            'age': [20.0 + u for u in range(USERS)],
            'segment': ['a' if u % 3 else 'b' for u in range(USERS)],
        }
    )
    rows = []
    for u in range(USERS):
        # User u orders every (u % 5 + 3) days, from day u, up to day 180;
        # the last five users never order.
        if u >= USERS - 5:
            continue
        for day in range(u, 180, u % 5 + 3):
            rows.append((u, days[day], float(day % 7 + 1), 'xyz'[day % 3]))
    orders = pd.DataFrame(rows, columns=['user_id', 'at', 'amount', 'item'])
    orders.insert(0, 'order_id', range(len(orders)))
    orders['date_id'] = [int(d.strftime('%Y%m%d')) for d in orders['at']]
    return {'users': users, 'orders': orders, 'dates': dates}


def with_items() -> dict[str, pd.DataFrame]:
    """The shop with two `items` (no key) for each order, each timed by
    its order's `at` and priced apart from the order's amount."""
    shop = tables()
    orders = shop['orders']
    shop['items'] = pd.DataFrame(
        {
            'order_id': [o for o in orders['order_id'] for _ in range(2)],
            'at': [at for at in orders['at'] for _ in range(2)],
            'price': [
                float(o % 4 + k) for o in orders['order_id'] for k in range(2)
            ],
        }
    )
    return shop


LINKS = [
    Relationship('orders', 'user_id', 'users', 'user_id'),
    Relationship('orders', 'date_id', 'dates', 'date_id'),
]
ITEM_LINKS = [*LINKS, Relationship('items', 'order_id', 'orders', 'order_id')]
KEYS: dict[str, Any] = {
    'users': 'user_id',
    'orders': 'order_id',
    'dates': 'date_id',
}


@dataclass
class Asked:
    request: Any
    error: StructuredDataError | None
    said: list[str]

    def context(self) -> pd.DataFrame:
        """Every context example the request carries, one row each."""
        assert self.error is None, self.error
        frames = []
        for payload in self.request.payloads:
            table = payload['context']['instance_table']
            frames.append(pd.DataFrame(table['rows'], columns=table['columns']))
        return pd.concat(frames, ignore_index=True)

    def scored(self) -> list[Any]:
        assert self.error is None, self.error
        return sorted(
            e
            for payload in self.request.payloads
            for e in pd.DataFrame(
                payload['predict']['instance_table']['rows'],
                columns=payload['predict']['instance_table']['columns'],
            )['__kumo_entity_ref_0']
        )


def refused_with(query: str) -> str:
    """The code the labels of `query` over the shop on frames are refused
    with."""
    schema = Schema.from_data(
        tables(),
        primary_keys=KEYS,
        time_columns={'orders': 'at'},
        relationships=LINKS,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            PredictiveQuery(query, schema).labels(10, anchor_time=ANCHOR)
    except StructuredDataError as error:
        return str(error.details['reason'])
    raise AssertionError(f'{query} was answered')


def asked(
    query: str,
    source: str,
    scratch: Path,
    *,
    data: dict[str, pd.DataFrame] | None = None,
    times: dict[str, Any] | None = None,
    keys: dict[str, Any] | None = None,
    links: list[Relationship] | None = None,
    stypes: dict[tuple[str, str], str] | None = None,
    **options: Any,
) -> Asked:
    """`query` materialized over the shop (or `data`) on `source`."""
    data = tables() if data is None else data
    given: dict[str, Any] = {
        'primary_keys': KEYS if keys is None else keys,
        'time_columns': {'orders': 'at'} if times is None else times,
        'relationships': LINKS if links is None else links,
    }
    options = {
        'indices': [1, 2],
        'model': KumoRelational(),
        'anchor_time': ANCHOR,
        **options,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with opened(source, data, scratch) as db:
                schema = (
                    Schema.from_data(data, **given)
                    if db is None
                    else Schema.from_source(db, **given)
                )
                for (table, column), stype in (stypes or {}).items():
                    schema[table][column].stype = stype
                request = PredictiveQuery(
                    query, schema, **own_clock(query, schema)
                ).materialize(**options)
        except StructuredDataError as error:
            return Asked(None, error, [str(w.message) for w in caught])
    return Asked(request, None, [str(w.message) for w in caught])
