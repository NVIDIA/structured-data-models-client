# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two tables joined by more than one link: the query writes the path it
follows, before the aggregated rows or before a filter's column; with none
written, it is refused. Every label is checked against pandas, on every
kind of source.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

SOURCES = ['frames', 'duckdb', 'sqlite', 'postgres', 'custom', 'partner']
ANCHOR = pd.Timestamp('2024-04-01')
WINDOW = pd.Timedelta(days=30)
START = pd.Timestamp('2024-01-01')


def days(rng: np.random.Generator, n: int) -> pd.Series:
    return START + pd.to_timedelta(rng.integers(0, 180, n), 'D')


def nullable(values: list[Any]) -> pd.Series:
    return pd.Series(values, dtype='Int64')


# --- orders reach a date by the day they were placed or shipped -------------


def dated_orders() -> dict[str, pd.DataFrame]:
    """`order_date_id` is filled on 90% of orders, but half of those name no
    date; `ship_date_id` is filled on 70% and every one names a date."""
    rng = np.random.default_rng(2)
    n = 500
    placed = [
        None if i % 10 == 0 else (1000 + i if i % 2 else i % 200)
        for i in range(n)
    ]
    shipped = [None if i % 10 < 3 else (i * 7) % 200 for i in range(n)]
    return {
        'customers': pd.DataFrame({'customer_id': range(25)}),
        'dates': pd.DataFrame(
            {
                'date_id': range(200),
                # 0 or 1: a filter on a SQLite boolean fails apart from
                # path choice, a separate defect.
                'weekend': [int(i % 7 in (5, 6)) for i in range(200)],
            }
        ),
        'orders': pd.DataFrame(
            {
                'order_id': range(n),
                'customer_id': rng.integers(0, 25, n),
                'order_date_id': nullable(placed),
                'ship_date_id': nullable(shipped),
                'ts': days(rng, n),
            }
        ),
    }


DATE_LINKS = [
    Relationship('orders', 'customer_id', 'customers', 'customer_id'),
    Relationship('orders', 'order_date_id', 'dates', 'date_id'),
    Relationship('orders', 'ship_date_id', 'dates', 'date_id'),
]
DATE_KEYS = {
    'customers': 'customer_id',
    'dates': 'date_id',
    'orders': 'order_id',
}


def in_window(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return frame[(frame[column] > ANCHOR) & (frame[column] <= ANCHOR + WINDOW)]


# --- running a query on one source -------------------------------------------


def labelled(
    source: str,
    tables: dict[str, pd.DataFrame],
    keys: dict[str, str],
    links: list[Relationship],
    times: dict[str, str],
    query: str,
    scratch: Path,
    **given: Any,
) -> tuple[dict, list[str]]:
    """Each entity's label at `ANCHOR`, and what the run said."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with opened(source, tables, scratch) as db:
            settings: dict[str, Any] = {
                'primary_keys': keys,
                'time_columns': times,
                'relationships': links,
            }
            schema = (
                Schema.from_data(tables, **settings)
                if db is None
                else Schema.from_source(db, **settings)
            )
            frame = PredictiveQuery(query, schema, **given).labels(
                1000, anchor_time=ANCHOR
            )
    labels = {
        int(entity): float(target)
        for entity, _, target in frame.itertuples(index=False)
    }
    return labels, [str(w.message) for w in caught]


def assert_labels(labels: dict, expected: dict) -> None:
    assert labels, 'no example was labelled'
    assert set(labels) <= set(expected)
    for entity, label in labels.items():
        assert label == pytest.approx(expected[entity]), entity


# --- the tests ----------------------------------------------------------------


def date_labels(source, scratch, query, **given):
    return labelled(
        source,
        dated_orders(),
        DATE_KEYS,
        DATE_LINKS,
        {'orders': 'ts'},
        query,
        scratch,
        **given,
    )


@pytest.mark.parametrize('source', SOURCES)
def test_keys_that_name_nothing_do_not_count(source, tmp_path):
    """A path written through `orders.ship_date_id` counts each date's
    orders by that link alone, on every source.

    Assumptions:
    - Two links join orders to dates; the query writes one of them.
    - A ship date naming no date row counts toward no date.
    """
    labels, _ = date_labels(
        source,
        tmp_path,
        'PREDICT COUNT(orders.ship_date_id -> orders.*, 0, 30, days) '
        'FOR EACH dates.date_id',
    )
    orders = in_window(dated_orders()['orders'], 'ts')
    expected = {
        d: float((orders['ship_date_id'] == d).sum()) for d in range(200)
    }
    assert_labels(labels, expected)


@pytest.mark.parametrize('source', SOURCES)
def test_a_filter_follows_the_explicit_path(source, tmp_path):
    """A filter on `dates` written along `orders.ship_date_id` counts each
    customer's orders shipped on a weekend.

    Assumptions:
    - Two links join orders to dates; the filter writes one of them.
    """
    labels, _ = date_labels(
        source,
        tmp_path,
        'PREDICT COUNT(orders.* WHERE orders.ship_date_id -> dates.date_id '
        '-> dates.weekend = 1, 0, 30, days) FOR EACH customers.customer_id',
    )
    tables = dated_orders()
    orders = in_window(tables['orders'], 'ts')
    weekend = set(
        tables['dates'].loc[tables['dates']['weekend'] == 1, 'date_id']
    )
    hits = orders[orders['ship_date_id'].isin(weekend)]
    expected = {c: float((hits['customer_id'] == c).sum()) for c in range(25)}
    assert_labels(labels, expected)


@pytest.mark.parametrize('source', SOURCES)
def test_a_filter_across_two_links_is_refused(source, tmp_path):
    """A filter on `dates`, which orders reach by two links, is refused
    with no path written.

    Assumptions:
    - The target reaches customers by one link; only the filter is open.
    """
    with pytest.raises(StructuredDataError) as raised:
        date_labels(
            source,
            tmp_path,
            'PREDICT COUNT(orders.* WHERE dates.weekend = 1, 0, 30, days) '
            'FOR EACH customers.customer_id',
        )
    assert raised.value.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
