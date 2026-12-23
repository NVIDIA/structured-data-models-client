# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A date outside the years 1677 to 2262 in a table's time columns.

A far first date leaves its row out: of the labels, also where a window
counts by a later date, and of a path through its table. A far later date
is read as empty and its row stays; the run says so once, under
`TIME_VALUES_UNREAD`. Alike on frames, DuckDB, SQLite, and a source of the
caller's own that reads by scans or answers every read itself. The shop is
the core's (`sdm-testkit/tests/far_time_columns.rs`); each count is by hand.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_a_warning_is_given_once import OWN
from test_groups_across_tables import FullSource
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship, Schema

#: Each store's orders shipped in the 30 days after an anchor.
SHIPPED = (
    'PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON '
    'orders.shipped_at) FOR EACH stores.store_id'
)
#: Each store's orders placed in the 30 days after an anchor.
ORDERED = (
    'PREDICT COUNT(orders.store_id -> orders.*, 0, 30, days ON '
    'orders.ordered_at) FOR EACH stores.store_id'
)
#: Each store's lines made in the 30 days after an anchor, through their
#: orders.
THROUGH = (
    'PREDICT COUNT(orders.store_id -> orders.order_id -> lines.order_id -> '
    'lines.*, 0, 30, days) FOR EACH stores.store_id'
)
MARCH = pd.Timestamp('2024-03-01')
APRIL = pd.Timestamp('2024-04-01')
ROUTES = pytest.mark.parametrize(
    'route', ['frames', 'duckdb', 'sqlite', 'custom', 'custom-pushed']
)
#: What a run says of order 3's far shipping date.
READ_EMPTY = (
    '[TIME_VALUES_UNREAD] orders.shipped_at holds a date outside the years '
    '1677 to 2262 in 1 row(s) of orders. The engine cannot hold such a '
    'date, so it read those dates as empty and kept the rows. Correct those '
    'dates to use them.'
)


def days(*written: str) -> pd.Series:
    """`written` as dates held to the microsecond, which reach past 2262."""
    return pd.Series(np.array(written, dtype='datetime64[us]'))


def shop(lines: bool) -> dict[str, pd.DataFrame]:
    """Stores 1 and 2; order 0 of store 1, placed 2024-03-03 and shipped
    03-05; order 1 of store 2, placed 03-04 and shipped 03-06; order 2 of
    store 1, placed 2400-01-01 and shipped 2024-03-10; order 3 of store 2,
    placed 2024-03-05 and shipped 2400-01-01; orders 4 and 5, of stores 1
    and 2, placed 2024-01-01 and 01-02 and shipped a day later. Where
    `lines`: lines 0, 1 and 2, of orders 0, 2 and 1, made on 2024-03-06,
    03-07 and 03-08; lines 3 and 4, of orders 4 and 5, made in January."""
    data = {
        'stores': pd.DataFrame({'store_id': [1, 2]}),
        'orders': pd.DataFrame(
            {
                'order_id': range(6),
                'store_id': [1, 2, 1, 2, 1, 2],
                'ordered_at': days(
                    '2024-03-03',
                    '2024-03-04',
                    '2400-01-01',
                    '2024-03-05',
                    '2024-01-01',
                    '2024-01-02',
                ),
                'shipped_at': days(
                    '2024-03-05',
                    '2024-03-06',
                    '2024-03-10',
                    '2400-01-01',
                    '2024-01-02',
                    '2024-01-03',
                ),
            }
        ),
    }
    if lines:
        data['lines'] = pd.DataFrame(
            {
                'line_id': range(5),
                'order_id': [0, 2, 1, 4, 5],
                'made_at': days(
                    '2024-03-06',
                    '2024-03-07',
                    '2024-03-08',
                    '2024-01-02',
                    '2024-01-03',
                ),
            }
        )
    return data


def options(lines: bool) -> dict[str, Any]:
    """The shop's keys, dates and links: the orders' first date
    `ordered_at`, then `shipped_at`."""
    keys: dict[str, Any] = {'stores': 'store_id', 'orders': 'order_id'}
    times: dict[str, Any] = {
        'stores': None,
        'orders': ['ordered_at', 'shipped_at'],
    }
    links = [Relationship('orders', 'store_id', 'stores', 'store_id')]
    if lines:
        keys['lines'] = 'line_id'
        times['lines'] = 'made_at'
        links.append(Relationship('lines', 'order_id', 'orders', 'order_id'))
    return {'primary_keys': keys, 'time_columns': times, 'relationships': links}


@contextmanager
def shop_on(route: str, scratch: Path, query: str) -> Iterator[PredictiveQuery]:
    """`query` over the shop on `route`; `custom-pushed` is a source of the
    caller's own that answers every read itself, `custom` one that reads by
    scans."""
    lines = 'lines.' in query
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if route == 'custom-pushed':
            schema = Schema.from_source(
                FullSource(shop(lines)), **options(lines)
            )
            yield PredictiveQuery(query, schema)
            return
        with described(route, shop(lines), options(lines), scratch) as schema:
            yield PredictiveQuery(query, schema)


def labels(route: str, scratch: Path, query: str) -> dict[Any, float]:
    """Each store's count at MARCH on `route`."""
    with shop_on(route, scratch, query) as asked:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            got = asked.labels(100, anchor_time=MARCH)
    return dict(zip(got.ENTITY, got.TARGET, strict=True))


def day(value: Any) -> str | None:
    """A payload's time as its day, or None."""
    return None if value is None else str(pd.Timestamp(value).date())


@ROUTES
def test_a_window_on_a_later_date_counts_no_far_date(
    route: str, tmp_path: Path
) -> None:
    """A row whose first date is far is left out, also where a window
    counts by a later date; a far later date never enters a window by it.

    Assumptions:
    - The window covers the 30 days after 2024-03-01.
    - By hand, by `shipped_at`: store 1 order 0 (03-05), order 2 left out,
      placed in 2400; store 2 order 1 (03-06), order 3 shipped in 2400.
    """
    assert labels(route, tmp_path, SHIPPED) == {1: 1.0, 2: 1.0}


@ROUTES
def test_a_window_on_the_first_date_counts_a_row_whose_later_date_is_far(
    route: str, tmp_path: Path
) -> None:
    """A row whose later date is far stays, counted by a window on its
    first date.

    Assumptions:
    - By hand, by `ordered_at`: store 1 order 0 (03-03), order 2 left out;
      store 2 orders 1 (03-04) and 3 (03-05).
    """
    assert labels(route, tmp_path, ORDERED) == {1: 1.0, 2: 2.0}


@ROUTES
def test_a_row_reached_through_a_far_first_date_is_not_reached(
    route: str, tmp_path: Path
) -> None:
    """A line reached through an order whose first date is far is not
    counted: the order is left out of the path, as an order with no date
    is.

    Assumptions:
    - By hand: line 0 of order 0 (store 1, 03-06) and line 2 of order 1
      (store 2, 03-08) are counted; line 1 of order 2, placed in 2400, is
      not; lines 3 and 4 are before the window. With order 2 kept, store 1
      would count 2.
    """
    assert labels(route, tmp_path, THROUGH) == {1: 1.0, 2: 1.0}


def test_duckdb_negative_infinity_excludes_the_order_and_its_lines(
    tmp_path: Path,
) -> None:
    data = shop(True)
    # DuckDB stores TIMESTAMP '-infinity' as the negative of INT64_MAX.
    data['orders'].loc[2, 'ordered_at'] = np.datetime64(
        -np.iinfo(np.int64).max, 'us'
    )
    with described('duckdb', data, options(True), tmp_path) as schema:
        query = PredictiveQuery(THROUGH, schema)
        with pytest.warns(match=r'\[TIME_VALUES_UNREAD\] orders\.ordered_at'):
            got = query.labels(100, anchor_time=MARCH)
    assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == {1: 1.0, 2: 1.0}


@ROUTES
def test_the_model_input_holds_a_far_later_date_as_empty(
    route: str, tmp_path: Path
) -> None:
    """The model input holds a row whose later date is far with that date
    empty, said once, and no row whose first date is far.

    Assumptions:
    - Predicted at 2024-04-01 for stores 1 and 2: orders 0, 1, 3, 4 and 5
      were placed before; order 2, placed in 2400, is left out.
    - Order 3's shipping date is far; the others' are before the anchor.
    - Only this client's own warnings are compared.
    """
    with shop_on(route, tmp_path, SHIPPED) as asked:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = asked.materialize(indices=[1, 2], anchor_time=APRIL)
    orders = request.payloads[0]['predict']['related_tables']['orders']
    at = {name: i for i, name in enumerate(orders['columns'])}
    sent = sorted(
        (day(row[at['ordered_at']]), day(row[at['shipped_at']]))
        for row in orders['rows']
    )
    said = [
        str(w.message)
        for w in caught
        if issubclass(w.category, OWN) and 'orders.shipped_at' in str(w.message)
    ]

    assert sent == [
        ('2024-01-01', '2024-01-02'),
        ('2024-01-02', '2024-01-03'),
        ('2024-03-03', '2024-03-05'),
        ('2024-03-04', '2024-03-06'),
        ('2024-03-05', None),
    ]
    assert said == [READ_EMPTY]


@ROUTES
def test_a_second_materialize_asks_the_same(route: str, tmp_path: Path) -> None:
    """A second request from the same query, over the same far dates, is
    the first one again.

    Assumptions:
    - `SHIPPED` for stores 1 and 2 at 2024-04-01, asked twice.
    """
    with shop_on(route, tmp_path, SHIPPED) as asked:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            first, second = (
                json.dumps(
                    asked.materialize(
                        indices=[1, 2], anchor_time=APRIL
                    ).payloads,
                    default=str,
                    sort_keys=True,
                )
                for _ in range(2)
            )

    assert first == second
