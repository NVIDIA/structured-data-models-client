# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A table's time where it is not a timestamp column of its own (G1, G2,
owner, 1 and 3 Dec).

- Read through a link: `ON orders.date_id -> dates.date_id -> dates.date`
  counts each order by the `date` of the `dates` row its `date_id` points
  at. With one link to `dates`, `ON dates.date` is that path; with
  several, it is refused, listing them. A schema time spelled through a
  link is no column.
- A `YYYYMMDD` integer: `time_columns={'orders': 'date_id'}` reads
  `20240301` as 1 March 2024. A number that is no date stops the run; one
  naming a date outside the years 1677 to 2262 leaves its row out, said.
- The key: `dates` keyed by its `YYYYMMDD` integer is timed by it too.

Every orders row's own timestamp `at` is the date its `date_id` names, so
each of these asks the question `time_columns={'orders': 'at'}` asks, and
the context must be the same, label for label, on every source.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from shop_on_three_sources import (
    ANCHOR,
    ITEM_LINKS,
    KEYS,
    LINKS,
    SOURCES,
    asked,
    tables,
    with_items,
)

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client._rust.errors import render
from sdm_client.errors import StructuredDataError

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id'
#: Each order's date, read through its `date_id`.
THROUGH_A_LINK = 'orders.date_id -> dates.date_id -> dates.date'


def on(query: str, date: str) -> str:
    """`query` with its window counted by `date`."""
    return query.replace(', 0, 30, days)', f', 0, 30, days ON {date})')


def examples(got: Any) -> set[tuple[Any, Any, Any]]:
    context = got.context()
    return set(
        zip(
            context['__kumo_entity_ref_0'],
            context['__kumo_anchor_time'],
            context['TARGET'],
            strict=True,
        )
    )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'times,query',
    [
        ({'orders': None}, on(COUNT, THROUGH_A_LINK)),
        ({'orders': None}, on(COUNT, 'dates.date')),
        ({'orders': 'date_id'}, COUNT),
    ],
    ids=['date_id.date', 'dates.date', 'date_id'],
)
def test_a_time_not_of_its_own_column_asks_what_its_own_asks(
    source: str, times: dict[str, Any], query: str, tmp_path: Path
) -> None:
    own = asked(COUNT, source, tmp_path)
    got = asked(query, source, tmp_path, times=times)

    assert examples(got) == examples(own)
    assert not [s for s in got.said if '__kumo_' in s]


@pytest.mark.parametrize('time', ['date_id.date', 'date', 'dates.date'])
def test_a_time_spelled_through_a_link_is_no_column(time: str) -> None:
    """A schema time spelled through a link is refused where it is
    declared: it names no column of the table.

    Assumptions:
    - `orders` has no column of any of these names.
    """
    with pytest.raises(StructuredDataError) as error:
        Schema.from_data(
            tables(),
            primary_keys=KEYS,
            relationships=LINKS,
            time_columns={'orders': time},
        )

    assert error.value.details['reason'] == 'no_column'
    assert error.value.details['column'] == time


def test_two_paths_to_a_time_are_refused_naming_both() -> None:
    shop = tables()
    shop['orders']['ship_id'] = shop['orders']['date_id']
    schema = Schema.from_data(
        shop,
        primary_keys=KEYS,
        time_columns={'orders': None},
        relationships=[
            *LINKS,
            Relationship('orders', 'ship_id', 'dates', 'date_id'),
        ],
    )

    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(on(COUNT, 'dates.date'), schema).labels(
            10, anchor_time=ANCHOR
        )
    text = str(error.value)
    assert error.value.code == 'INVALID_REQUEST'
    assert error.value.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
    assert THROUGH_A_LINK in text
    assert 'orders.ship_id -> dates.date_id -> dates.date' in text


@pytest.mark.parametrize('source', SOURCES)
def test_a_number_that_is_no_date_stops_the_run(
    source: str, tmp_path: Path
) -> None:
    """A `YYYYMMDD` number that names no date stops the run, naming the
    column and the first such number.

    Assumptions:
    - Two orders of user 1 hold 20241301 and then 0; every other order's
      `date_id` names its date.
    """
    shop = tables()
    orders = shop['orders']
    wrong = orders.index[orders['user_id'] == 1][:2]
    orders.loc[wrong, 'date_id'] = [20241301, 0]
    shop['orders'] = orders

    got = asked(COUNT, source, tmp_path, data=shop, times={'orders': 'date_id'})

    assert got.error is not None
    assert got.error.code == 'INVALID_REQUEST'
    assert got.error.message == render(
        'time_number_no_date',
        {
            'column': 'orders.date_id',
            'example': '20241301',
            'format': 'YYYYMMDD',
        },
    )


@pytest.mark.parametrize('source', SOURCES)
def test_a_number_naming_a_far_date_is_left_out_and_said(
    source: str, tmp_path: Path
) -> None:
    """A `YYYYMMDD` number naming a date outside the years 1677 to 2262
    leaves its row out of the run, said once with the rows left out.

    Assumptions:
    - Two orders of user 1 hold 30000101 and 10000101, real dates outside
      those years; every other order's `date_id` names its date.
    """
    shop = tables()
    orders = shop['orders']
    far = orders.index[orders['user_id'] == 1][:2]
    orders.loc[far, 'date_id'] = [30000101, 10000101]
    shop['orders'] = orders
    clean = tables()
    clean['orders'] = orders.drop(index=far)

    got = asked(COUNT, source, tmp_path, data=shop, times={'orders': 'date_id'})
    want = asked(
        COUNT, source, tmp_path, data=clean, times={'orders': 'date_id'}
    )

    assert examples(got) == examples(want)
    said = render(
        'time_values_far',
        {'table': 'orders', 'column': 'orders.date_id', 'rows': 2},
    )
    assert got.said.count(f'[TIME_VALUES_UNREAD] {said}') == 1, got.said


@pytest.mark.parametrize('source', SOURCES)
def test_a_table_is_timed_by_its_key(source: str, tmp_path: Path) -> None:
    got = asked(
        'PREDICT COUNT(orders.*, 0, 7, days) FOR EACH dates.date_id',
        source,
        tmp_path,
        times={'orders': 'at', 'dates': 'date_id'},
        indices=[20240510],
    )

    context = got.context()
    assert len(context)
    for day, at in zip(
        context['__kumo_entity_ref_0'],
        context['__kumo_anchor_time'],
        strict=True,
    ):
        # A day is an entity only from its own time.
        assert pd.Timestamp(str(day)) <= pd.Timestamp(at).tz_localize(None)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'query',
    [
        # Summed by a SQL source in one statement along the route.
        'PREDICT COUNT(orders.user_id -> orders.order_id -> items.order_id '
        '-> items.*, 0, 30, days) FOR EACH users.user_id',
        # No answer over no rows: the draw's check for rows in the window
        # is nested along the route.
        'PREDICT AVG(orders.user_id -> orders.order_id -> items.order_id '
        '-> items.price, 0, 30, days) FOR EACH users.user_id',
        'PREDICT AVG(orders.amount, 0, 30, days) FOR EACH users.user_id',
    ],
)
@pytest.mark.parametrize(
    'times,dates',
    [
        ({'orders': None, 'items': 'at'}, {'orders': THROUGH_A_LINK}),
        ({'orders': 'date_id', 'items': 'at'}, {}),
        (
            {'orders': 'at', 'items': None},
            {'items': f'items.order_id -> orders.order_id -> {THROUGH_A_LINK}'},
        ),
    ],
    ids=['orders-through-a-link', 'orders-yyyymmdd', 'items-through-two'],
)
def test_a_route_across_a_derived_time_asks_what_its_own_asks(
    source: str,
    query: str,
    times: dict[str, Any],
    dates: dict[str, str],
    tmp_path: Path,
) -> None:
    # A route crossing, or ending at, rows dated through their links gives
    # the context their own timestamps give. `ON` names the linked date
    # where the counted table has none of its own.
    counted = re.search(r'(\w+)\.[\w*]+, 0, 30, days\)', query)
    assert counted
    linked = on(query, dates[counted[1]]) if counted[1] in dates else query
    shop = with_items()
    own = asked(
        query,
        source,
        tmp_path,
        data=shop,
        links=ITEM_LINKS,
        times={'orders': 'at', 'items': 'at'},
    )
    got = asked(
        linked,
        source,
        tmp_path,
        data=with_items(),
        links=ITEM_LINKS,
        times=times,
    )

    assert examples(got) == examples(own)
    assert len(examples(own))


@pytest.mark.parametrize('source', SOURCES)
def test_a_filter_on_rows_timed_yyyymmdd_is_some_such_row(
    source: str, tmp_path: Path
) -> None:
    """An entity filter counting the orders of an item up to the anchor
    keeps the same examples with orders timed by `YYYYMMDD` integers.

    Assumptions:
    - Every order's `date_id` names the date of its own `at`.
    """
    query = (
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id '
        "WHERE COUNT(orders.* WHERE orders.item = 'x', -INF, 0, days) > 0"
    )
    own = asked(query, source, tmp_path)
    got = asked(query, source, tmp_path, times={'orders': 'date_id'})

    assert examples(got) == examples(own)
    assert len(examples(own))
