# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A table's time where it is not a timestamp column of its own (G1, G2,
owner, 1 and 3 Dec).

- Read through a link: `time_columns={'orders': 'date_id.date'}` is the
  `date` of the `dates` row each order's `date_id` points at. A spelling
  with one path to it (`'date'`, `'dates.date'`) is that path, said; one
  with several is refused, listing them.
- A `YYYYMMDD` integer: `time_columns={'orders': 'date_id'}` reads
  `20240301` as 1 March 2024, and a number that is no date as no time.
- The key: `dates` keyed by its `YYYYMMDD` integer is timed by it too.

Every orders row's own timestamp `at` is the date its `date_id` names, so
each of these asks the question `time_columns={'orders': 'at'}` asks, and
the context must be the same, label for label, on every source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from shop_on_three_sources import ITEM_LINKS, SOURCES, asked, tables, with_items

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id'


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
    'time', ['date_id.date', 'date', 'dates.date', 'date_id']
)
def test_a_time_not_of_its_own_column_asks_what_its_own_asks(
    source: str, time: str, tmp_path: Path
) -> None:
    own = asked(COUNT, source, tmp_path)
    got = asked(COUNT, source, tmp_path, times={'orders': time})

    assert examples(got) == examples(own)
    if time != 'date_id':
        said = [s for s in got.said if 'date_id.date' in s]
        assert len(said) == 1, got.said
        assert '__kumo_' not in said[0]


def test_two_paths_to_a_time_are_refused_naming_both(tmp_path: Path) -> None:
    shop = tables()
    shop['orders']['ship_id'] = shop['orders']['date_id']
    from shop_on_three_sources import LINKS

    from sdm_client import Relationship, Schema
    from sdm_client.errors import StructuredDataError

    with pytest.raises(StructuredDataError) as error:
        Schema.from_data(
            shop,
            primary_keys={
                'users': 'user_id',
                'orders': 'order_id',
                'dates': 'date_id',
            },
            time_columns={'orders': 'date'},
            relationships=[
                *LINKS,
                Relationship('orders', 'ship_id', 'dates', 'date_id'),
            ],
        )
    text = str(error.value)
    assert error.value.code == 'INVALID_REQUEST'
    assert 'date_id.date' in text and 'ship_id.date' in text


@pytest.mark.parametrize('source', SOURCES)
def test_a_number_that_is_no_date_is_no_time(
    source: str, tmp_path: Path
) -> None:
    shop = tables()
    orders = shop['orders']
    # Two orders of user 1 whose day is no date: neither is counted.
    wrong = orders.index[orders['user_id'] == 1][:2]
    orders.loc[wrong, 'date_id'] = [20241301, 0]
    shop['orders'] = orders
    clean = tables()
    clean['orders'] = orders.drop(index=wrong)

    got = asked(COUNT, source, tmp_path, data=shop, times={'orders': 'date_id'})
    want = asked(
        COUNT, source, tmp_path, data=clean, times={'orders': 'date_id'}
    )

    assert examples(got) == examples(want)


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
    'times',
    [
        {'orders': 'date_id.date', 'items': 'at'},
        {'orders': 'date_id', 'items': 'at'},
        {'orders': 'at', 'items': 'order_id.date_id.date'},
    ],
    ids=['orders-through-a-link', 'orders-yyyymmdd', 'items-through-two'],
)
def test_a_route_across_a_derived_time_asks_what_its_own_asks(
    source: str, query: str, times: dict[str, str], tmp_path: Path
) -> None:
    # A table whose time the run derives is held in memory: a route
    # crossing it, or ending at it, is neither summed by the source nor
    # sent a check of its time, and the context is the one its own
    # timestamps give.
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
        query,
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
    # The entity filter on a column many orders hold (owner decision D5)
    # is a count of such orders up to the anchor, read on their time
    # however it is written.
    query = (
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id '
        "WHERE orders.item = 'x'"
    )
    own = asked(query, source, tmp_path)
    got = asked(query, source, tmp_path, times={'orders': 'date_id'})

    assert examples(got) == examples(own)
    assert len(examples(own))
    assert any(
        'filter_read_as_count' in s or "orders.item = 'x'" in s
        for s in got.said
    ), got.said
