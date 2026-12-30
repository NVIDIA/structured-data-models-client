# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Labels past the end of the data say so, as `materialize()` says it.

Labels at an anchor more than a day after the data's latest time, or whose
window ends after that time, warn under `ANCHOR_AFTER_DATA`. The shop is the
core's (`sdm-testkit/tests/support/store_orders.rs`): stores 1 and 2, and
order `i` of store `i % 2 + 1` on 2024-03-01 plus `i` days, the latest on
2024-03-10. Each label is counted by hand.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from test_a_warning_is_given_once import OWN
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship

#: Each store's orders in the 7 days after an anchor.
ORDERS = 'PREDICT COUNT(orders.*, 0, 7, days) FOR EACH stores.store_id'
#: Each order's amount, at the order's own day.
AMOUNT = 'PREDICT orders.amount FOR EACH orders.order_id'
MARCH_1 = pd.Timestamp('2024-03-01')
DAY = pd.Timedelta(days=1)
OPTIONS = {
    'primary_keys': {'stores': 'store_id', 'orders': 'order_id'},
    'time_columns': {'stores': None, 'orders': 'ordered_at'},
    'relationships': [Relationship('orders', 'store_id', 'stores', 'store_id')],
}
SOURCES = pytest.mark.parametrize('source', ['frames', 'duckdb'])
CODE = '[ANCHOR_AFTER_DATA]'
#: What a run says of an anchor on 2024-04-01, after the latest order.
AFTER = (
    f"{CODE} Anchor timestamp '2024-04-01 00:00:00' is after the latest "
    "timestamp '2024-03-10 00:00:00' in the data. Please make sure this is "
    'intended.'
)


def shop() -> dict[str, pd.DataFrame]:
    """Stores 1 and 2; order `i` of store `i % 2 + 1` on 2024-03-01 plus
    `i` days, its amount `i`."""
    return {
        'stores': pd.DataFrame({'store_id': [1, 2]}),
        'orders': pd.DataFrame(
            {
                'order_id': range(10),
                'store_id': [i % 2 + 1 for i in range(10)],
                'ordered_at': [MARCH_1 + i * DAY for i in range(10)],
                'amount': [float(i) for i in range(10)],
            }
        ),
    }


def own(caught: list[warnings.WarningMessage]) -> list[str]:
    """The words of this client's own warnings among `caught`."""
    return [str(w.message) for w in caught if issubclass(w.category, OWN)]


def labelled(
    source: str, scratch: Path, anchor: Any, query: str = ORDERS
) -> tuple[dict[Any, float], list[str]]:
    """Each entity's label at `anchor` on `source`, and what the run said."""
    with described(source, shop(), OPTIONS, scratch) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            got = PredictiveQuery(query, schema).labels(100, anchor_time=anchor)
    return dict(zip(got.ENTITY, got.TARGET, strict=True)), own(caught)


def window(anchor: str, end: str) -> str:
    """What a run says of labels at `anchor` whose window ends at `end`."""
    return (
        f"{CODE} Labels at anchor timestamp '{anchor}' read a window that "
        f"ends at '{end}', after the latest timestamp '2024-03-10 00:00:00' "
        'in the data. They count only the data up to then. Please make sure '
        'this is intended.'
    )


@SOURCES
def test_labels_after_the_data_say_so_as_materialize_does(
    source: str, tmp_path: Path
) -> None:
    """Labels at an anchor more than a day after the data's latest time
    count nothing and say the anchor is after the data, in the words
    `materialize()` uses.

    Assumptions:
    - The latest order is on 2024-03-10; labelled at 2024-04-01.
    - By hand: no order falls in the 7 days after 2024-04-01, so both
      stores count 0.
    """
    april = pd.Timestamp('2024-04-01')
    with described(source, shop(), OPTIONS, tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            PredictiveQuery(ORDERS, schema).materialize(
                indices=[1, 2], anchor_time=april
            )
    materialized = [said for said in own(caught) if said.startswith(CODE)]

    got, said = labelled(source, tmp_path, april)

    assert got == {1: 0.0, 2: 0.0}
    assert said == materialized == [AFTER]


@SOURCES
@pytest.mark.parametrize(
    ('anchor', 'end', 'expected'),
    [
        ('2024-03-07 00:00:00', '2024-03-14 00:00:00', {1: 1.0, 2: 2.0}),
        ('2024-03-10 12:00:00', '2024-03-17 12:00:00', {1: 0.0, 2: 0.0}),
    ],
    ids=['inside-the-data', 'half-a-day-after'],
)
def test_labels_whose_window_ends_after_the_data_say_so(
    anchor: str,
    end: str,
    expected: dict[int, float],
    source: str,
    tmp_path: Path,
) -> None:
    """Labels whose window ends after the data's latest time count only
    the orders up to it and say so, naming the anchor, the window's end and
    the latest time; also at an anchor less than a day after the latest
    time, which `materialize()` does not hold to be after the data.

    Assumptions:
    - By hand, a window holds the orders after its anchor, up to 7 days on:
      at 2024-03-07, orders 7, 8 and 9, so store 1 (order 8) counts 1 and
      store 2 (orders 7 and 9) 2; at 2024-03-10 12:00, none.
    """
    got, said = labelled(source, tmp_path, pd.Timestamp(anchor))

    assert got == expected
    assert said == [window(anchor, end)]


@SOURCES
@pytest.mark.parametrize(
    'anchor',
    [pd.Timestamp('2024-03-03'), None],
    ids=['window-ends-at-the-latest-time', 'default-anchor'],
)
def test_labels_whose_window_ends_at_the_latest_time_say_nothing(
    anchor: pd.Timestamp | None, source: str, tmp_path: Path
) -> None:
    """Labels whose window ends at the data's latest time say nothing of
    it, given that anchor or by default.

    Assumptions:
    - The default anchor is 2024-03-03 too: its window ends on 2024-03-10,
      the latest order's day.
    - By hand: orders 3 to 9 fall in the window, so store 1 (orders 4, 6
      and 8) counts 3 and store 2 (orders 3, 5, 7 and 9) 4.
    """
    got, said = labelled(source, tmp_path, anchor)

    assert got == {1: 3.0, 2: 4.0}
    assert said == []


@SOURCES
def test_labels_at_each_entity_s_own_time_say_nothing(
    source: str, tmp_path: Path
) -> None:
    """Labels of a static target at each entity's own time say nothing of
    the data's end.

    Assumptions:
    - `AMOUNT` is anchored at each order's day, the latest 2024-03-10.
    - Order `i`'s amount is `i`.
    """
    got, said = labelled(source, tmp_path, 'entity', AMOUNT)

    assert got == {i: float(i) for i in range(10)}
    assert said == []
