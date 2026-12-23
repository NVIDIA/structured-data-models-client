# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A target's filter may hold an aggregation whose window covers the target's.

Both windows are in one unit. A forecast moves the nested window with each
step. Examples step back by the target's own window.
"""

import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from customer_journeys import ANCHOR, frame
from test_linked_dates import described
from test_nested_count_filters import shop

from sdm_client import KumoRelational, PredictiveQuery, Request
from sdm_client.errors import StructuredDataError

ITEMS = "COUNT(OrderItems.* WHERE OrderItems.ProductKey = 'X', {})"
SOURCES = ['frames', 'duckdb']
# Orders placed in the 30 days after ANCHOR, with items around it.
AROUND = (
    (50, 7, 10, 'X', 20),
    (51, 8, 12, 'X', -5),
    (52, 9, 14, 'X', -20),
    (53, 10, 16, 'X', 35),
    (54, 11, 18, 'Y', 20),
    (55, 12, 40, 'X', 20),
)


def target(inner: str, outer: str = '0, 30, days') -> str:
    """Counts each customer's orders in `outer` with an X item in `inner`."""
    return (
        f'PREDICT COUNT(Orders.* WHERE {ITEMS.format(inner)} > 0, {outer}) '
        'FOR EACH Customers.CustomerKey'
    )


def counted(labels: dict[Any, float]) -> dict[Any, float]:
    """The labels that are not 0."""
    return {key: label for key, label in labels.items() if label}


def drawn(payload: dict[str, Any]) -> dict[tuple[int, pd.Timestamp], float]:
    """Each context example's label, by its customer and anchor."""
    context = frame(payload['context']['instance_table'])
    return {
        (customer, pd.Timestamp(at).tz_localize(None)): label
        for customer, at, label in zip(
            context.__kumo_entity_ref_0,
            context.__kumo_anchor_time,
            context.TARGET,
            strict=True,
        )
    }


class Ahead:
    """The shop, with paid orders placed after ANCHOR, one item each."""

    def __init__(self, *orders: tuple[int, int, int, str, int]) -> None:
        """Takes each order's key, customer and day placed, then its item's
        product and day. Days count from ANCHOR. The item takes the order's
        key."""
        self.data, self.options = shop()
        rows = pd.DataFrame(
            orders,
            columns=['key', 'customer', 'placed', 'product', 'item_day'],
        )
        added = {
            'Orders': pd.DataFrame(
                {
                    'OrderKey': rows.key,
                    'CustomerKey': rows.customer,
                    'Status': 'paid',
                    'OrderDate': ANCHOR + pd.to_timedelta(rows.placed, 'D'),
                }
            ),
            'OrderItems': pd.DataFrame(
                {
                    'ItemKey': rows.key,
                    'OrderKey': rows.key.astype('Int64'),
                    'ProductKey': rows['product'],
                    'ItemDate': ANCHOR + pd.to_timedelta(rows.item_day, 'D'),
                }
            ),
        }
        for table, more in added.items():
            self.data[table] = pd.concat(
                [self.data[table], more], ignore_index=True
            )

    def labels(self, source: str, scratch: Path, text: str) -> dict[int, float]:
        """Each customer's label for `text` at ANCHOR."""
        with described(source, self.data, self.options, scratch) as schema:
            labels = PredictiveQuery(text, schema).labels(
                100, anchor_time=ANCHOR
            )
        return labels.set_index('ENTITY').TARGET.to_dict()

    def materialized(
        self, source: str, scratch: Path, text: str, **options: Any
    ) -> Request:
        """The request `text` gathers for the relational model."""
        with described(source, self.data, self.options, scratch) as schema:
            return PredictiveQuery(text, schema).materialize(
                model=KumoRelational(), **options
            )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'inner,expected',
    [
        ('0, 30, days', {7: 1.0}),
        ('-INF, 30, days', {7: 1.0, 8: 1.0, 9: 1.0}),
        ('-10, 40, days', {7: 1.0, 8: 1.0, 10: 1.0}),
    ],
)
def test_a_covering_nested_window_counts_around_the_anchor(
    source: str, inner: str, expected: dict, tmp_path: Path
) -> None:
    """An order in the 30 days after ANCHOR is counted when its X item
    falls in the nested window around ANCHOR.

    Assumptions:
    - Customers 7 to 10 each have one order, placed on days 10 to 16.
      Their X items are on days 20, -5, -20 and 35, in that order.
    - Customer 11's order holds a Y item. Customer 12's is placed on day
      40, after the target's window.
    - The target's own window counts customer 7. An open start adds 8
      and 9. Days -10 to 40 add 8 and 10.
    """
    labels = Ahead(*AROUND).labels(source, tmp_path, target(inner))
    assert len(labels) == 24
    assert counted(labels) == expected


@pytest.mark.parametrize(
    'inner,wrong',
    [
        ('5, 30, days', 'starts at 5, after 0'),
        ('5, 20, days', 'starts at 5, after 0 and ends at 20, before 30'),
    ],
)
def test_a_nested_window_that_does_not_cover_is_refused(
    inner: str, wrong: str, tmp_path: Path
) -> None:
    """A nested window that starts after the target's, or also ends
    before it, is refused with the window to write. That one is answered.

    Assumptions:
    - The orders of the covering test. The window to write is the
      target's own, which counts customer 7 only.
    """
    orders = Ahead(*AROUND)
    with pytest.raises(StructuredDataError) as error:
        orders.labels('frames', tmp_path, target(inner))
    assert error.value.details['reason'] == (
        'PQL_TIME_NESTED_WINDOW_NOT_COVERED'
    )
    message = str(error.value)
    assert f'Its window {wrong}.' in message
    (instead,) = re.findall(r"Write '(.*)' instead\.$", message)
    assert instead == ITEMS.format('0, 30, days')
    text = target(inner).replace(ITEMS.format(inner), instead)
    assert counted(orders.labels('frames', tmp_path, text)) == {7: 1.0}


@pytest.mark.parametrize(
    'inner,outer,ending',
    [
        (
            '0, 1, months',
            '0, 30, days',
            'Write both windows in days, or both in months.',
        ),
        (
            '0, 30, days',
            '0, 1, months',
            'Write both windows in months, or both in days.',
        ),
    ],
)
def test_a_nested_window_in_another_unit_is_refused(
    inner: str, outer: str, ending: str, tmp_path: Path
) -> None:
    """A nested window in another unit than the target's is refused, and
    the refusal names both units.

    Assumptions:
    - Either window may be the one in months.
    """
    with pytest.raises(StructuredDataError) as error:
        Ahead(*AROUND).labels('frames', tmp_path, target(inner, outer))
    assert error.value.details['reason'] == (
        'PQL_TIME_NESTED_WINDOW_UNITS_DIFFER'
    )
    message = str(error.value)
    assert f"The window of '{ITEMS.format(inner)}' is in" in message
    assert message.endswith(ending)


@pytest.mark.parametrize('source', SOURCES)
def test_a_forecast_moves_its_nested_window_with_each_step(
    source: str, tmp_path: Path
) -> None:
    """Each step of a forecast moves the nested window with the target's
    window, and counts by the moved one.

    Assumptions:
    - Each step's examples are drawn at ANCHOR.
    - Customer 3's orders, with their X items: day 5 (item day 6), 35
      (40), 65 (20), 70 (75) and 80 (85).
    - Steps 1 to 3 count 1, 1 and 2. A nested window left at days 0 to
      30 would count 1, 0 and 1.
    """
    orders = Ahead(
        (30, 3, 5, 'X', 6),
        (31, 3, 35, 'X', 40),
        (32, 3, 65, 'X', 20),
        (33, 3, 70, 'X', 75),
        (34, 3, 80, 'X', 85),
    )
    text = target('0, 30, days').replace(
        ' FOR EACH', ' FORECAST 3 TIMEFRAMES FOR EACH'
    )
    request = orders.materialized(
        source,
        tmp_path,
        text,
        indices=[3],
        anchor_time=ANCHOR + pd.Timedelta(days=90),
        context_anchor_time=ANCHOR,
        num_context_samples=48,
    )
    steps = [('0, 30, days', 1.0), ('30, 60, days', 1.0), ('60, 90, days', 2.0)]
    for part, (window, count) in zip(request.parts, steps, strict=True):
        assert part.query == target(window, window)
        (payload,) = part.payloads
        labels = drawn(payload)
        assert {at for _, at in labels} == {ANCHOR}
        assert len(labels) == 24
        assert counted(labels) == {(3, ANCHOR): count}


@pytest.mark.parametrize('source', SOURCES)
def test_a_nested_target_steps_by_its_own_window(
    source: str, tmp_path: Path
) -> None:
    """Examples step back by the target's own 30 days, from 40 days
    before the prediction, where the nested window ends.

    Assumptions:
    - The prediction is at day 120. The nested window runs from 10 days
      before each example's anchor to 40 days after it.
    - Examples reach back to day -10, where the shop's orders and items
      begin: days 80, 50, 20 and -10. Steps of 50 days, the nested
      window's length, would give days 80 and 30.
    - Customer 5's orders on days 85, 55 and 25 have X items on days 119,
      88 and 15, each inside its example's nested window: 1 at days 80,
      50 and 20.
    - Customer 6's orders on days 57 and 27 have X items on days 91 and
      9, each just outside its example's nested window: 0.
    """
    orders = Ahead(
        (40, 5, 25, 'X', 15),
        (41, 5, 55, 'X', 88),
        (42, 5, 85, 'X', 119),
        (43, 6, 57, 'X', 91),
        (44, 6, 27, 'X', 9),
    )
    request = orders.materialized(
        source,
        tmp_path,
        target('-10, 40, days'),
        indices=[5],
        anchor_time=ANCHOR + pd.Timedelta(days=120),
        num_context_samples=200,
    )
    (payload,) = request.payloads
    labels = {
        (customer, (at - ANCHOR).days): label
        for (customer, at), label in drawn(payload).items()
    }
    assert {day for _, day in labels} == {80, 50, 20, -10}
    assert len(labels) == 24 * 4
    assert counted(labels) == {(5, 80): 1.0, (5, 50): 1.0, (5, 20): 1.0}
