# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Times held in a zone (`docs/development/designs/zoned-times.md`).

A time column held with a zone is read as its UTC instant on every
source, so a window counts the same rows on a caller's own Source as on
frames or a database, across a daylight-saving change.

Every label is checked against pandas, on every source.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened
from test_window_on import SOURCES, _partner, check

from sdm_client import PredictiveQuery, Relationship, Schema

DAY = pd.Timedelta(days=1)


def world(zone: str) -> dict[str, pd.DataFrame]:
    """Orders over a year, held in `zone`, so some fall on each side of a
    daylight-saving change."""
    rng = random.Random(11)
    start = pd.Timestamp('2024-01-01', tz=zone)
    times = [
        start
        + rng.randrange(0, 360) * DAY
        + rng.randrange(0, 24) * pd.Timedelta(hours=1)
        for _ in range(200)
    ]
    orders = pd.DataFrame(
        {
            'order_id': range(1, 201),
            'customer_id': [rng.randrange(1, 11) for _ in range(200)],
            'order_date': pd.Series(times, dtype=f'datetime64[us, {zone}]'),
        }
    )
    return {
        'customers': pd.DataFrame({'customer_id': range(1, 11)}),
        'orders': orders,
    }


@pytest.mark.parametrize('zone', ['UTC', 'America/New_York'])
@pytest.mark.parametrize('source', SOURCES)
def test_a_zoned_time_is_its_utc_instant(
    source: str, zone: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    if source == 'sqlite' and zone != 'UTC':
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason='B43: SQLite holds a zoned time as text with an offset, '
                'read as if the offset were not there',
            )
        )
    data = world(zone)
    given: dict[str, Any] = {
        'primary_keys': {'customers': 'customer_id', 'orders': 'order_id'},
        'time_columns': {'orders': 'order_date'},
        'relationships': [
            Relationship('orders', 'customer_id', 'customers', 'customer_id')
        ],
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
        got = PredictiveQuery(
            'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id',
            schema,
        ).labels(60)
    o = data['orders']
    utc = o.order_date.dt.tz_convert('UTC').dt.tz_localize(None)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (o.customer_id == customer)
                & (utc > anchor)
                & (utc <= anchor + 30 * DAY)
            ).sum()
        )

    check(got, expected)
