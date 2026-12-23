# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An entity filter mixing a column condition and an aggregate.

`FOR EACH customers.cid WHERE customers.segment = 'retail' OR COUNT(...) > 0`
and its `AND`, `NOT` and nested forms, with an ordinary primary-key entity.
The context examples at every anchor are the customers a direct computation
keeps, in memory and over DuckDB. A finite window works today; an open start
(`-INF`) fails with `INTERNAL_ERROR` however it is combined.

The fixture is `test_per_value_entities.py`'s; the Java twin is
`MixedEntityFilterTest.java`; the design is
`docs/development/designs/mixed-entity-filter.md`.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest
from test_per_value_entities import (
    ANCHOR,
    WINDOW,
    customers,
    duckdb_schema,
    instances,
    materialize,
    schema,
    transactions,
)

TARGET = (
    'PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH customers.cid '
    'WHERE '
)
COL = "customers.segment = 'retail'"
VIP = 'customers.vip = True'
FINITE = 'COUNT(transactions.*, -30, 0, days) > 0'
OPEN = 'COUNT(transactions.*, -INF, 0, days) > 0'

# Each filter, with AGG for its aggregate, and what it keeps from whether a
# customer meets the column condition, the aggregate and the vip condition.
Keeps = Callable[[bool, bool, bool], bool]
CASES: list[tuple[str, Keeps]] = [
    ('AGG', lambda c, a, v: a),
    ('NOT AGG', lambda c, a, v: not a),
    (f'{COL} AND AGG', lambda c, a, v: c and a),
    (f'{COL} OR AGG', lambda c, a, v: c or a),
    (f'AGG OR {COL}', lambda c, a, v: a or c),
    (f'{COL} AND NOT AGG', lambda c, a, v: c and not a),
    (f'{COL} OR NOT AGG', lambda c, a, v: c or not a),
    (f'NOT ({COL} OR AGG)', lambda c, a, v: not (c or a)),
    (f'NOT ({COL} AND AGG)', lambda c, a, v: not (c and a)),
    (f'({COL} AND AGG) OR {VIP}', lambda c, a, v: (c and a) or v),
    (f'({COL} OR AGG) AND {VIP}', lambda c, a, v: (c or a) and v),
]
PARAMS = [
    pytest.param(where, keeps, source, id=f'{source}: {where}')
    for where, keeps in CASES
    for source in ('memory', 'duckdb')
]


def active(anchor: pd.Timestamp, open_start: bool) -> set[int]:
    """The customers with a transaction in the window up to `anchor`."""
    rows = transactions()
    since = rows['at'] > anchor - WINDOW if not open_start else True
    return set(rows[since & (rows['at'] <= anchor)].cid)


def check(where: str, keeps: Keeps, source: str, open_start: bool) -> None:
    if source == 'duckdb':
        pytest.importorskip('duckdb')
        described = duckdb_schema()
    else:
        described = schema()
    query = TARGET + where.replace('AGG', OPEN if open_start else FINITE)
    request, _ = materialize(query, described, [0, 1, 2])
    frame = instances(request)
    anchors = pd.to_datetime(frame['__kumo_anchor_time']).dt.tz_localize(None)
    assert ANCHOR in set(anchors)
    people = customers()
    for anchor in sorted(set(anchors)):
        got = sorted(
            frame[anchors == anchor]['__kumo_entity_ref_0'].astype(int)
        )
        hits = active(anchor, open_start)
        want = [
            int(row.cid)
            for row in people.itertuples()
            if row.joined <= anchor
            and keeps(row.segment == 'retail', row.cid in hits, bool(row.vip))
        ]
        assert got == want, anchor


@pytest.mark.parametrize(('where', 'keeps', 'source'), PARAMS)
def test_a_finite_window_keeps_the_customers_the_filter_keeps(
    where, keeps, source
):
    """Works today: a guard."""
    check(where, keeps, source, open_start=False)


@pytest.mark.parametrize(('where', 'keeps', 'source'), PARAMS)
def test_an_open_start_keeps_the_customers_the_filter_keeps(
    where, keeps, source
):
    """Fails today with INTERNAL_ERROR, in every combination."""
    check(where, keeps, source, open_start=True)
