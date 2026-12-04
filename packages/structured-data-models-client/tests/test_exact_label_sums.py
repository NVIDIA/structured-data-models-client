# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sums and means are exact and rounded once (`exact-label-sums.md`): the
same rows in another order give the same label bits on every source, and
large values that cancel leave the small one."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from composite_backends import Link, World
from test_composite_keys_adversarial import ANCHOR, GIVEN, ask, on, opened

DAY = pd.Timedelta(days=1)


def world(seed: int) -> World:
    """Two customers; every 10 days each has values that cancel (1e8,
    -1e8) and small ones, its rows in an order set by `seed`."""
    values = [1e8, -1e8, 3.3, 0.1, 7.25, -2.5, 1e8, -1e8, 0.7]
    rows = []
    for cid in range(2):
        for block in range(-7, 4):
            for i, value in enumerate(values):
                rows.append(
                    {
                        'cid': cid,
                        'amount': value * (cid + 1),
                        't': ANCHOR
                        + block * 10 * DAY
                        + i * pd.Timedelta(hours=1),
                    }
                )
    random.Random(seed).shuffle(rows)
    for oid, row in enumerate(rows):
        row['oid'] = oid
    orders = pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                ('cid', pa.int64()),
                ('amount', pa.float32()),
                ('oid', pa.int64()),
                ('t', pa.timestamp('us')),
            ]
        ),
    )
    customers = pa.table({'cid': pa.array(range(2), pa.int64())})
    return World(
        {'customers': customers, 'orders': orders},
        {'customers': ('cid',), 'orders': ('oid',)},
        [Link('orders', ('cid',), 'customers', ('cid',))],
        {'orders': 't'},
    )


def exact(values: list[float], divisor: int = 1) -> np.float32:
    """The exact sum of the float32 values over `divisor`, rounded to float32."""
    held = [float(np.float32(v)) for v in values]
    return np.float32(math.fsum(held) / divisor)


@on(GIVEN)
@pytest.mark.parametrize('aggregation', ['SUM', 'AVG'])
def test_a_sum_is_exact_and_the_same_in_any_row_order(
    aggregation: str, route: tuple[str, str], tmp_path: Path
) -> None:
    seen: dict[tuple[int, pd.Timestamp], np.float32] = {}
    for seed in range(3):
        folder = tmp_path / str(seed)
        folder.mkdir()
        with opened(world(seed), route, folder) as got:
            answer = ask(
                got,
                f'PREDICT {aggregation}(orders.amount, 0, 30, days) '
                'FOR EACH customers.cid',
                indices=[0, 1],
            )
            assert answer.error is None, answer.error
            orders = got.oracle('SELECT * FROM orders')
            for _, row in answer.labels().iterrows():
                window = orders[
                    (orders['cid'] == row['entity'])
                    & (orders['t'] > row['anchor'])
                    & (orders['t'] <= row['anchor'] + 30 * DAY)
                ]['amount'].tolist()
                if not window:
                    continue
                want = exact(window, len(window) if aggregation == 'AVG' else 1)
                label = np.float32(row['label'])
                assert label.tobytes() == want.tobytes(), (row, window)
                key = (row['entity'], row['anchor'])
                if key in seen:
                    assert label.tobytes() == seen[key].tobytes()
                seen[key] = label
