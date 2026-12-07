# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sums and means are exact and rounded once (`exact-label-sums.md`): the
same rows in another order give the same label bits on every source, and
large values that cancel leave the small one."""

from __future__ import annotations

import math
import random
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from composite_backends import Link, World
from test_composite_keys_adversarial import ANCHOR, GIVEN, ask, on, opened

from sdm_client import PredictiveQuery, StructuredDataError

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


def numeric_world(values: list, dtype: pa.DataType, seed: int) -> World:
    """One valued customer, one all-null customer, and one empty customer.

    Repeat each window so materialization and direct labels see the same sum.
    """
    rows = [
        {'cid': cid, 'amount': value, 't': ANCHOR + day * DAY}
        for day in (-55, -25, 5)
        for cid, value in [
            *[(0, value) for value in values],
            (0, None),
            (1, None),
        ]
    ]
    random.Random(seed).shuffle(rows)
    for oid, row in enumerate(rows):
        row['oid'] = oid
    return World(
        {
            'customers': pa.table({'cid': [0, 1, 2]}),
            'orders': pa.Table.from_pylist(
                rows,
                schema=pa.schema(
                    [
                        ('cid', pa.int64()),
                        ('amount', dtype),
                        ('t', pa.timestamp('us')),
                        ('oid', pa.int64()),
                    ]
                ),
            ),
        },
        {'customers': ('cid',), 'orders': ('oid',)},
        [Link('orders', ('cid',), 'customers', ('cid',))],
        {'orders': 't'},
    )


NUMERIC_CASES = [
    pytest.param(pa.int64(), [2**63 - 1] * 2, 2**64, id='integer-positive'),
    pytest.param(pa.int64(), [-(2**63)] * 2, -(2**64), id='integer-negative'),
    pytest.param(
        pa.int64(),
        [2**63 - 1, 7, 2**63 - 1, -(2**63 - 1), -(2**63 - 1)],
        7.0,
        id='integer-cancellation',
    ),
    pytest.param(
        pa.decimal128(38, 1),
        [
            Decimal('9e36'),
            Decimal('0.1'),
            Decimal('9e36'),
            Decimal('-9e36'),
            Decimal('-9e36'),
        ],
        0.10000000149011612,
        id='decimal-cancellation-rounding',
    ),
    pytest.param(
        pa.float32(),
        [np.finfo(np.float32).max] * 2
        + [-np.finfo(np.float32).max] * 2
        + [3.25],
        3.25,
        id='float-cancellation',
    ),
    pytest.param(
        pa.float64(),
        [16777217.0, -16777216.0],
        0.0,
        id='existing-double-input-conversion',
    ),
]


@on(GIVEN)
@pytest.mark.parametrize('dtype,values,want', NUMERIC_CASES)
def test_numeric_totals_keep_types_and_round_only_the_final_sum(
    dtype: pa.DataType,
    values: list,
    want: float,
    route: tuple[str, str],
    tmp_path: Path,
) -> None:
    if route[0] == 'sqlite' and pa.types.is_decimal(dtype):
        pytest.skip(
            'SQLite stores decimals as floats, not exact decimal values'
        )
    for seed in range(2):
        folder = tmp_path / str(seed)
        folder.mkdir()
        tables = numeric_world(values, dtype, seed)
        original = tables.tables['orders']
        with opened(tables, route, folder) as got:
            assert got.schema is not None, got.error
            source_dtype = got.schema['orders']['amount'].dtype
            query = (
                'PREDICT SUM(orders.amount, 0, 30, days) FOR EACH customers.cid'
            )
            labels = PredictiveQuery(query, got.schema).labels(
                10, anchor_time=ANCHOR
            )
            assert labels.TARGET.dtype == np.dtype('float32')
            assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
                0: want,
                1: 0.0,
                2: 0.0,
            }
            assert (labels.ANCHOR_TIMESTAMP == ANCHOR).all()
            answer = ask(got, query, indices=[0, 1, 2])
            assert answer.error is None, answer.error
            actual = {
                (row.entity, row.anchor): row.label
                for row in answer.labels().itertuples()
            }
            assert actual == {
                (cid, ANCHOR - day * DAY): want if cid == 0 else 0.0
                for cid in range(3)
                for day in (0, 30)
            }
            assert got.schema['orders']['amount'].dtype == source_dtype
        assert tables.tables['orders'].equals(original)
        assert tables.tables['orders'].schema.field('amount').type == dtype


@on(
    [
        r
        for r in GIVEN
        if r[0] in ('duckdb', 'postgres', 'custom', 'partner-filters', 'sqlkit')
    ]
)
def test_filtered_sums_discard_extra_source_rows_before_adding(
    route: tuple[str, str],
    tmp_path: Path,
) -> None:
    big = 2**63 - 1
    with opened(
        numeric_world([big, big, -big, -big, 7], pa.int64(), 1), route, tmp_path
    ) as got:
        assert got.schema is not None, got.error
        query = (
            'PREDICT SUM(orders.amount WHERE orders.amount < 7, 0, 30, days) '
            'FOR EACH customers.cid'
        )
        labels = PredictiveQuery(query, got.schema).labels(
            10, anchor_time=ANCHOR
        )
        assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
            0: -(2**64),
            1: 0.0,
            2: 0.0,
        }


@on([r for r in GIVEN if r[0] != 'sqlite'])
@pytest.mark.parametrize(
    'dtype,values,want_mean',
    [
        pytest.param(
            pa.float32(),
            [np.finfo(np.float32).max] * 2,
            float(np.finfo(np.float32).max),
            id='float',
        ),
        pytest.param(
            pa.decimal128(38, 1),
            [Decimal('9e36')] * 40 + [Decimal('0.1')],
            float(np.float32(8.780487804878049e36)),
            id='decimal',
        ),
    ],
)
def test_a_total_outside_float32_reports_the_model_range(
    dtype: pa.DataType,
    values: list,
    want_mean: float,
    route: tuple[str, str],
    tmp_path: Path,
) -> None:
    with opened(numeric_world(values, dtype, 0), route, tmp_path) as got:
        assert got.schema is not None, got.error
        query = 'PREDICT SUM(orders.amount, 0, 30, days) FOR EACH customers.cid'
        with pytest.raises(StructuredDataError, match='float32.*range'):
            PredictiveQuery(query, got.schema).labels(10, anchor_time=ANCHOR)
        answer = ask(got, query, indices=[0])
        assert answer.error is not None
        assert 'float32' in str(answer.error) and 'range' in str(answer.error)
        mean = PredictiveQuery(query.replace('SUM', 'AVG'), got.schema).labels(
            10, anchor_time=ANCHOR
        )
        assert mean.ENTITY.tolist() == [0]
        assert mean.TARGET.tolist() == [want_mean]
