# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`COUNT_DISTINCT`, `FIRST` and `LAST` over a window (G3, owner, 1 Dec).

Each aggregates the rows a user's window holds, as every aggregation does:
`COUNT_DISTINCT` the distinct values (0 with no row), `FIRST` and `LAST`
the value of the earliest and the latest row (no label with no row). A
number's is a regression; a category's a class of its own values. Each
context label is checked against pandas, on every source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from shop_on_three_sources import SOURCES, asked, tables

WINDOW = pd.Timedelta(days=30)


def expected(aggregation: str, column: str, user: Any, anchor: Any) -> Any:
    orders = tables()['orders']
    rows = orders[
        (orders['user_id'] == user)
        & (orders['at'] > anchor)
        & (orders['at'] <= anchor + WINDOW)
    ].sort_values('at')
    values = rows[column]
    if aggregation == 'COUNT_DISTINCT':
        return float(values.nunique())
    if values.empty:
        return None
    return values.iloc[0] if aggregation == 'FIRST' else values.iloc[-1]


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'aggregation, column, task',
    [
        ('COUNT_DISTINCT', 'item', 'regression'),
        ('COUNT_DISTINCT', 'amount', 'regression'),
        ('FIRST', 'amount', 'regression'),
        ('LAST', 'amount', 'regression'),
        ('FIRST', 'item', 'multiclass_classification'),
        ('LAST', 'item', 'multiclass_classification'),
    ],
)
def test_each_label_is_the_window_s_rows_folded(
    source: str, aggregation: str, column: str, task: str, tmp_path: Path
) -> None:
    query = (
        f'PREDICT {aggregation}(orders.{column}, 0, 30, days) '
        'FOR EACH users.user_id'
    )

    got = asked(query, source, tmp_path)

    assert got.request.task.kind == task
    context = got.context()
    assert len(context)
    for user, label, at in zip(
        context['__kumo_entity_ref_0'],
        context['TARGET'],
        context['__kumo_anchor_time'],
        strict=True,
    ):
        anchor = pd.Timestamp(at).tz_localize(None)
        want = expected(aggregation, column, user, anchor)
        assert want is not None, (user, anchor)
        if isinstance(want, float):
            assert label == pytest.approx(want), (user, anchor)
        else:
            assert label == want, (user, anchor)


@pytest.mark.parametrize('source', SOURCES)
def test_last_compared_is_a_binary_question(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        "PREDICT LAST(orders.item, 0, 30, days) = 'x' FOR EACH users.user_id",
        source,
        tmp_path,
    )

    assert got.request.task.kind == 'binary_classification'
    context = got.context()
    for user, label, at in zip(
        context['__kumo_entity_ref_0'],
        context['TARGET'],
        context['__kumo_anchor_time'],
        strict=True,
    ):
        anchor = pd.Timestamp(at).tz_localize(None)
        want = expected('LAST', 'item', user, anchor)
        assert label == (want == 'x'), (user, anchor)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'column, stype', [('item', 'text'), ('at', 'timestamp')]
)
def test_a_distinct_count_of_free_text_or_a_time_is_a_count(
    source: str, column: str, stype: str, tmp_path: Path
) -> None:
    # A distinct count is a count whatever its column holds: free text
    # and a time are counted as any other column is.
    got = asked(
        f'PREDICT COUNT_DISTINCT(orders.{column}, 0, 30, days) '
        'FOR EACH users.user_id',
        source,
        tmp_path,
        stypes={('orders', column): stype},
    )

    assert got.request.task.kind == 'regression'
    context = got.context()
    assert len(context)
    for user, label, at in zip(
        context['__kumo_entity_ref_0'],
        context['TARGET'],
        context['__kumo_anchor_time'],
        strict=True,
    ):
        anchor = pd.Timestamp(at).tz_localize(None)
        want = expected('COUNT_DISTINCT', column, user, anchor)
        assert label == pytest.approx(want), (user, anchor)
