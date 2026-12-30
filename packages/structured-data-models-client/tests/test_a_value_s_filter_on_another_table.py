# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A query for each value of a column (`FOR EACH orders.item`) whose entity
filter or static target names a column of another table.

Each value reaches many `users` rows, through its `orders`, so a column of
`users` has no one value for it: the entity filter `WHERE users.segment =
'a'` is refused. The static target `users.age > 30` is refused too, as is
any target for each value that aggregates nothing. The count
`COUNT(orders.* WHERE users.segment = 'a', -INF, 0, days) > 0` reads the
segment on each order by its one link to `users`, and keeps the same
examples on every source.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shop_on_three_sources import SOURCES, asked, refused_with

FILTERED = (
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.item '
    "WHERE users.segment = 'a'"
)
COUNTED = (
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.item '
    "WHERE COUNT(orders.* WHERE users.segment = 'a', -INF, 0, days) > 0"
)
TARGET = 'PREDICT users.age > 30 FOR EACH orders.item'


def examples(got: object) -> set[tuple[object, object, object]]:
    context = got.context()  # type: ignore[attr-defined]
    return set(
        zip(
            context['__kumo_entity_ref_0'],
            context['__kumo_anchor_time'],
            context['TARGET'],
            strict=True,
        )
    )


def test_a_value_s_filter_on_another_table_is_refused() -> None:
    """A filter on a column of `users` for each item is refused.

    Assumptions:
    - Each item reaches many users through its orders.
    """
    assert refused_with(FILTERED) == 'PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER'


@pytest.mark.parametrize('source', SOURCES)
def test_a_value_s_count_of_orders_on_another_table_answers_alike(
    source: str, tmp_path: Path
) -> None:
    """The count of an item's orders by users of segment `a` keeps the
    same examples on every source as on frames.

    Assumptions:
    - `users.segment` is read on each order by its one link to `users`.
    """
    got = asked(COUNTED, source, tmp_path, indices=['x', 'y'])
    want = asked(COUNTED, 'frames', tmp_path, indices=['x', 'y'])

    assert examples(got) == examples(want)
    assert len(examples(want))


def test_a_value_s_target_on_another_table_is_refused_by_its_code() -> None:
    """A static target on a column of `users` for each item is refused:
    the target aggregates nothing.

    Assumptions:
    - `users.age > 30` reads a column, not an aggregation.
    """
    assert refused_with(TARGET) == 'PQL_TARGET_GROUP_NOT_AGGREGATED'


@pytest.mark.parametrize('source', SOURCES)
def test_a_value_s_target_on_another_table_is_refused(
    source: str, tmp_path: Path
) -> None:
    """The refusal of a static target on a column of `users` names the
    values it is asked for and no internal name.

    Assumptions:
    - `users.age > 30` reads a column, not an aggregation.
    """
    got = asked(TARGET, source, tmp_path, indices=['x'])

    assert got.error is not None
    assert got.error.code == 'INVALID_REQUEST'
    text = str(got.error)
    assert 'values of orders.item' in text
    assert '__kumo' not in text
