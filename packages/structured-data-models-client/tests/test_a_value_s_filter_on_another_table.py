# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A query for each value of a column (`FOR EACH orders.item`) whose entity
filter or static target names a column of another table.

Each value reaches many `users` rows, through its `orders`. The entity
filter `WHERE users.segment = 'a'` holds for a value some of whose orders,
up to the example's anchor, belong to such a user: the count
`COUNT(orders.* WHERE users.segment = 'a', -INF, 0, days) > 0`, read along
the same links, as an entity filter on a column many rows hold means for a
key's entity. `users` has no time of its own, so the orders are counted,
and that is said. A static target of such a column has no one value for
each, and is refused with the count to write instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shop_on_three_sources import SOURCES, asked

FILTERED = (
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.item '
    "WHERE users.segment = 'a'"
)
COUNTED = (
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH orders.item '
    "WHERE COUNT(orders.* WHERE users.segment = 'a', -INF, 0, days) > 0"
)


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


@pytest.mark.parametrize('source', SOURCES)
def test_a_value_s_filter_on_another_table_is_some_order_s(
    source: str, tmp_path: Path
) -> None:
    got = asked(FILTERED, source, tmp_path, indices=['x', 'y'])
    want = asked(COUNTED, source, tmp_path, indices=['x', 'y'])

    assert examples(got) == examples(want)
    assert len(examples(want))
    said = [s for s in got.said if "users.segment = 'a'" in s]
    assert said and 'orders' in said[0], got.said


@pytest.mark.parametrize('source', SOURCES)
def test_a_value_s_target_on_another_table_is_refused_naming_the_count(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        'PREDICT users.age > 30 FOR EACH orders.item',
        source,
        tmp_path,
        indices=['x'],
    )

    assert got.error is not None
    assert got.error.code == 'INVALID_REQUEST'
    text = str(got.error)
    assert 'values of orders.item' in text
    assert 'COUNT(orders.* WHERE users.age > 30, 0, 30, days) > 0' in text
    assert '__kumo' not in text
