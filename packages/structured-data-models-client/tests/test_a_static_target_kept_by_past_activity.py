# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A static target with a windowed entity filter (Q6, owner, 2 Dec).

`PREDICT users.age FOR EACH users.user_id WHERE COUNT(orders.*, -INF, 0,
days) > 0` learns each user's age from the users who had ordered by the
anchor: the filter counts the orders up to it, and the age is read as it is
now. It was refused as a temporal aggregation where the query reads a
static value.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from shop_on_three_sources import SOURCES, START, asked, tables

QUERY = (
    'PREDICT users.age FOR EACH users.user_id '
    'WHERE COUNT(orders.*, -INF, 0, days) > 0'
)
AT = START + pd.Timedelta(days=10)


@pytest.mark.parametrize('source', SOURCES)
def test_the_examples_are_the_users_who_had_ordered_by_the_anchor(
    source: str, tmp_path: Path
) -> None:
    shop = tables()
    orders = shop['orders']
    ordered = set(orders.loc[orders['at'] <= AT, 'user_id'])
    want = {
        u: 20.0 + u for u in sorted(ordered) if u not in (1, 2)
    }  # the users scored are not context

    got = asked(QUERY, source, tmp_path, anchor_time=AT)

    context = got.context()
    got_labels = dict(
        zip(context['__kumo_entity_ref_0'], context['TARGET'], strict=True)
    )
    assert got_labels == want
    assert got.scored() == [1, 2]
