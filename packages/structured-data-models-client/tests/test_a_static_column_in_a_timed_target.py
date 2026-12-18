# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A column of the entity's row beside a windowed aggregation in the target.

`COUNT(orders.*, 0, 30, days) > 0 AND users.segment = 'a'` asks whether a
user of segment `a` orders in the next 30 days. The segment is read as it
is now at every anchor, as an entity filter reads it (D4, owner, 3 Dec), and
the leak that can bring is warned of. It was refused as mixing static and
temporal targets, though the entity filter took the same column.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from shop_on_three_sources import SOURCES, asked, tables

QUERY = (
    "PREDICT COUNT(orders.*, 0, 30, days) > 0 AND users.segment = 'a' "
    'FOR EACH users.user_id'
)


@pytest.mark.parametrize('source', SOURCES)
def test_the_label_reads_the_column_as_it_is_now(
    source: str, tmp_path: Path
) -> None:
    shop = tables()
    orders, users = shop['orders'], shop['users'].set_index('user_id')

    got = asked(QUERY, source, tmp_path)

    assert got.request.task.kind == 'binary_classification'
    assert any('as each is now' in s for s in got.said), got.said
    context = got.context()
    assert len(context)
    for user, label, at in zip(
        context['__kumo_entity_ref_0'],
        context['TARGET'],
        context['__kumo_anchor_time'],
        strict=True,
    ):
        anchor = pd.Timestamp(at).tz_localize(None)
        ordered = (
            (orders['user_id'] == user)
            & (orders['at'] > anchor)
            & (orders['at'] <= anchor + pd.Timedelta(days=30))
        ).any()
        assert label == bool(ordered and users.loc[user, 'segment'] == 'a')
