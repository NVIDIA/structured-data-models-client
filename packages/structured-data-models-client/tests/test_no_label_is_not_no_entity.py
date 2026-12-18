# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Why no context example was collected: no entity passed the filter, or
entities passed and none had a label.

An average over rows a filter never keeps has no label for any entity, at
any anchor. Said as "no entity passed" it sent the caller to the entity
filter, which kept users; the refusal now says no example had a label.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shop_on_three_sources import SOURCES, asked

NEVER = "AVG(orders.amount WHERE orders.item = 'x' AND orders.item = 'y', 0, 30, days)"


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('filtered', [False, True])
def test_entities_with_no_label_are_said_to_have_none(
    source: str, filtered: bool, tmp_path: Path
) -> None:
    query = f'PREDICT {NEVER} FOR EACH users.user_id'
    if filtered:
        query += " WHERE users.segment = 'a'"

    got = asked(query, source, tmp_path)

    assert got.error is not None
    text = str(got.error)
    assert 'had a label' in text, text
    assert 'No entity passed' not in text


def test_no_entity_passing_the_filter_is_still_said(tmp_path: Path) -> None:
    got = asked(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id '
        "WHERE users.segment = 'a' AND users.segment = 'b'",
        'frames',
        tmp_path,
    )

    assert got.error is not None
    assert 'No entity passed' in str(got.error)
