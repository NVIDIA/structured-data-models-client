# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`FOR t.c IN (...)` beside `indices` (D6, owner, 3 Dec).

Both name the entities to score. The list is a filter, as `WHERE` is: the
entities scored are the indices it names, and the indices it drops are
said. It was overridden by `indices` without a word.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from shop_on_three_sources import SOURCES, asked

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR {} '


@pytest.mark.parametrize('source', SOURCES)
def test_the_indices_the_list_names_are_scored_and_the_rest_said(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2, 3)'),
        source,
        tmp_path,
        indices=[2, 3, 4, 9],
    )

    assert got.scored() == [2, 3]
    said = [s for s in got.said if 'FOR users.user_id IN' in s]
    assert len(said) == 1, got.said
    assert '2 of the 4 entities in indices' in said[0]
    assert '4 and 9' in said[0]


def test_one_entity_named_with_equals_is_a_list_of_one(tmp_path: Path) -> None:
    got = asked(
        COUNT.format('users.user_id = 2'), 'frames', tmp_path, indices=[2, 5]
    )

    assert got.scored() == [2]


def test_indices_the_list_names_none_of_are_refused(tmp_path: Path) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2)'),
        'frames',
        tmp_path,
        indices=[7, 8],
    )

    assert got.error is not None
    assert got.error.code == 'INVALID_REQUEST'
    text = str(got.error)
    assert 'none of the 2 entities in indices' in text
    assert 'FOR users.user_id IN (1, 2)' in text


def test_indices_all_in_the_list_say_nothing(tmp_path: Path) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2, 3)'),
        'frames',
        tmp_path,
        indices=[1, 2],
    )

    assert got.scored() == [1, 2]
    assert not [s for s in got.said if 'FOR users.user_id IN' in s]
