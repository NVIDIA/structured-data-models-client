# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A column target whose every entity with a value is being scored has no
context to learn from (`context-all-scored.md`): refused, never sent empty;
and the request's count of context examples is the rows it sends."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest
from test_composite_keys_adversarial import (
    GIVEN,
    INT,
    ask,
    keyed_world,
    on,
    opened,
)

QUERY = 'PREDICT parents.pv FOR EACH parents.a'


@on(GIVEN)
def test_every_entity_with_a_value_scored_is_refused(
    route: tuple[str, str], tmp_path: Path
) -> None:
    world = keyed_world([(1,), (2,), (3,)], [(1,)], [INT])
    with opened(world, route, tmp_path) as got:
        answer = ask(got, QUERY, indices=[1, 2, 3])
        assert answer.error is not None
        assert answer.error._sentence == 'no_context_rows', answer.error


@on(GIVEN)
@pytest.mark.parametrize('scored', [[1], [1, 2]])
def test_the_context_count_is_the_rows_sent(
    scored: list[int], route: tuple[str, str], tmp_path: Path
) -> None:
    world = keyed_world([(1,), (2,), (3,)], [(1,)], [INT])
    with opened(world, route, tmp_path) as got:
        answer = ask(got, QUERY, indices=scored)
        assert answer.error is None, answer.error
        for payload in answer.request.payloads:
            sent = len(payload['context']['instance_table']['rows'])
            assert payload['metadata']['num_context_examples'] == sent
            assert sent == 3 - len(scored)


@on(GIVEN)
def test_scored_entities_with_no_value_take_nothing_out(
    route: tuple[str, str], tmp_path: Path
) -> None:
    world = keyed_world([(1,), (2,), (3,)], [(1,)], [INT])
    parents = world.tables['parents']
    at = parents.column_names.index('pv')
    world.tables['parents'] = parents.set_column(
        at, 'pv', pa.array([1.0, 2.0, None], pa.float64())
    )
    with opened(world, route, tmp_path) as got:
        answer = ask(got, QUERY, indices=[3])
        assert answer.error is None, answer.error
        for payload in answer.request.payloads:
            sent = len(payload['context']['instance_table']['rows'])
            assert payload['metadata']['num_context_examples'] == sent == 2
