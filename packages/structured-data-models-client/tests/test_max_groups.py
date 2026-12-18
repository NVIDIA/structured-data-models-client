# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`max_groups`: the most groups a request for each value of a column
predicts for.

Such a request says how many groups it predicts for, in how many model
calls, and the limit. Past the limit it is refused before any model call.
The client passes the option as given, and the core checks it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_linked_dates import described
from test_per_value_entities import (
    ALL_CITIES,
    CITY,
    KEYS,
    LINK,
    SUM_PER_CITY,
    TIMES,
    customers,
    materialize,
    schema,
    transactions,
)

from sdm_client import Schema
from sdm_client.errors import StructuredDataError

#: One prediction for each city. The fixture holds seven cities.
PER_CITY = SUM_PER_CITY + CITY


@pytest.fixture(params=['frames', 'duckdb', 'partial'])
def cities(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Schema]:
    """The customers and their transactions: as frames, in DuckDB, and in a
    custom source that reads most requests by scans."""
    data = {'customers': customers(), 'transactions': transactions()}
    options = {
        'relationships': [LINK],
        'primary_keys': KEYS,
        'time_columns': TIMES,
    }
    with described(request.param, data, options, tmp_path) as held:
        yield held


def statements(said: list[str]) -> list[str]:
    """The statements of groups among the warnings `said`."""
    return [text for text in said if text.startswith('[GROUP_CALLS]')]


@pytest.mark.parametrize(
    ('given', 'limit'),
    [
        ({}, '10,000'),
        ({'max_groups': None}, '10,000'),
        ({'max_groups': 7}, '7'),
    ],
    ids=['absent', 'none', 'at_the_limit'],
)
def test_a_request_for_groups_says_its_groups_calls_and_limit(
    cities: Schema, given: dict[str, Any], limit: str
) -> None:
    """A request for each city is answered. It says once how many groups it
    predicts for, in how many model calls, and the limit: `max_groups` as
    given, or 10,000.

    Assumptions:
    - Seven cities asked. One call scores up to 10,000 entities by default.
    """
    request, said = materialize(PER_CITY, cities, ALL_CITIES, **given)

    assert len(request.payloads) == 1
    assert statements(said) == [
        '[GROUP_CALLS] You are predicting for each value of customers.city. '
        'This request predicts for 7 of these groups in one model call; the '
        f'limit is {limit}.'
    ]


def test_rows_per_call_sets_the_calls_a_request_for_groups_states() -> None:
    """Seven groups at two a call are asked in four model calls, and the
    statement says four.

    Assumptions:
    - Frames. `rows_per_call` 2, so ceil(7 / 2) = 4 calls.
    """
    request, said = materialize(PER_CITY, schema(), ALL_CITIES, rows_per_call=2)

    assert len(request.payloads) == 4
    assert statements(said) == [
        '[GROUP_CALLS] You are predicting for each value of customers.city. '
        'This request predicts for 7 of these groups in 4 model calls; the '
        'limit is 10,000.'
    ]


@pytest.mark.parametrize(
    ('per_call', 'calls', 'in_calls'),
    [({}, 1, 'one model call'), ({'rows_per_call': 2}, 4, '4 model calls')],
    ids=['one_call', 'several_calls'],
)
def test_past_the_limit_a_request_for_groups_is_refused(
    cities: Schema, per_call: dict[str, Any], calls: int, in_calls: str
) -> None:
    """One group past `max_groups` is refused as too many combinations. The
    refusal gives the counts in its details and spells the way out in
    Python.

    Assumptions:
    - Seven cities asked, `max_groups` 6.
    - One call by default; four at two rows a call.
    """
    with pytest.raises(StructuredDataError) as refused:
        materialize(PER_CITY, cities, ALL_CITIES, max_groups=6, **per_call)

    error = refused.value
    assert error.code == 'INVALID_REQUEST'
    assert error.reason == 'too_many_combinations'
    assert {
        name: error.details[name]
        for name in ('column', 'groups', 'calls', 'limit')
    } == {'column': 'customers.city', 'groups': 7, 'calls': calls, 'limit': 6}
    assert str(error) == (
        '[INVALID_REQUEST] You are predicting for each value of '
        'customers.city. This request would predict for 7 of these groups in '
        f'{in_calls}, more than the limit of 6, so it was refused before any '
        'model call. Raise the limit with materialize(..., max_groups=7), or '
        'pass fewer indices.'
    )


@pytest.mark.parametrize(
    ('given', 'why'),
    [
        (0, 'below_one'),
        (-1, 'below_one'),
        (2.5, 'not_a_whole_number'),
        (True, 'not_a_whole_number'),
        ('two', 'not_a_whole_number'),
    ],
)
def test_a_max_groups_that_is_not_a_whole_number_of_at_least_one_is_refused(
    given: Any, why: str
) -> None:
    """A `max_groups` below one, a fraction, a boolean or text is refused.
    The refusal names the field, in the core's words.

    Assumptions:
    - Frames. One city asked, within any valid limit.
    """
    with pytest.raises(StructuredDataError) as refused:
        materialize(PER_CITY, schema(), ['Paris'], max_groups=given)

    error = refused.value
    assert error.code == 'INVALID_REQUEST'
    assert error.details['field'] == 'max_groups'
    assert error.details['reason'] == why
    assert error.reason is None
    assert str(error) == (
        '[INVALID_REQUEST] max_groups is the most groups one request may '
        'predict for, so it is a whole number of at least one, and the value '
        'given is not.'
    )


def test_a_request_for_a_key_is_not_limited() -> None:
    """`max_groups` limits only a request for each value of a column. A
    request for each customer key goes past it and says nothing of groups.

    Assumptions:
    - Frames. Three customer keys asked, `max_groups` 1.
    """
    request, said = materialize(
        SUM_PER_CITY + 'customers.cid', schema(), [0, 1, 2], max_groups=1
    )

    assert len(request.payloads) == 1
    assert statements(said) == []
