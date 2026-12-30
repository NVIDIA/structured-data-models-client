# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step between past examples' dates, and which examples a cap keeps.

`context_step`, such as `{'days': 7}`, takes the context's dates that far
apart, from the same newest date back; a month step moves by calendar
months. `context_sampling='across_dates'` keeps as many examples from each
date where a cap narrows them. With neither, a request is as before. The
shops are the core's (`sdm-testkit/tests/context_options.rs`); each count is
by hand.
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship, StructuredDataError

#: Each user's orders in the 90 days after an anchor.
QUARTER = 'PREDICT COUNT(orders.*, 0, 90, days) FOR EACH users.user_id'
#: Each user's orders in the month after an anchor, for 2 months.
MONTHS = (
    'PREDICT COUNT(orders.*, 0, 1, months) FORECAST 2 TIMEFRAMES '
    'FOR EACH users.user_id'
)
#: Each user's orders in the 7 days after an anchor.
WEEK = 'PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id'
JULY_1 = pd.Timestamp('2024-07-01')
MARCH_1 = pd.Timestamp('2024-03-01')
OPTIONS = {
    'primary_keys': {'users': 'user_id', 'orders': 'order_id'},
    'time_columns': {'users': None, 'orders': 'ordered_at'},
    'relationships': [Relationship('orders', 'user_id', 'users', 'user_id')],
}
SOURCES = pytest.mark.parametrize('source', ['frames', 'duckdb'])
WEEKLY = {'days': 7}


def shop(users: int, orders: int, first: str) -> dict[str, pd.DataFrame]:
    """Users `0..users`; order `i` of user `i % users` on `first` plus `i`
    days."""
    return {
        'users': pd.DataFrame({'user_id': range(users)}),
        'orders': pd.DataFrame(
            {
                'order_id': range(orders),
                'user_id': [i % users for i in range(orders)],
                'ordered_at': [
                    pd.Timestamp(first) + pd.Timedelta(days=i)
                    for i in range(orders)
                ],
            }
        ),
    }


def stepped() -> dict[str, pd.DataFrame]:
    """5 users, each at every date; 213 orders from 2023-12-01."""
    return shop(5, 213, '2023-12-01')


def crowded() -> dict[str, pd.DataFrame]:
    """600 users, each at every date; 10 orders from 2024-02-05."""
    return shop(600, 10, '2024-02-05')


def asked(
    source: str,
    scratch: Path,
    tables: dict[str, pd.DataFrame],
    query: str,
    anchor: pd.Timestamp,
    **options: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """`query`'s payloads for user 0 at `anchor`, each step's, and the
    codes of the warnings the run gave."""
    with described(source, tables, OPTIONS, scratch) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = PredictiveQuery(query, schema).materialize(
                indices=[0], anchor_time=anchor, **options
            )
    payloads = json.loads(json.dumps(request.payloads, default=str))
    codes = [
        str(w.message)[1:].split(']')[0]
        for w in caught
        if str(w.message).startswith('[')
    ]
    return payloads, codes


def when(value: Any) -> pd.Timestamp:
    """A payload's time as a timestamp with no zone, at UTC."""
    at = pd.Timestamp(value)
    return at.tz_convert(None) if at.tzinfo is not None else at


def examples(payload: dict[str, Any]) -> list[tuple[Any, str]]:
    """The context's examples, in order: each entity and its day."""
    table = payload['context']['instance_table']
    entity = table['columns'].index('__kumo_entity_ref_0')
    at = table['columns'].index('__kumo_anchor_time')
    return [
        (row[entity], when(row[at]).strftime('%Y-%m-%d'))
        for row in table['rows']
    ]


def per_day(payload: dict[str, Any]) -> list[tuple[str, int]]:
    """How many context examples each day holds, newest first."""
    counted = Counter(day for _, day in examples(payload))
    return sorted(counted.items(), reverse=True)


def every(newest: str, step: int, dates: int, count: int) -> list[Any]:
    """`count` examples on each of `dates` days `step` days apart, from
    `newest` back."""
    first = pd.Timestamp(newest)
    return [
        ((first - pd.Timedelta(days=k * step)).strftime('%Y-%m-%d'), count)
        for k in range(dates)
    ]


@SOURCES
def test_a_step_shorter_than_the_window_takes_denser_dates(
    source: str, tmp_path: Path
) -> None:
    """A 7-day step takes the context's dates a week apart, from the same
    newest date back to the orders' first day; without it they are one
    window apart.

    Assumptions:
    - `stepped()`, asked `QUARTER` at 2024-07-01: the newest date is
      2024-04-02, the anchor less the window.
    - By hand: one window back, 2024-01-03, then 2023-10-05, before the
      first order: 2 dates. A week back from 2024-04-02 down to 2023-12-05
      (119 days back), 2023-11-28 being before it: 18 dates.
    """
    default, _ = asked(source, tmp_path, stepped(), QUARTER, JULY_1)
    weekly, _ = asked(
        source, tmp_path, stepped(), QUARTER, JULY_1, context_step=WEEKLY
    )

    assert per_day(default[0]) == every('2024-04-02', 90, 2, 5)
    assert per_day(weekly[0]) == every('2024-04-02', 7, 18, 5)


@SOURCES
def test_no_example_reads_past_its_date_or_labels_past_the_anchor(
    source: str, tmp_path: Path
) -> None:
    """With a 7-day step, no example's date is after 2024-04-02, so no label
    window ends after the anchor, and no order an example is given is dated
    after the example's date, though neighbouring windows overlap.

    Assumptions:
    - `stepped()`, `QUARTER` at 2024-07-01: a label's window ends 90 days
      after its date.
    """
    weekly, _ = asked(
        source, tmp_path, stepped(), QUARTER, JULY_1, context_step=WEEKLY
    )
    context = weekly[0]['context']
    table = context['instance_table']
    at = table['columns'].index('__kumo_anchor_time')
    instance = table['columns'].index('instance_id')
    dated = {row[instance]: when(row[at]) for row in table['rows']}
    orders = context['related_tables']['orders']
    given = [
        dict(zip(orders['columns'], row, strict=True)) for row in orders['rows']
    ]

    assert max(dated.values()) <= pd.Timestamp('2024-04-02')
    assert given
    assert all(
        when(order['ordered_at']) <= dated[order['instance_id']]
        for order in given
    )


@SOURCES
def test_a_month_step_takes_month_starts_in_every_forecast_step(
    source: str, tmp_path: Path
) -> None:
    """A step of one month moves the dates by calendar months, the same
    step in each step of a forecast.

    Assumptions:
    - `stepped()`, `MONTHS` at 2024-07-01: the first step's newest date is
      2024-06-01, the second's 2024-05-01; dates stop at the first order,
      2023-12-01.
    - By hand: 06-01 back to 2023-12-01 (7 dates), and 05-01 back (6).
    """
    payloads, _ = asked(
        source,
        tmp_path,
        stepped(),
        MONTHS,
        JULY_1,
        context_step={'months': 1},
    )
    firsts = [
        f'{year}-{month:02d}-01'
        for year, month in [(2024, m) for m in range(6, 0, -1)] + [(2023, 12)]
    ]

    assert [[day for day, _ in per_day(p)] for p in payloads] == [
        firsts,
        firsts[1:],
    ]


@SOURCES
@pytest.mark.parametrize(
    ('options', 'newest', 'across', 'capped'),
    [
        (
            {},
            [('2024-02-23', 600), ('2024-02-16', 400)],
            [('2024-02-23', 334), ('2024-02-16', 333), ('2024-02-09', 333)],
            True,
        ),
        (
            {'num_context_samples': 300},
            [('2024-02-23', 300)],
            [('2024-02-23', 100), ('2024-02-16', 100), ('2024-02-09', 100)],
            False,
        ),
    ],
    ids=['cap-1000', 'asked-300'],
)
def test_across_dates_keeps_as_many_examples_from_each_date(
    options: dict[str, Any],
    newest: list[Any],
    across: list[Any],
    capped: bool,
    source: str,
    tmp_path: Path,
) -> None:
    """Past the cap, `across_dates` keeps the examples evenly over the
    context dates where the default keeps the newest first; the default cap
    is still said.

    Assumptions:
    - `crowded()`, `WEEK` at 2024-03-01: dates 2024-02-23, 02-16 and 02-09,
      600 examples each.
    - By hand: the default cap of 1,000 keeps 600 and 400 newest first, and
      334, 333 and 333 across the dates; 300 asked keeps 300 of the newest
      date, and 100 of each.
    """
    default, said = asked(source, tmp_path, crowded(), WEEK, MARCH_1, **options)
    even, said_even = asked(
        source,
        tmp_path,
        crowded(),
        WEEK,
        MARCH_1,
        context_sampling='across_dates',
        **options,
    )

    assert per_day(default[0]) == newest
    assert per_day(even[0]) == across
    assert ('CONTEXT_CAPPED' in said, 'CONTEXT_CAPPED' in said_even) == (
        capped,
        capped,
    )


@SOURCES
@pytest.mark.parametrize(
    ('options', 'field', 'reason'),
    [
        ({'context_step': {'days': 0}}, 'context_step', 'not_positive'),
        ({'context_step': {'weeks': -1}}, 'context_step', 'not_positive'),
        ({'context_step': {'days': 7.5}}, 'context_step', 'not_a_length'),
        ({'context_step': {'days': '7'}}, 'context_step', 'not_a_length'),
        ({'context_step': {'fortnights': 1}}, 'context_step', 'not_a_length'),
        ({'context_step': {'Days': 7}}, 'context_step', 'not_a_length'),
        (
            {'context_step': {'days': 7, 'hours': 1}},
            'context_step',
            'not_a_length',
        ),
        ({'context_step': {}}, 'context_step', 'not_a_length'),
        ({'context_step': '7 days'}, 'context_step', 'not_a_length'),
        ({'context_step': 7}, 'context_step', 'not_a_length'),
        ({'context_sampling': 'oldest'}, 'context_sampling', 'not_a_sampling'),
        (
            {'context_sampling': 'Across_Dates'},
            'context_sampling',
            'not_a_sampling',
        ),
        ({'context_sampling': ''}, 'context_sampling', 'not_a_sampling'),
        ({'context_sampling': 7}, 'context_sampling', 'not_a_sampling'),
        ({'context_sampling': True}, 'context_sampling', 'not_a_sampling'),
        (
            {'context_sampling': ['across_dates']},
            'context_sampling',
            'not_a_sampling',
        ),
    ],
)
def test_a_step_or_a_sampling_the_core_cannot_read_is_refused(
    options: dict[str, Any],
    field: str,
    reason: str,
    source: str,
    tmp_path: Path,
) -> None:
    """A step that is no positive whole number of one unit, or a sampling
    other than `newest` and `across_dates`, is refused, naming the option
    and why.

    Assumptions:
    - `stepped()`, `QUARTER` at 2024-07-01.
    """
    with pytest.raises(StructuredDataError) as raised:
        asked(source, tmp_path, stepped(), QUARTER, JULY_1, **options)

    assert raised.value.code == 'INVALID_REQUEST'
    assert (raised.value.details['field'], raised.value.details['reason']) == (
        field,
        reason,
    )


@SOURCES
@pytest.mark.parametrize(
    'options',
    [
        {'context_step': None},
        {'context_step': {'days': 90}},
        {'context_sampling': None},
        {'context_sampling': 'newest'},
    ],
    ids=['no-step', 'a-window-s-step', 'no-sampling', 'newest'],
)
def test_no_option_or_the_default_asks_as_before(
    options: dict[str, Any], source: str, tmp_path: Path
) -> None:
    """`None`, a step as long as the window, and `newest` each send what
    no option sends.

    Assumptions:
    - `stepped()`, `QUARTER` at 2024-07-01: the window is 90 days.
    """
    default, _ = asked(source, tmp_path, stepped(), QUARTER, JULY_1)

    given, _ = asked(source, tmp_path, stepped(), QUARTER, JULY_1, **options)

    assert given == default
