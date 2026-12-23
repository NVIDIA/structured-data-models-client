# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An `ASSUMING` window longer than the target's reads no row after the
prediction date when past examples are chosen.

The newest past example is dated the assumption's window before the
prediction date too, so no assumption reads past it. Where no example is
left, the request is refused; an explicit context date whose assumption
reads past the prediction date is said to leak. Alike on frames, DuckDB,
SQLite and a source of the caller's own that reads by scans or answers
every read itself. The shop is the core's
(`sdm-testkit/tests/assumption_reads_nothing_after_the_anchor.rs`); each
example is counted by hand.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from test_a_warning_is_given_once import OWN
from test_groups_across_tables import FullSource
from test_linked_dates import described

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

#: Each user's orders in the 7 days after an anchor, assuming a coupon in
#: the 30 days after it.
MONTH = (
    'PREDICT COUNT(orders.*, 0, 7, days) FOR EACH users.user_id '
    'ASSUMING COUNT(coupons.*, 0, 30, days) > 0'
)
JANUARY_1 = pd.Timestamp('2024-01-01')
#: The prediction date.
ANCHOR = pd.Timestamp('2024-06-01')
OPTIONS = {
    'primary_keys': {
        'users': 'user_id',
        'orders': 'order_id',
        'coupons': 'coupon_id',
    },
    'time_columns': {
        'users': None,
        'orders': 'ordered_at',
        'coupons': 'sent_at',
    },
    'relationships': [
        Relationship('orders', 'user_id', 'users', 'user_id'),
        Relationship('coupons', 'user_id', 'users', 'user_id'),
    ],
}
ROUTES = pytest.mark.parametrize(
    'route', ['frames', 'duckdb', 'sqlite', 'custom', 'custom-pushed']
)
#: Coupons only after the prediction date: each user's on 2024-06-02 and
#: 06-03, as `(user, days after 2024-01-01)`.
LATE = [(user, day) for user in range(3) for day in (153, 154)]
#: User 0's coupon on 2024-04-10, user 1's on 05-20, user 2's on 02-15;
#: and each user's on 06-05, after the prediction date.
MIXED = [(0, 100), (1, 140), (2, 45), (0, 156), (1, 156), (2, 156)]
#: The examples MIXED keeps, by hand: dates a week apart from 2024-05-02,
#: 30 days before the prediction date, each kept where its user has a
#: coupon in its 30 days. User 0's of 04-10 falls after 03-14, 03-21, 03-28
#: and 04-04; user 1's of 05-20 after 04-25 and 05-02; user 2's of 02-15
#: after 01-18, 01-25, 02-01 and 02-08; those of 06-05 after none.
KEPT = {
    (0, '2024-03-14'),
    (0, '2024-03-21'),
    (0, '2024-03-28'),
    (0, '2024-04-04'),
    (1, '2024-04-25'),
    (1, '2024-05-02'),
    (2, '2024-01-18'),
    (2, '2024-01-25'),
    (2, '2024-02-01'),
    (2, '2024-02-08'),
}


def shop(coupons: list[tuple[int, int]]) -> dict[str, pd.DataFrame]:
    """Users 0 to 2, with no date; each with an order on 2024-01-01 and one
    on 2024-06-30; and `coupons`, each `(user, days after 2024-01-01)`."""
    return {
        'users': pd.DataFrame({'user_id': [0, 1, 2]}),
        'orders': pd.DataFrame(
            {
                'order_id': range(6),
                'user_id': [i // 2 for i in range(6)],
                'ordered_at': [
                    JANUARY_1 + pd.Timedelta(days=(i % 2) * 181)
                    for i in range(6)
                ],
            }
        ),
        'coupons': pd.DataFrame(
            {
                'coupon_id': range(len(coupons)),
                'user_id': [user for user, _ in coupons],
                'sent_at': [
                    JANUARY_1 + pd.Timedelta(days=d) for _, d in coupons
                ],
            }
        ),
    }


@contextmanager
def asked_on(
    route: str, scratch: Path, coupons: list[tuple[int, int]]
) -> Iterator[PredictiveQuery]:
    """`MONTH` over the shop on `route`; `custom-pushed` is a source of the
    caller's own that answers every read itself, `custom` one that reads by
    scans."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if route == 'custom-pushed':
            schema = Schema.from_source(FullSource(shop(coupons)), **OPTIONS)
            yield PredictiveQuery(MONTH, schema)
            return
        with described(route, shop(coupons), OPTIONS, scratch) as schema:
            yield PredictiveQuery(MONTH, schema)


def materialized(
    route: str, scratch: Path, coupons: list[tuple[int, int]], **options: Any
) -> tuple[set[tuple[Any, str]], list[str]]:
    """The context's examples, each `(user, day)`, of `MONTH` for user 0 at
    the prediction date, and the words of this client's own warnings."""
    with asked_on(route, scratch, coupons) as query:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = query.materialize(
                indices=[0], anchor_time=ANCHOR, **options
            )
    table = request.payloads[0]['context']['instance_table']
    user = table['columns'].index('__kumo_entity_ref_0')
    at = table['columns'].index('__kumo_anchor_time')
    examples = {
        (row[user], str(pd.Timestamp(row[at]).date())) for row in table['rows']
    }
    said = [str(w.message) for w in caught if issubclass(w.category, OWN)]
    return examples, said


@ROUTES
def test_coupons_only_after_the_prediction_date_leave_no_example(
    route: str, tmp_path: Path
) -> None:
    """Where every coupon is after the prediction date, no past example
    holds the assumption, and the request is refused as too restrictive.

    Assumptions:
    - `LATE`; the newest past date is 2024-05-02, whose 30 days end on the
      prediction date, and no coupon falls in any date's 30 days.
    - The orders span 2024-01-01 to 06-30, room for the target's window.
    """
    with pytest.raises(StructuredDataError) as raised:
        materialized(route, tmp_path, LATE)

    assert raised.value.code == 'INVALID_REQUEST'
    assert raised.value._sentence == 'context_too_restrictive'
    assert raised.value.details['reason'] == 'too_restrictive'


@ROUTES
def test_coupons_before_the_prediction_date_keep_examples_a_month_before_it(
    route: str, tmp_path: Path
) -> None:
    """Every past example kept is dated 30 days or more before the
    prediction date, each where its user's coupon falls in its 30 days.

    Assumptions:
    - `MIXED`; dates step back a week, the target's window, from
      2024-05-02 to 2024-01-04.
    - The examples are counted by hand (`KEPT`).
    """
    examples, _ = materialized(route, tmp_path, MIXED)

    assert max(day for _, day in examples) <= '2024-05-02'
    assert examples == KEPT


@ROUTES
def test_a_context_date_whose_assumption_reads_past_the_prediction_date_leaks(
    route: str, tmp_path: Path
) -> None:
    """An explicit context date inside the last 30 days, whose assumption's
    window passes the prediction date, is kept and said to leak, as one
    whose target window does.

    Assumptions:
    - `MIXED`, the context dated 2024-05-25: its 30 days end on 06-24.
    - Only this client's own warnings are compared.
    """
    examples, said = materialized(
        route,
        tmp_path,
        MIXED,
        context_anchor_time=pd.Timestamp('2024-05-25'),
    )

    assert any(day == '2024-05-25' for _, day in examples)
    assert any(words.startswith('[CONTEXT_LEAKS]') for words in said)
