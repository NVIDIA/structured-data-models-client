# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A sum over a table dated through its links counts a repeated key once.

Order lines hold no date of their own; each is dated by its order. Where a
line's key repeats and the keys were counted, a sum over the lines counts
the key's first row only, and the run says the row it dropped, on every
route: frames, DuckDB, SQLite, and a source of the caller's own that reads
by scans or answers every read itself. With the keys unchecked, both rows
are summed and nothing is said. The shop is the core's (`LinesDated` in
`sdm-testkit/tests/repeated_keys.rs`); each label is counted by hand.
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

from sdm_client import PredictiveQuery, Relationship, Schema

#: Each entity's spending on lines in the 30 days after an anchor, each
#: line dated by its order.
SPENT = (
    'PREDICT SUM(orders.cid -> orders.oid -> lines.oid -> lines.amount, '
    '0, 30, days ON lines.oid -> orders.oid -> orders.at) FOR EACH '
)
MARCH = pd.Timestamp('2024-03-01')
OPTIONS = {
    'primary_keys': {
        'customers': 'cid',
        'orders': 'oid',
        'lines': ('oid', 'line_no'),
    },
    'time_columns': {'customers': None, 'orders': 'at', 'lines': None},
    'relationships': [
        Relationship('orders', 'cid', 'customers', 'cid'),
        Relationship('lines', 'oid', 'orders', 'oid'),
    ],
}
#: What a run says of the line it drops.
DROPPED = '[lines: 1 of 103 rows dropped (1 with a repeated primary key)]'
#: Each entity's sum at MARCH, counted by hand: the lines whose order is
#: placed in the 30 days after it are (1, 1) of customer 0, 5.0, and
#: (2, 1) of customer 1, 3.0; customer 2's order is earlier. `M` holds
#: customers 0 and 2, `F` customer 1. Counting (1, 1)'s second row too
#: would add 500.0 to customer 0 and to `M`.
COUNTED = {'customers.cid': {0: 5.0, 1: 3.0, 2: 0.0}}
COUNTED['customers.gender'] = {'F': 3.0, 'M': 5.0}
ENTITIES = pytest.mark.parametrize(
    'entity', list(COUNTED), ids=['entity', 'group']
)


def shop() -> dict[str, pd.DataFrame]:
    """Customers 0 and 2 `M`, 1 `F`; order 1 of customer 0 on 2024-03-05,
    2 of customer 1 on 2024-03-06, 3 of customer 2 on 2023-06-01; lines
    keyed by order and line number: (1, 1) of 5.0, (2, 1) of 3.0, (3, 1)
    to (3, 100) of 0.0, then a second row of (1, 1), of 500.0. So one row
    in 103 repeats a key."""
    return {
        'customers': pd.DataFrame(
            {'cid': [0, 1, 2], 'gender': ['M', 'F', 'M']}
        ),
        'orders': pd.DataFrame(
            {
                'oid': [1, 2, 3],
                'cid': [0, 1, 2],
                'at': pd.to_datetime(
                    ['2024-03-05', '2024-03-06', '2023-06-01']
                ),
            }
        ),
        'lines': pd.DataFrame(
            {
                'oid': [1, 2] + [3] * 100 + [1],
                'line_no': [1, 1, *range(1, 101), 1],
                'amount': [5.0, 3.0] + [0.0] * 100 + [500.0],
            }
        ),
    }


@contextmanager
def shop_on(route: str, scratch: Path, **given: Any) -> Iterator[Schema]:
    """The shop's schema on `route`; `custom-pushed` is a source of the
    caller's own that answers every read itself, `custom` one that reads by
    scans."""
    options = {**OPTIONS, **given}
    if route == 'custom-pushed':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            yield Schema.from_source(FullSource(shop()), **options)
        return
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with described(route, shop(), options, scratch) as schema:
            yield schema


def labelled(
    route: str, scratch: Path, entity: str, **given: Any
) -> tuple[dict[Any, float], list[str]]:
    """Each entity's sum at MARCH on `route`, and the words of this
    client's own warnings that say a row was dropped."""
    with shop_on(route, scratch, **given) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            got = PredictiveQuery(SPENT + entity, schema).labels(
                100, anchor_time=MARCH
            )
    said = [
        str(w.message)
        for w in caught
        if issubclass(w.category, OWN) and 'rows dropped' in str(w.message)
    ]
    return dict(zip(got.ENTITY, got.TARGET, strict=True)), said


@ENTITIES
@pytest.mark.parametrize(
    'route', ['frames', 'duckdb', 'sqlite', 'custom', 'custom-pushed']
)
def test_a_repeated_key_s_first_row_alone_is_summed_and_said(
    route: str, entity: str, tmp_path: Path
) -> None:
    """A sum over lines dated by their order counts a repeated line key's
    first row only, and the run says the row it dropped, for each customer
    and for each gender.

    Assumptions:
    - The keys are counted: `check_keys` is left as it is, True.
    - Line (1, 1)'s first row, 5.0, is written first.
    - The sums are counted by hand (`COUNTED`).
    """
    got, said = labelled(route, tmp_path, entity)

    assert got == COUNTED[entity]
    assert [DROPPED in words for words in said] == [True]


@pytest.mark.parametrize(
    'route', ['duckdb', 'sqlite', 'custom', 'custom-pushed']
)
def test_with_keys_unchecked_every_row_of_a_repeated_key_is_summed(
    route: str, tmp_path: Path
) -> None:
    """With the keys unchecked, a repeated line key's rows are each summed,
    and no row is said to be dropped: the caller vouched for the keys.

    Assumptions:
    - `check_keys=False`, so no repeat is counted.
    - By hand: customer 0's lines in the window are (1, 1)'s two rows, 5.0
      and 500.0; customer 1's, (2, 1), 3.0.
    """
    got, said = labelled(route, tmp_path, 'customers.cid', check_keys=False)

    assert got == {0: 505.0, 1: 3.0, 2: 0.0}
    assert said == []
