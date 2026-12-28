# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A table with several time columns, declared as a list in `time_columns`.

The first says when a row is known; each later one, such as a ship date,
is blanked in the model input while it is after the example's anchor.
`ON` after a window names the date it counts by.

Five sales of three customers, by when each was sold and shipped:

| sale | customer | sold_at    | shipped_at |
| ---- | -------- | ---------- | ---------- |
| 1    | 1        | 2024-01-05 | 2024-01-10 |
| 2    | 1        | 2024-01-20 | 2024-02-05 |
| 3    | 2        | 2023-12-28 | 2024-01-03 |
| 4    | 2        | 2024-01-25 | never      |
| 5    | 3        | 2024-02-10 | 2024-02-12 |
"""

from __future__ import annotations

import copy
import pickle
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import LimitedSource, opened
from test_label_reads_within_memory import held_to

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.provider import Fallback

ANCHOR = pd.Timestamp('2024-01-01')
TIMES = {'sales': ['sold_at', 'shipped_at']}


def shop() -> dict[str, pd.DataFrame]:
    return {
        'customers': pd.DataFrame({'customer_id': [1, 2, 3]}),
        'sales': pd.DataFrame(
            {
                'sale_id': [1, 2, 3, 4, 5],
                'customer_id': [1, 1, 2, 2, 3],
                'amount': [10.0, 20.0, 30.0, 40.0, 50.0],
                'sold_at': pd.to_datetime(
                    [
                        '2024-01-05',
                        '2024-01-20',
                        '2023-12-28',
                        '2024-01-25',
                        '2024-02-10',
                    ]
                ),
                'shipped_at': pd.to_datetime(
                    [
                        '2024-01-10',
                        '2024-02-05',
                        '2024-01-03',
                        None,
                        '2024-02-12',
                    ]
                ),
            }
        ),
    }


GIVEN: dict[str, Any] = {
    'primary_keys': {'customers': 'customer_id', 'sales': 'sale_id'},
    'time_columns': TIMES,
    'relationships': [
        Relationship('sales', 'customer_id', 'customers', 'customer_id')
    ],
}


def counted(schema: Schema, date: str) -> dict[int, float]:
    """Each customer's sales in the month after `ANCHOR`, by `date`."""
    query = (
        f'PREDICT COUNT(sales.*, 0, 30, days ON {date}) '
        'FOR EACH customers.customer_id'
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        labels = PredictiveQuery(query, schema).labels(10, anchor_time=ANCHOR)
    return {
        int(e): float(t)
        for e, t in zip(labels.ENTITY, labels.TARGET, strict=True)
    }


@pytest.mark.parametrize(
    ('clock', 'budget', 'fallback', 'expected'),
    [
        ('sold_at', 400_000, None, {1: 600, 2: 300, 3: 0}),
        (
            'sold_at',
            400_000,
            Fallback(max_rows=200_000, max_bytes=2**31),
            {1: 600, 2: 300, 3: 0},
        ),
        ('shipped_at', 110_000, None, {1: 300, 2: 300, 3: 0}),
    ],
)
def test_on_applies_text_offsets_under_memory_pressure(
    clock: str,
    budget: int,
    fallback: Fallback | None,
    expected: dict[int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables = shop()
    sales = tables['sales']
    sales.loc[0, ['sold_at', 'shipped_at']] = ANCHOR + pd.Timedelta(hours=1)
    sales[clock] = (sales[clock] - pd.Timedelta(hours=5)).dt.strftime(
        '%Y-%m-%d %H:%M:%S-05:00'
    )
    # The buyers fit in separate reads under this budget.
    sales = pd.concat([sales] * 300, ignore_index=True)
    sales['sale_id'] = range(len(sales))
    tables['sales'] = sales
    with opened('duckdb', tables, tmp_path) as db:
        source = LimitedSource(db, fallback) if fallback else db
        schema = Schema.from_source(source, **GIVEN)
        held_to(monkeypatch, budget)
        assert counted(schema, f'sales.{clock}') == expected


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_a_list_of_time_columns_round_trips_with_its_later_columns(
    source: str, tmp_path: Path
) -> None:
    """The later time columns hold through description, an edit,
    pickling and copying, and are still sent: the ship date counts.

    Assumptions:
    - By ship date, January holds sale 1 of customer 1 and sale 3 of
      customer 2: `{1: 1, 2: 1, 3: 0}`.
    - A schema over a source holds a connection: it is copied, not
      pickled or deep-copied.
    """
    with opened(source, shop(), tmp_path) as db:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = (
                Schema.from_data(shop(), **GIVEN)
                if db is None
                else Schema.from_source(db, **GIVEN)
            )
        assert schema['sales'].time_column == 'sold_at'
        assert schema['sales'].later_time_columns == ('shipped_at',)
        schema['sales']['amount'].stype = 'numerical'
        kept = [schema, copy.copy(schema)]
        if db is None:
            kept += [copy.deepcopy(schema), pickle.loads(pickle.dumps(schema))]
        for each in kept:
            assert each['sales'].later_time_columns == ('shipped_at',)
            assert counted(each, 'sales.shipped_at') == {1: 1, 2: 1, 3: 0}


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_on_picks_between_two_dates_of_one_table(
    source: str, tmp_path: Path
) -> None:
    """Each date of a table counts its own sales in a window.

    Assumptions:
    - January by sale date: sales 1 and 2 of customer 1, sale 4 of
      customer 2: `{1: 2, 2: 1, 3: 0}`.
    - January by ship date: sale 1 of customer 1, sale 3 of customer 2
      (sale 4 never ships): `{1: 1, 2: 1, 3: 0}`.
    """
    with opened(source, shop(), tmp_path) as db:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = (
                Schema.from_data(shop(), **GIVEN)
                if db is None
                else Schema.from_source(db, **GIVEN)
            )
        assert counted(schema, 'sales.sold_at') == {1: 2, 2: 1, 3: 0}
        assert counted(schema, 'sales.shipped_at') == {1: 1, 2: 1, 3: 0}


def test_a_sale_shipped_after_the_anchor_is_sent_with_a_blank_ship_date() -> (
    None
):
    """At the end of January the model sees every sale sold by then; a
    ship date after it is blank.

    Assumptions:
    - Sold by January 31: sales 1 to 4. Sale 2 ships February 5, sale 4
      never; sales 1 and 3 shipped in January.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(shop(), **GIVEN)
        request = PredictiveQuery(
            'PREDICT COUNT(sales.*, 0, 30, days ON sales.sold_at) '
            'FOR EACH customers.customer_id',
            schema,
        ).materialize(
            indices=[1, 2, 3],
            model=KumoRelational(),
            anchor_time=pd.Timestamp('2024-01-31'),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['predict']['related_tables']['sales']
    sent = pd.DataFrame(table['rows'], columns=table['columns'])
    sent = sent.set_index('sale_id')
    assert sorted(sent.index) == [1, 2, 3, 4]
    shipped = {
        sale: None if pd.isna(day) else pd.Timestamp(day).date().isoformat()
        for sale, day in sent.shipped_at.items()
    }
    assert shipped == {1: '2024-01-10', 2: None, 3: '2024-01-03', 4: None}
    assert pd.Timestamp(sent.sold_at[2]).date().isoformat() == '2024-01-20'
