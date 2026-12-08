# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which path a query follows when two tables are joined by more than one
(`docs/development/designs/path-choice.md`).

Among paths of one kind, the run follows the one along which the most rows
reach the other table, never the one whose link columns are merely filled
in, and never one picked by name. One path serves the target and every
filter on the same pair. `via` picks a path by its link columns. Every
label is checked against pandas, on every kind of source.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

SOURCES = ['frames', 'duckdb', 'sqlite', 'postgres', 'custom', 'partner']
ANCHOR = pd.Timestamp('2024-04-01')
WINDOW = pd.Timedelta(days=30)
START = pd.Timestamp('2024-01-01')


def days(rng: np.random.Generator, n: int) -> pd.Series:
    return START + pd.to_timedelta(rng.integers(0, 180, n), 'D')


def nullable(values: list[Any]) -> pd.Series:
    return pd.Series(values, dtype='Int64')


# --- promotions reach sales through their product or their customer --------


def promotions(product_reach: bool) -> dict[str, pd.DataFrame]:
    """`product_reach`: most promotions name a product and almost none a
    customer, so far more sales reach a promotion through products; else
    the other way round."""
    rng = np.random.default_rng(1)
    sales = pd.DataFrame(
        {
            'sale_id': range(600),
            'customer_id': rng.integers(0, 30, 600),
            'product_id': rng.integers(0, 20, 600),
            'order_date': days(rng, 600),
            'amount': rng.integers(1, 100, 600).astype(float),
        }
    )
    many, few = list(range(12)), [0] + [None] * 11
    return {
        'customers': pd.DataFrame({'customer_id': range(30)}),
        'products': pd.DataFrame({'product_id': range(20)}),
        'sales': sales,
        'promotions': pd.DataFrame(
            {
                'promotion_id': range(12),
                'product_id': nullable(many if product_reach else few),
                'customer_id': nullable(few if product_reach else many),
            }
        ),
    }


PROMOTION_LINKS = [
    Relationship('sales', 'customer_id', 'customers', 'customer_id'),
    Relationship('sales', 'product_id', 'products', 'product_id'),
    Relationship('promotions', 'product_id', 'products', 'product_id'),
    Relationship('promotions', 'customer_id', 'customers', 'customer_id'),
]
PROMOTION_KEYS = {
    'customers': 'customer_id',
    'products': 'product_id',
    'sales': 'sale_id',
    'promotions': 'promotion_id',
}


def sales_by(tables: dict[str, pd.DataFrame], through: str) -> dict:
    """Each promotion's sum of sales in the window after `ANCHOR`, along the
    link `promotions.<through>`; none where that link is null."""
    sales = tables['sales']
    window = sales[
        (sales['order_date'] > ANCHOR)
        & (sales['order_date'] <= ANCHOR + WINDOW)
    ]
    out = {}
    for promotion, value in tables['promotions'][
        ['promotion_id', through]
    ].itertuples(index=False):
        if not pd.isna(value):
            out[promotion] = float(
                window.loc[window[through] == value, 'amount'].sum()
            )
    return out


# --- orders reach a date by the day they were placed or shipped -------------


def dated_orders() -> dict[str, pd.DataFrame]:
    """`order_date_id` is filled on 90% of orders, but half of those name no
    date; `ship_date_id` is filled on 70% and every one names a date. Filled
    in, the order date wins; reaching a date, the ship date does."""
    rng = np.random.default_rng(2)
    n = 500
    placed = [
        None if i % 10 == 0 else (1000 + i if i % 2 else i % 200)
        for i in range(n)
    ]
    shipped = [None if i % 10 < 3 else (i * 7) % 200 for i in range(n)]
    return {
        'customers': pd.DataFrame({'customer_id': range(25)}),
        'dates': pd.DataFrame(
            {
                'date_id': range(200),
                # 0 or 1: a filter on a SQLite boolean fails apart from
                # path choice, a separate defect.
                'weekend': [int(i % 7 in (5, 6)) for i in range(200)],
            }
        ),
        'orders': pd.DataFrame(
            {
                'order_id': range(n),
                'customer_id': rng.integers(0, 25, n),
                'order_date_id': nullable(placed),
                'ship_date_id': nullable(shipped),
                'ts': days(rng, n),
            }
        ),
    }


DATE_LINKS = [
    Relationship('orders', 'customer_id', 'customers', 'customer_id'),
    Relationship('orders', 'order_date_id', 'dates', 'date_id'),
    Relationship('orders', 'ship_date_id', 'dates', 'date_id'),
]
DATE_KEYS = {
    'customers': 'customer_id',
    'dates': 'date_id',
    'orders': 'order_id',
}


def in_window(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return frame[(frame[column] > ANCHOR) & (frame[column] <= ANCHOR + WINDOW)]


# --- running a query on one source -------------------------------------------


def labelled(
    source: str,
    tables: dict[str, pd.DataFrame],
    keys: dict[str, str],
    links: list[Relationship],
    times: dict[str, str],
    query: str,
    scratch: Path,
    **given: Any,
) -> tuple[dict, list[str]]:
    """Each entity's label at `ANCHOR`, and what the run said."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with opened(source, tables, scratch) as db:
            settings: dict[str, Any] = {
                'primary_keys': keys,
                'time_columns': times,
                'relationships': links,
            }
            schema = (
                Schema.from_data(tables, **settings)
                if db is None
                else Schema.from_source(db, **settings)
            )
            frame = PredictiveQuery(query, schema, **given).labels(
                1000, anchor_time=ANCHOR
            )
    labels = {
        int(entity): float(target)
        for entity, _, target in frame.itertuples(index=False)
    }
    return labels, [str(w.message) for w in caught]


def promotion_labels(source, scratch, product_reach, **given):
    return labelled(
        source,
        promotions(product_reach),
        PROMOTION_KEYS,
        PROMOTION_LINKS,
        {'sales': 'order_date'},
        'PREDICT SUM(sales.amount, 0, 30, days) '
        'FOR EACH promotions.promotion_id',
        scratch,
        **given,
    )


def assert_labels(labels: dict, expected: dict) -> None:
    assert labels, 'no example was labelled'
    assert set(labels) <= set(expected)
    for entity, label in labels.items():
        assert label == pytest.approx(expected[entity]), entity


# --- the tests ----------------------------------------------------------------


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('product_reach', [True, False])
def test_the_path_most_rows_follow_is_taken(source, product_reach, tmp_path):
    labels, _ = promotion_labels(source, tmp_path, product_reach)
    through = 'product_id' if product_reach else 'customer_id'
    assert_labels(labels, sales_by(promotions(product_reach), through))


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('through', ['product_id', 'customer_id'])
def test_via_picks_the_path_whatever_the_data(source, through, tmp_path):
    for product_reach in (True, False):
        labels, _ = promotion_labels(
            source, tmp_path, product_reach, via=[f'promotions.{through}']
        )
        assert_labels(labels, sales_by(promotions(product_reach), through))


def test_the_warning_shows_the_via_that_picks_the_path_left():
    tables = promotions(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = Schema.from_data(
            tables,
            primary_keys=PROMOTION_KEYS,
            time_columns={'sales': 'order_date'},
            relationships=PROMOTION_LINKS,
        )
        PredictiveQuery(
            'PREDICT SUM(sales.amount, 0, 30, days) '
            'FOR EACH promotions.promotion_id',
            schema,
        ).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=ANCHOR + WINDOW,
            context_anchor_time=ANCHOR,
        )
    told = ' '.join(str(w.message) for w in caught)
    assert "via=['promotions.customer_id']" in told


def date_labels(source, scratch, query, **given):
    return labelled(
        source,
        dated_orders(),
        DATE_KEYS,
        DATE_LINKS,
        {'orders': 'ts'},
        query,
        scratch,
        **given,
    )


@pytest.mark.parametrize('source', SOURCES)
def test_keys_that_name_nothing_do_not_count(source, tmp_path):
    labels, _ = date_labels(
        source,
        tmp_path,
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH dates.date_id',
        via=['orders.ship_date_id'],
    )
    orders = in_window(dated_orders()['orders'], 'ts')
    expected = {
        d: float((orders['ship_date_id'] == d).sum()) for d in range(200)
    }
    assert_labels(labels, expected)


@pytest.mark.parametrize('source', SOURCES)
def test_a_filter_follows_the_explicit_path(source, tmp_path):
    labels, _ = date_labels(
        source,
        tmp_path,
        'PREDICT COUNT(orders.* WHERE dates.weekend = 1, 0, 30, days) '
        'FOR EACH customers.customer_id',
        via=['orders.ship_date_id'],
    )
    tables = dated_orders()
    orders = in_window(tables['orders'], 'ts')
    weekend = set(
        tables['dates'].loc[tables['dates']['weekend'] == 1, 'date_id']
    )
    hits = orders[orders['ship_date_id'].isin(weekend)]
    expected = {c: float((hits['customer_id'] == c).sum()) for c in range(25)}
    assert_labels(labels, expected)


def test_the_target_and_its_filter_follow_one_path(tmp_path):
    labels, _ = date_labels(
        'frames',
        tmp_path,
        'PREDICT COUNT(orders.* WHERE dates.weekend = 1, 0, 30, days) '
        'FOR EACH dates.date_id',
        via=['orders.ship_date_id'],
    )
    tables = dated_orders()
    orders = in_window(tables['orders'], 'ts')
    weekend = set(
        tables['dates'].loc[tables['dates']['weekend'] == 1, 'date_id']
    )
    expected = {
        d: float((orders['ship_date_id'] == d).sum()) if d in weekend else 0.0
        for d in range(200)
    }
    assert_labels(labels, expected)


@pytest.mark.parametrize(
    ('via', 'said'),
    [
        (['orders.ts'], 'orders.ts'),
        (['orders.customer_id'], 'orders.customer_id'),
        (['orders.order_date_id', 'orders.ship_date_id'], 'together'),
    ],
)
def test_a_via_that_picks_nothing_is_refused_before_reading(
    via, said, tmp_path
):
    with pytest.raises(StructuredDataError) as raised:
        date_labels(
            'frames',
            tmp_path,
            'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH dates.date_id',
            via=via,
        )
    assert said in str(raised.value)


def test_via_is_kept_with_the_query():
    query = PredictiveQuery(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH dates.date_id',
        Schema.from_data(
            dated_orders(),
            primary_keys=DATE_KEYS,
            time_columns={'orders': 'ts'},
            relationships=DATE_LINKS,
        ),
        via=['orders.ship_date_id'],
    )
    assert query.via == ('orders.ship_date_id',)


@pytest.mark.parametrize('via', ['orders.ship_date_id', [1], ['']])
def test_via_must_be_a_list_of_link_columns(via):
    with pytest.raises(StructuredDataError):
        PredictiveQuery(
            'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH dates.date_id',
            Schema.from_data(dated_orders(), primary_keys=DATE_KEYS),
            via=via,
        )
