# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One clock per window (`docs/development/designs/window-clock.md`).

A window counts the aggregated table's rows by that table's own time (its
time column, or one set in `time_columns`); a middle table's time plays
no part. A table with no time takes the clock of the one table on its
route that has one; where several do, `window_on` picks one. The entity's
own table never counts.

Every label is checked against pandas, on every source.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource, arrow, opened

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import Capabilities, FilterKind, Scan

SOURCES = ['frames', 'duckdb', 'postgres', 'sqlite', 'custom', 'partner']
# The sources that need no service: the compatibility gate runs the two
# tests it names on these alone, and Postgres gets them in its own test.
LOCAL = [source for source in SOURCES if source != 'postgres']
DAY = pd.Timedelta(days=1)
START = pd.Timestamp('2024-01-01')


def world(*, products_timed: bool = False) -> dict[str, pd.DataFrame]:
    """A small shop: customers place orders of items of products, write
    reviews of orders, and orders carry promotions through a bridge."""
    rng = random.Random(7)
    customers = pd.DataFrame(
        {
            'customer_id': range(1, 31),
            'segment': [rng.choice('ab') for _ in range(30)],
        }
    )
    order_dates = [
        START
        + rng.randrange(0, 360) * DAY
        + rng.randrange(1, 23) * pd.Timedelta(hours=1)
        for _ in range(160)
    ]
    orders = pd.DataFrame(
        {
            'order_id': range(1, 161),
            'customer_id': [rng.randrange(1, 31) for _ in range(160)],
            'order_date': pd.to_datetime(order_dates),
        }
    )
    products = pd.DataFrame(
        {
            'product_id': range(1, 13),
            'category': [f'c{p % 4}' for p in range(1, 13)],
        }
    )
    if products_timed:
        products['created_at'] = pd.to_datetime(
            [START + rng.randrange(0, 360) * DAY for _ in range(12)]
        )
    items = pd.DataFrame(
        {
            'item_id': range(1, 321),
            'order_id': [rng.randrange(1, 161) for _ in range(320)],
            'product_id': [rng.randrange(1, 13) for _ in range(320)],
        }
    )
    reviewed = [rng.randrange(1, 161) for _ in range(100)]
    reviews = pd.DataFrame(
        {
            'review_id': range(1, 101),
            'order_id': reviewed,
            'review_date': pd.to_datetime(
                [
                    order_dates[o - 1] + rng.randrange(0, 60) * DAY
                    for o in reviewed
                ]
            ),
        }
    )
    promotions = pd.DataFrame(
        {'promotion_id': range(1, 6), 'name': list('vwxyz')}
    )
    order_promotions = pd.DataFrame(
        {
            'link_id': range(1, 121),
            'order_id': [rng.randrange(1, 161) for _ in range(120)],
            'promotion_id': [rng.randrange(1, 6) for _ in range(120)],
        }
    )
    return {
        'customers': customers,
        'orders': orders,
        'products': products,
        'order_items': items,
        'reviews': reviews,
        'promotions': promotions,
        'order_promotions': order_promotions,
    }


KEYS = {
    'customers': 'customer_id',
    'orders': 'order_id',
    'products': 'product_id',
    'order_items': 'item_id',
    'reviews': 'review_id',
    'promotions': 'promotion_id',
    'order_promotions': 'link_id',
}
LINKS = [
    Relationship('orders', 'customer_id', 'customers', 'customer_id'),
    Relationship('order_items', 'order_id', 'orders', 'order_id'),
    Relationship('order_items', 'product_id', 'products', 'product_id'),
    Relationship('reviews', 'order_id', 'orders', 'order_id'),
    Relationship('order_promotions', 'order_id', 'orders', 'order_id'),
    Relationship(
        'order_promotions', 'promotion_id', 'promotions', 'promotion_id'
    ),
]


class PartnerSource(InMemorySource):
    """A caller's own source that is not SQL: rows shuffled into batches
    of three, and comparisons and `In` declared but never applied, which
    the contract allows (the client checks every row)."""

    def capabilities(self) -> Capabilities:
        base = super().capabilities()
        return Capabilities(
            fallback=base.fallback,
            text_times=base.text_times,
            filters=frozenset({FilterKind.COMPARE, FilterKind.IN}),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        if not isinstance(request, Scan):
            return super().answer(request, expected)
        kept = [
            f
            for f in request.filters
            if type(f).__name__ not in ('Compare', 'In')
        ]
        table = super().answer(
            Scan(**{**request.__dict__, 'filters': tuple(kept)}), expected
        )
        order = list(range(len(table)))
        random.Random(len(order)).shuffle(order)
        shuffled = table.take(order)
        return pa.Table.from_batches(shuffled.to_batches(max_chunksize=3))


def labels(
    query: str,
    source: str,
    scratch: Path,
    *,
    data: dict[str, pd.DataFrame] | None = None,
    times: dict[str, str] | None = None,
    window_on: str | None = None,
) -> pd.DataFrame:
    """`query`'s labels over the shop on `source`."""
    data = world() if data is None else data
    given: dict[str, Any] = {
        'primary_keys': KEYS,
        'time_columns': {
            'orders': 'order_date',
            'reviews': 'review_date',
            **(times or {}),
        },
        'relationships': LINKS,
    }
    if source == 'partner':
        db_context: Any = _partner(data)
    else:
        db_context = opened(source, data, scratch)
    with db_context as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        if (
            'created_at' in data['products']
            and 'products' not in given['time_columns']
        ):
            schema['products'].time_column = 'created_at'
        kwargs = {} if window_on is None else {'window_on': window_on}
        return PredictiveQuery(query, schema, **kwargs).labels(60)


class _partner:
    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        self.source = PartnerSource({n: arrow(f) for n, f in data.items()})

    def __enter__(self) -> PartnerSource:
        return self.source

    def __exit__(self, *exc: object) -> None:
        return None


def events(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each item with its customer, product, category and order date."""
    return (
        data['order_items']
        .merge(data['orders'], on='order_id')
        .merge(data['products'], on='product_id')
    )


def in_window(times: pd.Series, anchor: pd.Timestamp) -> pd.Series:
    return (times > anchor) & (times <= anchor + 30 * DAY)


def check(got: pd.DataFrame, expected: Any) -> None:
    """Every label `got` holds equals `expected(entity, anchor)`."""
    assert len(got) > 0
    for entity, anchor, target in zip(
        got['ENTITY'], got['ANCHOR_TIMESTAMP'], got['TARGET'], strict=True
    ):
        anchor = pd.Timestamp(anchor).tz_localize(None)
        assert target == expected(int(entity), anchor), (entity, anchor)


def products_bought(data: dict[str, pd.DataFrame]) -> Any:
    rows = events(data)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        mine = rows[
            (rows.customer_id == customer) & in_window(rows.order_date, anchor)
        ]
        return mine.product_id.nunique()

    return expected


def products_created(data: dict[str, pd.DataFrame]) -> Any:
    """The products a customer bought that were created in the window,
    whenever the order buying them was placed."""
    rows = events(data)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        mine = rows[
            (rows.customer_id == customer) & in_window(rows.created_at, anchor)
        ]
        return mine.product_id.nunique()

    return expected


def reviews_written(data: dict[str, pd.DataFrame]) -> Any:
    rows = data['reviews'].merge(data['orders'], on='order_id')

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (rows.customer_id == customer)
                & in_window(rows.review_date, anchor)
            ).sum()
        )

    return expected


#: The written routes from a customer to its items and their products.
TO_ITEMS = 'orders.customer_id -> orders.order_id -> order_items.order_id'
TO_PRODUCTS = f'{TO_ITEMS} -> order_items.product_id -> products.product_id'
CATEGORIES = (
    f'PREDICT COUNT_DISTINCT({TO_PRODUCTS} -> products.category, 0, 30, days) '
    'FOR EACH customers.customer_id'
)
PRODUCTS = (
    f'PREDICT COUNT({TO_PRODUCTS} -> products.*, 0, 30, days) '
    'FOR EACH customers.customer_id'
)
ITEMS = (
    f'PREDICT COUNT({TO_ITEMS} -> order_items.*, 0, 30, days) '
    'FOR EACH customers.customer_id'
)
REVIEWS = (
    'PREDICT COUNT(orders.customer_id -> orders.order_id -> '
    'reviews.order_id -> reviews.*, 0, 30, days) '
    'FOR EACH customers.customer_id'
)
BRIDGE = (
    'PREDICT COUNT(orders.customer_id -> orders.order_id -> '
    'order_promotions.order_id -> order_promotions.*, 0, 30, days) '
    'FOR EACH customers.customer_id'
)
ORDERS = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id'


@pytest.mark.parametrize('source', SOURCES)
def test_products_bought_are_timed_by_their_order(
    source: str, tmp_path: Path
) -> None:
    data = world()
    check(labels(PRODUCTS, source, tmp_path, data=data), products_bought(data))


@pytest.mark.parametrize('source', SOURCES)
def test_categories_bought_are_timed_by_their_order(
    source: str, tmp_path: Path
) -> None:
    data = world()
    rows = events(data)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        mine = rows[
            (rows.customer_id == customer) & in_window(rows.order_date, anchor)
        ]
        return mine.category.nunique()

    check(labels(CATEGORIES, source, tmp_path, data=data), expected)


@pytest.mark.parametrize('source', SOURCES)
def test_items_are_timed_by_their_order(source: str, tmp_path: Path) -> None:
    data = world()
    rows = events(data)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (rows.customer_id == customer)
                & in_window(rows.order_date, anchor)
            ).sum()
        )

    check(labels(ITEMS, source, tmp_path, data=data), expected)


@pytest.mark.parametrize('source', SOURCES)
def test_a_time_set_through_a_link_is_the_same_clock(
    source: str, tmp_path: Path
) -> None:
    data = world()
    got = labels(
        ITEMS,
        source,
        tmp_path,
        data=data,
        times={'order_items': 'order_id.order_date'},
    )
    rows = events(data)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (rows.customer_id == customer)
                & in_window(rows.order_date, anchor)
            ).sum()
        )

    check(got, expected)


@pytest.mark.parametrize('source', SOURCES)
def test_an_untimed_bridge_is_timed_by_its_order(
    source: str, tmp_path: Path
) -> None:
    data = world()
    rows = data['order_promotions'].merge(data['orders'], on='order_id')

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (rows.customer_id == customer)
                & in_window(rows.order_date, anchor)
            ).sum()
        )

    check(labels(BRIDGE, source, tmp_path, data=data), expected)


@pytest.mark.parametrize('source', LOCAL)
def test_timed_products_are_counted_by_their_own_time(
    source: str, tmp_path: Path
) -> None:
    """With no `window_on`, products count by their creation date, as
    `window_on='products'` counts them.

    Assumptions:
    - A middle table's time plays no part: the orders' dates, on the route
      to the products, neither refuse the query nor gate a product.
    """
    data = world(products_timed=True)
    check(labels(PRODUCTS, source, tmp_path, data=data), products_created(data))


@pytest.mark.parametrize('source', LOCAL)
def test_window_on_picks_the_order_date(source: str, tmp_path: Path) -> None:
    data = world(products_timed=True)
    got = labels(PRODUCTS, source, tmp_path, data=data, window_on='orders')
    check(got, products_bought(data))


def test_the_clock_rules_on_postgres(tmp_path: Path) -> None:
    for check_one, folder in (
        (test_timed_products_are_counted_by_their_own_time, 'own'),
        (test_window_on_picks_the_order_date, 'picked'),
    ):
        (tmp_path / folder).mkdir()
        check_one('postgres', tmp_path / folder)


@pytest.mark.parametrize('source', SOURCES)
def test_window_on_picks_the_product_creation_date(
    source: str, tmp_path: Path
) -> None:
    """`window_on='products'` counts the products created in the window.

    Assumptions:
    - A middle table's time plays no part: at the November 24 window,
      customer 9's product 1, created December 12, counts though the
      order buying it is placed December 25, after the window's end.
    """
    data = world(products_timed=True)
    rows = events(data)
    witness = rows[(rows.customer_id == 9) & (rows.product_id == 1)]
    assert not witness.empty
    assert witness.created_at.eq(pd.Timestamp('2024-12-12')).all()
    assert witness.order_date.gt(pd.Timestamp('2024-12-24')).all()

    check(
        labels(PRODUCTS, source, tmp_path, data=data, window_on='products'),
        products_created(data),
    )


@pytest.mark.parametrize('source', SOURCES)
def test_reviews_are_counted_by_their_own_date(
    source: str, tmp_path: Path
) -> None:
    """With no `window_on`, reviews count by their own date.

    Assumptions:
    - A middle table's time plays no part: the orders' dates, on the route
      to the reviews, neither refuse the query nor gate a review.
    """
    data = world()
    check(labels(REVIEWS, source, tmp_path, data=data), reviews_written(data))


@pytest.mark.parametrize('source', SOURCES)
def test_window_on_picks_the_review_date(source: str, tmp_path: Path) -> None:
    data = world()
    check(
        labels(REVIEWS, source, tmp_path, data=data, window_on='reviews'),
        reviews_written(data),
    )


def test_window_on_another_time_for_rows_with_their_own_is_refused(
    tmp_path: Path,
) -> None:
    # Reviews have their own time; counting them by their order's date
    # would also move them in the context, so it is refused for now.
    with pytest.raises(StructuredDataError) as error:
        labels(REVIEWS, 'frames', tmp_path, window_on='orders')
    assert "window_on='reviews'" in str(error.value)


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_window_on_the_only_clock_changes_nothing(
    source: str, tmp_path: Path
) -> None:
    data = world()
    plain = labels(ITEMS, source, tmp_path, data=data)
    picked = labels(ITEMS, source, tmp_path, data=data, window_on='orders')
    pd.testing.assert_frame_equal(plain, picked)


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_a_target_timed_alone_is_unchanged(source: str, tmp_path: Path) -> None:
    data = world()
    orders = data['orders']

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (orders.customer_id == customer)
                & in_window(orders.order_date, anchor)
            ).sum()
        )

    check(labels(ORDERS, source, tmp_path, data=data), expected)


@pytest.mark.parametrize('window_on', ['promotions', 'customers', 'nowhere'])
def test_window_on_off_the_path_or_the_entity_is_refused(
    window_on: str, tmp_path: Path
) -> None:
    with pytest.raises(StructuredDataError) as error:
        labels(ITEMS, 'frames', tmp_path, window_on=window_on)
    assert 'orders' in str(error.value)


def test_no_clock_on_the_path_is_refused(tmp_path: Path) -> None:
    data = world()
    query = 'PREDICT COUNT(order_promotions.*, 0, 30, days) FOR EACH promotions.promotion_id'
    with pytest.raises(StructuredDataError) as error:
        labels(query, 'frames', tmp_path, data=data)
    assert 'time_columns' in str(error.value)


def test_window_on_is_kept_and_checked() -> None:
    data = world()
    schema = Schema.from_data(
        data,
        primary_keys=KEYS,
        time_columns={'orders': 'order_date', 'reviews': 'review_date'},
        relationships=LINKS,
    )
    query = PredictiveQuery(REVIEWS, schema, window_on='orders')
    assert query.window_on == 'orders'
    assert "window_on='orders'" in repr(query)
    with pytest.raises(StructuredDataError):
        PredictiveQuery(REVIEWS, schema, window_on='')
