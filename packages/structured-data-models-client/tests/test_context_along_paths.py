# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A context draw sends its window check along the aggregation's whole path.

An average over no rows has no answer, so an entity with no rows in its
window gives no context example. When one entity in thirty has rows, a draw
of every entity keeps a thirtieth of what it reads. The check that the
entity has rows in the window goes to the source with the sample, along the
same path the label follows: through a shared parent, a bridge, two turns,
a bridge and a parent, and to a column's values. A source that can apply it
fills the context in one draw; any other source draws again, larger, and
gives the same labels.

Each label is checked against SQL written by hand over the same tables, on
DuckDB, a source of the caller's own that only scans, one that also looks
rows up, and one that samples with SQL of its own (and so is sent the
nested check).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd
import pytest
from generated_sources import InMemorySource
from sql_source import Engine, SqlSource

from sdm_client import (
    DuckDBSource,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client import provider as p

ASKED = 100
ANCHOR = pd.Timestamp('2024-12-01')
WINDOW = "INTERVAL '30 days'"

# Rows of an active parent: one every five days through 2023 and 2024.
EVERY_FIVE_DAYS = """
    TIMESTAMP '2023-01-01' + k * INTERVAL '5 days' AS at,
    CAST(({p} % 7) + k % 3 AS DOUBLE) AS amount
    FROM range(0, {n}, 30) a({p}), range(146) b(k)
"""


@dataclass(frozen=True)
class Shape:
    tables: tuple[str, ...]
    keys: dict[str, str]
    times: dict[str, str]
    links: tuple[Relationship, ...]
    query: str
    indices: tuple[Any, ...]
    #: Each context example's label, from `ctx(entity, anchor)`.
    oracle: str


SHAPES = {
    # facts -> accounts <- cards: a card's facts are its account's.
    'shared parent': Shape(
        tables=(
            'CREATE TABLE accounts AS SELECT a AS id FROM range(2000) t(a)',
            'CREATE TABLE cards AS SELECT c AS id, c // 3 AS account_id '
            'FROM range(6000) t(c)',
            'CREATE TABLE facts AS SELECT row_number() OVER () AS id, '
            'a AS account_id, ' + EVERY_FIVE_DAYS.format(p='a', n=2000),
        ),
        keys={'accounts': 'id', 'cards': 'id', 'facts': 'id'},
        times={'facts': 'at'},
        links=(
            Relationship('cards', 'account_id', 'accounts', 'id'),
            Relationship('facts', 'account_id', 'accounts', 'id'),
        ),
        query='PREDICT AVG(facts.amount, 0, 30, days) FOR EACH cards.id',
        indices=(0, 90),
        oracle=f"""
            SELECT x.entity, x.anchor, AVG(f.amount) AS label
            FROM ctx x JOIN cards c ON c.id = x.entity
            JOIN facts f ON f.account_id = c.account_id
             AND f.at > x.anchor AND f.at <= x.anchor + {WINDOW}
            GROUP BY ALL
        """,
    ),
    # orders <- order_promotions -> promotions, the bridge keyless, each
    # tenth link written twice: an order counts once for its promotion.
    'bridge': Shape(
        tables=(
            'CREATE TABLE promotions AS SELECT p AS id FROM range(6000) t(p)',
            'CREATE TABLE orders AS SELECT p * 1000 + k AS id, '
            + EVERY_FIVE_DAYS.format(p='p', n=6000),
            'CREATE TABLE order_promotions AS '
            'SELECT id AS order_id, id // 1000 AS promotion_id FROM orders '
            'UNION ALL SELECT id, id // 1000 FROM orders WHERE id % 10 = 0',
        ),
        keys={'promotions': 'id', 'orders': 'id'},
        times={'orders': 'at'},
        links=(
            Relationship('order_promotions', 'order_id', 'orders', 'id'),
            Relationship(
                'order_promotions', 'promotion_id', 'promotions', 'id'
            ),
        ),
        query='PREDICT AVG(orders.amount, 0, 30, days) FOR EACH promotions.id',
        indices=(0, 30),
        oracle=f"""
            SELECT x.entity, x.anchor, AVG(o.amount) AS label
            FROM ctx x
            JOIN (SELECT DISTINCT order_id, promotion_id
                  FROM order_promotions) b ON b.promotion_id = x.entity
            JOIN orders o ON o.id = b.order_id
             AND o.at > x.anchor AND o.at <= x.anchor + {WINDOW}
            GROUP BY ALL
        """,
    ),
    # sales -> products <- stock -> shops: a shop's sales are those of the
    # products it stocks.
    'two turns': Shape(
        tables=(
            'CREATE TABLE products AS SELECT p AS id FROM range(2000) t(p)',
            'CREATE TABLE shops AS SELECT s AS id FROM range(6000) t(s)',
            'CREATE TABLE stock AS SELECT s AS shop_id, s // 3 AS product_id '
            'FROM range(6000) t(s)',
            'CREATE TABLE sales AS SELECT row_number() OVER () AS id, '
            'p AS product_id, ' + EVERY_FIVE_DAYS.format(p='p', n=2000),
        ),
        keys={'products': 'id', 'shops': 'id', 'sales': 'id'},
        times={'sales': 'at'},
        links=(
            Relationship('stock', 'shop_id', 'shops', 'id'),
            Relationship('stock', 'product_id', 'products', 'id'),
            Relationship('sales', 'product_id', 'products', 'id'),
        ),
        query='PREDICT AVG(sales.amount, 0, 30, days) FOR EACH shops.id',
        indices=(0, 90),
        oracle=f"""
            SELECT x.entity, x.anchor, AVG(s.amount) AS label
            FROM ctx x
            JOIN (SELECT DISTINCT shop_id, product_id FROM stock) k
              ON k.shop_id = x.entity
            JOIN sales s ON s.product_id = k.product_id
             AND s.at > x.anchor AND s.at <= x.anchor + {WINDOW}
            GROUP BY ALL
        """,
    ),
    # orders <- order_promotions -> promotions <- notes: a note's orders
    # are its promotion's.
    'down up down': Shape(
        tables=(
            'CREATE TABLE promotions AS SELECT p AS id FROM range(2000) t(p)',
            'CREATE TABLE notes AS SELECT n AS id, n // 3 AS promotion_id '
            'FROM range(6000) t(n)',
            'CREATE TABLE orders AS SELECT p * 1000 + k AS id, '
            + EVERY_FIVE_DAYS.format(p='p', n=2000),
            'CREATE TABLE order_promotions AS '
            'SELECT id AS order_id, id // 1000 AS promotion_id FROM orders',
        ),
        keys={'promotions': 'id', 'notes': 'id', 'orders': 'id'},
        times={'orders': 'at'},
        links=(
            Relationship('notes', 'promotion_id', 'promotions', 'id'),
            Relationship('order_promotions', 'order_id', 'orders', 'id'),
            Relationship(
                'order_promotions', 'promotion_id', 'promotions', 'id'
            ),
        ),
        query='PREDICT AVG(orders.amount, 0, 30, days) FOR EACH notes.id',
        indices=(0, 90),
        oracle=f"""
            SELECT x.entity, x.anchor, AVG(o.amount) AS label
            FROM ctx x JOIN notes n ON n.id = x.entity
            JOIN (SELECT DISTINCT order_id, promotion_id
                  FROM order_promotions) b ON b.promotion_id = n.promotion_id
            JOIN orders o ON o.id = b.order_id
             AND o.at > x.anchor AND o.at <= x.anchor + {WINDOW}
            GROUP BY ALL
        """,
    ),
    # facts -> customers, FOR EACH customers.city: a city's facts are its
    # customers'.
    "a column's values": Shape(
        tables=(
            'CREATE TABLE customers AS SELECT c AS id, c % 3000 AS city '
            'FROM range(6000) t(c)',
            'CREATE TABLE facts AS SELECT row_number() OVER () AS id, '
            'c AS customer_id, ' + EVERY_FIVE_DAYS.format(p='c', n=6000),
        ),
        keys={'customers': 'id', 'facts': 'id'},
        times={'facts': 'at'},
        links=(Relationship('facts', 'customer_id', 'customers', 'id'),),
        query='PREDICT AVG(facts.amount, 0, 30, days) FOR EACH customers.city',
        indices=(0, 30),
        oracle=f"""
            SELECT x.entity, x.anchor, AVG(f.amount) AS label
            FROM ctx x JOIN customers c ON c.city = x.entity
            JOIN facts f ON f.customer_id = c.id
             AND f.at > x.anchor AND f.at <= x.anchor + {WINDOW}
            GROUP BY ALL
        """,
    ),
}

#: The shapes whose path the planner does not find yet: down, up, then
#: down again is found once the one join system (step 5) adds its kind.
NOT_FOUND_YET = {'down up down'}

SOURCES = ('duckdb', 'scan only', 'lookup', 'own sample')


def _connection(shape: Shape) -> Any:
    connection = duckdb.connect()
    for statement in shape.tables:
        connection.execute(statement)
    return connection


def _engine(connection: Any) -> Engine:
    return Engine(
        query=lambda sql: connection.sql(sql).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )


def _source(kind: str, connection: Any) -> Any:
    if kind == 'duckdb':
        return DuckDBSource(connection)
    if kind == 'scan only':
        names = connection.sql(
            'SELECT table_name FROM information_schema.tables '
            "WHERE table_schema = 'main'"
        ).fetchall()
        return InMemorySource(
            {
                name: connection.sql(f'SELECT * FROM "{name}"').to_arrow_table()
                for (name,) in names
            }
        )
    if kind == 'lookup':
        return SqlSource(
            _engine(connection), optional=(p.OptionalRequest.LOOKUP,)
        )
    return SqlSource(
        _engine(connection),
        optional=(
            p.OptionalRequest.SAMPLE_ENTITIES,
            p.OptionalRequest.LOOKUP,
        ),
    )


def _materialized(shape: Shape, source: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys=shape.keys,
            time_columns=shape.times,
            relationships=list(shape.links),
        )
        return PredictiveQuery(shape.query, schema).materialize(
            indices=list(shape.indices),
            anchor_time=ANCHOR,
            num_context_samples=ASKED,
        )


def _labels(request: Any) -> pd.DataFrame:
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    return pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'],
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )


def _expected(connection: Any, shape: Shape, labels: pd.DataFrame) -> dict:
    context = labels[['entity', 'anchor']]
    connection.register('ctx', context)
    try:
        rows = connection.sql(shape.oracle).fetchall()
    finally:
        connection.unregister('ctx')
    return {(e, pd.Timestamp(a)): label for e, a, label in rows}


@pytest.fixture(params=list(SHAPES))
def shape(request: pytest.FixtureRequest) -> Iterator[str]:
    if request.param in NOT_FOUND_YET:
        request.applymarker(
            pytest.mark.xfail(
                raises=StructuredDataError,
                strict=True,
                reason='down, up, then down is no path kind before step 5',
            )
        )
    yield request.param


@pytest.mark.parametrize('kind', SOURCES)
def test_the_context_is_full_and_every_label_is_the_path_s(
    shape: str, kind: str
) -> None:
    connection = _connection(SHAPES[shape])
    try:
        request = _materialized(SHAPES[shape], _source(kind, connection))
        labels = _labels(request)
        expected = _expected(connection, SHAPES[shape], labels)
    finally:
        connection.close()
    assert request.context_rows == ASKED
    for entity, anchor, label in labels.itertuples(index=False):
        # A float average, compared within its last digits (owner, D3).
        want = expected[(entity, anchor)]
        assert math.isclose(label, want, rel_tol=1e-6), (entity, anchor)
    [part] = request.context_report.parts
    assert part.stopped == 'full'
    # DuckDB builds a table of values itself; a source of your own that
    # samples is drawn from the values the client built.
    sampled_at_source = kind == 'duckdb' or (
        kind == 'own sample' and shape != "a column's values"
    )
    if sampled_at_source:
        # The check went with the sample: one draw, of entities that answer.
        assert (part.draws, part.filtered_at_source) == (1, True)
    else:
        # A sample drawn in memory cannot check another table's rows: it is
        # drawn over every anchor, and filled from the entities that answer.
        assert part.filtered_at_source is False


def test_a_source_of_your_own_is_sent_the_check_nested_along_the_path() -> None:
    connection = _connection(SHAPES['bridge'])
    try:
        source = _source('own sample', connection)
        _materialized(SHAPES['bridge'], source)
    finally:
        connection.close()
    checks = [
        f
        for asked in source.asked
        if isinstance(asked, p.SampleEntities)
        for f in asked.filters
        if isinstance(f, p.HasRows)
    ]
    assert checks
    # The promotion's links, then the orders those links name, in the
    # window.
    outer = checks[0]
    assert (outer.column, outer.table.table, outer.key) == (
        'id',
        'order_promotions',
        'promotion_id',
    )
    [inner] = [f for f in outer.filters if isinstance(f, p.HasRows)]
    assert (inner.column, inner.table.table, inner.key) == (
        'order_id',
        'orders',
        'id',
    )
    assert any(isinstance(f, p.TimeRange) for f in inner.filters)
