# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A context draw sends the conditions on another table's column.

An entity filter or a static target may name a column of a table the
entity's row reaches up its links, such as `customers.segment` for each
order. The draw sends the source that condition as a check that the
entity's row reaches a row meeting it, nested along the links, so a source
that can apply it draws only orders that may give an example. An entity
filter counting rows many of which one entity holds is sent as the window
check of that count.

When one customer in twenty is in the segment, a draw of every order keeps
a twentieth of what it reads. Each label is checked against SQL written by
hand over the same tables, on DuckDB, a source of the caller's own that
only scans, and one that samples with SQL of its own (and so is sent the
nested check).
"""

from __future__ import annotations

import warnings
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
)
from sdm_client import provider as p

ASKED = 100
ANCHOR = pd.Timestamp('2024-12-01')

# A customer in twenty is in segment 'a'; a fifth hold no tier. An order
# in seventeen names no customer, and one in nineteen a customer that is
# not there. Every order is in 2024, a paid one in seven.
TABLES = (
    'CREATE TABLE customers AS SELECT c AS id, '
    "CASE WHEN c % 20 = 0 THEN 'a' ELSE 'b' END AS segment, "
    'CASE WHEN c % 5 = 0 THEN NULL ELSE c % 3 END AS tier '
    'FROM range(2000) t(c)',
    'CREATE TABLE orders AS SELECT o AS id, '
    'CASE WHEN o % 17 = 0 THEN NULL WHEN o % 19 = 0 THEN 999999 '
    'ELSE o % 2000 END AS customer_id, '
    "TIMESTAMP '2024-01-01' + (o % 330) * INTERVAL '1 day' AS at, "
    "CASE WHEN o % 7 = 0 THEN 'paid' ELSE 'open' END AS status, "
    'CAST(o % 11 AS DOUBLE) AS amount '
    'FROM range(40000) t(o)',
)
KEYS = {'customers': 'id', 'orders': 'id'}
TIMES = {'orders': 'at'}
LINKS = (Relationship('orders', 'customer_id', 'customers', 'id'),)

SOURCES = ('duckdb', 'scan only', 'own sample')


def _connection() -> Any:
    connection = duckdb.connect()
    for statement in TABLES:
        connection.execute(statement)
    return connection


def _source(kind: str, connection: Any) -> Any:
    if kind == 'duckdb':
        return DuckDBSource(connection)
    if kind == 'scan only':
        return InMemorySource(
            {
                name: connection.sql(f'SELECT * FROM "{name}"').to_arrow_table()
                for name in KEYS
            }
        )
    return SqlSource(
        Engine(
            query=lambda sql: connection.sql(sql).to_arrow_table(),
            table=lambda name: f'"{name}"',
            hashed=lambda text: f'hash({text})',
            schema_name='main',
        ),
        optional=(
            p.OptionalRequest.SAMPLE_ENTITIES,
            p.OptionalRequest.LOOKUP,
        ),
    )


def _materialized(query: str, source: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys=KEYS,
            time_columns=TIMES,
            relationships=list(LINKS),
        )
        return PredictiveQuery(query, schema).materialize(
            indices=[20], num_context_samples=ASKED, **kwargs
        )


def _rows(request: Any) -> pd.DataFrame:
    table = request.payloads[0]['context']['instance_table']
    return pd.DataFrame(table['rows'], columns=table['columns'])


def _checks(source: Any) -> list[Any]:
    return [
        f
        for asked in source.asked
        if isinstance(asked, p.SampleEntities)
        for f in asked.filters
        if isinstance(f, p.HasRows)
    ]


def _oracle(connection: Any, sql: str) -> dict:
    return dict(connection.sql(sql).fetchall())


@pytest.mark.parametrize('kind', SOURCES)
def test_an_entity_filter_on_a_parent_s_column_is_sent_with_the_draw(
    kind: str,
) -> None:
    connection = _connection()
    try:
        source = _source(kind, connection)
        request = _materialized(
            'PREDICT orders.amount FOR EACH orders.id '
            "WHERE customers.segment = 'a'",
            source,
        )
        rows = _rows(request)
        segment = _oracle(
            connection,
            'SELECT o.id, c.segment FROM orders o '
            'LEFT JOIN customers c ON c.id = o.customer_id',
        )
    finally:
        connection.close()
    assert request.context_rows == ASKED
    assert all(segment[int(e)] == 'a' for e in rows['__kumo_entity_ref_0'])
    [part] = request.context_report.parts
    assert part.stopped == 'full'
    if kind != 'scan only':
        # The condition went with the sample: one draw, of orders in it.
        assert (part.draws, part.filtered_at_source) == (1, True)
    if kind == 'own sample':
        [check] = _checks(source)
        assert (check.column, check.table.table, check.key) == (
            'customer_id',
            'customers',
            'id',
        )
        assert check.at_least == 1
        assert check.filters and not any(
            isinstance(f, p.HasRows) for f in check.filters
        )


@pytest.mark.parametrize('kind', SOURCES)
def test_a_static_target_of_a_parent_s_column_is_drawn_where_it_holds_a_value(
    kind: str,
) -> None:
    connection = _connection()
    try:
        source = _source(kind, connection)
        request = _materialized(
            'PREDICT customers.tier FOR EACH orders.id', source
        )
        rows = _rows(request)
        tier = _oracle(
            connection,
            'SELECT o.id, c.tier FROM orders o '
            'LEFT JOIN customers c ON c.id = o.customer_id',
        )
    finally:
        connection.close()
    assert request.context_rows == ASKED
    for entity, label in zip(
        rows['__kumo_entity_ref_0'], rows['TARGET'], strict=True
    ):
        assert tier[int(entity)] is not None
        assert float(label) == float(tier[int(entity)])
    if kind == 'own sample':
        [check] = _checks(source)
        assert (check.column, check.table.table, check.key) == (
            'customer_id',
            'customers',
            'id',
        )
        assert [type(f) for f in check.filters] == [p.NotNull]


@pytest.mark.parametrize('kind', SOURCES)
def test_an_entity_filter_on_a_child_s_column_is_sent_as_its_count_s_check(
    kind: str,
) -> None:
    """A count of a customer's paid orders in the entity filter keeps only
    customers with a paid order by the anchor, and is sent as the window
    check of that count.

    Assumptions:
    - Each customer has many orders, a paid one in seven.
    """
    connection = _connection()
    try:
        source = _source(kind, connection)
        request = _materialized(
            'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.id '
            "WHERE COUNT(orders.* WHERE orders.status = 'paid', "
            '-INF, 0, days) > 0',
            source,
            anchor_time=ANCHOR,
        )
        rows = _rows(request)
        frame = pd.DataFrame(
            {
                'entity': rows['__kumo_entity_ref_0'],
                'anchor': pd.to_datetime(
                    rows['__kumo_anchor_time']
                ).dt.tz_localize(None),
            }
        )
        connection.register('ctx', frame)
        paid = connection.execute(
            'SELECT count(*) FROM ctx x WHERE NOT EXISTS ('
            'SELECT 1 FROM orders o WHERE o.customer_id = x.entity '
            "AND o.status = 'paid' AND o.at <= x.anchor)"
        ).fetchone()[0]
    finally:
        connection.close()
    assert len(rows)
    assert paid == 0
    if kind == 'own sample':
        checks = _checks(source)
        assert checks
        assert all(
            (c.column, c.table.table, c.key) == ('id', 'orders', 'customer_id')
            for c in checks
        )
