# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Times held in a zone (`docs/development/designs/zoned-times.md`).

A time column held with a zone is read as its UTC instant on every
source, so a window counts the same rows on a caller's own Source as on
frames or a database, across a daylight-saving change.

Every label is checked against pandas, on every source.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened
from test_window_on import SOURCES, _partner, check

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

DAY = pd.Timedelta(days=1)


@pytest.mark.parametrize('zone', ['UTC', 'Europe/Paris', 'America/New_York'])
@pytest.mark.parametrize('fraction', [0, 123456])
def test_sqlite_compact_offsets_keep_labels_and_neighbors(
    zone: str, fraction: int, tmp_path: Path
) -> None:
    times = pd.date_range('2024-01-01', periods=120, tz=zone)
    times += pd.Timedelta(microseconds=fraction)
    anchor = pd.Timestamp('2024-03-01')
    payloads = []
    for compact in (False, True):
        spellings = [
            t.strftime('%Y-%m-%d %H:%M:%S' + ('.%f' if fraction else '') + '%z')
            if compact
            else t.isoformat(sep=' ')
            for t in times
        ]
        data = {
            'users': pd.DataFrame({'user_id': [1, 2]}),
            'orders': pd.DataFrame(
                {
                    'order_id': range(120),
                    'user_id': [1, 2] * 60,
                    'price': range(120),
                    'ts': spellings,
                }
            ),
        }
        with opened('sqlite', data, tmp_path) as db:
            schema = Schema.from_source(
                db,
                primary_keys={'users': 'user_id', 'orders': 'order_id'},
                time_columns={'orders': 'ts'},
                relationships=[
                    Relationship('orders', 'user_id', 'users', 'user_id')
                ],
            )
            query = PredictiveQuery(
                'PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id',
                schema,
            )
            payloads.append(
                query.materialize(
                    indices=[1, 2],
                    model=KumoRelational(),
                    num_context_samples=2,
                    anchor_time=anchor,
                    random_seed=1,
                ).payloads
            )
            labels = query.labels(2, anchor_time=anchor)
        utc = times.tz_convert('UTC').tz_localize(None)
        for entity, target in zip(labels.ENTITY, labels.TARGET, strict=True):
            wanted = (
                (data['orders'].user_id == entity)
                & (utc > anchor)
                & (utc <= anchor + 30 * DAY)
            )
            assert target == data['orders'].price[wanted].sum()
    assert payloads[0][0]['predict']['related_tables']['orders']['rows']
    assert payloads[1] == payloads[0]


def world(zone: str) -> dict[str, pd.DataFrame]:
    """Orders over a year, held in `zone`, so some fall on each side of a
    daylight-saving change."""
    rng = random.Random(11)
    start = pd.Timestamp('2024-01-01', tz=zone)
    times = [
        start
        + rng.randrange(0, 360) * DAY
        + rng.randrange(0, 24) * pd.Timedelta(hours=1)
        for _ in range(200)
    ]
    orders = pd.DataFrame(
        {
            'order_id': range(1, 201),
            'customer_id': [rng.randrange(1, 11) for _ in range(200)],
            'order_date': pd.Series(times, dtype=f'datetime64[us, {zone}]'),
        }
    )
    return {
        'customers': pd.DataFrame({'customer_id': range(1, 11)}),
        'orders': orders,
    }


@pytest.mark.parametrize('zone', ['UTC', 'America/New_York'])
@pytest.mark.parametrize('source', SOURCES)
def test_a_zoned_time_is_its_utc_instant(
    source: str, zone: str, tmp_path: Path
) -> None:
    data = world(zone)
    given: dict[str, Any] = {
        'primary_keys': {'customers': 'customer_id', 'orders': 'order_id'},
        'time_columns': {'orders': 'order_date'},
        'relationships': [
            Relationship('orders', 'customer_id', 'customers', 'customer_id')
        ],
    }
    ctx: Any = (
        _partner(data)
        if source == 'partner'
        else opened(source, data, tmp_path)
    )
    with ctx as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        got = PredictiveQuery(
            'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH customers.customer_id',
            schema,
        ).labels(60)
    o = data['orders']
    utc = o.order_date.dt.tz_convert('UTC').dt.tz_localize(None)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (o.customer_id == customer)
                & (utc > anchor)
                & (utc <= anchor + 30 * DAY)
            ).sum()
        )

    check(got, expected)


@pytest.mark.parametrize('source', ['duckdb', 'postgres'])
def test_a_session_in_another_zone_reads_the_same_instants(source: str) -> None:
    """A database session set to another zone (B45) counts the same rows:
    a seed time is a UTC instant whatever the session's zone."""
    import uuid

    import pyarrow as pa
    from generated_sources import postgres_dsn

    # Many orders a day, so one-day windows meet rows a few hours apart.
    rng = random.Random(5)
    start = pd.Timestamp('2024-03-01', tz='America/New_York')
    times = [
        start + rng.randrange(0, 60 * 24 * 60) * pd.Timedelta(minutes=1)
        for _ in range(2000)
    ]
    data = {
        'customers': pd.DataFrame({'customer_id': range(1, 51)}),
        'orders': pd.DataFrame(
            {
                'order_id': range(1, 2001),
                'customer_id': [rng.randrange(1, 51) for _ in range(2000)],
                'order_date': pd.Series(
                    times, dtype='datetime64[us, America/New_York]'
                ),
            }
        ),
    }
    given: dict[str, Any] = {
        'primary_keys': {'customers': 'customer_id', 'orders': 'order_id'},
        'time_columns': {'orders': 'order_date'},
        'relationships': [
            Relationship('orders', 'customer_id', 'customers', 'customer_id')
        ],
    }
    # One-day windows, so a shift of a few hours moves rows across them.
    query = 'PREDICT COUNT(orders.*, 0, 1, days) FOR EACH customers.customer_id'
    if source == 'duckdb':
        duckdb = pytest.importorskip('duckdb')
        from sdm_client import DuckDBSource

        connection = duckdb.connect()
        connection.execute("SET TimeZone = 'America/New_York'")
        for name, frame in data.items():
            connection.register('frame', pa.Table.from_pandas(frame))
            connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            connection.unregister('frame')
        schema = Schema.from_source(DuckDBSource(connection), **given)
        got = PredictiveQuery(query, schema).labels(400)
        connection.close()
    else:
        dsn = postgres_dsn()
        psycopg = pytest.importorskip('psycopg')
        from sdm_client import PostgresSource

        namespace = f'sdm_{uuid.uuid4().hex[:8]}'
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute("SET TIME ZONE 'America/New_York'")
            connection.execute(f'CREATE SCHEMA {namespace}')
            try:
                connection.execute(
                    f'CREATE TABLE {namespace}.customers (customer_id bigint)'
                )
                connection.execute(
                    f'CREATE TABLE {namespace}.orders (order_id bigint, '
                    'customer_id bigint, order_date timestamptz)'
                )
                with connection.cursor() as cursor:
                    cursor.executemany(
                        f'INSERT INTO {namespace}.customers VALUES (%s)',
                        [(int(c),) for c in data['customers'].customer_id],
                    )
                    cursor.executemany(
                        f'INSERT INTO {namespace}.orders VALUES (%s, %s, %s)',
                        [
                            (int(i), int(c), t.to_pydatetime())
                            for i, c, t in data['orders'].itertuples(
                                index=False
                            )
                        ],
                    )
                schema = Schema.from_source(
                    PostgresSource(connection, schema=namespace), **given
                )
                got = PredictiveQuery(query, schema).labels(400)
            finally:
                connection.execute(f'DROP SCHEMA {namespace} CASCADE')
    o = data['orders']
    utc = o.order_date.dt.tz_convert('UTC').dt.tz_localize(None)

    def expected(customer: int, anchor: pd.Timestamp) -> int:
        return int(
            (
                (o.customer_id == customer)
                & (utc > anchor)
                & (utc <= anchor + DAY)
            ).sum()
        )

    check(got, expected)
