# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a table whose time the client derives is read: through a link
(`'date_id.date'`), from `YYYYMMDD` numbers (`'date_id'`), or from its key.

No source holds such a time, so the client computes it on the rows a source
returns. Each read still goes to the source with its key filter, and a
`YYYYMMDD` time's window as bounds on the numbers, so a large table is never
read whole: the source returns what a timestamp column of its own would
have it return, and the labels are the ones that column gives.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from generated_sources import arrow
from shop_on_three_sources import ANCHOR, KEYS, LINKS, tables
from sql_source import Engine, SqlSource

from sdm_client import DuckDBSource, KumoRelational, PredictiveQuery, Schema
from sdm_client import provider as p

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id'


def shop() -> Any:
    connection = duckdb.connect()
    for name, frame in tables().items():
        connection.register('frame', arrow(frame))
        connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
        connection.unregister('frame')
    return connection


class Recording(SqlSource):
    """A source of the caller's own over DuckDB that keeps each scan of
    `orders` it answers, with the rows it returned."""

    def __init__(self, connection: Any, optional: tuple[Any, ...]) -> None:
        super().__init__(
            Engine(
                query=lambda sql: connection.sql(sql).to_arrow_table(),
                table=lambda name: f'"{name}"',
                hashed=lambda text: f'hash({text})',
                schema_name='main',
            ),
            optional=optional,
        )
        self.scans: list[tuple[Any, int]] = []

    def answer(self, request: Any, expected: pa.Schema | None) -> pa.Table:
        answered = super().answer(request, expected)
        if isinstance(request, p.Scan) and request.table.table == 'orders':
            self.scans.append((request, answered.num_rows))
        return answered


def labels(source: Any, time: str, query: str = COUNT) -> set[Any]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys=KEYS,
            time_columns={'orders': time},
            relationships=LINKS,
        )
        if isinstance(source, Recording):
            source.scans.clear()
        request = PredictiveQuery(query, schema).materialize(
            indices=[1, 2], model=KumoRelational(), anchor_time=ANCHOR
        )
    table = request.payloads[0]['context']['instance_table']
    at = {name: i for i, name in enumerate(table['columns'])}
    return {
        (
            row[at['__kumo_entity_ref_0']],
            row[at['__kumo_anchor_time']],
            row[at['TARGET']],
        )
        for row in table['rows']
    }


OPTIONAL = {
    'scan-only': (),
    'lookup': (p.OptionalRequest.LOOKUP,),
    'draws': (p.OptionalRequest.SAMPLE_ENTITIES, p.OptionalRequest.LOOKUP),
}


@pytest.mark.parametrize('optional', list(OPTIONAL))
@pytest.mark.parametrize('time', ['date_id', 'date_id.date'])
def test_a_derived_time_s_rows_are_read_by_key(
    optional: str, time: str
) -> None:
    own = Recording(shop(), OPTIONAL[optional])
    got = Recording(shop(), OPTIONAL[optional])

    assert labels(got, time) == labels(own, 'at')

    # The source is never asked for the time it does not hold, and never
    # for the whole table: a read of its rows carries their keys.
    for scan, _ in got.scans:
        assert not any(c.startswith('__kumo') for c in scan.columns)
        if len(scan.columns) > 1:
            assert any(isinstance(f, p.KeyIn) for f in scan.filters), scan
    if time == 'date_id':
        # The window is sent as bounds on the numbers, so the source
        # returns the rows its own timestamp's window returns.
        assert any(
            isinstance(f, p.Compare) and f.column == 'date_id'
            for scan, _ in got.scans
            for f in scan.filters
        )
        assert sum(n for _, n in got.scans) == sum(n for _, n in own.scans)


def test_a_number_naming_no_date_inside_the_bounds_is_still_no_time() -> None:
    connection = shop()
    # 20240230 sorts between two dates of the window and names none.
    connection.execute(
        'UPDATE orders SET date_id = 20240230 WHERE order_id IN '
        '(SELECT order_id FROM orders WHERE user_id = 1 LIMIT 3)'
    )
    clean = shop()
    clean.execute(
        'DELETE FROM orders WHERE order_id IN '
        '(SELECT order_id FROM orders WHERE user_id = 1 LIMIT 3)'
    )

    for optional in OPTIONAL.values():
        assert labels(Recording(connection, optional), 'date_id') == labels(
            Recording(clean, optional), 'date_id'
        )
    assert labels(DuckDBSource(connection), 'date_id') == labels(
        DuckDBSource(clean), 'date_id'
    )


@pytest.mark.parametrize('time', ['date_id', 'date_id.date'])
def test_duckdb_reads_no_table_whole_for_a_derived_time(time: str) -> None:
    connection = shop()
    own = labels(DuckDBSource(shop()), 'at')
    connection.execute("CALL enable_logging('QueryLog')")

    got = labels(DuckDBSource(connection), time)

    assert got == own
    # A read of `orders` with no condition asks one column at most (its
    # time's, for the table's time bounds): every other read is by key.
    whole = [
        sql
        for (sql,) in connection.execute(
            "SELECT message FROM duckdb_logs WHERE type = 'QueryLog'"
        ).fetchall()
        if re.search(r'FROM "orders"\s*$', sql.strip().rstrip(';'))
    ]
    assert all(sql.count('"') <= 4 for sql in whole), whole
