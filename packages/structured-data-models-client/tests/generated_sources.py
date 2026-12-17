# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a generated case's tables are read from: frames, DuckDB, SQLite,
Postgres (where `SDM_POSTGRES_TEST_DSN` names a server), and sources of
the caller's own, `InMemorySource` and `PartnerLikeSource`, written
against the public `Source` interface alone
(`docs/reference/data-providers.md`).

`stored` is each table as the source holds it, which is what the oracle
reads: SQLite has no decimal or time type, so a decimal is held as a
float, and a date or a timestamp as ISO text, as SQLite's own date
functions write them. A boolean is stored as 0 or 1 in a column declared
`BOOLEAN`, which the client reads as a boolean.
"""

from __future__ import annotations

import datetime as dt
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from sdm_client import Source
from sdm_client.provider import (
    Capabilities,
    Describe,
    DescribePart,
    Fallback,
    FilterKind,
    KeyIn,
    NotNull,
    Scan,
    TextTimes,
    TimeRange,
)


def arrow(frame: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(frame, preserve_index=False)


def stored(source: str, frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` as `source` holds it."""
    if source != 'sqlite':
        return frame
    out = frame.copy()
    for column in out.columns:
        series = out[column]
        sample = series.dropna()
        if len(sample) and isinstance(sample.iloc[0], Decimal):
            out[column] = series.map(
                lambda v: None if v is None else float(v)
            ).astype('Float64')
        elif pd.api.types.is_datetime64_any_dtype(series):
            out[column] = series.map(
                lambda v: None if pd.isna(v) else v.isoformat(sep=' ')
            ).astype('string')
        elif len(sample) and isinstance(sample.iloc[0], dt.date):
            out[column] = series.map(
                lambda v: None if v is None else v.isoformat()
            ).astype('string')
    return out


class InMemorySource(Source):
    """A source of the caller's own over Arrow tables: it answers the two
    requests every source answers, `describe` and `scan`, and lets the
    client answer the rest in memory from scans. It declares how a time
    held as text reads, as a source of text times must; it declares no
    order of text."""

    def __init__(self, tables: dict[str, pa.Table]) -> None:
        self.tables = tables

    def capabilities(self) -> Capabilities:
        return Capabilities(
            fallback=Fallback(max_rows=10_000_000, max_bytes=2**31),
            text_times=TextTimes.CLIENT_RULES,
        )

    def answer(self, request: Any, expected: Any) -> Any:
        if isinstance(request, Describe):
            return self._describe(request, expected)
        if isinstance(request, Scan):
            table = self.tables[request.table.table]
            for condition in request.filters:
                table = table.filter(_holds(table, condition))
            table = table.select(list(request.columns))
            return (
                table
                if request.limit is None
                else table.slice(0, request.limit)
            )
        raise NotImplementedError(request.name)

    def _describe(self, request: Any, expected: Any) -> pa.Table:
        names = [r.table for r in request.tables] or list(self.tables)
        if request.part is DescribePart.TABLES:
            rows = [{'table': name} for name in names]
        elif request.part is DescribePart.COLUMNS:
            rows = [
                {
                    'name': f.name,
                    'type': str(f.type),
                    'not_null': False,
                    'primary_key': False,
                }
                for f in self.tables[names[0]].schema
            ]
        else:
            rows = []
        return pa.Table.from_pylist(rows, schema=expected)


class PartnerLikeSource(InMemorySource):
    """A source of the caller's own that is not SQL, as a partner writes
    one: it declares the ``IN`` and ``COMPARE`` filters but applies none,
    returning more rows than asked (the contract allows more, never
    fewer), and answers every scan shuffled, in small batches."""

    def capabilities(self) -> Capabilities:
        return Capabilities(
            fallback=Fallback(max_rows=10_000_000, max_bytes=2**31),
            text_times=TextTimes.CLIENT_RULES,
            filters=frozenset({FilterKind.IN, FilterKind.COMPARE}),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        if not isinstance(request, Scan):
            return super().answer(request, expected)
        table = self.tables[request.table.table].select(list(request.columns))
        order = pa.array(
            sorted(range(table.num_rows), key=lambda i: (i * 7919) % 104729)
        )
        table = table.take(order)
        if request.limit is not None:
            table = table.slice(0, request.limit)
        return pa.Table.from_batches(
            table.to_batches(max_chunksize=7), schema=table.schema
        )


def _holds(table: pa.Table, condition: Any) -> Any:
    column = table[
        condition.columns[0]
        if isinstance(condition, KeyIn)
        else condition.column
    ]
    if isinstance(condition, NotNull):
        return pc.is_valid(column)
    if isinstance(condition, KeyIn):
        keys = condition.keys.reader.read_all().column(0)
        return pc.is_in(column, value_set=keys.cast(column.type))
    if isinstance(condition, TimeRange):
        mask = pc.is_valid(column)
        for bound, inclusive, exclusive in (
            (condition.lower, pc.greater_equal, pc.greater),
            (condition.upper, pc.less_equal, pc.less),
        ):
            if bound is not None:
                op = inclusive if bound.inclusive else exclusive
                mask = pc.and_(
                    mask, op(column, pa.scalar(bound.value.value, column.type))
                )
        return mask
    raise NotImplementedError(type(condition).__name__)


def _postgres_type(series: pd.Series) -> str:
    sample = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return 'BOOLEAN'
    if pd.api.types.is_integer_dtype(series):
        return 'BIGINT'
    if pd.api.types.is_float_dtype(series):
        return 'DOUBLE PRECISION'
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'TIMESTAMPTZ' if series.dt.tz is not None else 'TIMESTAMP'
    if len(sample) and isinstance(sample.iloc[0], Decimal):
        return 'NUMERIC(12, 2)'
    if len(sample) and not isinstance(sample.iloc[0], str):
        return 'DATE'
    return 'TEXT'


def _python(value: Any) -> Any:
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, 'item'):
        return value.item()
    return value


def postgres_dsn() -> str | None:
    """The Postgres server to run on, or a skip; where a job requires it,
    a failure."""
    dsn = os.environ.get('SDM_POSTGRES_TEST_DSN')
    if not dsn:
        if os.environ.get('SDM_REQUIRE_POSTGRES'):
            pytest.fail('SDM_REQUIRE_POSTGRES requires SDM_POSTGRES_TEST_DSN')
        pytest.skip('requires SDM_POSTGRES_TEST_DSN')
    return dsn


def _declared(kind: pa.DataType) -> str:
    """The SQLite type a column of `kind` is declared with."""
    if pa.types.is_boolean(kind):
        return 'BOOLEAN'
    if pa.types.is_integer(kind):
        return 'INTEGER'
    if pa.types.is_floating(kind):
        return 'REAL'
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return 'TEXT'
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return 'BLOB'
    raise TypeError(f'no SQLite declaration for {kind}')


@contextmanager
def opened(
    source: str, tables: dict[str, pd.DataFrame], scratch: Path
) -> Iterator[Any]:
    """A source over `tables`, or None for frames, open for the block."""
    if source == 'frames':
        yield None
    elif source == 'custom':
        yield InMemorySource({n: arrow(f) for n, f in tables.items()})
    elif source == 'partner':
        yield PartnerLikeSource({n: arrow(f) for n, f in tables.items()})
    elif source == 'duckdb':
        duckdb = pytest.importorskip('duckdb')
        from sdm_client import DuckDBSource

        connection = duckdb.connect()
        try:
            for name, frame in tables.items():
                connection.register('frame', arrow(frame))
                connection.execute(
                    f'CREATE TABLE "{name}" AS SELECT * FROM frame'
                )
                connection.unregister('frame')
            yield DuckDBSource(connection)
        finally:
            connection.close()
    elif source == 'sqlite':
        dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
        from sdm_client import SQLiteSource

        lite = dbapi.connect(str(scratch / f'{uuid.uuid4().hex}.sqlite'))
        try:
            for name, frame in tables.items():
                table = arrow(stored('sqlite', frame))
                with lite.cursor() as cursor:
                    # Declared as a SQLite table is written by hand: the
                    # driver's own table would declare a boolean INTEGER.
                    columns = ', '.join(
                        f'"{f.name}" {_declared(f.type)}' for f in table.schema
                    )
                    cursor.execute(f'CREATE TABLE "{name}" ({columns})')
                    cursor.adbc_ingest(name, table, mode='append')
            lite.commit()
            yield SQLiteSource(lite)
        finally:
            lite.close()
    else:
        dsn = postgres_dsn()
        psycopg = pytest.importorskip('psycopg')
        from sdm_client import PostgresSource

        namespace = f'sdm_{uuid.uuid4().hex[:8]}'
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(f'CREATE SCHEMA {namespace}')
            try:
                for name, frame in tables.items():
                    columns = ', '.join(
                        f'"{c}" {_postgres_type(frame[c])}'
                        for c in frame.columns
                    )
                    connection.execute(
                        f'CREATE TABLE {namespace}."{name}" ({columns})'
                    )
                    markers = ', '.join(['%s'] * len(frame.columns))
                    rows = [
                        tuple(_python(v) for v in row)
                        for row in frame.astype(object).itertuples(index=False)
                    ]
                    with connection.cursor() as cursor:
                        cursor.executemany(
                            f'INSERT INTO {namespace}."{name}" VALUES ({markers})',
                            rows,
                        )
                yield PostgresSource(connection, schema=namespace)
            finally:
                connection.execute(f'DROP SCHEMA {namespace} CASCADE')


def own_clock(query: str, schema: Any) -> dict[str, str]:
    """`window_on` naming `query`'s target table where it has a time of its
    own: what these tests mean by a window (`window-clock.md`); none where
    it has none, so the client's own rule applies. The target table is the
    aggregated column's, after any path written before it."""
    import re

    found = re.search(
        r'\b(?:SUM|COUNT|AVG|MIN|MAX|FIRST|LAST|COUNT_DISTINCT|LIST_DISTINCT)'
        r'\((?:[\w.*]+\s*->\s*)*(\w+)\.',
        query,
    )
    if found is None or found.group(1) not in schema.tables:
        return {}
    table = found.group(1)
    return {'window_on': table} if schema[table].time_column else {}
