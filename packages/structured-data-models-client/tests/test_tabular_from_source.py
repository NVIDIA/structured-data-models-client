# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""The tabular model asked over one table left in its source.

Each source holds a table of its own, and the oracle is the request the
same rows give once read whole through the public reader and handed to
``Schema.from_data``. The warehouse sources are their drivers' stand-ins
over a DuckDB twin, so the statements they receive are the dialect's.
"""

from __future__ import annotations

import dataclasses
import datetime
import importlib.util
import json
import os
import sys
import uuid
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import test_databricks_from_source as databricks_stub
from sdm_connectors import read_table
from sql_source import Engine, SqlSource
from test_adapter_and_result import envelope

from sdm_client import (
    DatabricksSource,
    DuckDBSource,
    KumoTabular,
    PostgresSource,
    PredictiveQuery,
    Schema,
    SDMWarning,
    SnowflakeSource,
    SQLiteSource,
    StructuredDataError,
)
from sdm_client import provider as p

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / 'tests' / 'compatibility' / 'fixtures'


@pytest.fixture(autouse=True)
def _driver(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    r"""The Databricks driver's stand-ins, but for a live test, which
    connects through the driver as it is installed."""
    if request.node.get_closest_marker('live_warehouse') is None:
        yield from databricks_stub._driver.__wrapped__(monkeypatch)
    else:
        yield


@pytest.mark.live_warehouse
def test_a_live_test_reads_the_databricks_driver_as_it_is_installed() -> None:
    assert 'Warehouse' not in str(
        getattr(sys.modules.get('databricks.sql.client'), 'Connection', '')
    )


USERS = (
    'CREATE TABLE users AS SELECT i AS id, 20 + i % 50 AS age, '
    "['US', 'DE', 'IN'][1 + i % 3] AS country, "
    'CASE WHEN i % 5 = 0 THEN NULL ELSE i % 2 END AS label '
    'FROM range(40) t(i)'
)


@dataclass
class Shop:
    r"""One table in a source, and the same rows read whole."""

    source: Any
    rows: Callable[[], pd.DataFrame]
    table: str = 'users'
    key: str = 'id'
    target: str = 'label'
    task: str = 'classification'
    scored: tuple[Any, ...] = (1, 2, 5)
    labelled: int = 2
    dialect: tuple[str, ...] = ()
    check_keys: bool = True
    sql_column: tuple[str, str] | None = None

    @property
    def query(self) -> str:
        return f'PREDICT users.{self.target} FOR EACH users.{self.key}'

    def in_source(self) -> Schema:
        schema = Schema.from_source(
            self.source,
            {'users': self.table},
            primary_keys={'users': self.key},
            check_keys=self.check_keys,
        )
        if self.sql_column is not None:
            schema = schema.with_sql_column('users', *self.sql_column)
        return schema

    def in_memory(self, like: Schema) -> Schema:
        r"""The rows in key order, each column meaning what ``like`` says,
        and one holding no value typed as ``like`` types it."""
        rows = self.rows().sort_values(self.key, ignore_index=True)
        schema = Schema.from_data(
            {'users': rows}, primary_keys={'users': self.key}
        )
        for name in schema['users'].columns:
            if rows[name].isna().all():
                schema['users'][name].dtype = like['users'][name].dtype
            schema['users'][name].stype = like['users'][name].stype
        return schema

    def frame(self) -> pd.DataFrame:
        r"""Rows to score: two the table holds, and one of a new key."""
        rows = self.rows()
        held = rows[rows[self.key].isin(self.scored[:2])]
        fresh = held.head(1).assign(**{self.key: 1000})
        return pd.concat([held, fresh], ignore_index=True).drop(
            columns=[self.target]
        )


def _duck(*statements: str) -> Any:
    import duckdb

    connection = duckdb.connect()
    for statement in statements:
        connection.execute(statement)
    return connection


def _duckdb(*statements: str, **how: Any) -> Shop:
    connection = _duck(*statements or (USERS,))
    how.setdefault(
        'dialect',
        (
            '"label" IS NOT NULL',
            'USING SAMPLE reservoir(5 ROWS) REPEATABLE (42)',
        ),
    )
    return Shop(
        DuckDBSource(connection),
        lambda: read_table(connection, table=how.get('table', 'users')),
        **how,
    )


def _module(name: str, path: Path) -> Any:
    r"""A repository module that is no package's, loaded from its file."""
    name = f'test_tabular_from_source_{name}'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[name] = loaded
        spec.loader.exec_module(loaded)
    return sys.modules[name]


def _load(duck: Any, engine: str, target: Any) -> None:
    databases = _module('databases', ROOT / 'contract/runners/databases.py')
    databases.load(duck, engine, target)


def _sqlite(request: pytest.FixtureRequest, tmp_path: Path, duck: Any) -> Shop:
    from adbc_driver_sqlite import dbapi

    _load(duck, 'sqlite', tmp_path / 'shop.sqlite')
    connection = dbapi.connect(str(tmp_path / 'shop.sqlite'))
    request.addfinalizer(connection.close)
    return Shop(
        SQLiteSource(connection),
        lambda: read_table(connection, table='users'),
        dialect=('"label" IS NOT NULL', 'LIMIT 5'),
    )


def _postgres(request: pytest.FixtureRequest, duck: Any) -> Shop:
    r"""A database made for the test on the local server, dropped after."""
    dsn = os.getenv('SDM_POSTGRES_TEST_DSN')
    if not dsn:
        if os.getenv('SDM_REQUIRE_POSTGRES'):
            pytest.fail(
                'SDM_REQUIRE_POSTGRES is set but SDM_POSTGRES_TEST_DSN is not'
            )
        pytest.skip('SDM_POSTGRES_TEST_DSN is not set')
    import psycopg
    from psycopg.conninfo import make_conninfo

    name = f'sdm_tabular_{uuid.uuid4().hex[:12]}'
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE {name}')

    def dropped() -> None:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f'DROP DATABASE {name} WITH (FORCE)')

    request.addfinalizer(dropped)
    server = make_conninfo(dsn, dbname=name)
    _load(duck, 'postgres', server)
    connection = psycopg.connect(server, autocommit=True)
    request.addfinalizer(connection.close)
    return Shop(
        PostgresSource(connection),
        lambda: read_table(connection, table='users'),
        dialect=(
            '"label" IS NOT NULL',
            'setseed',
            'ORDER BY random()',
            'LIMIT 5',
        ),
    )


class _SparkFrame:
    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def toArrow(self) -> pa.Table:  # noqa: N802
        return self._table


class _SparkSession:
    r"""A notebook's Spark session over the Databricks stand-in."""

    __module__ = 'pyspark.sql.session'
    version = '4.0.0'

    def __init__(self) -> None:
        self.warehouse = databricks_stub._CompletingWarehouse()

    def sql(self, query: str, args: Any = None) -> _SparkFrame:
        return _SparkFrame(self.warehouse.answer(query, list(args or [])))


_SparkSession.__name__ = 'SparkSession'

_DATABRICKS = (
    '`age` IS NOT NULL',
    'TABLESAMPLE (100.0 PERCENT) REPEATABLE (42)',
    'LIMIT 5',
)


def _databricks(spark: bool) -> Shop:
    session = _SparkSession() if spark else None
    warehouse = (
        session.warehouse
        if session is not None
        else databricks_stub._CompletingConnection()
    )
    return Shop(
        DatabricksSource(session or warehouse, catalog='main'),
        lambda: read_table(warehouse._db, table='users'),
        key='user_id',
        target='age',
        task='regression',
        scored=(1, 2),
        dialect=_DATABRICKS,
    )


def _snowflake(snowpark: bool) -> Shop:
    import duckdb
    import test_snowflake_from_source as snowflake_stub

    class Twin(snowflake_stub._Warehouse):
        r"""The recorded warehouse, completing on DuckDB what no
        recording holds."""

        def __init__(self) -> None:
            super().__init__()
            self.db = duckdb.connect()
            rows = next(
                answer
                for (text, _), answer in self._recording.answers.items()
                if text.startswith('SELECT ')
                and text.endswith('LIMIT 1000')
                and '."users" ' in text
            )
            self.db.register('rows', rows)
            self.db.execute('CREATE TABLE users AS SELECT * FROM rows')
            self.db.unregister('rows')

        def answer(self, text: str, parameters: list[Any]) -> pa.Table:
            try:
                return super().answer(text, parameters)
            except AssertionError:
                if not text.lstrip().startswith('SELECT ') or parameters:
                    raise
                namespace = f'"{snowflake_stub.DB}"."{snowflake_stub.SCHEMA}".'
                return self.db.sql(text.replace(namespace, '')).to_arrow_table()

    twin = Twin()
    return Shop(
        SnowflakeSource(
            snowflake_stub.Session(twin) if snowpark else twin,
            **snowflake_stub._NAMED,
        ),
        lambda: read_table(twin.db, table='users'),
        key='user_id',
        target='age',
        task='regression',
        scored=(1, 2),
        dialect=(
            '"age" IS NOT NULL',
            'ORDER BY HASH("user_id", 42)',
            'LIMIT 5',
        ),
    )


def _own(duck: Any, **how: Any) -> Shop:
    engine = Engine(
        query=lambda sql: duck.sql(sql).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )
    return Shop(
        SqlSource(engine, **how), lambda: read_table(duck, table='users')
    )


_ANSWERED = (
    p.OptionalRequest.LOOKUP,
    p.OptionalRequest.COUNT_ROWS,
    p.OptionalRequest.SAMPLE_ENTITIES,
)

SOURCES: dict[str, Callable[[pytest.FixtureRequest, Path], Shop]] = {
    'duckdb': lambda request, tmp_path: _duckdb(),
    'sqlite': lambda request, tmp_path: _sqlite(
        request, tmp_path, _duck(USERS)
    ),
    'postgres': lambda request, tmp_path: _postgres(request, _duck(USERS)),
    'databricks-sql': lambda request, tmp_path: _databricks(spark=False),
    'databricks-spark': lambda request, tmp_path: _databricks(spark=True),
    'snowflake': lambda request, tmp_path: _snowflake(snowpark=False),
    'snowpark': lambda request, tmp_path: _snowflake(snowpark=True),
    'own-source': lambda request, tmp_path: _own(
        _duck(USERS), optional=_ANSWERED
    ),
}

WHOLE: dict[str, Callable[[pytest.FixtureRequest, Path], Shop]] = {
    **SOURCES,
    'own-source-of-scans': lambda request, tmp_path: _own(
        _duck(USERS), optional=(), fallback_text_order=p.TextOrder.BINARY_UTF8
    ),
    'view': lambda request, tmp_path: _duckdb(
        USERS,
        'CREATE VIEW grown AS SELECT * FROM users WHERE age >= 30',
        table='grown',
        scored=(11, 12, 15),
    ),
    'sql-column': lambda request, tmp_path: _sql_column(),
}


def _sql_column() -> Shop:
    connection = _duck(USERS)
    return Shop(
        DuckDBSource(connection),
        lambda: read_table(
            connection, query='SELECT *, age + 1 AS age_next FROM users'
        ),
        sql_column=('age_next', 'age + 1'),
    )


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], int]]:
    r"""Each request a run asks of its source, and the rows it was
    answered with."""
    from sdm_client._rust import run as run_module

    seen: list[tuple[dict[str, Any], int]] = []
    steps = run_module._steps

    class Recorded:
        def __init__(self, provider: Any) -> None:
            self._provider = provider

        def __call__(self, step: dict[str, Any], keys: Any) -> Any:
            answer = pa.table(self._provider(step, keys))
            seen.append((step['request'], answer.num_rows))
            return answer

        def __getattr__(self, name: str) -> Any:
            return getattr(self._provider, name)

    def recorded(core: Any, handle: Any, provider: Any, *rest: Any) -> Any:
        wrapped = None if provider is None else Recorded(provider)
        return steps(core, handle, wrapped, *rest)

    monkeypatch.setattr(run_module, '_steps', recorded)
    return seen


@pytest.fixture
def statements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    r"""Each statement a built-in source's SQL kit runs."""
    from sdm_client._rust.sql_kit import KitRun

    texts: list[str] = []
    run = KitRun._run

    def recorded(kit: Any, plan: Any, *rest: Any) -> Any:
        texts.extend(s['text'] for s in json.loads(plan)['statements'])
        return run(kit, plan, *rest)

    monkeypatch.setattr(KitRun, '_run', recorded)
    return texts


def _posted(request: Any) -> dict[str, Any]:
    body = envelope(request)
    body.get('metadata', {}).pop('request_id', None)
    return body


def _ask(shop: Shop, schema: Schema, **how: Any) -> Any:
    r"""The request, any warning of the client's an error but the one a
    small draw of one label gives."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', SDMWarning)
        warnings.filterwarnings('ignore', 'every context row has the same')
        return PredictiveQuery(shop.query, schema).materialize(
            model=KumoTabular(), task=shop.task, **how
        )


FORMS: dict[str, Callable[[Shop], dict[str, Any]]] = {
    'indices': lambda shop: {'indices': list(shop.scored)},
    'frame': lambda shop: {'predict': shop.frame()},
    'frame-without-the-key': lambda shop: {
        'predict': shop.frame().drop(columns=[shop.key])
    },
}


@pytest.mark.parametrize('form', FORMS)
@pytest.mark.parametrize('source', WHOLE)
def test_a_table_in_its_source_is_asked_as_its_rows_in_memory_are(
    source: str, form: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    shop = WHOLE[source](request, tmp_path)
    schema = shop.in_source()
    there = _ask(shop, schema, **FORMS[form](shop))
    here = _ask(shop, shop.in_memory(schema), **FORMS[form](shop))
    assert _posted(there) == _posted(here)


@pytest.mark.parametrize(
    ('time', 'end'),
    [(None, None), ('expires_at', 'created_at')],
    ids=['no-time', 'another-time-and-an-end-time'],
)
def test_the_request_says_the_time_columns_its_schema_does(
    time: str | None, end: str | None
) -> None:
    connection = _duck(
        'CREATE TABLE users AS SELECT i AS id, i % 2 AS label, '
        "DATE '2024-01-01' + CAST(i AS INTEGER) AS created_at, "
        "DATE '2025-01-01' + CAST(i AS INTEGER) AS expires_at "
        'FROM range(40) t(i)'
    )
    source = DuckDBSource(connection)
    schema = Schema.from_source(
        source,
        {'users': 'users'},
        primary_keys={'users': 'id'},
        time_columns={'users': time},
    )
    schema['users'].end_time_column = end
    said = _ask(Shop(source, lambda: None), schema, indices=[1]).schema
    assert (said['users'].time_column, said['users'].end_time_column) == (
        time,
        end,
    )


@pytest.mark.parametrize('source', SOURCES)
def test_the_context_is_filtered_and_reduced_where_the_rows_are(
    source: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    asked: list[tuple[dict[str, Any], int]],
    statements: list[str],
) -> None:
    shop = SOURCES[source](request, tmp_path)
    schema = shop.in_source()
    del asked[:], statements[:]
    there = _ask(shop, schema, indices=list(shop.scored), num_context_samples=3)
    described = ('describe', 'preview')
    read = [(r, rows) for r, rows in asked if r['request'] not in described]
    assert [r['request'] for r, _ in read] == [
        'lookup',
        'count_rows',
        'sample_entities',
    ]
    (_, looked), (count, counted), (sample, sampled) = read
    known = [{'filter': 'not_null', 'column': shop.target}]
    assert count['filters'] == sample['filters'] == known
    assert sample['n'] == 3 + shop.labelled
    assert (looked, counted) == (len(shop.scored), 1)
    assert sampled <= 3 + shop.labelled
    text = '\n'.join(statements)
    assert all(part in text for part in shop.dialect), text
    rows = shop.rows()
    eligible = rows[
        rows[shop.target].notna() & ~rows[shop.key].isin(shop.scored)
    ]
    context = there.context.instance_table
    assert len(context) == 3
    assert set(context[shop.key]) < set(eligible[shop.key])
    assert context[shop.key].is_monotonic_increasing
    scored = there.predict.instance_table[shop.key]
    assert not set(context[shop.key]) & set(scored)
    again = _ask(shop, schema, indices=list(shop.scored), num_context_samples=3)
    assert _posted(again) == _posted(there)


NAN = (
    'CREATE TABLE users AS SELECT i AS id, i % 7 AS age, '
    "CASE WHEN i < 30 THEN 'nan'::DOUBLE ELSE i END AS label "
    'FROM range(40) t(i)'
)


def _nan_in_a_stand_in(shop: Shop) -> Shop:
    r"""The stand-in's users with a float column most rows hold a NaN in:
    a SQL column, since the recorded description holds integers alone."""
    shop.sql_column = (
        'label',
        "CASE WHEN user_id < 6 THEN CAST('nan' AS DOUBLE) ELSE age END",
    )
    shop.target = 'label'
    return shop


def _nan_in_a_decimal(request: pytest.FixtureRequest) -> Shop:
    r"""A NUMERIC of a declared scale, which Postgres lets hold a NaN and
    hands over as a decimal."""
    shop = _postgres(request, _duck(NAN))
    shop.source._connection.execute(
        'ALTER TABLE users ALTER COLUMN label TYPE NUMERIC(10, 2)'
    )
    return shop


NANS: dict[str, tuple[Callable[[pytest.FixtureRequest, Path], Shop], int]] = {
    'duckdb': (lambda request, tmp_path: _duckdb(NAN), 10),
    'postgres': (lambda request, tmp_path: _postgres(request, _duck(NAN)), 10),
    'postgres-decimal': (
        lambda request, tmp_path: _nan_in_a_decimal(request),
        10,
    ),
    'databricks-sql': (
        lambda request, tmp_path: _nan_in_a_stand_in(_databricks(spark=False)),
        2,
    ),
    'snowflake': (
        lambda request, tmp_path: _nan_in_a_stand_in(
            _snowflake(snowpark=False)
        ),
        2,
    ),
}


@pytest.mark.parametrize('source', NANS)
def test_a_float_target_holding_a_nan_is_no_label(
    source: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    asked: list[tuple[dict[str, Any], int]],
    statements: list[str],
) -> None:
    r"""SQLite is left out: it stores a NaN as NULL, which is no label."""
    build, labelled = NANS[source]
    shop = build(request, tmp_path)
    shop.task = 'regression'
    schema = shop.in_source()
    fresh = (
        shop.rows().head(1).drop(columns=[shop.key, 'label'], errors='ignore')
    )
    del asked[:], statements[:]
    there = _ask(shop, schema, predict=fresh)
    context = there.context.instance_table
    assert len(context) == labelled
    assert context[shop.target].notna().all()
    finite = [
        {
            'filter': 'compare',
            'column': shop.target,
            'op': op,
            'value': {'t': 'f64', 'v': value},
        }
        for op, value in (
            ('ge', '-1.7976931348623157e308'),
            ('le', '1.7976931348623157e308'),
        )
    ]
    known = [{'filter': 'not_null', 'column': shop.target}, *finite]
    read = [
        r['filters']
        for r, _ in asked
        if r['request'] in ('count_rows', 'sample_entities', 'scan')
    ]
    assert read and all(filters == known for filters in read), read
    if statements:
        quoted = '`label`' if 'databricks' in source else '"label"'
        within = (
            f'{quoted} IS NOT NULL AND {quoted} >= -1.7976931348623157e308 '
            f'AND {quoted} <= 1.7976931348623157e308'
        )
        assert sum(within in text for text in statements) == 2, statements
    if shop.sql_column is None:
        fewer = _ask(shop, schema, indices=[39], num_context_samples=5)
        reduced = fewer.context.instance_table
        assert len(reduced) == 5
        assert reduced[shop.target].notna().all()


INFINITE = (
    'CREATE TABLE users AS SELECT i AS id, i % 7 AS age, '
    "CASE WHEN i < 15 THEN 'inf'::DOUBLE WHEN i < 30 THEN '-inf'::DOUBLE "
    'ELSE i END AS label FROM range(40) t(i)'
)


def test_an_infinite_float_target_on_sqlite_is_no_label(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    asked: list[tuple[dict[str, Any], int]],
) -> None:
    r"""SQLite is sent no comparison, so a draw holding an infinite target
    is drawn again from every row holding a target."""
    shop = _sqlite(request, tmp_path, _duck(INFINITE))
    shop.task = 'regression'
    schema = shop.in_source()
    del asked[:]
    there = _ask(shop, schema, indices=[39], num_context_samples=5)
    assert np.isfinite(there.context.instance_table['label']).sum() == 5
    drawn = [rows for r, rows in asked if r['request'] == 'sample_entities']
    assert drawn == [6, 40]


class _Declaring(SqlSource):
    r"""A source that fails on a comparison it did not declare and, unless
    ``exact``, answers a scan or a sample without the comparisons it was
    sent, returning more rows than they hold for, as a source may."""

    exact = True

    def answer(self, request: Any, expected: pa.Schema | None) -> pa.Table:
        filters = getattr(request, 'filters', ())
        compared = [f for f in filters if isinstance(f, p.Compare)]
        if p.FilterKind.COMPARE not in self._declared.filters:
            assert not compared, request
        if not self.exact and isinstance(request, p.Scan | p.SampleEntities):
            request = dataclasses.replace(
                request,
                filters=tuple(f for f in filters if f not in compared),
            )
        return super().answer(request, expected)


@pytest.mark.parametrize(
    ('compare', 'exact'),
    [(True, True), (True, False), (False, True)],
    ids=['compare', 'compare-more-rows', 'no-compare'],
)
@pytest.mark.parametrize('sample', [True, False], ids=['sample', 'no-sample'])
@pytest.mark.parametrize('count', [True, False], ids=['count', 'no-count'])
def test_whatever_a_source_declares_the_context_is_of_labelled_rows(
    count: bool,
    sample: bool,
    compare: bool,
    exact: bool,
    asked: list[tuple[dict[str, Any], int]],
) -> None:
    duck = _duck(NAN)
    engine = Engine(
        query=lambda sql: duck.sql(sql).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )
    optional = [p.OptionalRequest.LOOKUP]
    if count:
        optional.append(p.OptionalRequest.COUNT_ROWS)
    if sample:
        optional.append(p.OptionalRequest.SAMPLE_ENTITIES)
    source = _Declaring(
        engine,
        optional=optional,
        filters=[p.FilterKind.COMPARE] if compare else [],
        fallback_text_order=p.TextOrder.BINARY_UTF8,
    )
    source.exact = exact
    shop = Shop(source, lambda: read_table(duck, table='users'))
    shop.task = 'regression'
    schema = shop.in_source()
    counted_again = count and sample and compare and not exact
    for size, held in ((5, 5), (None, 9)):
        del asked[:]
        there = _ask(shop, schema, indices=[39], num_context_samples=size)
        context = there.context.instance_table
        assert len(context) == held
        assert context['label'].notna().all()
        assert set(context['id']) <= set(range(30, 39))
        counts = [r for r, _ in asked if r['request'] == 'count_rows']
        assert len(counts) == count + counted_again


KEYS = {
    'int64': 'i::BIGINT',
    'uint64': 'CASE i WHEN 3 THEN 9223372036854775809 ELSE i END::UBIGINT',
    'float32': 'CASE i WHEN 3 THEN 0.1 WHEN 4 THEN 16777216 ELSE i END::FLOAT',
    'float64': 'CASE i WHEN 3 THEN 0.1 WHEN 4 THEN 9007199254740992 ELSE i '
    'END::DOUBLE',
    'decimal': 'CASE i WHEN 3 THEN 0.1 WHEN 4 THEN 2.5 ELSE i '
    'END::DECIMAL(18, 2)',
    'text': 'i::VARCHAR',
}

IDS: dict[str, Any] = {
    'ints': [1, 2, 1000],
    'int8': pd.Series([1, 2, 100], dtype='int8'),
    'uint64': pd.Series([1, 2**63 + 1, 7], dtype='uint64'),
    'past-int64': [2**63 + 1, 1, 2**64],
    'past-128-bits': [10**40, 1, -(10**40)],
    'floats': [1.0, 2.5, 0.1],
    'float32': pd.Series([1.0, 0.1, 2.5], dtype='float32'),
    'near': [1.0000000001, 16777217.0, 2.0],
    'wide-wholes': [2**53 + 1, 16777217, 2**53],
    'decimals': [Decimal('1'), Decimal('0.1'), Decimal('2.50')],
    'long-decimals': [
        Decimal(0.1),
        Decimal(float(np.float32(0.1))),
        Decimal('2.505'),
    ],
    'digits': ['1', '2.5', '0.1'],
    'spellings': ['01', '1.0', ' 1'],
    'mixed': [1, 'new', 2.5],
    'mixed-numbers': [np.int8(1), np.float32(0.1), Decimal('2.5')],
    'booleans': [True, False, 2],
}

KEYED: dict[str, Callable[[Any], Shop]] = {
    'duckdb': lambda duck: Shop(
        DuckDBSource(duck), lambda: read_table(duck, table='users')
    ),
    'declared': lambda duck: _own(
        duck,
        optional=[
            p.OptionalRequest.LOOKUP,
            p.OptionalRequest.COUNT_ROWS,
            p.OptionalRequest.SAMPLE_ENTITIES,
        ],
        fallback_text_order=p.TextOrder.BINARY_UTF8,
    ),
    'scans': lambda duck: _own(
        duck, optional=(), fallback_text_order=p.TextOrder.BINARY_UTF8
    ),
}


def _outcome(shop: Shop, schema: Schema, **how: Any) -> Any:
    try:
        return _posted(_ask(shop, schema, **how))
    except StructuredDataError as refused:
        return refused.code, str(refused)


@pytest.mark.parametrize('ids', IDS)
@pytest.mark.parametrize('key', KEYS)
@pytest.mark.parametrize('source', KEYED)
def test_a_supplied_id_leaves_out_of_the_context_what_it_does_in_memory(
    source: str, key: str, ids: str
) -> None:
    duck = _duck(
        f'CREATE TABLE users AS SELECT {KEYS[key]} AS id, 20 + i AS age, '
        'CASE WHEN i = 7 THEN NULL ELSE i % 2 END AS label '
        'FROM range(12) t(i)'
    )
    shop = KEYED[source](duck)
    schema = shop.in_source()
    given = IDS[ids]
    if not isinstance(given, pd.Series):
        given = pd.Series(given, dtype=object).infer_objects()
    frame = pd.DataFrame({'id': given, 'age': [30, 40, 50]})
    there = _outcome(shop, schema, predict=frame)
    assert there == _outcome(shop, shop.in_memory(schema), predict=frame)


@pytest.mark.parametrize(
    'given',
    [np.longdouble(1), Fraction(1, 2), Fraction(1, 10)],
    ids=['a-longdouble', 'a-fraction', 'a-fraction-no-double-holds'],
)
def test_a_supplied_real_of_another_type_is_the_double_it_is(
    given: Any,
) -> None:
    shop = _duckdb(
        'CREATE TABLE users AS SELECT i / 10.0 AS id, 20 + i AS age, '
        'i % 2 AS label FROM range(12) t(i)'
    )
    ids = pd.Series([given], dtype=object)
    frame = pd.DataFrame({'id': ids, 'age': [30]})
    context = _ask(shop, shop.in_source(), predict=frame).context.instance_table
    keys = [i / 10.0 for i in range(12)]
    assert list(context['id']) == [key for key in keys if key != given]


def test_a_supplied_date_is_refused_as_it_is_in_memory() -> None:
    shop = _duckdb(
        'CREATE TABLE users AS SELECT i AS id, 20 + i AS age, '
        'i % 2 AS label FROM range(12) t(i)'
    )
    schema = shop.in_source()
    frame = pd.DataFrame({'id': [datetime.date(2020, 1, 1)], 'age': [30]})
    there = _outcome(shop, schema, predict=frame)
    assert there == _outcome(shop, shop.in_memory(schema), predict=frame)
    assert there[0] == 'INVALID_REQUEST'


@pytest.mark.parametrize(
    ('key', 'indices'),
    [
        ('i', [None]),
        ('i', [1, None]),
        ("CASE WHEN i = 3 THEN 'nan' ELSE i::VARCHAR END", [float('nan')]),
        (
            "CASE WHEN i = 3 THEN 'NaN' ELSE i::VARCHAR END",
            [Decimal('NaN'), '1'],
        ),
    ],
    ids=[
        'missing',
        'one-missing',
        'a-nan-beside-a-key-of-that-text',
        'a-decimal-nan-beside-text',
    ],
)
def test_an_index_that_is_missing_is_refused_as_it_is_in_memory(
    key: str, indices: list[Any]
) -> None:
    shop = _duckdb(
        f'CREATE TABLE users AS SELECT {key} AS id, i AS age, '
        'i % 2 AS label FROM range(12) t(i)'
    )
    schema = shop.in_source()
    there = _outcome(shop, schema, indices=indices)
    assert there == _outcome(shop, shop.in_memory(schema), indices=indices)
    assert there[0] == 'INVALID_REQUEST'


def test_a_missing_index_is_refused_whatever_the_source_answers() -> None:
    r"""A source may hold a missing key equal to a missing seed, as a
    pandas merge does."""
    duck = _duck(USERS, 'UPDATE users SET id = NULL WHERE id = 3')
    engine = Engine(
        query=lambda sql: duck.sql(
            sql.replace(' = s.', ' IS NOT DISTINCT FROM s.')
        ).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )
    shop = Shop(
        SqlSource(engine, optional=_ANSWERED),
        lambda: read_table(duck, table='users'),
        check_keys=False,
    )
    with pytest.raises(StructuredDataError, match='not in users.id'):
        _ask(shop, shop.in_source(), indices=[None, 1])


def test_a_missing_id_leaves_nothing_out_and_is_not_refused() -> None:
    shop = _duckdb(
        USERS, 'UPDATE users SET id = NULL WHERE id = 3', check_keys=False
    )
    ids = pd.Series([1, None, 2], dtype='Int64')
    frame = shop.rows().head(3).drop(columns=['label']).assign(id=ids)
    context = _ask(shop, shop.in_source(), predict=frame).context.instance_table
    assert len(context) == 30
    assert context['id'].isna().sum() == 1


def _numeric_key(request: pytest.FixtureRequest) -> Shop:
    r"""A key of numbers Postgres hands over as their exact text."""
    shop = _unbounded_numeric(request)
    shop.source._connection.execute(
        'UPDATE users SET wide = CASE id '
        f'WHEN 3 THEN {Decimal(0.1)} WHEN 4 THEN 2.5 WHEN 5 THEN 1e40 '
        'WHEN 6 THEN 0.1 WHEN 8 THEN -10 WHEN 9 THEN -1 WHEN 10 THEN 3.5 '
        'WHEN 11 THEN 16777216 ELSE id END'
    )
    return dataclasses.replace(shop, key='wide')


def _kept(shop: Shop, schema: Schema, **how: Any) -> Any:
    r"""The ``id`` of each context row, in order, and of each row scored.
    A key handed over as text is posted as that text, and in memory as
    the double pandas makes of it, so the bodies are not compared."""
    outcome = _outcome(shop, schema, **how)
    if isinstance(outcome, tuple):
        return outcome
    return [
        [row[0] for row in outcome[part]['instance_table']['rows']]
        for part in ('context', 'predict')
    ]


@pytest.mark.parametrize('ids', IDS)
def test_a_supplied_number_is_the_key_a_source_hands_over_as_text(
    request: pytest.FixtureRequest, ids: str
) -> None:
    shop = _numeric_key(request)
    schema = shop.in_source()
    given = IDS[ids]
    if not isinstance(given, pd.Series):
        given = pd.Series(given, dtype=object).infer_objects()
    frame = shop.rows().head(3).drop(columns=['label']).assign(wide=given)
    there = _kept(shop, schema, predict=frame)
    here = _kept(shop, shop.in_memory(schema), predict=frame)
    if isinstance(here, tuple):
        assert 'to strings' in here[1]
        rows = shop.rows().sort_values('wide')
        left = rows['wide'].isin(set(given)) | rows['label'].isna()
        here = [list(rows[~left]['id']), [0, 1, 2]]
    assert there == here


@pytest.mark.parametrize(
    ('kind', 'value'),
    [
        ('uuid', 'gen_random_uuid()'),
        ('inet', "('10.0.0.' || id)::inet"),
        ('cidr', "('10.' || id || '.0.0/16')::cidr"),
    ],
    ids=['uuid', 'inet', 'cidr'],
)
def test_an_id_the_driver_reads_as_an_object_is_the_text_of_its_key(
    request: pytest.FixtureRequest, kind: str, value: str
) -> None:
    shop = _postgres(request, _duck(USERS))
    connection = shop.source._connection
    connection.execute(f'ALTER TABLE users ADD COLUMN uid {kind}')
    connection.execute(f'UPDATE users SET uid = {value}')
    shop = dataclasses.replace(shop, key='uid')
    rows = shop.rows()
    frame = rows[rows['id'].isin([1, 2, 3])].drop(columns=['label'])
    asked = _ask(shop, shop.in_source(), predict=frame)
    assert not set(asked.context.instance_table['id']) & {1, 2, 3}


@pytest.mark.parametrize(
    ('kind', 'held', 'given'),
    [
        ('FLOAT', 2**25, 2**25),
        ('DOUBLE', 2**54, 2**54),
        ('DECIMAL(38, 0)', 2**60, 2.0**60),
    ],
    ids=['float32', 'float64', 'decimal'],
)
def test_a_whole_number_is_the_key_holding_it_past_where_a_float_counts(
    kind: str, held: int, given: Any
) -> None:
    shop = KEYED['duckdb'](
        _duck(
            f'CREATE TABLE users AS SELECT CASE i WHEN 3 THEN {held} ELSE i '
            f'END::{kind} AS id, 20 + i AS age, i % 2 AS label '
            'FROM range(12) t(i)'
        )
    )
    frame = pd.DataFrame({'id': pd.Series([given], dtype=object), 'age': 23})
    there = _outcome(shop, shop.in_source(), predict=frame)
    assert len(there['context']['instance_table']['rows']) == 11


@pytest.mark.parametrize(
    'indices',
    [
        [Decimal('2.5'), -10, 1, Decimal('3.50')],
        [0.1, 2.5, 3.5, 7.0],
        [Decimal('0.1'), Decimal('-1.0'), 16777216, 12],
    ],
    ids=['decimals', 'floats', 'spellings'],
)
def test_a_key_handed_over_as_text_is_asked_and_ordered_as_its_numbers(
    request: pytest.FixtureRequest, indices: list[Any]
) -> None:
    shop = _numeric_key(request)
    schema = shop.in_source()
    there = _kept(shop, schema, indices=indices)
    assert there == _kept(shop, shop.in_memory(schema), indices=indices)
    reduced = _ask(shop, schema, indices=indices, num_context_samples=5)
    keys = [Decimal(key) for key in reduced.context.instance_table['wide']]
    assert len(keys) == 5 and keys == sorted(keys)


@pytest.mark.parametrize(
    'indices',
    [
        [1, 2, 1],
        [1, 1.0],
        [1, '1'],
        [1, '01'],
    ],
    ids=[
        'same',
        'int-and-float',
        'int-and-text',
        'int-and-another-spelling',
    ],
)
def test_an_index_asked_twice_is_scored_twice(indices: list[Any]) -> None:
    shop = _duckdb()
    schema = shop.in_source()
    there = _ask(shop, schema, indices=indices)
    scored = list(there.predict.instance_table['id'])
    assert scored == [int(index) for index in indices]
    if not any(isinstance(index, str) for index in indices):
        here = _ask(shop, shop.in_memory(schema), indices=indices)
        assert _posted(there) == _posted(here)


@pytest.mark.parametrize(
    'key',
    ['((i - 20) / 4.0)::DECIMAL(10, 2)', '(i - 20)::DOUBLE / 2'],
    ids=['decimals', 'halves'],
)
def test_the_context_is_in_the_order_of_its_keys_values(key: str) -> None:
    shop = _duckdb(
        f'CREATE TABLE users AS SELECT {key} AS id, i % 7 AS age, '
        'i % 5 AS label FROM range(40) t(i)'
    )
    shop.task = 'regression'
    fresh = shop.rows().head(1).drop(columns=['id', 'label'])
    context = _ask(shop, shop.in_source(), predict=fresh).context.instance_table
    keys = [float(value) for value in context['id']]
    assert len(keys) == 40
    assert keys == sorted(keys)


def test_the_sample_is_seeded_within_what_the_source_takes() -> None:
    shop = _own(_duck(USERS), optional=_ANSWERED)
    source = shop.source
    source._declared = dataclasses.replace(source._declared, max_seed=10)
    _ask(shop, shop.in_source(), indices=[1], num_context_samples=5)
    assert [
        request.seed.value
        for request in source.asked
        if isinstance(request, p.SampleEntities)
    ] == [10]


class _Turned(SqlSource):
    r"""A source that hands a sample over in the reverse of its order
    when ``turned``."""

    turned = False

    def answer(self, request: Any, expected: pa.Schema | None) -> pa.Table:
        answered = super().answer(request, expected)
        if self.turned and isinstance(request, p.SampleEntities):
            return answered.take(list(range(answered.num_rows - 1, -1, -1)))
        return answered


def test_rows_sharing_a_key_are_cut_the_same_however_the_source_orders_them() -> (
    None
):
    duck = _duck(
        'CREATE TABLE users AS SELECT CASE WHEN i = 4 THEN 1 ELSE 7 END '
        'AS id, i AS age, i % 2 AS label FROM range(5) t(i)'
    )
    engine = Engine(
        query=lambda sql: duck.sql(sql).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )
    source = _Turned(engine, optional=_ANSWERED)
    shop = Shop(
        source, lambda: read_table(duck, table='users'), check_keys=False
    )
    shop.task = 'regression'
    schema = shop.in_source()
    contexts = []
    for source.turned in (False, True):
        asked = _ask(shop, schema, indices=[1], num_context_samples=3)
        contexts.append(asked.context.instance_table['age'].tolist())
    assert len(contexts[0]) == 3
    assert contexts[0] == contexts[1]


def _hugeint(*after: str) -> Shop:
    r"""A HUGEINT the driver hands over as a decimal, whatever it holds."""
    return _duckdb(
        'SET arrow_lossless_conversion = true',
        'CREATE TABLE users AS SELECT i AS id, i::HUGEINT * 1000 AS wide, '
        'i % 5 AS label FROM range(40) t(i)',
        *after,
    )


def _unbounded_numeric(request: pytest.FixtureRequest) -> Shop:
    r"""A NUMERIC of no declared scale, which Postgres hands over as text."""
    shop = _postgres(request, _duck(USERS))
    connection = shop.source._connection
    connection.execute('ALTER TABLE users ADD COLUMN wide NUMERIC')
    connection.execute('UPDATE users SET wide = id * 1.5')
    return shop


CONFORMED: dict[str, tuple[Callable[[pytest.FixtureRequest], Shop], str]] = {
    'duckdb-hugeint': (lambda request: _hugeint(), 'int64'),
    'postgres-numeric': (_unbounded_numeric, 'float64'),
}


@pytest.mark.parametrize('source', CONFORMED)
def test_each_fetch_holds_a_column_in_the_type_it_was_described_in(
    source: str, request: pytest.FixtureRequest
) -> None:
    build, dtype = CONFORMED[source]
    shop = build(request)
    shop.task = 'regression'
    there = _ask(shop, shop.in_source(), indices=[1], num_context_samples=5)
    context = there.context.instance_table
    predict = there.predict.instance_table
    assert (context['wide'].dtype, predict['wide'].dtype) == (dtype, dtype)
    assert predict['wide'].tolist() == [1000 if dtype == 'int64' else 1.5]


@pytest.mark.parametrize('scored', [39, 1], ids=['wide', 'narrow'])
def test_a_column_wider_in_one_row_is_one_type_in_every_fetch(
    scored: int,
) -> None:
    r"""The wide row makes the column a decimal, which no numerical column
    of a request carries: both fetches are refused in the same words,
    whichever holds the wide row."""
    shop = _hugeint(
        "UPDATE users SET wide = '1000000000000000000000000000000' "
        'WHERE id = 39'
    )
    shop.task = 'regression'
    with pytest.raises(StructuredDataError, match="'wide'.*'string'") as told:
        _ask(shop, shop.in_source(), indices=[scored], num_context_samples=5)
    assert told.value.code == 'INVALID_REQUEST'


def test_a_column_of_no_value_in_the_context_is_typed_as_its_source_types_it() -> (
    None
):
    shop = _duckdb(
        'CREATE TABLE users AS SELECT i AS id, '
        'CASE WHEN i % 5 = 0 THEN i * 1.01 END::DECIMAL(10, 2) AS spend, '
        'CASE WHEN i % 5 = 0 THEN NULL ELSE i % 2 END AS label '
        'FROM range(400) t(i)'
    )
    schema = shop.in_source()
    there = _outcome(shop, schema, indices=[5, 10])
    assert there == _outcome(shop, shop.in_memory(schema), indices=[5, 10])


NOTED = (
    "UPDATE users SET country = CASE WHEN label IS NULL THEN 'a note about "
    "user ' || id || ', long enough to be read as text' END"
)

UNTYPED: dict[str, tuple[Any, ...]] = {
    'null-in-the-row-scored': (
        ('UPDATE users SET country = NULL WHERE id = 1',),
        'indices',
        1,
    ),
    'null-in-the-context': ((NOTED,), 'indices', 5),
    'null-in-the-context-of-a-frame': ((NOTED,), 'frame', 5),
    'null-in-the-context-and-the-row-scored': ((NOTED,), 'indices', 1),
    'whole-number-in-the-row-scored': (
        (
            'ALTER TABLE users ADD COLUMN spend DECIMAL(10, 2)',
            'UPDATE users SET spend = CASE id WHEN 1 THEN 10 ELSE id + 0.5 END',
        ),
        'indices',
        1,
    ),
    'number-in-the-row-scored-among-text': (
        (
            'ALTER TABLE users ADD COLUMN zip NUMERIC',
            "UPDATE users SET zip = CASE WHEN id % 3 = 0 THEN 'K1A ' || id "
            'ELSE 90000 + id END',
        ),
        'indices',
        1,
    ),
    'number-in-every-row-gathered-among-text': (
        (
            'ALTER TABLE users ADD COLUMN zip NUMERIC',
            "UPDATE users SET zip = CASE WHEN label IS NULL THEN 'K1A ' || id "
            'ELSE 90000 + id END',
        ),
        'indices',
        1,
    ),
    'number-of-a-key-among-text': (
        ("UPDATE users SET id = 'A' || id WHERE id % 2 = 1",),
        'indices',
        '2',
    ),
    'text-of-a-frame-in-a-key-described-by-its-first-rows': (
        (
            'ALTER TABLE users RENAME COLUMN id TO was',
            'ALTER TABLE users ADD COLUMN id NUMERIC',
            'UPDATE users SET id = CASE WHEN was < 1000 THEN was '
            "ELSE 'A' || was END",
        ),
        'frame',
        'A1051',
        1100,
    ),
    'number-of-a-frame-in-a-key-of-no-type-among-text': (
        (
            'ALTER TABLE users RENAME COLUMN id TO was',
            'ALTER TABLE users ADD COLUMN id',
            "UPDATE users SET id = CASE WHEN was % 2 = 1 THEN 'A' || was "
            'ELSE was END',
        ),
        'frame',
        '2',
    ),
    'text-in-a-float-target-described-by-its-first-rows': (
        (
            'ALTER TABLE users RENAME COLUMN label TO was',
            'ALTER TABLE users ADD COLUMN label REAL',
            'UPDATE users SET label = CASE WHEN id < 1000 THEN was + 0.5 '
            "ELSE 'n/a' END",
        ),
        'indices',
        1,
        1100,
    ),
    'real-in-the-row-scored-among-text': (
        (
            'ALTER TABLE users ADD COLUMN zip NUMERIC',
            "UPDATE users SET zip = CASE WHEN id % 3 = 0 THEN 'K1A ' || id "
            'ELSE id + 0.5 END',
        ),
        'indices',
        1,
    ),
    'text-in-the-row-scored-among-reals': (
        (
            'ALTER TABLE users ADD COLUMN zip NUMERIC',
            "UPDATE users SET zip = CASE id WHEN 5 THEN 'K1A' ELSE id + 0.5 END",
        ),
        'indices',
        5,
    ),
    'text-that-is-no-number-of-a-key-among-numbers': (
        ("UPDATE users SET id = 'nan' WHERE id = 7",),
        'indices',
        '2',
    ),
    'text-written-as-a-real-of-a-key-declared-text': (
        (
            'ALTER TABLE users RENAME COLUMN id TO was',
            'ALTER TABLE users ADD COLUMN id TEXT',
            "UPDATE users SET id = CASE was WHEN 7 THEN '1.500000e+00' "
            'ELSE was END',
        ),
        'indices',
        '2',
    ),
}


@pytest.mark.parametrize('case', UNTYPED)
def test_a_column_sqlite_types_by_each_fetch_is_one_type_in_the_request(
    case: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    statements, form, scored, *rows = UNTYPED[case]
    users = USERS.replace('(40)', f'({rows[0] if rows else 400})')
    shop = _sqlite(request, tmp_path, _duck(users))
    with shop.source._connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement)
    shop.source._connection.commit()
    shop.scored = (scored,)
    schema = shop.in_source()
    how = FORMS[form](shop)
    there = _outcome(shop, schema, **how)
    assert there == _outcome(shop, shop.in_memory(schema), **how)


@pytest.mark.parametrize(
    ('statements', 'given'),
    [
        ((), '2'),
        (("UPDATE users SET id = 'A' || id WHERE id % 2 = 1",), 2),
    ],
    ids=['text-of-a-number-key', 'number-of-a-key-carried-as-text'],
)
def test_a_supplied_id_names_a_sqlite_key_written_as_it_is(
    statements: tuple[str, ...],
    given: Any,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    r"""SQLite holds a number in one row and text in another of one key
    column, and a fetch of it is numbers or text by the rows it holds."""
    shop = _sqlite(request, tmp_path, _duck(USERS))
    with shop.source._connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement)
    shop.source._connection.commit()
    frame = pd.DataFrame({'id': [given], 'age': [30], 'country': ['US']})
    there = _ask(shop, shop.in_source(), predict=frame)
    context = there.context.instance_table
    assert len(context) == 31
    assert '2' not in set(context['id'].astype(str))


@pytest.mark.parametrize(
    ('statements', 'how'),
    [
        (
            (
                "UPDATE users SET id = CASE WHEN id % 2 = 1 THEN 'A' || id "
                'ELSE id + 0.5 END',
            ),
            {'indices': ['2.5']},
        ),
        (
            (
                "UPDATE users SET id = CASE WHEN id = 32 THEN 'A32' "
                'WHEN id % 2 = 1 THEN id ELSE id + 0.5 END',
            ),
            {'indices': ['5']},
        ),
        (
            (
                'ALTER TABLE users RENAME COLUMN id TO was',
                'ALTER TABLE users ADD COLUMN id',
                "UPDATE users SET id = CASE WHEN was % 2 = 1 THEN 'A' || was "
                'ELSE was + 0.5 END',
            ),
            {
                'predict': pd.DataFrame(
                    {
                        'id': ['2.500000e+00'],
                        'age': [30],
                        'country': ['US'],
                        'was': [2],
                    }
                )
            },
        ),
    ],
    ids=['alone', 'beside-integers', 'in-a-frame-the-lookup-does-not-find'],
)
def test_a_sqlite_key_of_reals_and_text_is_not_scored(
    statements: tuple[str, ...],
    how: dict[str, Any],
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    r"""The driver writes a real beside text one way in the rows it types
    a read by and another way after them, and a whole number read after a
    real as that real, so the row scored and the same row drawn can be two
    keys."""
    shop = _sqlite(request, tmp_path, _duck(USERS))
    with shop.source._connection.cursor() as cursor:
        for statement in statements:
            cursor.execute(statement)
    shop.source._connection.commit()
    with pytest.raises(StructuredDataError, match='reals beside text'):
        _ask(shop, shop.in_source(), **how)


class TypedByValue(SqlSource):
    r"""A source that types each answer by the values in it, so a column
    of the table is of no type in an answer of no rows."""

    def answer(self, request: Any, expected: pa.Schema | None) -> pa.Table:
        table = super().answer(request, expected)
        if isinstance(request, p.Describe):
            return table
        if not len(table):
            return pa.table(
                {
                    name: table[name] if name.startswith('__') else pa.nulls(0)
                    for name in table.column_names
                }
            )
        return pa.Table.from_pylist(table.to_pylist())


def _typed_by_value(statement: str, **how: Any) -> Shop:
    duck = _duck(statement)
    engine = Engine(
        query=lambda sql: duck.sql(sql).to_arrow_table(),
        table=lambda name: f'"{name}"',
        hashed=lambda text: f'hash({text})',
        schema_name='main',
    )
    return Shop(TypedByValue(engine, optional=_ANSWERED), lambda: None, **how)


@pytest.mark.parametrize(
    ('held', 'scored'),
    [
        ('CASE WHEN i = 5 THEN 7 END', 7),
        (
            '(CASE WHEN i = 5 THEN 12345.67 ELSE i + 0.25 END)::DECIMAL(10, 2)',
            Decimal('12345.67'),
        ),
    ],
    ids=['no-value-in-the-context', 'a-wider-decimal-in-the-row-scored'],
)
def test_a_column_a_source_types_by_each_fetch_is_scored_as_it_is_held(
    held: str, scored: Any
) -> None:
    shop = _typed_by_value(
        f'CREATE TABLE users AS SELECT i AS id, {held} AS x, '
        'CASE WHEN i = 5 THEN NULL ELSE i % 2 END AS label '
        'FROM range(20) t(i)'
    )
    asked = _ask(shop, shop.in_source(), indices=[5])
    assert asked.predict.instance_table['x'].tolist() == [scored]
    assert len(asked.context.instance_table) == 19


def test_a_key_of_no_value_in_a_fetch_typed_by_values_holds_no_key() -> None:
    shop = _typed_by_value(
        'CREATE TABLE users AS SELECT CASE WHEN i < 2 THEN i END AS id, '
        'i AS age, CASE WHEN i >= 2 THEN i % 2 END AS label '
        'FROM range(20) t(i)',
        check_keys=False,
    )
    scored = pd.DataFrame({'id': [1000], 'age': [7]})
    asked = _ask(shop, shop.in_source(), predict=scored)
    assert asked.context.instance_table['id'].isna().sum() == 18


def test_an_own_source_typing_by_value_is_compared_as_sqlite_is() -> None:
    shop = _typed_by_value(
        'CREATE TABLE users AS SELECT i::VARCHAR AS id, i AS age, '
        'i % 2 AS label FROM range(12) t(i)',
        check_keys=False,
    )
    source = shop.source
    source._declared = dataclasses.replace(
        source._declared, column_types_are_affinities=True
    )
    schema = shop.in_source()
    asked = _ask(shop, schema, predict=pd.DataFrame({'id': [2], 'age': [3]}))
    assert '2' not in asked.context.instance_table['id'].tolist()
    with pytest.raises(StructuredDataError, match='reals beside text'):
        _ask(shop, schema, predict=pd.DataFrame({'id': ['inf'], 'age': [3]}))


def _column(values: list[Any], kind: str | None) -> pa.Array:
    r"""A fixture column as the Arrow type the fixture names for it."""
    if kind is None:
        return pa.array(values)
    if kind.startswith('decimal128('):
        precision, scale = map(int, kind[11:-1].split(','))
        return pa.array(
            [None if v is None else Decimal(str(v)) for v in values],
            pa.decimal128(precision, scale),
        )
    if kind.startswith('timestamp['):
        unit, _, zone = kind[10:-1].partition(',')
        return pa.array(
            [None if v is None else pd.Timestamp(v) for v in values],
            pa.timestamp(unit, tz=zone or None),
        )
    if kind == 'date32':
        return pa.array(
            [
                None if v is None else datetime.date.fromisoformat(v)
                for v in values
            ],
            pa.date32(),
        )
    return pa.array(values, pa.type_for_alias(kind))


def _typed(name: str, table: str, *without: str) -> Any:
    r"""A typed fixture's table in DuckDB, named ``users``."""
    fixtures = _module(
        'shop_fixtures', ROOT / 'tests/compatibility/shop_fixtures.py'
    )
    held = fixtures.load_fixture(FIXTURES / f'{name}.json')['tables'][table]
    kinds = {'event_time': 'timestamp[us]', **held.get('types', {})}
    rows = pa.table(
        {
            column: _column(
                [row[at] for row in held['rows']], kinds.get(column)
            )
            for at, column in enumerate(held['columns'])
            if column not in without
        }
    )
    connection = _duck()
    connection.register('rows', rows)
    connection.execute('CREATE TABLE users AS SELECT * FROM rows')
    connection.unregister('rows')
    return connection


TYPED = [
    ('shop-numeric', 'users', 'id', 'value'),
    ('shop-date', 'users', 'id', 'value'),
    ('shop-null', 'users', 'id', 'value'),
    ('shop-text', 'users', 'id', 'value'),
    ('shop-temporal', 'users', 'id', 'value'),
    ('shop-temporal-micro', 'users', 'id', 'value'),
    ('shop', 'events', 'event', 'feature'),
]

ENGINES: dict[str, Callable[[pytest.FixtureRequest, Path, Any], Shop]] = {
    'duckdb': lambda request, tmp_path, duck: Shop(
        DuckDBSource(duck), lambda: read_table(duck, table='users')
    ),
    'sqlite': lambda request, tmp_path, duck: _sqlite(request, tmp_path, duck),
    'postgres': lambda request, tmp_path, duck: _postgres(request, duck),
}

LEFT_OUT: dict[tuple[str, str], tuple[tuple[str, ...], str]] = {
    ('postgres', 'shop-temporal'): (
        ('observed_at',),
        'Postgres holds no nanoseconds',
    ),
}


def _cells() -> Iterator[Any]:
    for engine in ENGINES:
        for name, table, key, target in TYPED:
            without, reason = LEFT_OUT.get((engine, name), ((), ''))
            label = f'{engine}:{name}:{table}'
            if without:
                label += f' without {",".join(without)} ({reason})'
            yield pytest.param(
                engine, name, table, key, target, without, id=label
            )


@pytest.mark.parametrize(
    ('engine', 'name', 'table', 'key', 'target', 'without'), list(_cells())
)
def test_each_type_a_source_holds_is_sent_as_its_rows_in_memory_are(
    engine: str,
    name: str,
    table: str,
    key: str,
    target: str,
    without: tuple[str, ...],
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    shop = ENGINES[engine](request, tmp_path, _typed(name, table, *without))
    shop.key, shop.target, shop.task = key, target, 'regression'
    schema = shop.in_source()
    there = _ask(shop, schema, indices=[1, 2, 5])
    here = _ask(shop, shop.in_memory(schema), indices=[1, 2, 5])
    assert _posted(there) == _posted(here)


def _few() -> Shop:
    r"""Four rows, two of them labelled."""
    return _duckdb(
        'CREATE TABLE users AS SELECT i AS id, i * 2 AS age, '
        'CASE WHEN i IN (1, 2) THEN i - 1 END AS label FROM range(4) t(i)'
    )


REFUSED: dict[
    str, tuple[Callable[[], Shop], Callable[[Shop], dict[str, Any]]]
] = {
    'indices-the-table-lacks': (
        _duckdb,
        lambda shop: {'indices': [1, 99, 100]},
    ),
    'no-row-left-for-the-context': (
        _few,
        lambda shop: {'indices': [1, 2]},
    ),
    'frame-with-another-column': (
        _duckdb,
        lambda shop: {'predict': shop.frame().assign(extra=1)},
    ),
    'frame-without-a-column': (
        _duckdb,
        lambda shop: {'predict': shop.frame().drop(columns=['age'])},
    ),
    'frame-with-the-target': (
        _duckdb,
        lambda shop: {'predict': shop.frame().assign(label=1)},
    ),
}


@pytest.mark.parametrize('case', REFUSED)
def test_what_the_rows_in_memory_refuse_is_refused_in_the_same_words(
    case: str,
) -> None:
    build, how = REFUSED[case]
    shop = build()
    schema = shop.in_source()
    with pytest.raises(StructuredDataError) as here:
        _ask(shop, shop.in_memory(schema), **how(shop))
    with pytest.raises(StructuredDataError) as there:
        _ask(shop, schema, **how(shop))
    assert (there.value.code, str(there.value)) == (
        here.value.code,
        str(here.value),
    )


def test_a_context_size_is_taken_with_a_frame_over_a_source() -> None:
    r"""One row short of the 30 that can be context, so the draw holds the
    frame's keys."""
    shop = _duckdb()
    try:
        frame = shop.frame()
        there = _ask(
            shop, shop.in_source(), predict=frame, num_context_samples=29
        )
    finally:
        shop.source.connection.close()
    context = there.context.instance_table
    assert len(context) == 29
    assert not set(context[shop.key]) & set(frame[shop.key])


CALL_ALONE: dict[str, tuple[Callable[[Shop], dict[str, Any]], str]] = {
    'task-not-served': (
        lambda shop: {'indices': [1], 'task': 'ranking'},
        'does not serve',
    ),
    'frame-with-the-target': (
        REFUSED['frame-with-the-target'][1],
        'carries the target column',
    ),
    'frame-with-another-column': (
        REFUSED['frame-with-another-column'][1],
        'that context does not',
    ),
    'frame-without-a-column': (
        REFUSED['frame-without-a-column'][1],
        'is missing column',
    ),
}


@pytest.mark.parametrize('case', CALL_ALONE)
def test_what_the_call_alone_refuses_is_refused_before_the_source_is_asked(
    case: str,
    asked: list[tuple[dict[str, Any], int]],
) -> None:
    how, words = CALL_ALONE[case]
    shop = _duckdb()
    try:
        schema = shop.in_source()
        del asked[:]
        with pytest.raises(StructuredDataError, match=words):
            PredictiveQuery(shop.query, schema).materialize(
                model=KumoTabular(), **how(shop)
            )
    finally:
        shop.source.connection.close()
    assert asked == []


def _unchecked(*extra: str) -> Shop:
    r"""Two hundred labelled rows and ``extra``, its keys left unchecked:
    enough that a key missing or repeated once still reads as a key."""
    return _duckdb(
        'CREATE TABLE users AS SELECT i AS id, i * 2 AS age, i % 2 AS label '
        'FROM range(200) t(i)',
        *extra,
        check_keys=False,
    )


@pytest.mark.parametrize(
    'how',
    [
        {'indices': [1, 7]},
        {'predict': pd.DataFrame({'id': ['new', 7], 'age': 3})},
    ],
    ids=['indices', 'frame-after-an-id-that-is-no-key'],
)
def test_a_key_several_rows_hold_is_not_scored_and_the_way_out_works(
    how: dict[str, Any],
) -> None:
    shop = _unchecked(
        'INSERT INTO users VALUES (7, 100, 1)',
        'CREATE VIEW once AS SELECT id, min(age) AS age, min(label) AS label '
        'FROM users GROUP BY id',
    )
    with pytest.raises(StructuredDataError) as refused:
        _ask(shop, shop.in_source(), **how)
    assert refused.value.code == 'INVALID_REQUEST'
    assert str(refused.value) == (
        '[INVALID_REQUEST] 1 of the rows to score have a key that more than '
        'one row of users holds: [7]. A row is scored and left out of the '
        'context by its key, so keep one row per value, or key the table on '
        'a column that identifies a row'
    )
    kept = dataclasses.replace(shop, table='once').in_source()
    assert _ask(shop, kept, **how).predict_rows == len(next(iter(how.values())))


def test_a_key_a_partial_index_keeps_once_is_not_scored_where_rows_repeat_it(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    shop = dataclasses.replace(
        _sqlite(request, tmp_path, _duck(USERS)), check_keys=False
    )
    with shop.source._connection.cursor() as cursor:
        cursor.execute("INSERT INTO users VALUES (7, 100, 'US', 1)")
        cursor.execute('CREATE UNIQUE INDEX once ON users(id) WHERE age < 100')
    shop.source._connection.commit()
    with pytest.raises(StructuredDataError, match=r'of users holds: \[7\]'):
        _ask(shop, shop.in_source(), indices=[1, 7])


@pytest.mark.parametrize(
    'extra',
    [
        'INSERT INTO users VALUES (NULL, 100, 1)',
        'INSERT INTO users VALUES (7, 100, 1)',
    ],
    ids=['no-key', 'repeated-key'],
)
def test_a_context_row_whose_key_is_missing_or_repeated_is_a_row(
    extra: str,
) -> None:
    shop = _unchecked(extra)
    schema = shop.in_source()
    whole = _ask(shop, schema, indices=[1]).context.instance_table
    assert sorted(whole['age']) == sorted(
        age for age in shop.rows()['age'] if age != 2
    )
    fewer = _ask(shop, schema, indices=[1], num_context_samples=4)
    assert fewer.context_rows == 4


@pytest.mark.parametrize(
    ('how', 'said'),
    [
        (
            {'fallback': p.Fallback(10, 1 << 30)},
            ('UNSUPPORTED_REQUEST', 'rule', 'fallback_limit'),
        ),
        ({}, ('INVALID_REQUEST', 'field', 'fallback_text_order')),
    ],
    ids=['more-rows-than-it-holds', 'a-text-column-in-no-declared-order'],
)
def test_a_source_of_scans_alone_is_refused_past_its_fallback(
    how: dict[str, Any], said: tuple[str, str, str]
) -> None:
    duck = _duck(USERS)
    described = _own(duck, optional=()).in_source()
    shop = _own(duck, optional=(), **how)
    schema = Schema(described.tables, source=shop.source)
    with pytest.raises(StructuredDataError) as refused:
        _ask(shop, schema, indices=[1])
    code, detail, held = said
    assert (refused.value.code, refused.value.details[detail]) == (code, held)


def test_several_tables_in_their_source_are_refused_with_the_ways_out() -> None:
    duck = _duck(USERS, 'CREATE TABLE notes AS SELECT 1 AS note_id')
    try:
        schema = Schema.from_source(
            DuckDBSource(duck),
            {'users': 'users', 'notes': 'notes'},
            relationships=[],
        )
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(
                'PREDICT users.label FOR EACH users.id', schema
            ).materialize(indices=[1], model=KumoTabular())
    finally:
        duck.close()
    assert str(refused.value) == (
        '[INVALID_REQUEST] kumo-tabular answers from a single table, and '
        'this schema has 2. Pass model=KumoRelational() with indices= to '
        'gather them as a graph, or keep one table with '
        'Schema.from_source(schema.source, {name: schema[name].source_name})'
    )


def _metric_view(
    definition: str | None = None, tables: dict[str, str] | None = None
) -> tuple[Any, Schema]:
    r"""The metric view warehouse of the filter tests and a schema over the
    view, or over the ``tables`` of it that are kept."""
    import test_a_metric_view_filter_holds as metric_view

    warehouse = (
        metric_view._Warehouse()
        if definition is None
        else metric_view._Warehouse(definition)
    )
    source = DatabricksSource(warehouse, catalog='cat', schema='sch')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        schema = Schema.from_source(source.semantic_model('sales_mv'), tables)
    return warehouse, schema


def test_a_semantic_model_of_several_tables_is_refused_with_the_ways_out() -> (
    None
):
    _, schema = _metric_view()
    query = 'PREDICT order_lines.quantity FOR EACH order_lines.line_id'
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(query, schema).materialize(
            indices=[1], model=KumoTabular()
        )
    assert str(refused.value) == (
        '[INVALID_REQUEST] this semantic model gives 2 tables and how they '
        'join, which the relational model reads, and the tabular model reads '
        'one table. Use model=KumoRelational() with indices=, or keep one '
        'table with Schema.from_source(schema.source, '
        '{name: schema[name].source_name})'
    )


def _one_table_view() -> tuple[Any, Schema, str]:
    import test_a_metric_view_filter_holds as metric_view

    alone = metric_view._VIEW.split('joins:')[0] + (
        'dimensions:\n'
        '  - name: line_id\n    expr: source.line_id\n'
        '  - name: quantity\n    expr: source.quantity\n'
        'measures:\n'
        '  - name: total_quantity\n    expr: SUM(source.quantity)\n'
    )
    return *_metric_view(alone), 'source.`line_id`, source.`quantity`'


def _one_table_kept() -> tuple[Any, Schema, str]:
    return (
        *_metric_view(tables={'order_lines': 'order_lines'}),
        'source.`line_id`, source.`ordered_at`, source.`quantity`, '
        'source.`customer_id`',
    )


@pytest.mark.parametrize('view', [_one_table_view, _one_table_kept])
def test_a_semantic_model_of_one_table_is_read_through_its_filter(
    view: Callable[[], tuple[Any, Schema, str]],
) -> None:
    import test_a_metric_view_filter_holds as metric_view

    warehouse, schema, selected = view()
    schema['order_lines'].primary_key = 'line_id'
    described = len(warehouse.statements)
    request = PredictiveQuery(
        'PREDICT order_lines.quantity FOR EACH order_lines.line_id', schema
    ).materialize(
        indices=[2, 3],
        num_context_samples=3,
        model=KumoTabular(),
        task='regression',
    )
    kept = (
        f'(SELECT {selected} FROM `cat`.`sch`.`order_lines` AS source '
        f"WHERE (source.status = 'VALID'))"
    )
    names = selected.replace('source.', '')
    lookup, count, sample = warehouse.statements[described:][-3:]
    assert f'JOIN {kept} t' in lookup
    assert count == f'SELECT COUNT(*) FROM {kept} WHERE `quantity` IS NOT NULL'
    assert sample.startswith(f'SELECT {names}\nFROM {kept}\nTABLESAMPLE (')
    assert sample.endswith(
        ' PERCENT) REPEATABLE (42)\nWHERE `quantity` IS NOT NULL\nLIMIT 5'
    )
    context = request.context.instance_table
    assert list(request.predict.instance_table['line_id']) == [2, 3]
    assert len(context) == 3
    assert set(context['line_id']) <= set(metric_view._KEPT['line_id']) - {2, 3}


@pytest.mark.parametrize(
    'how',
    [{'indices': [1]}, {'predict': pd.DataFrame({'id': [1], 'age': [1]})}],
    ids=['indices', 'frame'],
)
def test_the_default_context_size_is_said_when_it_reduces(
    how: dict[str, Any],
) -> None:
    shop = _duckdb(
        'CREATE TABLE users AS SELECT i AS id, i % 7 AS age, i % 2 AS label '
        'FROM range(12000) t(i)'
    )
    try:
        with pytest.warns(SDMWarning) as said:
            there = PredictiveQuery(shop.query, shop.in_source()).materialize(
                model=KumoTabular(), task='classification', **how
            )
    finally:
        shop.source.connection.close()
    assert [str(w.message) for w in said if w.category is SDMWarning] == [
        'users has 11,999 rows that could be context, so 10,000, the '
        'default, were sampled. Pass num_context_samples to choose how '
        'many, or select the rows yourself.'
    ]
    assert there.context_rows == 10_000


@pytest.mark.live_warehouse
@pytest.mark.parametrize('connector', ['databricks-sql', 'snowflake'])
def test_live_tabular_request_from_the_shop_warehouse(connector: str) -> None:
    r"""Read-only, over the maintained shop fixture a warehouse already
    holds: the source configuration is the labels journeys'."""
    config_path = os.environ.get('SDM_LABELS_WAREHOUSE_CONFIG')
    if not config_path:
        pytest.skip(
            'set SDM_LABELS_WAREHOUSE_CONFIG to a private source configuration'
        )
    settings = json.loads(Path(config_path).read_text())['sources'][connector]
    driver, source_type = {
        'databricks-sql': ('databricks.sql', DatabricksSource),
        'snowflake': ('snowflake.connector', SnowflakeSource),
    }[connector]
    held = json.loads((FIXTURES / 'shop.json').read_text())['tables']['users']
    users = pd.DataFrame(held['rows'], columns=held['columns'])
    value = dict(zip(users['id'], users['value'], strict=True))
    with importlib.import_module(driver).connect(
        **settings['connect']
    ) as connection:
        source = source_type(connection, **settings.get('source', {}))
        schema = Schema.from_source(
            source, {'users': settings['tables']['users']}
        )
        schema['users'].primary_key = 'id'
        request = PredictiveQuery(
            'PREDICT users.value FOR EACH users.id', schema
        ).materialize(
            indices=[1, 2],
            num_context_samples=5,
            model=KumoTabular(),
            task='regression',
        )
    scored = request.predict.instance_table
    context = request.context.instance_table
    assert sorted(scored['id']) == [1, 2]
    assert 'value' not in scored.columns
    assert len(context) == 5
    assert not set(context['id']) & {1, 2}
    assert {
        key: float(seen)
        for key, seen in zip(context['id'], context['value'], strict=True)
    }.items() <= value.items()
