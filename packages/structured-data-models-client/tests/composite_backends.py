# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sources `test_composite_keys_adversarial.py` runs each case on.

A `World` is typed tables with their keys, links and time columns. Each
`Backend` of `BACKENDS` loads one into a source (or none, for frames), its
catalog declaring the keys or not. A backend enforcing a key holds only the
rows it accepts, and SQLite holds a NaN as NULL: `held` is what each holds,
and every expectation is computed from that, in DuckDB. Snowflake and
Databricks run where their credentials are set, in a schema of their own.
"""

from __future__ import annotations

import datetime as dt
import math
import os
import random
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from generated_sources import InMemorySource, postgres_dsn
from sql_source import Engine, SqlSource

from sdm_client import Relationship
from sdm_client import provider as p


@dataclass(frozen=True)
class Link:
    table: str
    columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]


@dataclass
class World:
    tables: dict[str, pa.Table]
    keys: dict[str, tuple[str, ...]]
    links: list[Link]
    times: dict[str, str] = field(default_factory=dict)

    def given(self, pairs: bool = True) -> dict[str, Any]:
        """What a caller names: keys and time columns. Each link of several
        columns named alike at both ends is given as its column pairs;
        where not `pairs`, its names are left to find it. The links of one
        column are given where any link is, or where a name cannot find
        one."""
        given: dict[str, Any] = {
            'primary_keys': {
                t: k if len(k) > 1 else k[0] for t, k in self.keys.items()
            },
            'time_columns': self.times,
        }
        single = [k for k in self.links if len(k.columns) == 1]
        several = [
            k
            for k in self.links
            if pairs and len(k.columns) > 1 and k.columns == k.parent_columns
        ]
        if several or any(k.columns != k.parent_columns for k in single):
            given['relationships'] = [
                Relationship(
                    k.table, k.columns[0], k.parent, k.parent_columns[0]
                )
                for k in single
            ] + [
                Relationship(
                    k.table,
                    dict(zip(k.columns, k.parent_columns, strict=True)),
                    k.parent,
                )
                for k in several
            ]
        return given

    def path(self, *tables: str) -> str:
        """The path a query writes from the entity's table, `tables[0]`,
        down to `tables[-1]`, by the one link of each table to the one
        before: the parent's columns, then the child's, pair by pair. Hop 1
        starts at the entity's key, which is not written."""
        items: list[str] = []
        for parent, child in pairwise(tables):
            (link,) = [
                k for k in self.links if (k.parent, k.table) == (parent, child)
            ]
            if items:
                items.append(_item(parent, link.parent_columns))
            items.append(_item(child, link.columns))
        return ' -> '.join(items)

    def ordered(self) -> list[str]:
        """Tables, each after the tables it points at."""
        done: list[str] = []
        while len(done) < len(self.tables):
            for name in self.tables:
                parents = {
                    k.parent
                    for k in self.links
                    if k.table == name and k.parent != name
                }
                if name not in done and parents <= set(done):
                    done.append(name)
        return done


def _item(table: str, columns: tuple[str, ...]) -> str:
    """A path item: `table.a`, or `table.(a, b)` for several columns."""
    if len(columns) == 1:
        return f'{table}.{columns[0]}'
    return f'{table}.({", ".join(columns)})'


# The rules a catalog declaring keys may enforce on the rows it holds.
NULL_KEY = 'a key part is null'
REPEAT = 'a key is repeated'
DANGLING = 'a foreign key names no row'
ALL_RULES = frozenset({NULL_KEY, REPEAT, DANGLING})


def held(world: World, rules: frozenset[str], nan_is_null: bool) -> World:
    """The rows of `world` a backend enforcing `rules` holds."""
    tables = dict(world.tables)
    if nan_is_null:
        tables = {n: _nan_to_null(t) for n, t in tables.items()}
    if rules:
        engine = duckdb.connect()
        for name in world.ordered():
            engine.register('f', tables[name])
            key = world.keys[name]
            where = ['TRUE']
            if NULL_KEY in rules:
                where += [f'f."{c}" IS NOT NULL' for c in key]
            for n, link in enumerate(world.links):
                own = link.table == name and link.parent != name
                if DANGLING not in rules or not own:
                    continue
                engine.register(f'parent{n}', tables[link.parent])
                null = ' OR '.join(f'f."{c}" IS NULL' for c in link.columns)
                on = ' AND '.join(
                    f'q."{b}" = f."{a}"'
                    for a, b in zip(
                        link.columns, link.parent_columns, strict=True
                    )
                )
                where.append(
                    f'({null} OR EXISTS (SELECT 1 FROM parent{n} q WHERE {on}))'
                )
            once = ''
            if REPEAT in rules:
                columns = ', '.join(f'f."{c}"' for c in key)
                once = (
                    f' QUALIFY row_number() OVER (PARTITION BY {columns}) = 1'
                )
            tables[name] = (
                engine.sql(
                    'SELECT * EXCLUDE (_row) FROM '
                    '(SELECT *, row_number() OVER () AS _row FROM f) f '
                    f'WHERE {" AND ".join(where)}{once} ORDER BY _row'
                )
                .to_arrow_table()
                .cast(tables[name].schema)
            )
    return World(tables, world.keys, world.links, world.times)


def _nan_to_null(table: pa.Table) -> pa.Table:
    rows = [
        {
            k: None if isinstance(v, float) and math.isnan(v) else v
            for k, v in row.items()
        }
        for row in table.to_pylist()
    ]
    return pa.Table.from_pylist(rows, schema=table.schema)


# --- SQL tables ------------------------------------------------------------

TYPES = {
    'bool': 'BOOLEAN',
    'int': 'BIGINT',
    'float': 'DOUBLE',
    'decimal': 'DECIMAL({p}, {s})',
    'date': 'DATE',
    'timestamp': 'TIMESTAMP',
    'text': 'VARCHAR',
}
DIALECTS = {
    'duckdb': TYPES,
    'sqlite': {**TYPES, 'int': 'INTEGER', 'float': 'REAL', 'text': 'TEXT'},
    'postgres': {
        **TYPES,
        'float': 'DOUBLE PRECISION',
        'decimal': 'NUMERIC({p}, {s})',
        'text': 'TEXT',
    },
    'snowflake': {
        **TYPES,
        'int': 'NUMBER(38, 0)',
        'float': 'FLOAT',
        'decimal': 'NUMBER({p}, {s})',
        'timestamp': 'TIMESTAMP_NTZ',
    },
    'databricks': {**TYPES, 'text': 'STRING', 'timestamp': 'TIMESTAMP_NTZ'},
}
_KINDS = [
    (pa.types.is_boolean, 'bool'),
    (pa.types.is_integer, 'int'),
    (pa.types.is_floating, 'float'),
    (pa.types.is_decimal, 'decimal'),
    (pa.types.is_date, 'date'),
    (pa.types.is_timestamp, 'timestamp'),
]


def _sql_type(kind: pa.DataType, dialect: str) -> str:
    name = next((n for test, n in _KINDS if test(kind)), 'text')
    return DIALECTS[dialect][name].format(
        p=getattr(kind, 'precision', 0), s=getattr(kind, 'scale', 0)
    )


def ddl(
    world: World,
    name: str,
    dialect: str,
    declared: bool,
    qualify: Callable[[str], str] = lambda n: f'"{n}"',
    quote: str = '"',
) -> str:
    """`CREATE TABLE` for `name`, its keys declared where `declared`;
    the warehouses also need each key part `NOT NULL`."""
    q = lambda n: f'{quote}{n}{quote}'  # noqa: E731
    key = world.keys[name]
    not_null = declared and dialect in ('snowflake', 'databricks')
    columns = [
        f'{q(f.name)} {_sql_type(f.type, dialect)}'
        + (' NOT NULL' if not_null and f.name in key else '')
        for f in world.tables[name].schema
    ]
    if declared:
        columns.append(f'PRIMARY KEY ({", ".join(map(q, key))})')
        columns += [
            f'FOREIGN KEY ({", ".join(map(q, k.columns))}) REFERENCES '
            f'{qualify(k.parent)} ({", ".join(map(q, k.parent_columns))})'
            for k in world.links
            if k.table == name
        ]
    return f'CREATE TABLE {qualify(name)} ({", ".join(columns)})'


def _duckdb_tables(world: World, declared: bool) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    for name in world.ordered():
        connection.register('frame', world.tables[name])
        try:
            connection.execute(ddl(world, name, 'duckdb', declared))
            connection.execute(f'INSERT INTO "{name}" SELECT * FROM frame')
        except (duckdb.BinderException, duckdb.ConstraintException) as error:
            pytest.skip(f'DuckDB cannot hold the declaration: {error}')
        connection.unregister('frame')
    return connection


@contextmanager
def _duckdb(world: World, declared: bool, scratch: Path) -> Iterator[Any]:
    from sdm_client import DuckDBSource

    connection = _duckdb_tables(world, declared)
    try:
        yield DuckDBSource(connection)
    finally:
        connection.close()


def _sqlite_value(value: Any) -> Any:
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=' ')
    if isinstance(value, dt.date):
        return value.isoformat()
    return float(value) if isinstance(value, Decimal) else value


@contextmanager
def _sqlite(world: World, declared: bool, scratch: Path) -> Iterator[Any]:
    dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
    from sdm_client import SQLiteSource

    path = scratch / f'{uuid.uuid4().hex}.sqlite'
    with sqlite3.connect(path) as lite:
        for name in world.ordered():
            table = world.tables[name]
            lite.execute(ddl(world, name, 'sqlite', declared))
            lite.executemany(
                f'INSERT INTO "{name}" VALUES '
                f'({", ".join("?" for _ in table.schema)})',
                [
                    tuple(map(_sqlite_value, row.values()))
                    for row in table.to_pylist()
                ],
            )
    connection = dbapi.connect(str(path))
    try:
        yield SQLiteSource(connection)
    finally:
        connection.close()


@contextmanager
def _postgres(world: World, declared: bool, scratch: Path) -> Iterator[Any]:
    dsn = postgres_dsn()
    psycopg = pytest.importorskip('psycopg')
    from sdm_client import PostgresSource

    namespace = f'sdm_ck_{uuid.uuid4().hex[:8]}'
    qualify = lambda n: f'{namespace}."{n}"'  # noqa: E731
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA {namespace}')
        try:
            for name in world.ordered():
                table = world.tables[name]
                try:
                    connection.execute(
                        ddl(world, name, 'postgres', declared, qualify)
                    )
                except (
                    psycopg.errors.DatatypeMismatch,
                    psycopg.errors.InvalidForeignKey,
                ) as error:
                    pytest.skip(
                        f'Postgres cannot hold the declaration: {error}'
                    )
                marks = ', '.join(['%s'] * len(table.schema))
                with connection.cursor() as cursor:
                    cursor.executemany(
                        f'INSERT INTO {qualify(name)} VALUES ({marks})',
                        [tuple(row.values()) for row in table.to_pylist()],
                    )
            yield PostgresSource(connection, schema=namespace)
        finally:
            connection.execute(f'DROP SCHEMA {namespace} CASCADE')


# --- a caller's own sources --------------------------------------------------

_KEY_PARTS = (
    p.DescribePart.COLUMNS,
    p.DescribePart.KEYS,
    p.DescribePart.FOREIGN_KEYS,
)


def described(
    world: World, schema: pa.Schema, name: str, part: p.DescribePart
) -> list[dict]:
    """A catalog's rows for `part` of `name` (columns `schema`), its keys
    and foreign keys declared."""
    key = world.keys.get(name, ())
    if part is p.DescribePart.COLUMNS:
        return [
            {
                'name': f.name,
                'type': str(f.type),
                'not_null': False,
                'primary_key': f.name in key,
            }
            for f in schema
        ]
    if part is p.DescribePart.KEYS:
        return [{'kind': 'primary', 'columns': list(key)}] if key else []
    return [
        {
            'key': n,
            'referenced_table': link.parent,
            'columns': list(link.columns),
            'referenced_columns': list(link.parent_columns),
        }
        for n, link in enumerate(k for k in world.links if k.table == name)
    ]


class DescribingSource(InMemorySource):
    """A caller's own source answering only `describe` and `scan`, its
    catalog declaring the world's keys and foreign keys, or none."""

    def __init__(self, world: World, declares: bool) -> None:
        super().__init__(dict(world.tables))
        self.world = world
        self.declares = declares

    def _describe(self, request: Any, expected: Any) -> pa.Table:
        if not self.declares or request.part not in _KEY_PARTS:
            return super()._describe(request, expected)
        name = request.tables[0].table
        schema = self.tables[name].schema
        rows = described(self.world, schema, name, request.part)
        return pa.Table.from_pylist(rows, schema=expected)


class PartnerSource(DescribingSource):
    """A caller's own source over a store that is not SQL, as awkward as
    the contract allows: rows shuffled into batches of three, and each
    foreign key part in another type the parent's key meets by a safe cast
    (int32 for int64, large string for string, timestamp for date).

    With `value_filters`, it declares comparisons and `In` and applies
    none of them, which the contract allows.
    """

    def __init__(
        self, world: World, declares: bool, value_filters: bool = False
    ) -> None:
        super().__init__(world, declares)
        self.tables = {n: _drifted(world, n) for n in world.tables}
        self.value_filters = value_filters

    def capabilities(self) -> p.Capabilities:
        filters = {p.FilterKind.COMPARE, p.FilterKind.IN}
        return replace(
            super().capabilities(),
            filters=frozenset(filters if self.value_filters else ()),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        if not isinstance(request, p.Scan):
            return super().answer(request, expected)
        table = self.tables[request.table.table]
        for condition in request.filters:
            mask = _partner_holds(table, condition)
            if mask is not None:
                table = table.filter(mask)
        table = table.select(list(request.columns))
        if request.limit is not None:
            table = table.slice(0, request.limit)
        order = list(range(len(table)))
        random.Random(len(table)).shuffle(order)
        shuffled = table.take(pa.array(order, pa.int64()))
        return pa.Table.from_batches(
            shuffled.to_batches(max_chunksize=3), schema=table.schema
        )


def _drifted(world: World, name: str) -> pa.Table:
    """`name` with each part of its foreign keys in a compatible type."""
    table = world.tables[name]
    parts = {c for k in world.links if k.table == name for c in k.columns}
    for i, f in enumerate(table.schema):
        if f.name not in parts - set(world.keys[name]):
            continue
        kind = f.type
        if pa.types.is_int64(kind):
            values = [v for v in table[i].to_pylist() if v is not None]
            if all(-(2**31) <= v < 2**31 for v in values):
                kind = pa.int32()
        elif pa.types.is_string(kind):
            kind = pa.large_string()
        elif pa.types.is_date32(kind):
            kind = pa.timestamp('us')
        if kind != f.type:
            table = table.set_column(i, f.name, table[i].cast(kind))
    return table


def _partner_holds(table: pa.Table, condition: Any) -> Any:
    """The rows `condition` keeps, or None for a value filter left out."""
    if isinstance(condition, p.NotNull):
        return pc.is_valid(table[condition.column])
    if isinstance(condition, p.KeyIn):
        keys = condition.keys.reader.read_all()
        wanted = {
            tuple(row.values())
            for row in keys.select(list(condition.keys.columns)).to_pylist()
        }
        rows = table.select(list(condition.columns)).to_pylist()
        return pa.array([tuple(r.values()) in wanted for r in rows])
    if isinstance(condition, p.TimeRange):
        column = table[condition.column]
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
    return None


class DescribingSqlSource(SqlSource):
    """A caller's own source over DuckDB (`sql_source.SqlSource`) answering
    `sample_entities` and `lookup` too, its catalog declaring the world's
    keys and foreign keys, or none."""

    def __init__(self, world: World, declares: bool) -> None:
        self.connection = _duckdb_tables(world, False)
        super().__init__(
            Engine(
                query=lambda sql: self.connection.sql(sql).to_arrow_table(),
                table=lambda name: f'"{name}"',
                hashed=lambda text: f'hash({text})',
                schema_name='main',
            ),
            optional=(
                p.OptionalRequest.SAMPLE_ENTITIES,
                p.OptionalRequest.LOOKUP,
            ),
        )
        self.world = world
        self.declares = declares

    def close(self) -> None:
        self.connection.close()

    def capabilities(self) -> p.Capabilities:
        # DuckDB compares text by its bytes, as the in-memory fallback does.
        return replace(
            super().capabilities(), fallback_text_order=p.TextOrder.BINARY_UTF8
        )

    def _describe(self, request: p.Describe) -> list[tuple[Any, ...]]:
        if not self.declares or request.part not in _KEY_PARTS:
            return super()._describe(request)
        name = request.tables[0].table
        schema = self.world.tables[name].schema
        rows = described(self.world, schema, name, request.part)
        if request.part is p.DescribePart.COLUMNS:
            # The engine's own type names.
            kinds = {r[0]: r[1] for r in super()._describe(request)}
            for row in rows:
                row['type'] = kinds[row['name']]
        return [tuple(row.values()) for row in rows]


# --- warehouses: run where credentials are set -------------------------------

SNOWFLAKE_KEYS = (
    'SNOWFLAKE_ACCOUNT',
    'SNOWFLAKE_USER',
    'SNOWFLAKE_PASSWORD',
    'SNOWFLAKE_DATABASE',
    'SNOWFLAKE_SCHEMA',
    'SNOWFLAKE_WAREHOUSE',
)
DATABRICKS_KEYS = (
    'DATABRICKS_SERVER_HOSTNAME',
    'DATABRICKS_HTTP_PATH',
    'DATABRICKS_TOKEN',
    'DATABRICKS_CATALOG',
)


def _needs(keys: tuple[str, ...], what: str) -> None:
    if not all(os.environ.get(k) for k in keys):
        pytest.skip(f'set {", ".join(keys)} to run on {what}')


def _literal(value: Any, dialect: str) -> str:
    """`value` as a SQL literal; both warehouses read a backslash in text
    as an escape."""
    if value is None:
        return 'NULL'
    if isinstance(value, bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, float):
        text = 'NaN' if math.isnan(value) else repr(value)
        if dialect == 'snowflake':
            return f"'{text}'::FLOAT"
        return f"CAST('{text}' AS DOUBLE)"
    if isinstance(value, dt.datetime):
        return f"TIMESTAMP_NTZ '{value.isoformat(sep=' ')}'"
    if isinstance(value, dt.date):
        return f"DATE '{value.isoformat()}'"
    text = str(value).replace('\\', '\\\\').replace("'", "\\'")
    return f"'{text}'"


@contextmanager
def _warehouse(
    world: World, declared: bool, dialect: str, connection: Any, scope: str
) -> Iterator[Callable[[str], str]]:
    """Loads `world` into a new schema `scope` and drops it afterwards;
    yields how a table in it is named."""
    quote = '"' if dialect == 'snowflake' else '`'
    qualify = lambda n: f'{scope}.{quote}{n}{quote}'  # noqa: E731
    cursor = connection.cursor()
    cursor.execute(f'CREATE SCHEMA {scope}')
    try:
        for name in world.ordered():
            cursor.execute(ddl(world, name, dialect, declared, qualify, quote))
            rows = world.tables[name].to_pylist()
            for start in range(0, len(rows), 200):
                values = ', '.join(
                    '('
                    + ', '.join(_literal(v, dialect) for v in r.values())
                    + ')'
                    for r in rows[start : start + 200]
                )
                cursor.execute(f'INSERT INTO {qualify(name)} VALUES {values}')
        yield qualify
    finally:
        cascade = ' CASCADE' if dialect == 'databricks' else ''
        cursor.execute(f'DROP SCHEMA IF EXISTS {scope}{cascade}')
        connection.close()


@contextmanager
def _snowflake(world: World, declared: bool, scratch: Path) -> Iterator[Any]:
    _needs(SNOWFLAKE_KEYS, 'Snowflake')
    connector = pytest.importorskip('snowflake.connector')
    from sdm_client import SnowflakeSource

    arguments = {
        k.removeprefix('SNOWFLAKE_').lower(): os.environ.get(k)
        for k in (*SNOWFLAKE_KEYS, 'SNOWFLAKE_ROLE')
    }
    connection = connector.connect(**{k: v for k, v in arguments.items() if v})
    database = os.environ['SNOWFLAKE_DATABASE']
    schema = f'SDM_CK_{uuid.uuid4().hex[:8].upper()}'
    scope = f'"{database}"."{schema}"'
    with _warehouse(world, declared, 'snowflake', connection, scope):
        yield SnowflakeSource(connection, database=database, schema=schema)


@contextmanager
def _databricks(world: World, declared: bool, scratch: Path) -> Iterator[Any]:
    _needs(DATABRICKS_KEYS, 'Databricks')
    sql = pytest.importorskip('databricks.sql')
    from sdm_client import DatabricksSource

    connection = sql.connect(
        server_hostname=os.environ['DATABRICKS_SERVER_HOSTNAME'],
        http_path=os.environ['DATABRICKS_HTTP_PATH'],
        access_token=os.environ['DATABRICKS_TOKEN'],
    )
    catalog = os.environ['DATABRICKS_CATALOG']
    schema = f'sdm_ck_{uuid.uuid4().hex[:8]}'
    scope = f'`{catalog}`.`{schema}`'
    with _warehouse(world, declared, 'databricks', connection, scope):
        yield DatabricksSource(connection, catalog=catalog, schema=schema)


# --- every backend -------------------------------------------------------------


def _no_nul(value: Any) -> str | None:
    if isinstance(value, str) and '\x00' in value:
        return 'it cannot hold a NUL character in text'
    return None


@dataclass(frozen=True)
class Backend:
    """`open(world, declared, scratch)` yields a source over `world`, its
    catalog declaring the keys where `declared` (None for frames)."""

    name: str
    open: Callable[[World, bool, Path], Any]
    describes: bool = True
    enforces: frozenset[str] = frozenset()
    nan_is_null: bool = False
    cannot_hold: Callable[[Any], str | None] = lambda value: None


BACKENDS = [
    Backend('frames', lambda *_: nullcontext(), describes=False),
    Backend('duckdb', _duckdb, enforces=ALL_RULES),
    Backend('sqlite', _sqlite, enforces=frozenset({REPEAT}), nan_is_null=True),
    Backend('postgres', _postgres, enforces=ALL_RULES, cannot_hold=_no_nul),
    Backend('custom', lambda w, d, _: nullcontext(DescribingSource(w, d))),
    Backend('partner', lambda w, d, _: nullcontext(PartnerSource(w, d))),
    Backend(
        'partner-filters',
        lambda w, d, _: nullcontext(PartnerSource(w, d, value_filters=True)),
    ),
    Backend('sqlkit', lambda w, d, _: closing(DescribingSqlSource(w, d))),
    Backend(
        'snowflake',
        _snowflake,
        enforces=frozenset({NULL_KEY}),
        cannot_hold=_no_nul,
    ),
    Backend(
        'databricks',
        _databricks,
        enforces=frozenset({NULL_KEY}),
        cannot_hold=_no_nul,
    ),
]
BY_NAME = {b.name: b for b in BACKENDS}

#: Every route: (backend, who declares the keys).
ROUTES = [
    (b.name, declared)
    for b in BACKENDS
    for declared in (('describe', 'user') if b.describes else ('user',))
]
