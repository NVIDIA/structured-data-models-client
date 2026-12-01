# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key of several columns, as the database or source declares it.

`offers` is keyed by `(offer_id, product_id)`, and each line points at one
offer by both columns together. The client keeps the key the catalog
declares, reads the foreign key of two columns as a link, and folds both of
its ends into the one hidden column it already keys in-memory data by. A
query through `offers` then has the answer a direct computation gives, on
every route: DuckDB, SQLite, frames in memory and a caller's own source.

`schema.relationships` stays a list of single-column `Relationship`s: the
link of two columns is in it under the folded column's name, on both ends,
so a schema rebuilt from its tables and relationships keeps it.

A query `FOR EACH offers.offer_id` names one column of a key of two, and no
answer is the right one: it is refused, saying so. A declared key of several
columns is never dropped without a word.
"""

from __future__ import annotations

import sqlite3
import warnings
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pytest
from sql_source import Engine, SqlSource

from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    SQLiteSource,
)
from sdm_client import provider as p
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Days from ANCHOR. 5, 15 and 25 fall in its window; none sits on an edge
# of the window at ANCHOR or at the anchors a month and two months earlier.
OFFSETS = [-20, 5, 15, 25, 40, 60]
PRODUCTS = 5  # The last one has no offers.
SELLERS = 4  # The last one has no offers.
OFFER_IDS = 6
LINES = 60

KEY = ('offer_id', 'product_id')
#: The hidden column a key of several columns is folded into: the prefix,
#: then each column's name as the hexadecimal of its UTF-8, joined by `_`.
FOLDED = '__kumo_key_' + '_'.join(c.encode().hex() for c in KEY)
COMPOSITE_LINK = Relationship('lines', FOLDED, 'offers', FOLDED)
OFFERS_TO_PRODUCTS = Relationship(
    'offers', 'product_id', 'products', 'product_id'
)
OFFERS_TO_SELLERS = Relationship('offers', 'seller_id', 'sellers', 'seller_id')

KEYS: dict[str, Any] = {
    'products': 'product_id',
    'sellers': 'seller_id',
    'offers': list(KEY),
    'lines': 'line_id',
}
TIMES = {'offers': 'listed', 'lines': 'sold'}

# Lines reach a seller only through the offer their two columns name.
THROUGH_OFFERS = (
    'PREDICT COUNT(lines.*, 0, 30, days) FOR EACH sellers.seller_id'
)
OFFERS_PER_PRODUCT = (
    'PREDICT SUM(offers.price, 0, 30, days) FOR EACH products.product_id'
)
FOR_EACH_OFFER = 'PREDICT COUNT(lines.*, 0, 30, days) FOR EACH offers.offer_id'


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def products() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'product_id': range(PRODUCTS),
            'name': [f'p{i}' for i in range(PRODUCTS)],
        }
    )


def sellers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'seller_id': range(SELLERS),
            'region': [f'r{i}' for i in range(SELLERS)],
        }
    )


def offers() -> pd.DataFrame:
    """Every offer id with each of the first four products: an offer id
    alone repeats, the two together never do."""
    pairs = [(o, q) for o in range(OFFER_IDS) for q in range(PRODUCTS - 1)]
    return pd.DataFrame(
        {
            'offer_id': [o for o, _ in pairs],
            'product_id': [q for _, q in pairs],
            'seller_id': [(o + q) % (SELLERS - 1) for o, q in pairs],
            'price': [10.0 * o + q + 1 for o, q in pairs],
            'listed': [
                _days(OFFSETS[(o * 4 + q) % len(OFFSETS)]) for o, q in pairs
            ],
        }
    )


def lines() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'line_id': range(LINES),
            'offer_id': [i % OFFER_IDS for i in range(LINES)],
            'product_id': [
                (i // OFFER_IDS) % (PRODUCTS - 1) for i in range(LINES)
            ],
            'qty': [i % 7 + 1 for i in range(LINES)],
            'sold': [
                _days(OFFSETS[(i // 2) % len(OFFSETS)]) for i in range(LINES)
            ],
        }
    )


def frames() -> dict[str, pd.DataFrame]:
    return {
        'products': products(),
        'sellers': sellers(),
        'offers': offers(),
        'lines': lines(),
    }


# --- the databases ---------------------------------------------------------

DDL = (
    'CREATE TABLE products (product_id BIGINT PRIMARY KEY, name VARCHAR)',
    'CREATE TABLE sellers (seller_id BIGINT PRIMARY KEY, region VARCHAR)',
    'CREATE TABLE offers (offer_id BIGINT, product_id BIGINT, '
    'seller_id BIGINT, price DOUBLE, listed TIMESTAMP, '
    'PRIMARY KEY (offer_id, product_id), '
    'FOREIGN KEY (product_id) REFERENCES products (product_id), '
    'FOREIGN KEY (seller_id) REFERENCES sellers (seller_id))',
    'CREATE TABLE lines (line_id BIGINT PRIMARY KEY, offer_id BIGINT, '
    'product_id BIGINT, qty BIGINT, sold TIMESTAMP, '
    'FOREIGN KEY (offer_id, product_id) '
    'REFERENCES offers (offer_id, product_id))',
)


def _literal(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return f"'{value.strftime('%Y-%m-%d %H:%M:%S')}'"
    if isinstance(value, str):
        return f"'{value}'"
    return repr(value)


def inserts(tables: dict[str, pd.DataFrame]) -> list[str]:
    return [
        f'INSERT INTO {name} VALUES '
        + ', '.join(
            '(' + ', '.join(_literal(v) for v in row) + ')'
            for row in frame.itertuples(index=False)
        )
        for name, frame in tables.items()
    ]


def duckdb_source(tmp_path: Path, ddl: tuple[str, ...] = DDL) -> DuckDBSource:
    connection = duckdb.connect(str(tmp_path / 'composite.duckdb'))
    for statement in (*ddl, *inserts(frames())):
        connection.execute(statement)
    return DuckDBSource(connection)


def sqlite_source(tmp_path: Path, ddl: tuple[str, ...] = DDL) -> SQLiteSource:
    dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
    path = tmp_path / 'composite.sqlite'
    with sqlite3.connect(path) as connection:
        for statement in (*ddl, *inserts(frames())):
            connection.execute(statement)
    return SQLiteSource(dbapi.connect(str(path)))


class CompositeSource(SqlSource):
    """A caller's own source over DuckDB tables with no constraints, whose
    `describe` declares the key of two columns and the foreign key of two
    columns itself."""

    def _describe(self, request: p.Describe) -> list[tuple[Any, ...]]:
        if request.part is p.DescribePart.COLUMNS:
            table = request.tables[0].table
            keyed = KEYS[table]
            keyed = [keyed] if isinstance(keyed, str) else keyed
            return [
                (name, kind, name in keyed, name in keyed)
                for name, kind, _, _ in super()._describe(request)
            ]
        if request.part is p.DescribePart.KEYS:
            keyed = KEYS[request.tables[0].table]
            return [('primary', [keyed] if isinstance(keyed, str) else keyed)]
        if request.part is p.DescribePart.FOREIGN_KEYS:
            table = request.tables[0].table
            if table == 'offers':
                return [
                    (0, 'products', ['product_id'], ['product_id']),
                    (1, 'sellers', ['seller_id'], ['seller_id']),
                ]
            if table == 'lines':
                return [(0, 'offers', list(KEY), list(KEY))]
            return []
        return super()._describe(request)


def custom_source(tmp_path: Path) -> CompositeSource:
    connection = duckdb.connect(str(tmp_path / 'custom.duckdb'))
    for name, frame in frames().items():
        # Registered as Arrow: DuckDB cannot read pandas 3's strings in place.
        connection.register(f'{name}_frame', pa.Table.from_pandas(frame))
        connection.execute(f'CREATE TABLE {name} AS SELECT * FROM {name}_frame')
        connection.unregister(f'{name}_frame')
    return CompositeSource(
        Engine(
            query=lambda sql: connection.sql(sql).to_arrow_table(),
            table=lambda name: f'"{name}"',
            hashed=lambda text: f'hash({text})',
            schema_name='main',
        )
    )


SOURCES = {
    'duckdb': duckdb_source,
    'sqlite': sqlite_source,
    'custom': custom_source,
}


def described(route: str, tmp_path: Path) -> tuple[Schema, list[str]]:
    """The schema `route` describes, and every warning describing it gave.
    Only the time columns are named: the keys and links are the catalog's,
    or, for frames, inferred from the names."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if route == 'frames':
            schema = Schema.from_data(
                frames(), primary_keys=KEYS, time_columns=TIMES
            )
        else:
            schema = Schema.from_source(
                SOURCES[route](tmp_path), time_columns=TIMES
            )
    return schema, [str(w.message) for w in caught]


# --- labels and their direct computation ----------------------------------


def context_labels(query: str, schema: Schema) -> pd.DataFrame:
    """The context's labels, one row for each entity at each anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    return pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )


def expected(labels: pd.DataFrame, query: str) -> list[float]:
    """Each context row's label, computed directly: a line reaches the
    seller of the offer its two columns name, an offer its own product."""
    if query == THROUGH_OFFERS:
        rows = lines().merge(offers(), on=list(KEY), suffixes=('', '_offer'))
        rows = rows.assign(
            value=1.0, time=rows['sold'], entity=rows['seller_id']
        )
    else:
        rows = offers().assign(
            value=offers()['price'],
            time=offers()['listed'],
            entity=offers()['product_id'],
        )
    answers = []
    for entity, anchor in zip(labels.entity, labels.anchor, strict=True):
        hits = rows[
            (rows['entity'] == entity)
            & (rows['time'] > anchor)
            & (rows['time'] <= anchor + WINDOW)
        ]
        answers.append(float(hits['value'].sum()))
    return answers


def assert_labels_match(query: str, schema: Schema) -> None:
    labels = context_labels(query, schema)
    assert len(labels), 'no context rows'
    want = expected(labels, query)
    assert labels.label.tolist() == want, labels
    # Something was reached, or the comparison above proves nothing.
    assert any(want)


# --- a declared key and foreign key of two columns are kept ---------------

ROUTES = ['duckdb', 'sqlite', 'custom', 'frames']


@pytest.mark.parametrize('route', ROUTES)
def test_a_key_of_two_columns_is_kept(route, tmp_path):
    schema, _ = described(route, tmp_path)
    assert schema['offers'].primary_key == KEY
    assert schema['products'].primary_key == 'product_id'
    assert schema['lines'].primary_key == 'line_id'


@pytest.mark.parametrize('route', ROUTES)
def test_a_foreign_key_of_two_columns_is_a_link(route, tmp_path):
    """The link is in `relationships` under the folded column's name on
    both ends; every relationship is still one column to one column."""
    schema, caught = described(route, tmp_path)
    links = list(schema.relationships)
    assert all(
        isinstance(link, Relationship)
        and isinstance(link.source_column, str)
        and isinstance(link.target_column, str)
        for link in links
    ), links
    assert COMPOSITE_LINK in links, links
    assert OFFERS_TO_PRODUCTS in links, links
    assert OFFERS_TO_SELLERS in links, links
    assert caught == []


@pytest.mark.parametrize('route', ROUTES)
def test_a_rebuilt_schema_keeps_the_link_of_two_columns(route, tmp_path):
    schema, _ = described(route, tmp_path)
    rebuilt = Schema(schema.tables, schema.relationships, source=schema.source)
    assert COMPOSITE_LINK in list(rebuilt.relationships)
    assert_labels_match(THROUGH_OFFERS, rebuilt)


# --- labels through a table keyed by two columns ---------------------------


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize(
    'query',
    [THROUGH_OFFERS, OFFERS_PER_PRODUCT],
    ids=['lines through offers', 'offers per product'],
)
def test_labels_through_a_table_keyed_by_two_columns(route, query, tmp_path):
    schema, _ = described(route, tmp_path)
    assert_labels_match(query, schema)


# --- a table keyed by two columns is a link's target -----------------------


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_a_link_to_one_column_of_the_key_is_read_as_the_whole_key(
    route, tmp_path
):
    """`lines.offer_id -> offers.offer_id` names one column of a key of
    two. `lines` holds both, so the best answer is the link of both, said
    in a warning naming the key; not a refusal."""
    named = [
        Relationship('lines', 'offer_id', 'offers', 'offer_id'),
        OFFERS_TO_PRODUCTS,
        OFFERS_TO_SELLERS,
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if route == 'frames':
            schema = Schema.from_data(
                frames(),
                primary_keys=KEYS,
                time_columns=TIMES,
                relationships=named,
            )
        else:
            schema = Schema.from_source(
                duckdb_source(tmp_path),
                primary_keys=KEYS,
                time_columns=TIMES,
                relationships=named,
            )
    said = [str(w.message) for w in caught]
    assert any(
        'offers' in text and 'offer_id' in text and 'product_id' in text
        for text in said
    ), said
    assert COMPOSITE_LINK in list(schema.relationships)
    assert_labels_match(THROUGH_OFFERS, schema)


# --- FOR EACH one column of a key of two -----------------------------------


@pytest.mark.parametrize('route', ROUTES)
def test_for_each_a_table_keyed_by_two_columns_is_refused_clearly(
    route, tmp_path
):
    """No answer is the right one, so it is refused: the message names the
    table and both of its key's columns, and none of the client's hidden
    names. The schema itself is accepted."""
    schema, _ = described(route, tmp_path)
    with pytest.raises(StructuredDataError) as error:
        context_labels(FOR_EACH_OFFER, schema)
    text = str(error.value)
    assert 'offers' in text, text
    assert 'offer_id' in text and 'product_id' in text, text
    assert '__kumo' not in text, text
    assert 'sampler' not in text.lower(), text


# --- a declared key is never dropped without a word ------------------------

FLOAT_KEY_DDL = (
    'CREATE TABLE offers (offer_id BIGINT, price DOUBLE, '
    'PRIMARY KEY (offer_id, price))',
)


@pytest.mark.parametrize('route', ['duckdb', 'sqlite'])
@pytest.mark.parametrize('ddl', ['plain', 'float'])
def test_a_declared_key_of_two_columns_is_kept_or_said(route, ddl, tmp_path):
    """A key with a float among its columns cannot be folded; it is then
    dropped with a warning naming the table and the key, never silently."""
    statements = DDL if ddl == 'plain' else FLOAT_KEY_DDL
    columns = KEY if ddl == 'plain' else ('offer_id', 'price')
    if ddl == 'float':
        build = {'duckdb': duckdb.connect, 'sqlite': sqlite3.connect}[route]
        path = tmp_path / f'float.{route}'
        connection = build(str(path))
        connection.execute(statements[0].replace('DOUBLE', 'REAL'))
        connection.execute(
            'INSERT INTO offers VALUES (1, 1.5), (1, 2.5), (2, 1.5)'
        )
        connection.commit()
        connection.close()
        if route == 'duckdb':
            source: Any = DuckDBSource(duckdb.connect(str(path)))
        else:
            dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
            source = SQLiteSource(dbapi.connect(str(path)))
    else:
        source = SOURCES[route](tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = Schema.from_source(source)
    if schema['offers'].primary_key == columns:
        return
    said = [str(w.message) for w in caught]
    assert any(
        'offers' in text and all(c in text for c in columns) for text in said
    ), (schema['offers'].primary_key, said)
