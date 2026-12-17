# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key of several columns, as the database or source declares it.

`offers` is keyed by `(offer_id, product_id)`, and each line points at one
offer by both columns together. The client keeps the key the catalog
declares, reads the foreign key of two columns as a link, and folds both of
its ends into one hidden column inside the core only. A query through
`offers` then has the answer a direct computation gives, on every route:
DuckDB, SQLite, frames in memory and a caller's own source.

`schema.relationships` stays a list of single-column `Relationship`s and
never holds the link of two columns or a hidden name: the schema keeps that
link privately and prints it by its real columns. Copying preserves it;
rebuilding from explicit tables and relationships does not infer more links.

`FOR EACH offers.offer_id` names one column of the key, and is one
prediction per distinct `offer_id` (a table of values,
`per-value-entities.md`). The design is
`docs/development/designs/composite-keys.md`; `CompositeKeysTest.java` holds
the same cases.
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
from generated_sources import own_clock
from sql_source import Engine, SqlSource

from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    SQLiteSource,
    StructuredDataError,
)
from sdm_client import provider as p
from sdm_client.core.warnings import SDMWarning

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
#: The link of two columns, as a schema prints it.
COMPOSITE_LINK = 'lines (offer_id, product_id) -> offers (offer_id, product_id)'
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
VISITS_PER_OFFER = (
    'PREDICT COUNT(visits.*, 0, 30, days) FOR EACH offers.offer_id'
)
#: Parked features, refused until they land.
SEVERAL_COLUMNS = (
    'Waits for a route of two or more links to cross a link of several columns.'
)
NOT_A_KEY = (
    'Waits for a link to a column that is not a primary key to be allowed '
    'as a step of a written route.'
)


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


def visits() -> pd.DataFrame:
    """Visits name an offer id alone: they hold no product."""
    return pd.DataFrame(
        {
            'visit_id': range(30),
            'offer_id': [i % OFFER_IDS for i in range(30)],
            'seen': [_days(OFFSETS[i % len(OFFSETS)]) for i in range(30)],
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
    columns itself. With `flagged` false it flags no column as part of a
    key and declares each key only as a constraint, as the Databricks and
    Snowflake catalogs do."""

    flagged = True

    def _describe(self, request: p.Describe) -> list[tuple[Any, ...]]:
        if request.part is p.DescribePart.COLUMNS:
            table = request.tables[0].table
            keyed = KEYS[table]
            keyed = [keyed] if isinstance(keyed, str) else keyed
            return [
                (
                    name,
                    kind,
                    self.flagged and name in keyed,
                    self.flagged and name in keyed,
                )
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


def constraint_source(tmp_path: Path) -> CompositeSource:
    """The caller's own source, its keys declared as constraints only."""
    source = custom_source(tmp_path)
    source.flagged = False
    return source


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
    'constraints': constraint_source,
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
    return schema, [
        str(w.message) for w in caught if issubclass(w.category, SDMWarning)
    ]


# --- labels and their direct computation ----------------------------------


def context_labels(query: str, schema: Schema) -> pd.DataFrame:
    """The context's labels, one row for each entity at each anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(
            query, schema, **own_clock(query, schema)
        ).materialize(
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
    elif query == FOR_EACH_OFFER:
        # A line counts toward the offer id of the offer its two columns
        # name.
        rows = lines().merge(offers(), on=list(KEY), suffixes=('', '_offer'))
        rows = rows.assign(
            value=1.0, time=rows['sold'], entity=rows['offer_id']
        )
    elif query == VISITS_PER_OFFER:
        rows = visits().assign(
            value=1.0, time=visits()['seen'], entity=visits()['offer_id']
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
        if query in (THROUGH_OFFERS, FOR_EACH_OFFER):
            # E.g. line 4 was sold March 16, but its offer (4, 0) was
            # listed April 10, after the March 31 label upper bound.
            hits = hits[hits['listed'] <= anchor + WINDOW]
        answers.append(float(hits['value'].sum()))
    return answers


def assert_labels_match(query: str, schema: Schema) -> None:
    labels = context_labels(query, schema)
    assert len(labels), 'no context rows'
    want = expected(labels, query)
    assert labels.label.tolist() == want, labels
    # Something was reached, or the comparison above proves nothing.
    assert any(want)


def links_printed(schema: Schema) -> list[str]:
    return schema.link_report().to_text().splitlines()


def assert_no_hidden_name(schema: Schema, said: list[str]) -> None:
    for link in schema.relationships:
        assert '__kumo' not in str(link), link
    assert not any('__kumo' in text for text in said), said
    assert not any('__kumo' in text for text in links_printed(schema))


# --- a declared key and foreign key of two columns are kept ---------------

ROUTES = ['duckdb', 'sqlite', 'custom', 'constraints', 'frames']


@pytest.mark.parametrize('route', ROUTES)
def test_a_key_of_two_columns_is_kept(route, tmp_path):
    schema, _ = described(route, tmp_path)
    assert schema['offers'].primary_key == KEY
    assert schema['products'].primary_key == 'product_id'
    assert schema['lines'].primary_key == 'line_id'


@pytest.mark.parametrize('route', ROUTES)
def test_a_foreign_key_of_two_columns_is_kept_apart_from_relationships(
    route, tmp_path
):
    """Every relationship is one column to one column; the link of two
    columns is not among them, is printed by its real columns, and is named
    in the one warning building the schema gives."""
    schema, said = described(route, tmp_path)
    links = list(schema.relationships)
    assert all(
        isinstance(link, Relationship)
        and isinstance(link.source_column, str)
        and isinstance(link.target_column, str)
        for link in links
    ), links
    # Only the declared links of one column: `lines.product_id` is part of
    # the link of two columns, so no name guesses a link of its own to
    # products.
    assert sorted(links, key=str) == sorted(
        [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS], key=str
    ), links
    assert COMPOSITE_LINK in links_printed(schema)
    assert len(said) == 1, said
    assert COMPOSITE_LINK in said[0], said
    assert_no_hidden_name(schema, said)


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
@pytest.mark.parametrize('route', ['duckdb', 'sqlite', 'custom'])
def test_relationships_given_keep_the_declared_link_of_two_columns(
    route, tmp_path
):
    """Relationships given name one column a side, so they cannot state
    the link of two columns: the source's declaration of it is kept, and
    the labels follow it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            SOURCES[route](tmp_path),
            time_columns=TIMES,
            relationships=[OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS],
        )
    assert schema['offers'].primary_key == KEY
    assert COMPOSITE_LINK in links_printed(schema)
    assert_labels_match(THROUGH_OFFERS, schema)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('keep_scalar_links', [False, True])
def test_a_rebuilt_schema_uses_only_its_declared_relationships(
    route, tmp_path, keep_scalar_links
):
    """Explicit relationships never acquire an undeclared compound link."""
    schema, _ = described(route, tmp_path)
    links = list(schema.relationships) if keep_scalar_links else []
    rebuilt = Schema(schema.tables, links, source=schema.source)
    assert list(rebuilt.relationships) == links
    assert COMPOSITE_LINK not in links_printed(rebuilt)
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(THROUGH_OFFERS, rebuilt).labels(10, anchor_time=ANCHOR)
    assert refused.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'


@pytest.mark.parametrize('source', ['custom', 'partner', 'partial'])
def test_declared_non_sql_schema_does_not_infer_compound_links(
    source, tmp_path
):
    from test_linked_dates import described as source_schema

    with source_schema(
        source, frames(), dict(primary_keys=KEYS, time_columns=TIMES), tmp_path
    ) as schema:
        assert COMPOSITE_LINK in links_printed(schema)
        rebuilt = Schema(schema.tables, [], source=schema.source)
        assert COMPOSITE_LINK not in links_printed(rebuilt)
        with pytest.raises(StructuredDataError) as refused:
            PredictiveQuery(THROUGH_OFFERS, rebuilt).labels(
                10, anchor_time=ANCHOR
            )
    assert refused.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
def test_a_copied_or_pickled_schema_keeps_the_link_of_two_columns(tmp_path):
    import copy
    import pickle

    schema, _ = described('frames', tmp_path)
    for kept in (
        copy.copy(schema),
        copy.deepcopy(schema),
        pickle.loads(pickle.dumps(schema)),
    ):
        assert list(kept.relationships) == list(schema.relationships)
        assert COMPOSITE_LINK in links_printed(kept)
        assert_labels_match(THROUGH_OFFERS, kept)


# --- labels through a table keyed by two columns ---------------------------


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize(
    'query',
    [
        pytest.param(
            THROUGH_OFFERS,
            id='lines through offers',
            marks=pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS),
        ),
        pytest.param(OFFERS_PER_PRODUCT, id='offers per product'),
    ],
)
def test_labels_through_a_table_keyed_by_two_columns(route, query, tmp_path):
    schema, _ = described(route, tmp_path)
    assert_labels_match(query, schema)


# --- a link to one column of a key of two ----------------------------------


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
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
    assert list(schema.relationships) == [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS]
    assert COMPOSITE_LINK in links_printed(schema)
    assert_no_hidden_name(schema, said)
    assert_labels_match(THROUGH_OFFERS, schema)


@pytest.mark.xfail(strict=True, reason=NOT_A_KEY)
def test_a_link_to_one_column_of_the_key_without_the_other_is_a_value():
    """`visits` holds an offer id and no product, so its link to
    `offers.offer_id` goes through the table of the offer ids' values, as a
    link to any column that is not a key does, with its warning."""
    tables = {**frames(), 'visits': visits()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = Schema.from_data(
            tables,
            primary_keys={**KEYS, 'visits': 'visit_id'},
            time_columns={**TIMES, 'visits': 'seen'},
            relationships=[
                Relationship('visits', 'offer_id', 'offers', 'offer_id'),
                Relationship('lines', 'offer_id', 'offers', 'offer_id'),
                OFFERS_TO_PRODUCTS,
                OFFERS_TO_SELLERS,
            ],
        )
        PredictiveQuery(VISITS_PER_OFFER, schema).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    said = [str(w.message) for w in caught]
    labels = context_labels(VISITS_PER_OFFER, schema)
    assert any('visits.offer_id' in text for text in said), said
    assert_no_hidden_name(schema, said)
    assert len(labels)
    assert labels.label.tolist() == expected(labels, VISITS_PER_OFFER)
    assert labels.label.any()


# --- FOR EACH one column of a key of two -----------------------------------


@pytest.mark.parametrize('route', ROUTES)
def test_for_each_one_column_of_the_key_predicts_per_value(route, tmp_path):
    """`FOR EACH offers.offer_id` names one column of the key: one
    prediction per distinct offer id, each counting the lines of every
    offer holding it."""
    schema, _ = described(route, tmp_path)
    labels = context_labels(FOR_EACH_OFFER, schema)
    assert set(labels.entity) <= set(range(OFFER_IDS))
    assert len(set(labels.entity)) > 1
    assert labels.label.tolist() == expected(labels, FOR_EACH_OFFER)
    assert labels.label.any()


# --- every part of a key folds exactly -------------------------------------

#: A second key column of each type, with the values each product takes.
PARTS = {
    'float': ('DOUBLE', [0.1, 1.5, 2.25, -3.0]),
    'date': (
        'DATE',
        [pd.Timestamp(f'2023-0{q + 1}-1{q}').date() for q in range(4)],
    ),
    'timestamp': (
        'TIMESTAMP',
        [
            pd.Timestamp(f'2023-0{q + 1}-1{q} 0{q}:3{q}:1{q}.12345{q}')
            for q in range(4)
        ],
    ),
    'decimal': (
        'DECIMAL(10, 2)',
        [
            __import__('decimal').Decimal(v)
            for v in ('0.10', '1.50', '2.25', '-3.00')
        ],
    ),
}


def typed_frames(kind: str) -> dict[str, pd.DataFrame]:
    """The fixture with `product_id` replaced, in `offers` and `lines`,
    by `part`, a column of `kind` holding each product's value of it."""
    values = PARTS[kind][1]
    tables = frames()
    del tables['products']
    for name in ('offers', 'lines'):
        frame = tables[name]
        frame.insert(1, 'part', [values[q] for q in frame['product_id']])
        tables[name] = frame.drop(columns=['product_id'])
    return tables


def typed_source(kind: str, tmp_path: Path) -> DuckDBSource:
    sql = PARTS[kind][0]
    connection = duckdb.connect(str(tmp_path / f'{kind}.duckdb'))
    ddl = (
        DDL[1],
        f'CREATE TABLE offers (offer_id BIGINT, part {sql}, seller_id BIGINT, '
        'price DOUBLE, listed TIMESTAMP, PRIMARY KEY (offer_id, part), '
        'FOREIGN KEY (seller_id) REFERENCES sellers (seller_id))',
        f'CREATE TABLE lines (line_id BIGINT PRIMARY KEY, offer_id BIGINT, '
        f'part {sql}, qty BIGINT, sold TIMESTAMP, '
        'FOREIGN KEY (offer_id, part) REFERENCES offers (offer_id, part))',
    )
    for statement in ddl:
        connection.execute(statement)
    for name, frame in typed_frames(kind).items():
        connection.register('frame', pa.Table.from_pandas(frame))
        connection.execute(f'INSERT INTO {name} BY NAME SELECT * FROM frame')
        connection.unregister('frame')
    return DuckDBSource(connection)


def typed_expected(labels: pd.DataFrame, kind: str) -> list[float]:
    tables = typed_frames(kind)
    rows = tables['lines'].merge(
        tables['offers'], on=['offer_id', 'part'], suffixes=('', '_offer')
    )
    answers = []
    for entity, anchor in zip(labels.entity, labels.anchor, strict=True):
        hits = rows[
            (rows['seller_id'] == entity)
            & (rows['sold'] > anchor)
            & (rows['sold'] <= anchor + WINDOW)
            & (rows['listed'] <= anchor + WINDOW)
        ]
        answers.append(float(len(hits)))
    return answers


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
@pytest.mark.parametrize('route', ['duckdb', 'frames'])
@pytest.mark.parametrize('kind', sorted(PARTS))
def test_every_part_of_a_key_folds_exactly(route, kind, tmp_path):
    """A float, a date, a timestamp or a decimal with a fraction as one
    part of the key: the key is kept, and lines reach their offers."""
    keys = {'sellers': 'seller_id', 'offers': ['offer_id', 'part']}
    keys['lines'] = 'line_id'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if route == 'frames':
            schema = Schema.from_data(
                typed_frames(kind), primary_keys=keys, time_columns=TIMES
            )
        else:
            schema = Schema.from_source(
                typed_source(kind, tmp_path), time_columns=TIMES
            )
    said = [str(w.message) for w in caught]
    assert schema['offers'].primary_key == ('offer_id', 'part'), said
    assert 'lines (offer_id, part) -> offers (offer_id, part)' in links_printed(
        schema
    ), said
    labels = context_labels(THROUGH_OFFERS, schema)
    assert len(labels)
    assert labels.label.tolist() == typed_expected(labels, kind)
    assert labels.label.any()


@pytest.mark.parametrize('route', ['duckdb', 'sqlite'])
def test_a_declared_key_with_a_float_is_kept(route, tmp_path):
    """A float among a key's columns folds by its value, as any key part
    does: the key is kept, never dropped."""
    build = {'duckdb': duckdb.connect, 'sqlite': sqlite3.connect}[route]
    path = tmp_path / f'float.{route}'
    connection = build(str(path))
    connection.execute(
        'CREATE TABLE offers (offer_id BIGINT, price REAL, '
        'PRIMARY KEY (offer_id, price))'
    )
    connection.execute('INSERT INTO offers VALUES (1, 1.5), (1, 2.5), (2, 1.5)')
    connection.commit()
    connection.close()
    if route == 'duckdb':
        source: Any = DuckDBSource(duckdb.connect(str(path)))
    else:
        dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
        source = SQLiteSource(dbapi.connect(str(path)))
    schema = Schema.from_source(source)
    assert schema['offers'].primary_key == ('offer_id', 'price')


# --- the time column as one part of the key --------------------------------


def snapshots() -> dict[str, pd.DataFrame]:
    """Accounts in regions, one snapshot of each account every 20 days, and
    events naming the snapshot they belong to by account and day."""
    days = [-60, -40, -20, 0, 20, 40]
    accounts = 6
    snaps = pd.DataFrame(
        [
            (a, _days(d), (a + i) % 3, float(a * 10 + i))
            for a in range(accounts)
            for i, d in enumerate(days)
        ],
        columns=['account_id', 'snapshot_date', 'region_id', 'balance'],
    )
    events = pd.DataFrame(
        {
            'event_id': range(48),
            'account_id': [i % accounts for i in range(48)],
            'snapshot_date': [
                _days(days[(i // accounts) % len(days)]) for i in range(48)
            ],
        }
    )
    events['ts'] = events['snapshot_date'] + pd.Timedelta(days=3)
    regions = pd.DataFrame({'region_id': range(3), 'name': ['a', 'b', 'c']})
    return {'regions': regions, 'snapshots': snaps, 'events': events}


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
def test_the_time_column_can_be_one_part_of_the_key():
    """`snapshots` is keyed by `(account_id, snapshot_date)`, whose second
    column is also its time column: it orders the rows as ever, and events
    reach the snapshot they name."""
    query = 'PREDICT COUNT(events.*, 0, 30, days) FOR EACH regions.region_id'
    tables = snapshots()
    schema = Schema.from_data(
        tables,
        primary_keys={
            'regions': 'region_id',
            'snapshots': ['account_id', 'snapshot_date'],
            'events': 'event_id',
        },
        time_columns={'snapshots': 'snapshot_date', 'events': 'ts'},
    )
    assert schema['snapshots'].primary_key == ('account_id', 'snapshot_date')
    assert schema['snapshots'].time_column == 'snapshot_date'
    assert (
        'events (account_id, snapshot_date) -> '
        'snapshots (account_id, snapshot_date)' in links_printed(schema)
    )
    labels = context_labels(query, schema)
    rows = tables['events'].merge(
        tables['snapshots'], on=['account_id', 'snapshot_date']
    )
    want = [
        float(
            (
                (rows['region_id'] == entity)
                & (rows['ts'] > anchor)
                & (rows['ts'] <= anchor + WINDOW)
            ).sum()
        )
        for entity, anchor in zip(labels.entity, labels.anchor, strict=True)
    ]
    assert len(labels)
    assert labels.label.tolist() == want
    assert any(want)


# --- a window read through a key of several columns, on stored text --------


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
def test_a_window_through_a_key_of_two_columns_reads_stored_text_times_as_times(
    tmp_path,
):
    """SQLite compares a window's bound with the time column's stored text,
    so the bound is spelled as the column stores it. Read through a key of
    several columns, the bound keeps that spelling: a line stamped at the
    anchor, stored as `...T00:00:00Z`, is in the history as it is in DuckDB's
    and as it is through a key of one column."""
    dbapi = pytest.importorskip('adbc_driver_sqlite.dbapi')
    ddl = (
        'CREATE TABLE sellers (seller_id INTEGER PRIMARY KEY, region TEXT)',
        'CREATE TABLE offers (offer_id INTEGER NOT NULL, product_id INTEGER NOT NULL, '
        'seller_id INTEGER REFERENCES sellers (seller_id), price REAL, '
        'PRIMARY KEY (offer_id, product_id))',
        'CREATE TABLE lines (line_id INTEGER PRIMARY KEY, offer_id INTEGER, '
        'product_id INTEGER, qty INTEGER, sold TIMESTAMP, '
        'FOREIGN KEY (offer_id, product_id) REFERENCES offers (offer_id, product_id))',
        "INSERT INTO sellers VALUES (1, 'a'), (2, 'b')",
        'INSERT INTO offers VALUES (1, 1, 1, 1.0), (1, 2, 2, 2.0)',
    )
    days = ['2025-03-01', '2025-03-01', '2025-02-01', '2025-01-01']
    query = 'PREDICT COUNT(lines.*, 0, 30, days) FOR EACH sellers.seller_id'

    def history(schema: Schema) -> list[str]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            request = PredictiveQuery(
                query, schema, **own_clock(query, schema)
            ).materialize(
                indices=[1, 2],
                model=KumoRelational(),
                anchor_time=pd.Timestamp('2025-03-01'),
            )
        table = request.payloads[0]['predict']['related_tables']['lines']
        at = table['columns'].index('sold')
        return sorted(str(row[at])[:10] for row in table['rows'])

    path = tmp_path / 'stored.sqlite'
    with sqlite3.connect(path) as connection:
        for statement in ddl:
            connection.execute(statement)
        connection.executemany(
            'INSERT INTO lines VALUES (?, ?, ?, ?, ?)',
            [
                (i + 1, 1, 1 + i % 2, 1, f'{day}T00:00:00Z')
                for i, day in enumerate(days)
            ],
        )
    stored = history(Schema.from_source(SQLiteSource(dbapi.connect(str(path)))))
    duck = duckdb.connect(str(tmp_path / 'times.duckdb'))
    for statement in ddl:
        duck.execute(statement)
    duck.executemany(
        'INSERT INTO lines VALUES (?, ?, ?, ?, ?)',
        [(i + 1, 1, 1 + i % 2, 1, day) for i, day in enumerate(days)],
    )
    assert (
        stored
        == history(Schema.from_source(DuckDBSource(duck)))
        == sorted(days)
    )


@pytest.mark.parametrize('column', ['a', 'b'])
def test_a_tabular_question_reads_a_composite_key_as_one(column: str) -> None:
    r"""A tabular request over a table keyed by several columns resolves
    its query against the key folded into one column, as the query was
    validated, not against the key's first column: a query naming one part
    of the key as its entity is refused alike for every part."""
    from sdm_client.models import KumoTabular

    frame = pd.DataFrame(
        {'a': [1, 1, 2, 2], 'b': [1, 2, 1, 2], 'y': [1.0, 2.0, 3.0, 4.0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data({'t': frame})
    schema['t'].primary_key = ['a', 'b']
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(f'PREDICT t.y FOR EACH t.{column}', schema).materialize(
            indices=[1], model=KumoTabular()
        )
    assert f"for a single 'values of t.{column}'" in str(refused.value)


def test_a_column_named_as_a_folded_key_is_refused_not_read_as_the_key() -> (
    None
):
    """A source column named as the hidden column a key of several columns
    is folded into was taken for that column: the request keyed the table
    by the caller's own values, and the key's columns were never read. Every
    name starting with the core's reserved prefix is now refused, as any
    other such column is, as the schema enters the core: here, as it is
    built from the frames."""
    hidden = '__kumo_key_61_62'
    items = pd.DataFrame(
        {
            'a': [1, 1, 2],
            'b': [10, 20, 10],
            hidden: ['mine-1', 'mine-2', 'mine-3'],
            'price': [5.0, 6.0, 7.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(StructuredDataError) as refused:
            Schema.from_data(
                {'items': items}, primary_keys={'items': ['a', 'b']}
            )
    message = str(refused.value)
    assert f'items.{hidden}' in message
    assert 'uses a name reserved' in message


def _held_with_a_folded_keys_name(hidden: str) -> Schema:
    """A schema keyed by ``(a, b)`` whose column ``mine`` the caller renamed,
    once built, to ``hidden``: past the check made as it was built."""
    items = pd.DataFrame(
        {
            'a': [1, 1, 2, 2],
            'b': [10, 20, 10, 20],
            'mine': ['w', 'x', 'y', 'z'],
            'price': [5.0, 6.0, 7.0, 8.0],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'items': items}, primary_keys={'items': ['a', 'b']}
        )
    columns = schema.tables['items'].columns
    mine = columns.pop('mine')
    columns[hidden] = type(mine)(hidden, dtype=mine.dtype, stype=mine.stype)
    return schema


def test_validating_a_query_refuses_a_column_named_as_a_folded_key() -> None:
    """The query's validation reads the schema as the host holds it, and
    refuses the name there, before anything else is read of it."""
    from sdm_client._rust import s0
    from sdm_client._rust.spec import held_schema

    hidden = '__kumo_key_61_62'
    schema = _held_with_a_folded_keys_name(hidden)
    with pytest.raises(StructuredDataError) as refused:
        s0.validate(
            'PREDICT items.price FOR EACH items.a',
            held_schema(schema),
            'RELATIONAL',
        )
    assert f'items.{hidden}' in str(refused.value)
    assert 'uses a name reserved' in str(refused.value)


@pytest.mark.parametrize('model', ['tabular', 'relational'])
def test_every_route_refuses_a_column_named_as_a_folded_key(model: str) -> None:
    """A tabular question read the column as the key's hidden one, keying
    the table by the caller's values; both models now refuse it."""
    from sdm_client.models import KumoRelational, KumoTabular

    hidden = '__kumo_key_61_62'
    schema = _held_with_a_folded_keys_name(hidden)
    chosen = KumoTabular() if model == 'tabular' else KumoRelational()
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(
            'PREDICT items.price FOR EACH items.a', schema
        ).materialize(indices=[1], model=chosen)
    assert f'items.{hidden}' in str(refused.value)
    assert 'uses a name reserved' in str(refused.value)
