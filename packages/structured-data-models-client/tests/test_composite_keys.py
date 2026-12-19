# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key of several columns, as the database or source declares it.

`offers` is keyed by `(offer_id, product_id)`, and each line points at one
offer by both columns together. The client keeps the key the catalog
declares, reads the foreign key of two columns as a link, and folds both of
its ends into one hidden column inside the core only. A query along that
link alone has the answer a direct computation gives, on every route:
DuckDB, SQLite, frames in memory and a caller's own source. A count of
lines per seller crosses it and one more link, the one route between them,
and follows that route as if it were written.

`schema.relationships` lists the link of two columns as its column pairs,
beside the links of one column, and never holds a hidden name; the schema
prints the link by its real columns. Copying preserves it; rebuilding from
explicit tables and relationships does not infer more links.

No link of two columns is found by names: the catalog declares it, or the
caller gives its column pairs, and relationships given replace the
catalog's. A link of one column to one column of the key is refused unless
that column is declared unique.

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
LINES_TO_OFFERS = Relationship(
    'lines', {'offer_id': 'offer_id', 'product_id': 'product_id'}, 'offers'
)
#: A link of `lines.offer_id` alone, one column of the key, and the
#: relationships naming it beside the links of one column.
TO_OFFER_ID = Relationship('lines', 'offer_id', 'offers', 'offer_id')
TO_ONE_COLUMN = [TO_OFFER_ID, OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS]

KEYS: dict[str, Any] = {
    'products': 'product_id',
    'sellers': 'seller_id',
    'offers': KEY,
    'lines': 'line_id',
}
TIMES = {'offers': 'listed', 'lines': 'sold'}

# Lines reach a seller only through the offer their two columns name.
THROUGH_OFFERS = (
    'PREDICT COUNT(lines.*, 0, 30, days) FOR EACH sellers.seller_id'
)
#: `THROUGH_OFFERS` with the path of its one route written.
THROUGH_OFFERS_WRITTEN = (
    'PREDICT COUNT(offers.seller_id -> offers.(offer_id, product_id) -> '
    'lines.(offer_id, product_id) -> lines.*, 0, 30, days) '
    'FOR EACH sellers.seller_id'
)
OFFERS_PER_PRODUCT = (
    'PREDICT SUM(offers.price, 0, 30, days) FOR EACH products.product_id'
)
FOR_EACH_OFFER = 'PREDICT COUNT(lines.*, 0, 30, days) FOR EACH offers.offer_id'
#: The refusal of a count no route reaches.
MISSING = 'PQL_JOIN_MISSING_FOREIGN_KEY'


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
            return [
                ('primary', [keyed] if isinstance(keyed, str) else list(keyed))
            ]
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
    A source is given only the time columns: the keys and links are its
    catalog's. Frames are given the keys and every link, the link of two
    columns as its column pairs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if route == 'frames':
            schema = Schema.from_data(
                frames(),
                primary_keys=KEYS,
                time_columns=TIMES,
                relationships=[
                    OFFERS_TO_PRODUCTS,
                    OFFERS_TO_SELLERS,
                    LINES_TO_OFFERS,
                ],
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
    """Each context row's label, computed directly: a line counts toward
    the offer id, or the seller, of the offer its two columns name, at its
    own time; an offer toward its own product."""
    if query == FOR_EACH_OFFER:
        rows = lines().merge(offers(), on=list(KEY), suffixes=('', '_offer'))
        rows = rows.assign(
            value=1.0, time=rows['sold'], entity=rows['offer_id']
        )
    elif query == THROUGH_OFFERS:
        rows = lines().merge(offers(), on=list(KEY))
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


def refused(query: str, schema: Schema) -> str:
    """The code `query`'s labels are refused with."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(StructuredDataError) as refusal:
            PredictiveQuery(query, schema).labels(10, anchor_time=ANCHOR)
    return refusal.value.details['reason']


def assert_labels_match(query: str, schema: Schema) -> None:
    labels = context_labels(query, schema)
    assert len(labels), 'no context rows'
    want = expected(labels, query)
    assert labels.label.tolist() == want, labels
    # Something was reached, or the comparison above proves nothing.
    assert any(want)


def assert_follows_the_one_route(
    schema: Schema, written: str = THROUGH_OFFERS_WRITTEN
) -> None:
    """Lines counted per seller with no path written label as `written`,
    the path of their one route, does, and as computed directly."""
    labels = context_labels(THROUGH_OFFERS, schema)
    pd.testing.assert_frame_equal(labels, context_labels(written, schema))
    assert len(labels), 'no context rows'
    assert labels.label.tolist() == expected(labels, THROUGH_OFFERS), labels
    # Something was reached, or the comparisons above prove nothing.
    assert labels.label.any()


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
def test_a_foreign_key_of_two_columns_is_listed_as_its_column_pairs(
    route, tmp_path
):
    """The link of two columns is listed among the relationships as its
    column pairs, beside the links of one column, and printed by its real
    columns. A catalog's link is named in the one warning building the
    schema gives; a link the caller gives as pairs is named in none.

    Assumptions:
    - Frames are given the link as pairs; every source's catalog declares
      it.
    """
    schema, said = described(route, tmp_path)
    links = list(schema.relationships)
    # Only the declared links of one column: `lines.product_id` is part of
    # the link of two columns, so no name guesses a link of its own to
    # products.
    assert sorted(links, key=str) == sorted(
        [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS, LINES_TO_OFFERS], key=str
    ), links
    assert COMPOSITE_LINK in links_printed(schema)
    if route == 'frames':
        assert said == [], said
    else:
        assert len(said) == 1, said
        assert COMPOSITE_LINK in said[0], said
    assert_no_hidden_name(schema, said)


def given_to(route: str, tmp_path: Path, links: list[Relationship]) -> Schema:
    """The schema of `route`'s source, given `links` as its relationships."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(
            SOURCES[route](tmp_path), time_columns=TIMES, relationships=links
        )


@pytest.mark.parametrize('route', ['duckdb', 'sqlite', 'custom'])
def test_relationships_given_replace_the_declared_link_of_two_columns(
    route, tmp_path
):
    """Relationships given replace the source's declared links, the link
    of two columns too: given links of one column only, it is not listed,
    and a count of lines per seller, which only it reaches, is refused.

    Assumptions:
    - The source's catalog declares the link of two columns.
    """
    given = [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS]
    schema = given_to(route, tmp_path, given)
    assert schema['offers'].primary_key == KEY
    assert list(schema.relationships) == given
    assert COMPOSITE_LINK not in links_printed(schema)
    assert refused(THROUGH_OFFERS, schema) == MISSING


@pytest.mark.parametrize('route', ['duckdb', 'sqlite', 'custom'])
def test_relationships_given_with_the_pairs_keep_the_link_of_two_columns(
    route, tmp_path
):
    """Relationships given with the link of two columns as its column
    pairs keep it. A count of lines per seller follows it and one more
    link, its one route, as written.

    Assumptions:
    - The source's catalog declares the link of two columns too.
    """
    schema = given_to(
        route,
        tmp_path,
        [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS, LINES_TO_OFFERS],
    )
    assert COMPOSITE_LINK in links_printed(schema)
    assert_follows_the_one_route(schema)


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('keep_links', [False, True])
def test_a_rebuilt_schema_uses_only_its_declared_relationships(
    route, tmp_path, keep_links
):
    """A schema rebuilt from its listed relationships has the same links,
    the link of two columns among them; rebuilt from none, it has none.

    Assumptions:
    - The schema lists the link of two columns as its column pairs.
    - A count of lines per seller crosses that link and one more: rebuilt
      with them, it follows that one route as written; rebuilt from none,
      no route reaches the lines, and it is refused.
    """
    schema, _ = described(route, tmp_path)
    links = list(schema.relationships) if keep_links else []
    rebuilt = Schema(schema.tables, links, source=schema.source)
    assert list(rebuilt.relationships) == links
    assert (COMPOSITE_LINK in links_printed(rebuilt)) == keep_links
    if keep_links:
        assert_follows_the_one_route(rebuilt)
    else:
        assert refused(THROUGH_OFFERS, rebuilt) == MISSING


def test_a_copied_or_pickled_schema_keeps_the_link_of_two_columns(tmp_path):
    """A copy keeps the link of two columns; a count of lines per seller
    follows it and one more link, its one route, on each copy alike, as
    written.

    Assumptions:
    - The frames are given the link of two columns as its column pairs.
    """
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
        assert_follows_the_one_route(kept)


# --- a link of two columns is declared, never found by names ---------------


def pairs_listed(schema: Schema) -> list[Relationship]:
    """The links of several columns `schema` lists."""
    return [
        r for r in schema.relationships if not isinstance(r.source_column, str)
    ]


@pytest.mark.parametrize('route', ROUTES)
def test_a_link_of_two_columns_is_recorded_as_declared(route, tmp_path):
    """The link of two columns reports its origin as declared, whether the
    caller gives it or the catalog declares it.

    Assumptions:
    - Frames are given the link as pairs; every source's catalog declares
      it.
    """
    schema, _ = described(route, tmp_path)
    origins = {each.relationship: each.origin for each in schema.link_origins}
    assert origins[LINES_TO_OFFERS] == 'declared'


def test_inferring_links_finds_no_link_of_two_columns_by_names():
    """`infer_links` links `lines` to `offers` by no names, though `lines`
    holds both columns of the key of `offers`.

    Assumptions:
    - The frames are given no relationship.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            frames(), primary_keys=KEYS, time_columns=TIMES, relationships=[]
        ).infer_links()
    assert pairs_listed(schema) == []
    assert COMPOSITE_LINK not in links_printed(schema)


@pytest.mark.parametrize('route', ['duckdb', 'sqlite', 'custom', 'constraints'])
def test_inferring_links_takes_the_link_of_two_columns_the_catalog_declares(
    route, tmp_path
):
    """`infer_links` takes the link of two columns the source's catalog
    declares, recorded as declared. No name links `lines.product_id`, a
    column of that link, to `products` alone.

    Assumptions:
    - The schema is given no relationship.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = given_to(route, tmp_path, []).infer_links()
    assert pairs_listed(schema) == [LINES_TO_OFFERS]
    origins = {each.relationship: each.origin for each in schema.link_origins}
    assert origins[LINES_TO_OFFERS] == 'declared'
    assert not [
        r
        for r in schema.relationships
        if (r.source_table, r.source_column) == ('lines', 'product_id')
    ], schema.relationships


def test_setting_a_key_of_two_columns_finds_no_link_by_names():
    """Setting the key of two columns of `offers` links no table to it by
    the names of its columns, though `lines` holds both.

    Assumptions:
    - `offers` has no key, and no relationship points at it.
    """
    keys = {table: key for table, key in KEYS.items() if table != 'offers'}
    given = [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            frames(), primary_keys=keys, time_columns=TIMES, relationships=given
        )
        assert schema['offers'].primary_key is None
        schema['offers'].primary_key = KEY
    assert list(schema.relationships) == given
    assert COMPOSITE_LINK not in links_printed(schema)


def keyed_by_offer_id() -> Schema:
    """`offers` keyed by `offer_id`, each held once, and given
    `TO_ONE_COLUMN`."""
    tables = frames()
    tables['offers'] = tables['offers'].drop_duplicates('offer_id')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            tables,
            primary_keys={**KEYS, 'offers': 'offer_id'},
            time_columns=TIMES,
            relationships=TO_ONE_COLUMN,
        )


def test_a_key_of_two_columns_under_a_link_to_one_of_them_is_refused():
    """Setting the key of two columns while a link of one column points
    at one of them is refused, and the schema stays as it was.

    Assumptions:
    - `TO_OFFER_ID` points at `offer_id`, the key set now.
    """
    schema = keyed_by_offer_id()
    with pytest.raises(StructuredDataError) as refusal:
        schema['offers'].primary_key = KEY
    assert refusal.value.details['reason'] == 'composite_key'
    assert schema['offers'].primary_key == 'offer_id'
    assert list(schema.relationships) == TO_ONE_COLUMN


def test_a_key_of_two_columns_set_without_the_link_takes_it_as_pairs():
    """With the link of one column left out first, the key of two columns
    is set, and the link is then given as its column pairs.

    Assumptions:
    - `TO_OFFER_ID` points at `offer_id` until it is left out.
    """
    schema = keyed_by_offer_id()
    schema.relationships = [OFFERS_TO_PRODUCTS, OFFERS_TO_SELLERS]
    schema['offers'].primary_key = KEY
    schema.relationships.append(LINES_TO_OFFERS)
    assert schema['offers'].primary_key == KEY
    assert pairs_listed(schema) == [LINES_TO_OFFERS]
    assert COMPOSITE_LINK in links_printed(schema)


# --- labels through a table keyed by two columns ---------------------------


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize(
    'query', [OFFERS_PER_PRODUCT], ids=['offers per product']
)
def test_labels_through_a_table_keyed_by_two_columns(route, query, tmp_path):
    schema, _ = described(route, tmp_path)
    assert_labels_match(query, schema)


@pytest.mark.parametrize('route', ROUTES)
def test_lines_per_seller_follow_the_one_route_across_the_key_of_two(
    route, tmp_path
):
    """Lines reach a seller across the link of two columns and the link of
    offers to sellers, the one route between them: with no path written,
    they are counted along it as with it written, and as computed directly.

    Assumptions:
    - No foreign key of `lines` points at the sellers' key.
    """
    schema, _ = described(route, tmp_path)
    assert_follows_the_one_route(schema)


# --- a link to one column of a key of two ----------------------------------


def given_one_column(route: str, tmp_path: Path, **options: Any) -> Schema:
    """The schema `route` builds, given `TO_ONE_COLUMN` and `options`."""
    given = dict(
        primary_keys=KEYS,
        time_columns=TIMES,
        relationships=TO_ONE_COLUMN,
        **options,
    )
    if route == 'frames':
        return Schema.from_data(frames(), **given)
    return Schema.from_source(duckdb_source(tmp_path), **given)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_a_link_to_one_column_of_the_key_is_refused_though_both_are_held(
    route, tmp_path
):
    """`lines.offer_id -> offers.offer_id` names one column of a key of
    two. `lines` holds both, yet the link is not read as the whole key:
    the schema is refused, saying to give the link as its pairs.

    Assumptions:
    - No column of `offers` is declared unique.
    """
    with pytest.raises(StructuredDataError) as refusal:
        given_one_column(route, tmp_path)
    assert refusal.value.details['reason'] == 'composite_key'
    assert 'give the relationship as pairs' in str(refusal.value)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_a_link_to_one_column_of_the_key_declared_unique_is_kept(
    route, tmp_path
):
    """Declared unique, `offers.offer_id` keeps the link naming it as a
    link of one column. No link of two columns is read, and none is named
    in a warning.

    Assumptions:
    - `offers.offer_id` repeats: declaring it unique is the caller's word.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = given_one_column(
            route, tmp_path, unique_columns={'offers': ['offer_id']}
        )
    said = [str(w.message) for w in caught]
    assert list(schema.relationships) == TO_ONE_COLUMN
    assert COMPOSITE_LINK not in links_printed(schema)
    assert not [text for text in said if '(offer_id, product_id)' in text]


def test_a_link_to_one_column_of_the_key_is_refused():
    """`visits` holds an offer id and no product, so its link points at
    `offers.offer_id`, one column of the key: the schema is refused when it
    is built, and the refusal says to declare that column unique.

    Assumptions:
    - `lines` links to `offers` by both columns of its key.
    """
    tables = {**frames(), 'visits': visits()}
    with pytest.raises(StructuredDataError) as refusal:
        Schema.from_data(
            tables,
            primary_keys={**KEYS, 'visits': 'visit_id'},
            time_columns={**TIMES, 'visits': 'seen'},
            relationships=[
                Relationship('visits', 'offer_id', 'offers', 'offer_id'),
                LINES_TO_OFFERS,
                OFFERS_TO_PRODUCTS,
                OFFERS_TO_SELLERS,
            ],
        )
    assert refusal.value.details['reason'] == 'composite_key'
    assert 'declare that column unique' in str(refusal.value)


# --- FOR EACH one column of a key of two -----------------------------------


@pytest.mark.parametrize('route', ROUTES)
def test_for_each_one_column_of_the_key_predicts_per_value(route, tmp_path):
    """`FOR EACH offers.offer_id` names one column of the key: one
    prediction per distinct offer id, each counting the lines of every
    offer holding it, by the lines' own time.

    Assumptions:
    - A middle table's time plays no part: line 4, sold March 16, counts
      though its offer (4, 0) is listed April 10, after the window.
    - No semantic type is declared: a column of the key reads as an ID.
    """
    schema, _ = described(route, tmp_path)
    labels = context_labels(FOR_EACH_OFFER, schema)
    assert set(labels.entity) <= set(range(OFFER_IDS))
    assert len(set(labels.entity)) > 1
    assert labels.label.tolist() == expected(labels, FOR_EACH_OFFER)
    assert labels.label.any()


def test_one_column_of_the_key_names_groups_on_frames_as_on_a_source(
    tmp_path,
):
    """On frames, `offers.offer_id`, one column of the key, reads as an ID,
    as on a source: `FOR EACH offers.offer_id` answers with the labels
    DuckDB gives.

    Assumptions:
    - No semantic type is declared on `offers.offer_id`.
    - DuckDB's catalog declares the keys and links the frames are given.
    """
    labels = []
    for route in ('frames', 'duckdb'):
        schema, _ = described(route, tmp_path)
        assert schema['offers']['offer_id'].stype == 'ID', route
        found = context_labels(FOR_EACH_OFFER, schema)
        labels.append(
            found.sort_values(['entity', 'anchor']).reset_index(drop=True)
        )
    assert len(labels[0]), 'no context rows'
    pd.testing.assert_frame_equal(*labels)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
@pytest.mark.parametrize('aggregation', ['SUM', 'AVG'])
def test_a_sum_or_mean_of_a_number_part_of_the_key_is_answered(
    route, aggregation, tmp_path
):
    """`offers.offer_id`, a part of the key stored as whole numbers and in
    no link of one column, is summed and averaged as the numbers it holds,
    as computed directly.

    Assumptions:
    - An offer counts toward its product at its listing time.
    - A product with no offer in the window sums to 0 and is no example
      of an average.
    """
    schema, _ = described(route, tmp_path)
    query = (
        f'PREDICT {aggregation}(offers.offer_id, 0, 30, days) '
        'FOR EACH products.product_id'
    )
    labels = context_labels(query, schema)
    rows = offers()
    want = []
    for entity, anchor in zip(labels.entity, labels.anchor, strict=True):
        held = rows[
            (rows['product_id'] == entity)
            & (rows['listed'] > anchor)
            & (rows['listed'] <= anchor + WINDOW)
        ]['offer_id']
        want.append(
            float(held.sum()) if aggregation == 'SUM' else float(held.mean())
        )
    assert len(labels), 'no context rows'
    assert labels.label.tolist() == want, labels
    assert any(want)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
@pytest.mark.parametrize('column', ['lines.line_id', 'offers.product_id'])
def test_a_sum_of_a_key_or_of_a_linked_part_of_one_is_refused(
    route, column, tmp_path
):
    """A sum of a key of one column, or of a key part that also ends a
    link of one column, is refused as an aggregation of a key.

    Assumptions:
    - `lines.line_id` is the key of `lines`; `offers.product_id`, a part
      of the key of `offers`, also links offers to products.
    """
    schema, _ = described(route, tmp_path)
    query = f'PREDICT SUM({column}, 0, 30, days) FOR EACH sellers.seller_id'
    assert refused(query, schema) == 'PQL_TYPE_AGGREGATION_ON_KEY_COLUMN'


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_a_sum_of_a_text_part_of_the_key_is_refused(route, tmp_path):
    """A sum of a key part stored as text is refused as a sum of what is
    no number.

    Assumptions:
    - `stock` is keyed by `(store, bin)`, `bin` text; `stock.store` links
      to `stores`.
    """
    from generated_sources import opened

    tables = {
        'stores': pd.DataFrame({'store': [1, 2]}),
        'stock': pd.DataFrame(
            {
                'store': [1, 1, 2],
                'bin': ['x', 'y', 'x'],
                'at': pd.to_datetime(
                    ['2024-03-05', '2024-03-06', '2024-03-07']
                ),
            }
        ),
    }
    options: dict[str, Any] = dict(
        primary_keys={'stores': 'store', 'stock': ('store', 'bin')},
        time_columns={'stores': None, 'stock': 'at'},
        relationships=[Relationship('stock', 'store', 'stores', 'store')],
    )
    with opened(route, tables, tmp_path) as db, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        reason = refused(
            'PREDICT SUM(stock.bin, 0, 30, days) FOR EACH stores.store', schema
        )
    assert reason == 'PQL_TYPE_AGGREGATION_NEEDS_NUMERIC'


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


@pytest.mark.parametrize('route', ['duckdb', 'frames'])
@pytest.mark.parametrize('kind', sorted(PARTS))
def test_every_part_of_a_key_is_kept(route, kind, tmp_path):
    """A float, a date, a timestamp or a decimal with a fraction as one
    part of the key: the key and its link are kept. A count of lines per
    seller follows the link and one more, its one route, as written.

    Assumptions:
    - Each product's `part` is its own, so the lines reach the offers they
      reach by `product_id`, and count as in the untyped fixture.
    """
    keys = {'sellers': 'seller_id', 'offers': ('offer_id', 'part')}
    keys['lines'] = 'line_id'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if route == 'frames':
            schema = Schema.from_data(
                typed_frames(kind),
                primary_keys=keys,
                time_columns=TIMES,
                relationships=[
                    OFFERS_TO_SELLERS,
                    Relationship(
                        'lines',
                        {'offer_id': 'offer_id', 'part': 'part'},
                        'offers',
                    ),
                ],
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
    assert_follows_the_one_route(
        schema, THROUGH_OFFERS_WRITTEN.replace('product_id', 'part')
    )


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


def test_the_time_column_can_be_one_part_of_the_key():
    """`snapshots` is keyed by `(account_id, snapshot_date)`, whose second
    column is also its time column: it orders the rows as ever, and events
    link to the snapshot they name. A count of events per region follows
    that link and one more, its one route, as written, and as counted
    directly.

    Assumptions:
    - Events count at their own time; a snapshot's time plays no part.
    """
    query = 'PREDICT COUNT(events.*, 0, 30, days) FOR EACH regions.region_id'
    written = (
        'PREDICT COUNT(snapshots.region_id -> '
        'snapshots.(account_id, snapshot_date) -> '
        'events.(account_id, snapshot_date) -> events.*, 0, 30, days) '
        'FOR EACH regions.region_id'
    )
    tables = snapshots()
    schema = Schema.from_data(
        tables,
        primary_keys={
            'regions': 'region_id',
            'snapshots': ('account_id', 'snapshot_date'),
            'events': 'event_id',
        },
        time_columns={'snapshots': 'snapshot_date', 'events': 'ts'},
        relationships=[
            Relationship('snapshots', 'region_id', 'regions', 'region_id'),
            Relationship(
                'events',
                {'account_id': 'account_id', 'snapshot_date': 'snapshot_date'},
                'snapshots',
            ),
        ],
    )
    assert schema['snapshots'].primary_key == ('account_id', 'snapshot_date')
    assert schema['snapshots'].time_column == 'snapshot_date'
    assert (
        'events (account_id, snapshot_date) -> '
        'snapshots (account_id, snapshot_date)' in links_printed(schema)
    )
    labels = context_labels(query, schema)
    pd.testing.assert_frame_equal(labels, context_labels(written, schema))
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


def test_a_count_through_a_key_of_two_columns_is_alike_on_both_databases(
    tmp_path,
):
    """A count of lines per seller follows the link of two columns and one
    more, its one route: alike on SQLite, which stores its times as text,
    and on DuckDB, as written, and as counted by hand.

    Assumptions:
    - Line 3, of seller 1, is sold February 1: on the window's upper bound
      at January 2, so counted; on its lower bound at February 1, so not.
    - Lines 1 and 2, of sellers 1 and 2, are sold March 1; line 4, of
      seller 2, January 1, before both windows.
    """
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
    # Each seller's lines in the 30 days after each anchor.
    by_hand = {
        pd.Timestamp('2025-01-02'): {1: 1.0, 2: 0.0},
        pd.Timestamp('2025-02-01'): {1: 1.0, 2: 1.0},
    }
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
    duck = duckdb.connect(str(tmp_path / 'times.duckdb'))
    for statement in ddl:
        duck.execute(statement)
    duck.executemany(
        'INSERT INTO lines VALUES (?, ?, ?, ?, ?)',
        [(i + 1, 1, 1 + i % 2, 1, day) for i, day in enumerate(days)],
    )
    for source in (SQLiteSource(dbapi.connect(str(path))), DuckDBSource(duck)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = Schema.from_source(source)
            for anchor, want in by_hand.items():
                for query in (THROUGH_OFFERS, THROUGH_OFFERS_WRITTEN):
                    got = PredictiveQuery(query, schema).labels(
                        10, anchor_time=anchor
                    )
                    labels = dict(zip(got.ENTITY, got.TARGET, strict=True))
                    assert labels == want, (query, anchor)


@pytest.mark.parametrize('column', ['a', 'b'])
def test_a_tabular_question_reads_a_composite_key_as_one(column: str) -> None:
    r"""A tabular request over a table keyed by several columns resolves
    its query against the key folded into one column, as the query was
    validated, not against the key's first column: a query naming one part
    of the key as its entity is refused alike for every part, its target a
    column that is not aggregated for the groups the part names."""
    from sdm_client.models import KumoTabular

    frame = pd.DataFrame(
        {'a': [1, 1, 2, 2], 'b': [1, 2, 1, 2], 'y': [1.0, 2.0, 3.0, 4.0]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data({'t': frame})
    schema['t'].primary_key = ('a', 'b')
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(f'PREDICT t.y FOR EACH t.{column}', schema).materialize(
            indices=[1], model=KumoTabular()
        )
    assert "'t.y' is a column, not an aggregation" in str(refused.value)
    assert f'FOR EACH t.{column} predicts' in str(refused.value)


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
                {'items': items}, primary_keys={'items': ('a', 'b')}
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
            {'items': items}, primary_keys={'items': ('a', 'b')}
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
