# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A relationship may point at a column declared unique, as at the key.

A run over such a link joins on the column. A sale whose code is empty or
names no product counts for nobody and is reported; a code two products
share stops the run.
"""

import copy
import pickle
import warnings
from contextlib import contextmanager, nullcontext

import duckdb
import pandas as pd
import pytest
from customer_journeys import SOURCES as EVERY_SOURCE
from customer_journeys import PartialPartnerSource
from generated_sources import arrow, opened

from sdm_client import (
    DuckDBSource,
    PredictiveQuery,
    RelationalTask,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client.core.warnings import SDMWarning
from sdm_client.provider import Scan

#: A sale's product, by its code: not the key of `Products`.
LINK = Relationship('Sales', 'ProductCode', 'Products', 'ProductCode')
UNIQUE = {'Products': ['ProductCode']}
KEYS = {'Products': 'ProductKey', 'Sales': 'SaleKey'}
TIMES = {'Sales': 'OrderDate'}
SOURCES = ['frames', 'duckdb', 'partial']
QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Products.ProductKey'
ANCHOR = pd.Timestamp('2024-04-01')
#: Each product's sum at `ANCHOR`. Sale `r` names code `r % 30` and spends
#: `[2, 3, 5, 7, 11, 13][r % 6]`; the window (2024-04-01, 2024-05-01]
#: holds sales 90 to 149, so code `i` has two of them, 90 + i and 120 + i,
#: each spending `[2, 3, 5, 7, 11, 13][i % 6]`.
EXPECTED = {
    100 + i: 2 * [2.0, 3.0, 5.0, 7.0, 11.0, 13.0][i % 6] for i in range(30)
}


def shop() -> dict[str, pd.DataFrame]:
    """30 products, each with its own code, even ones red; six sales of
    each code, 30 a day on six days."""
    return {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(100, 130),
                'ProductCode': pd.Series(range(30), dtype='Int64'),
                'Sku': [f's{i}' for i in range(30)],
                'Color': ['red', 'blue'] * 15,
            }
        ),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(180),
                'ProductKey': list(range(100, 130)) * 6,
                'ProductCode': pd.Series(list(range(30)) * 6, dtype='Int64'),
                'Amount': [2.0, 3.0, 5.0, 7.0, 11.0, 13.0] * 30,
                'OrderDate': pd.to_datetime(
                    [
                        '2024-01-01',
                        '2024-03-01',
                        '2024-04-01',
                        '2024-04-02',
                        '2024-05-01',
                        '2024-05-02',
                    ]
                ).repeat(30),
            }
        ),
    }


def report(missing: int, unmatched: int) -> str:
    """The words reporting sales that reach no product: `missing` with no
    code, `unmatched` naming no product."""
    return {
        (1, 0): 'Sales.ProductCode: 1 row has no value.',
        (0, 1): (
            'Sales.ProductCode: 1 row matches no row of Products.ProductCode.'
        ),
    }[missing, unmatched]


def unlinked(caught) -> list[str]:
    """The reports among the warnings `caught` that count the sales."""
    return [
        str(w.message)
        for w in caught
        if str(w.message).startswith('[UNLINKED_ROWS]')
        and 'not counted' not in str(w.message)
    ]


def ours(caught) -> list[str]:
    """The words of this library's own warnings among `caught`, sorted."""
    return sorted(
        str(w.message) for w in caught if issubclass(w.category, SDMWarning)
    )


def labelled(schema, query=QUERY):
    """Each product's label at `ANCHOR`, and the reports the run gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        frame = PredictiveQuery(query, schema).labels(1000, anchor_time=ANCHOR)
    labels = {int(row.ENTITY): float(row.TARGET) for row in frame.itertuples()}
    return labels, unlinked(caught)


@contextmanager
def schema_for(source, tmp_path, tables=None, links=(LINK,), **declared):
    """The schema of `tables`, the shop by default, on `source`."""
    tables = shop() if tables is None else tables
    connection = (
        nullcontext(
            PartialPartnerSource({n: arrow(t) for n, t in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    options = dict(
        primary_keys=KEYS,
        time_columns=TIMES,
        relationships=list(links),
        **declared,
    )
    with connection as db, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


@pytest.mark.parametrize('source', SOURCES)
def test_a_declared_unique_column_shows_in_the_schema(source, tmp_path):
    """`unique_columns=` reaches the core, and the table holds it.

    Assumptions:
    - Only `Products.ProductCode` is declared unique.
    """
    with schema_for(source, tmp_path, unique_columns=UNIQUE) as schema:
        assert schema['Products'].unique_columns == ('ProductCode',)
        assert schema['Sales'].unique_columns == ()


@pytest.mark.parametrize('source', SOURCES)
def test_a_link_to_a_declared_unique_column_is_kept(source, tmp_path):
    """A link to a column declared unique is kept when the schema is built.

    Assumptions:
    - `Products` is keyed by `ProductKey`, not by `ProductCode`.
    """
    with schema_for(source, tmp_path, unique_columns=UNIQUE) as schema:
        assert schema.relationships == [LINK]


@pytest.mark.parametrize('source', SOURCES)
def test_a_link_to_an_undeclared_column_is_refused(source, tmp_path):
    """Without the declaration, the same link is refused when the schema is
    built, and the refusal says to declare the column unique.

    Assumptions:
    - `Products.ProductCode` holds each value once, but is not declared.
    """
    with pytest.raises(StructuredDataError) as refused:
        with schema_for(source, tmp_path):
            pass
    assert refused.value.code == 'INVALID_REQUEST'
    assert refused.value.details['reason'] == 'not_the_key'
    said = str(refused.value)
    assert (
        'Sales.ProductCode -> Products.ProductCode does not join to a '
        'primary key or a unique column'
    ) in said
    assert "Declare 'ProductCode' unique" in said


def test_a_unique_constraint_of_the_database_declares_nothing():
    """A column the database holds UNIQUE is not declared by it: the link
    is refused until the caller declares the column.

    Assumptions:
    - DuckDB enforces the `UNIQUE` constraint on `Products.ProductCode`.
    """
    connection = duckdb.connect()
    connection.execute(
        'CREATE TABLE Products (ProductKey BIGINT PRIMARY KEY, '
        'ProductCode BIGINT UNIQUE)'
    )
    connection.execute('INSERT INTO Products VALUES (100, 0), (101, 1)')
    connection.execute(
        'CREATE TABLE Sales (SaleKey BIGINT PRIMARY KEY, ProductCode BIGINT)'
    )
    connection.execute('INSERT INTO Sales VALUES (0, 0), (1, 1)')
    options = dict(primary_keys=KEYS, time_columns={}, relationships=[LINK])
    with pytest.raises(StructuredDataError) as refused:
        Schema.from_source(DuckDBSource(connection), **options)
    assert refused.value.details['reason'] == 'not_the_key'
    declared = Schema.from_source(
        DuckDBSource(connection), unique_columns=UNIQUE, **options
    )
    assert declared.relationships == [LINK]


@pytest.mark.parametrize('source', SOURCES)
def test_unique_columns_are_declared_on_an_existing_schema(source, tmp_path):
    """`with_unique_columns` returns a schema that declares the columns, to
    which the link can then be added; the original declares none.

    Assumptions:
    - The schema starts with no relationship.
    """
    with schema_for(source, tmp_path, links=()) as original:
        declared = original.with_unique_columns('Products', ['ProductCode'])
        linked = declared.with_relationship(LINK)
        assert declared['Products'].unique_columns == ('ProductCode',)
        assert linked.relationships == [LINK]
        assert original['Products'].unique_columns == ()


@pytest.mark.parametrize('source', SOURCES)
def test_an_empty_list_clears_the_unique_columns(source, tmp_path):
    """An empty list declares no column unique.

    Assumptions:
    - No relationship points at `Products.ProductCode`.
    """
    with schema_for(source, tmp_path, links=(), unique_columns=UNIQUE) as held:
        cleared = held.with_unique_columns('Products', [])
        assert cleared['Products'].unique_columns == ()
        assert held['Products'].unique_columns == ('ProductCode',)


@pytest.mark.parametrize('source', SOURCES)
def test_clearing_a_unique_column_under_a_link_is_refused(source, tmp_path):
    """Clearing the declaration a link stands on is refused, and the schema
    keeps it.

    Assumptions:
    - `LINK` points at `Products.ProductCode`, declared unique.
    """
    with schema_for(source, tmp_path, unique_columns=UNIQUE) as schema:
        with pytest.raises(StructuredDataError) as refused:
            schema.with_unique_columns('Products', [])
        assert refused.value.details['reason'] == 'not_the_key'
        assert schema['Products'].unique_columns == ('ProductCode',)


@pytest.mark.parametrize('source', SOURCES)
def test_a_key_edit_under_a_link_is_refused(source, tmp_path):
    """Moving the key off the column a link points at is refused, and the
    key stays.

    Assumptions:
    - `Sales.ProductKey` points at the key of `Products`; `Sku` holds each
      value once and is not declared unique.
    """
    by_key = Relationship('Sales', 'ProductKey', 'Products', 'ProductKey')
    with schema_for(source, tmp_path, links=(by_key,)) as schema:
        with pytest.raises(StructuredDataError) as refused:
            schema['Products'].primary_key = 'Sku'
        assert refused.value.details['reason'] == 'not_the_key'
        assert schema['Products'].primary_key == 'ProductKey'


def test_the_declaration_survives_copies_and_edits(tmp_path):
    """A copy, a pickle, a snapshot and a schema edit keep the declared
    unique columns.

    Assumptions:
    - The schema is built from frames.
    """
    with schema_for('frames', tmp_path, unique_columns=UNIQUE) as schema:
        kept = [
            copy.copy(schema),
            copy.deepcopy(schema),
            pickle.loads(pickle.dumps(schema)),
            schema.snapshot(),
            schema.infer_links(),
            schema.with_relationship(LINK),
        ]
    for held in kept:
        assert held['Products'].unique_columns == ('ProductCode',)
        assert LINK in held.relationships


@pytest.mark.parametrize('source', EVERY_SOURCE)
@pytest.mark.parametrize('codes', ['integer', 'text', 'widened'])
def test_unique_alternate_key_preserves_product_ids_totals_and_filters(
    source, codes, tmp_path
):
    """Sales reach their product by its code, declared unique: each product,
    named by its key, sums its sales, and a filter reads its colour. Every
    sale names a product, so nothing is reported.

    Assumptions:
    - `EXPECTED` holds the hand totals; products with an even index are red.
    """
    tables = shop()
    if codes == 'text':
        for table in tables.values():
            table['ProductCode'] = 'p' + table['ProductCode'].astype('string')
    elif codes == 'widened':
        products, sales = tables['Products'], tables['Sales']
        products['ProductCode'] = products['ProductCode'].astype('int32')
        sales['ProductCode'] = sales['ProductCode'].astype('float64')
    red = QUERY.replace(
        'Sales.Amount,', "Sales.Amount WHERE Products.Color = 'red',"
    )
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        labels, reports = labelled(schema)
        filtered, _ = labelled(schema, red)
        assert schema['Products'].primary_key == 'ProductKey'
    assert labels == EXPECTED
    assert filtered == {
        key: value if key % 2 == 0 else 0.0 for key, value in EXPECTED.items()
    }
    assert reports == []


class WholeColumnReads(PartialPartnerSource):
    """A source counting each read of the whole `Products.ProductCode`."""

    def __init__(self, tables):
        super().__init__(tables)
        self.reads = 0

    def answer(self, request, expected):
        if (
            isinstance(request, Scan)
            and request.table.table == 'Products'
            and tuple(request.columns) == ('ProductCode',)
            and not request.filters
        ):
            self.reads += 1
        return super().answer(request, expected)


def test_shared_unique_parent_is_checked_once_per_request_and_refreshed():
    """A second link to `Products.ProductCode` adds no read of it to a
    request that follows the first, and the next request reads it again: a
    code repeated in between stops that request.

    Assumptions:
    - `Returns` copies `Sales` and links to the same column.
    """
    reads = []
    for shared in (False, True):
        tables = shop()
        links, keys, times = [LINK], dict(KEYS), dict(TIMES)
        if shared:
            tables['Returns'] = tables['Sales'].copy()
            links.append(
                Relationship(
                    'Returns', 'ProductCode', 'Products', 'ProductCode'
                )
            )
            keys['Returns'], times['Returns'] = 'SaleKey', 'OrderDate'
        source = WholeColumnReads({n: arrow(t) for n, t in tables.items()})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = Schema.from_source(
                source,
                primary_keys=keys,
                time_columns=times,
                relationships=links,
                unique_columns=UNIQUE,
            )
        source.reads = 0
        labels, _ = labelled(schema)
        assert labels == EXPECTED
        reads.append(source.reads)
    assert reads[0] == reads[1] > 0
    repeated = tables['Products'].copy()
    repeated.loc[0, 'ProductCode'] = repeated.loc[1, 'ProductCode']
    source.tables['Products'] = arrow(repeated)
    with pytest.raises(StructuredDataError, match='more than one row'):
        labelled(schema)


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_unique_relationship_is_checked_on_both_materialization_routes(
    source, tmp_path
):
    """With a sale naming no product, both routes run. `materialize` draws
    labels along the link and reports the sale; `materialize_examples` is
    given its labels and reports nothing.

    Assumptions:
    - Sale 0 names code 999.
    """
    tables = shop()
    tables['Sales'].loc[0, 'ProductCode'] = 999
    context = pd.DataFrame(
        {'ENTITY': [100, 101], 'TARGET': [4.0, 6.0], 'ANCHOR_TIMESTAMP': ANCHOR}
    )
    predict = pd.DataFrame({'ENTITY': [102], 'ANCHOR_TIMESTAMP': [ANCHOR]})
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with warnings.catch_warnings(record=True) as drawn:
            warnings.simplefilter('always')
            PredictiveQuery(QUERY, schema).materialize(
                indices=[100], anchor_time=ANCHOR
            )
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter('always')
            schema.materialize_examples(
                RelationalTask('regression', 'Products'), context, predict
            )
    assert [report(0, 1) in said for said in unlinked(drawn)] == [True]
    assert unlinked(given) == []


@pytest.mark.parametrize('source', EVERY_SOURCE)
def test_a_code_two_products_share_stops_the_run(source, tmp_path):
    """A code two products hold stops the labels, naming the column.

    Assumptions:
    - Product 101 also holds code 0.
    """
    tables = shop()
    tables['Products'].loc[1, 'ProductCode'] = 0
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with pytest.raises(StructuredDataError) as error:
            labelled(schema)
    assert error.value.code == 'INVALID_REQUEST'
    assert 'Products.ProductCode' in str(error.value)
    assert 'more than one row' in str(error.value)


@pytest.mark.parametrize('source', EVERY_SOURCE)
def test_a_code_two_products_share_stops_both_routes_alike(source, tmp_path):
    """A code two products hold stops `materialize_examples`, whose walk
    follows the link, as it stops `materialize`: the same refusal, naming
    the column.

    Assumptions:
    - Product 101 also holds code 0, which sales name.
    - The examples' products reach their sales through the link.
    """
    tables = shop()
    tables['Products'].loc[1, 'ProductCode'] = 0
    context = pd.DataFrame(
        {'ENTITY': [100, 101], 'TARGET': [4.0, 6.0], 'ANCHOR_TIMESTAMP': ANCHOR}
    )
    predict = pd.DataFrame({'ENTITY': [102], 'ANCHOR_TIMESTAMP': [ANCHOR]})
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with pytest.raises(StructuredDataError) as drawn:
            PredictiveQuery(QUERY, schema).materialize(
                indices=[100], anchor_time=ANCHOR
            )
        with pytest.raises(StructuredDataError) as given:
            schema.materialize_examples(
                RelationalTask('regression', 'Products'), context, predict
            )
    assert given.value.code == drawn.value.code == 'INVALID_REQUEST'
    assert str(given.value) == str(drawn.value)
    assert 'Products.ProductCode' in str(given.value)
    assert 'more than one row' in str(given.value)


@pytest.mark.parametrize('source', EVERY_SOURCE)
@pytest.mark.parametrize(
    'unlinked_sale,counts',
    [('missing', (1, 0)), ('missing_time', (1, 0)), ('unmatched', (0, 1))],
)
def test_an_unlinked_sale_counts_for_nobody_and_is_reported(
    source, unlinked_sale, counts, tmp_path
):
    """A sale with no code, or one naming no product, counts for nobody:
    every product keeps its label, and the run reports the sale once.

    Assumptions:
    - Sale 0, dated 2024-01-01, is outside the window, so `EXPECTED`
      holds; `missing_time` also leaves its date empty.
    """
    tables = shop()
    sales = tables['Sales']
    sales.loc[0, 'ProductCode'] = 999 if unlinked_sale == 'unmatched' else pd.NA
    if unlinked_sale == 'missing_time':
        sales.loc[0, 'OrderDate'] = pd.NaT
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        labels, reports = labelled(schema)
    assert labels == EXPECTED
    assert [report(*counts) in said for said in reports] == [True]


def test_unique_relationship_survives_schema_edits_and_serialization(tmp_path):
    """The declaration lives on the table: every copy, and the link removed
    and added again, still stops on a code two products share.

    Assumptions:
    - Product 101 also holds code 0; sales hold no product key, so
      inferring links adds none.
    """
    tables = shop()
    tables['Products'].loc[1, 'ProductCode'] = 0
    tables['Sales'] = tables['Sales'].drop(columns='ProductKey')
    with schema_for(
        'frames', tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        for copied in (
            schema.snapshot(),
            pickle.loads(pickle.dumps(schema)),
            schema.infer_links(),
            schema.with_relationship(LINK),
            schema.without_relationship(LINK).with_relationship(LINK),
        ):
            with pytest.raises(StructuredDataError, match='more than one row'):
                labelled(copied)


def test_sales_too_many_to_count_are_said_uncounted_and_the_run_goes_on(
    monkeypatch, tmp_path
):
    """Where reading the sales' codes would pass the memory the run may
    use, the report says they were not counted, in one `SDMWarning`, and
    every product keeps its label.

    Assumptions:
    - The run may use 8,000 bytes: enough for each lookup, too little to
      read the sales' codes whole.
    - Sale 0 names code 999; dated 2024-01-01, it is outside the window.
    """
    from sdm_client._rust import facts

    tables = shop()
    tables['Sales'].loc[0, 'ProductCode'] = 999
    monkeypatch.setattr(
        facts, 'memory', lambda: {'available': 8000, 'read_from': 'meminfo'}
    )
    with schema_for(
        'frames', tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            frame = PredictiveQuery(QUERY, schema).labels(
                1000, anchor_time=ANCHOR
            )
    labels = {int(row.ENTITY): float(row.TARGET) for row in frame.itertuples()}
    said = [w for w in caught if 'not counted' in str(w.message)]
    assert labels == EXPECTED
    assert unlinked(caught) == []
    assert [w.category for w in said] == [SDMWarning]
    assert str(said[0].message) == (
        '[UNLINKED_ROWS] Sales.ProductCode: the rows that match no row of '
        'Products.ProductCode were not counted, because reading them would '
        'pass max_bytes (8,000). Such rows count for no entity.'
    )


def test_the_report_of_unlinked_sales_is_one_warning(tmp_path):
    """Sales that reach no product are reported in one `SDMWarning` that
    names the link and counts the empty codes and the unmatched ones.

    Assumptions:
    - Sale 0 has no code and sale 1 names code 999.
    """
    tables = shop()
    tables['Sales'].loc[0, 'ProductCode'] = pd.NA
    tables['Sales'].loc[1, 'ProductCode'] = 999
    with schema_for(
        'frames', tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            PredictiveQuery(QUERY, schema).labels(1000, anchor_time=ANCHOR)
    reports = [w for w in caught if unlinked([w])]
    assert [w.category for w in reports] == [SDMWarning]
    assert str(reports[0].message) == (
        '[UNLINKED_ROWS] Sales.ProductCode: 1 row has no value and 1 row '
        'matches no row of Products.ProductCode. These rows count for no '
        'entity.'
    )


@pytest.mark.parametrize('source', ['custom', 'partial'])
def test_a_source_that_cannot_count_says_its_undated_sales_went_uncounted(
    source, tmp_path
):
    """A sale with no code and no date is reported as unlinked, and a
    second warning says the undated sales were left out uncounted.

    Assumptions:
    - The source declares no row count and no is-null filter.
    - Sale 0 has neither a code nor a date, so `EXPECTED` holds.
    - Only this library's warnings are compared; pandas may add its own.
    """
    tables = shop()
    tables['Sales'].loc[0, 'ProductCode'] = pd.NA
    tables['Sales'].loc[0, 'OrderDate'] = pd.NaT
    with schema_for(
        source, tmp_path, tables=tables, unique_columns=UNIQUE
    ) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            frame = PredictiveQuery(QUERY, schema).labels(
                1000, anchor_time=ANCHOR
            )
    labels = {int(row.ENTITY): float(row.TARGET) for row in frame.itertuples()}
    assert labels == EXPECTED
    assert ours(caught) == [
        '[FRAME_SCHEMA] Sales: the rows with no OrderDate were left out and '
        'not counted, because the source cannot count rows with no value. '
        'Such rows count for no entity.',
        '[UNLINKED_ROWS] Sales.ProductCode: 1 row has no value. This row '
        'counts for no entity.',
    ]
