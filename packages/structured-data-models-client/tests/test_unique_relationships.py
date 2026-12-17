# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A relationship may point at a column declared unique, as at the key.

Only the schema is asked here. A query whose route walks such a link waits
for the core to join on the unique column.
"""

import copy
import pickle
import warnings
from contextlib import contextmanager, nullcontext

import duckdb
import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource
from generated_sources import arrow, opened

from sdm_client import DuckDBSource, Relationship, Schema, StructuredDataError

#: A sale's product, by its code: not the key of `Products`.
LINK = Relationship('Sales', 'ProductCode', 'Products', 'ProductCode')
UNIQUE = {'Products': ['ProductCode']}
KEYS = {'Products': 'ProductKey', 'Sales': 'SaleKey'}
TIMES = {'Sales': 'OrderDate'}
SOURCES = ['frames', 'duckdb', 'partial']


def shop() -> dict[str, pd.DataFrame]:
    """30 products, each with its own code; six sales of each code."""
    return {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(100, 130),
                'ProductCode': pd.Series(range(30), dtype='Int64'),
                'Sku': [f's{i}' for i in range(30)],
            }
        ),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(180),
                'ProductKey': list(range(100, 130)) * 6,
                'ProductCode': pd.Series(list(range(30)) * 6, dtype='Int64'),
                'Amount': [2.0, 3.0, 5.0, 7.0, 11.0, 13.0] * 30,
                'OrderDate': pd.date_range('2024-01-01', periods=180, freq='D'),
            }
        ),
    }


@contextmanager
def schema_for(source, tmp_path, links=(LINK,), **declared):
    """The shop's schema on `source`, with `links` and `declared` options."""
    tables = shop()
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
