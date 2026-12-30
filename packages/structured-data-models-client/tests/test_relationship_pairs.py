# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key of several columns is a tuple, and a link of several columns pairs
each source column with the target column it names.

`Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'},
'Budget')` declares the pairs; nothing is read from the order of two
lists. A list names several separate things, so it is never a key.
"""

import copy
import operator
import pickle
import warnings
from contextlib import contextmanager

import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client._rust.codec import given_link

PAIRS = Relationship(
    'Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}, 'Budget'
)
KEYS = {'Budget': ('StoreKey', 'Month'), 'Sales': 'SaleKey'}


def shop() -> dict[str, pd.DataFrame]:
    """Budget rows keyed by store and month; six sales naming one each."""
    return {
        'Budget': pd.DataFrame(
            {
                'StoreKey': [1, 1, 2],
                'Month': ['a', 'b', 'a'],
                'Target': [1.0, 2.0, 3.0],
            }
        ),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(6),
                'StoreKey': [1, 1, 2, 2, 1, 2],
                'Month': ['a', 'b', 'a', 'a', 'a', 'a'],
                'Amount': [1.0] * 6,
                'At': pd.date_range('2024-03-01', periods=6),
            }
        ),
    }


@contextmanager
def described(source, tmp_path, links=(PAIRS,), keys=KEYS):
    """The shop's schema on `source`, with `links` and `keys`."""
    tables = shop()
    with opened(source, tables, tmp_path) as db, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        options = dict(
            primary_keys=keys,
            time_columns={'Sales': 'At'},
            relationships=list(links),
        )
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


def test_pairs_are_read_only_and_kept_in_the_order_given():
    """The pairs are the relationship's `source_column`, read-only, in the
    order given, and its repr writes each end's columns in that order.

    Assumptions:
    - The pairs are given store first.
    """
    assert dict(PAIRS.source_column) == {
        'StoreKey': 'StoreKey',
        'Month': 'Month',
    }
    assert PAIRS.target_column is None
    assert repr(PAIRS) == 'Sales.(StoreKey, Month) -> Budget.(StoreKey, Month)'
    with pytest.raises(TypeError):
        PAIRS.source_column['Month'] = 'Other'  # type: ignore[index]


def test_pairs_in_another_order_are_the_same_relationship():
    """Equality and hashing ignore the order of the pairs.

    Assumptions:
    - The second relationship gives the same two pairs, month first.
    """
    other = Relationship(
        'Sales', {'Month': 'Month', 'StoreKey': 'StoreKey'}, 'Budget'
    )
    assert other == PAIRS
    assert hash(other) == hash(PAIRS)
    assert len({other, PAIRS}) == 1


def test_pairs_survive_copy_and_pickle():
    """A copy and a pickle keep the pairs and their order.

    Assumptions:
    - None beyond the pairs of `PAIRS`.
    """
    for kept in (
        copy.copy(PAIRS),
        copy.deepcopy(PAIRS),
        pickle.loads(pickle.dumps(PAIRS)),
    ):
        assert kept == PAIRS
        assert repr(kept) == repr(PAIRS)


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_a_link_of_pairs_is_kept_listed_and_drawn(source, tmp_path):
    """A declared link of pairs is listed with the schema's relationships,
    in its report and in its diagram.

    Assumptions:
    - `Budget` is keyed by `('StoreKey', 'Month')`.
    """
    with described(source, tmp_path) as schema:
        assert schema.relationships == [PAIRS]
        assert schema['Budget'].primary_key == ('StoreKey', 'Month')
        assert 'Sales (StoreKey, Month) -> Budget (StoreKey, Month)' in (
            schema.link_report().to_text()
        )
        assert schema.to_mermaid().count('-->') == 1


def test_a_link_of_pairs_is_removed_and_added_again():
    """`without_relationship` removes a link of pairs and
    `with_relationship` adds it back, each on a new schema.

    Assumptions:
    - The schema is built from frames.
    """
    with described('frames', None) as schema:
        without = schema.without_relationship(PAIRS)
        again = without.with_relationship(PAIRS)
    assert without.relationships == []
    assert again.relationships == [PAIRS]
    assert schema.relationships == [PAIRS]


@pytest.mark.parametrize(
    'edit',
    [
        lambda schema: setattr(schema['Budget'], 'primary_key', 'Target'),
        lambda schema: operator.delitem(schema['Sales'], 'Month'),
    ],
    ids=['key-changed', 'column-left-out'],
)
def test_a_link_of_pairs_an_edit_leaves_out_leaves_the_list(edit, tmp_path):
    """An edit that leaves out a link of pairs (a new key for its target,
    or one of its columns left out) takes it from the relationships and
    the report, as the core holds the schema.

    Assumptions:
    - The schema is on DuckDB, where a column can be left out.
    """
    with described('duckdb', tmp_path) as schema:
        edit(schema)
        assert schema.relationships == []
        assert schema.link_report().to_text() == ''


def test_relationships_assigned_without_a_link_of_pairs_drop_it():
    """Assigning the relationships leaves out a link of pairs they do not
    name.

    Assumptions:
    - The schema holds only the link of pairs.
    """
    with described('frames', None) as schema:
        schema.relationships = []
        assert schema.relationships == []


@pytest.mark.parametrize(
    'table,key,shown',
    [
        ('Budget', ['StoreKey', 'Month'], "('StoreKey', 'Month')"),
        ('Sales', ['SaleKey'], "'SaleKey'"),
        ('Budget', pd.Index(['StoreKey', 'Month']), "('StoreKey', 'Month')"),
    ],
    ids=['list', 'one-item-list', 'index'],
)
def test_a_key_that_is_not_a_tuple_is_refused_saying_to_write_one(
    table, key, shown
):
    """A list, a list of one name or an index is refused as a key; the
    refusal names the table and shows the tuple or the name to write.

    Assumptions:
    - The table holds every column named.
    """
    with pytest.raises(StructuredDataError) as refused:
        with described('frames', None, keys={table: key}):
            pass
    assert refused.value.code == 'INVALID_REQUEST'
    assert refused.value.details['reason'] == 'key_not_a_tuple'
    assert str(refused.value) == (
        f'[INVALID_REQUEST] the primary key of {table!r} is {key!r}: a key '
        'of several columns is written as a tuple, and a key of one column '
        f'as its name, such as {shown}. A list names several separate '
        'things, so it is not a key'
    )


def test_a_key_set_to_a_list_is_refused_and_the_key_stays():
    """Setting a table's key to a list is refused the same way, and the
    table keeps its key.

    Assumptions:
    - `Budget` is keyed by `('StoreKey', 'Month')`.
    """
    with described('frames', None) as schema:
        with pytest.raises(StructuredDataError) as refused:
            schema['Budget'].primary_key = ['StoreKey', 'Month']
        assert refused.value.details['reason'] == 'key_not_a_tuple'
        assert schema['Budget'].primary_key == ('StoreKey', 'Month')


@pytest.mark.parametrize(
    'link,said',
    [
        (
            Relationship(
                'Sales', ['StoreKey', 'Month'], 'Budget', ['StoreKey', 'Month']
            ),
            'gives several columns a side by their order; a link of several '
            'columns pairs each column with the one it names, such as '
            "Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}"
            ", 'Budget')",
        ),
        (
            Relationship('Sales', {}, 'Budget'),
            'gives no column pairs; a link pairs each source column with the '
            'target column it names',
        ),
        (
            Relationship(
                'Sales',
                {'StoreKey': 'StoreKey', 'Month': 'Month'},
                'Budget',
                'Month',
            ),
            'gives column pairs and a target column; the pairs name every '
            'target column',
        ),
    ],
    ids=['parallel-lists', 'no-pairs', 'pairs-and-a-target'],
)
def test_a_link_not_written_as_pairs_is_refused_saying_how(link, said):
    """A link of several columns given by two lists, by no pairs, or by
    pairs beside a target column is refused, saying how to write it.

    Assumptions:
    - The shop holds every column named.
    """
    with pytest.raises(StructuredDataError) as refused:
        with described('frames', None, links=(link,)):
            pass
    assert refused.value.code == 'INVALID_REQUEST'
    assert said in str(refused.value)


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_one_pair_is_the_link_of_one_column(source, tmp_path):
    """One pair builds the link of one column: equal to the four-argument
    form, with its hash, repr and wire form, and listed once when given
    both ways.

    Assumptions:
    - `Stores` is keyed by `StoreKey`, which each sale names.
    """
    one = Relationship('Sales', {'StoreKey': 'StoreKey'}, 'Stores')
    four = Relationship('Sales', 'StoreKey', 'Stores', 'StoreKey')
    assert one == four
    assert hash(one) == hash(four)
    assert repr(one) == 'Sales.StoreKey -> Stores.StoreKey'
    assert (
        given_link(one)
        == given_link(four)
        == [
            {'table': 'Sales', 'column': 'StoreKey'},
            {'table': 'Stores', 'column': 'StoreKey'},
        ]
    )
    tables = {
        'Stores': pd.DataFrame({'StoreKey': [1, 2]}),
        'Sales': pd.DataFrame({'SaleKey': [1, 2, 3], 'StoreKey': [1, 2, 2]}),
    }
    with opened(source, tables, tmp_path) as db, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        options = dict(
            primary_keys={'Stores': 'StoreKey', 'Sales': 'SaleKey'},
            relationships=[one, four],
        )
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        assert schema.relationships == [four]


def test_an_entity_of_two_columns_given_as_a_list_is_refused():
    """An entity of a key of several columns is a tuple; a list is refused,
    showing the tuple to write.

    Assumptions:
    - `Budget` is keyed by `('StoreKey', 'Month')`.
    """
    with described('frames', None) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) '
            'FOR EACH Budget.(StoreKey, Month)',
            schema,
        )
        with pytest.raises(StructuredDataError) as refused:
            query.materialize(
                indices=[[1, 'a']],
                model=KumoRelational(),
                anchor_time=pd.Timestamp('2024-03-01'),
            )
    assert refused.value.details['reason'] == 'id_not_a_tuple'
    assert str(refused.value) == (
        "[INVALID_REQUEST] indices holds [1, 'a']: an entity of a key of "
        "several columns is written as a tuple, such as (1, 'a'). A list "
        'names several separate things, so it is not one entity'
    )
