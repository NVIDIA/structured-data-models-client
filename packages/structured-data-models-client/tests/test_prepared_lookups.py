# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare lookup mappings and the actual graph used for prediction."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from linked_dates import described
from test_per_value_entities import instances, labels_of, related

from sdm_client import PredictiveQuery, Relationship

LookupSelection = runpy.run_path(
    Path(__file__).resolve().parents[3] / 'examples/local/prepared_lookups.py'
)['LookupSelection']


def data():
    return {
        'Products': pd.DataFrame(
            {
                'ID': [101, 102, 103],
                'CategoryID': [1, 1, 2],
                'BrandCode': ['01', '02', '01'],
                'BrandName': ['Acme', 'Bay', 'Acme'],
            }
        ),
        'Categories': pd.DataFrame({'ID': [1, 2], 'Name': ['Shoes', 'Bags']}),
        'Brands': pd.DataFrame({'Code': ['02', '01'], 'Name': ['Bay', 'Acme']}),
        'Sales': pd.DataFrame(
            {
                'ID': range(10),
                'ProductID': [101, 102, 103, 101, 102] * 2,
                'Sold': pd.to_datetime(
                    ['2024-03-01'] * 3 + ['2024-03-02'] + ['2024-02-28'] * 6
                ),
                'Amount': [20, 30, 10, 90, 5, 2, 8, 17, 42, 90],
            }
        ),
    }


def select(tables, *, omit=None, extra=()):
    return LookupSelection(
        tables,
        primary_keys={
            name: 'Code' if 'Code' in table else 'ID'
            for name, table in tables.items()
        },
        relationships=[
            Relationship('Sales', 'ProductID', 'Products', 'ID'),
            Relationship('Products', 'CategoryID', 'Categories', 'ID'),
            Relationship('Products', 'BrandCode', 'Brands', 'Code'),
            *extra,
        ],
        required=['Sales', 'Products', 'Categories'],
        omit={'Brands': ('BrandName', 'Name')} if omit is None else omit,
    )


def test_no_last_row_wins_or_silent_missing_values():
    tables = data()
    for column, value in [
        ('BrandName', 'ACME'),
        ('BrandName', None),
        ('BrandCode', None),
        ('BrandName', ' '),
        ('BrandCode', '1'),
    ]:
        modified = tables['Products'].copy()
        modified.loc[0, column] = value
        with pytest.raises(ValueError, match='Brands'):
            select({**tables, 'Products': modified})
    brands = tables['Brands']
    extra = pd.DataFrame({'Code': ['03'], 'Name': ['West']})
    with pytest.raises(ValueError, match='Brands'):
        select({**tables, 'Brands': pd.concat([brands, extra])})
    for name in ['Acme', 'Other', None]:
        bad = pd.concat([brands.tail(1).assign(Name=name), brands])
        with pytest.raises(ValueError, match='Brands'):
            select({**tables, 'Brands': bad})
    with pytest.raises(ValueError, match='Brands'):
        select({**tables, 'Brands': brands.assign(Code=['02', None])})
    with pytest.raises(ValueError, match='Brands'):
        select({**tables, 'Brands': brands.assign(Name=[None, 'Acme'])})


def test_only_confirmed_leaf_lookups_without_extra_information_can_go():
    tables = data()
    with pytest.raises(ValueError, match='Categories'):
        select(tables, omit={'Categories': ('BrandName', 'Name')})
    with pytest.raises(ValueError, match='Brands'):
        select({**tables, 'Brands': tables['Brands'].assign(Region='North')})
    with pytest.raises(ValueError, match='Brands'):
        select(tables, extra=[Relationship('Sales', 'Other', 'Brands', 'Code')])
    shared = Relationship('Products', 'BrandCode', 'Other', 'Code')
    with pytest.raises(ValueError, match='Brands'):
        select({**tables, 'Other': tables['Brands']}, extra=[shared])
    tables['Products'] = tables['Products'].assign(
        Unit=[1, 1, 1], Description='Pair'
    )
    tables['Units'] = pd.DataFrame({'Code': [1], 'Label': ['Pair']})
    link = Relationship('Products', 'Unit', 'Units', 'Code')
    selected = select(
        tables,
        extra=[link],
        omit={
            'Brands': ('BrandName', 'Name'),
            'Units': ('Description', 'Label'),
        },
    )
    assert set(selected.omitted) == {'Brands', 'Units'}
    assert 'BrandCode' in selected.omitted['Brands']
    assert list(selected.tables) == ['Products', 'Categories', 'Sales']
    assert len(selected.graph['relationships']) == 2
    assert len(tables) == 5


@pytest.mark.parametrize('source', SOURCES)
def test_category_totals_and_scoring_order_survive_lookup_removal(
    source, tmp_path
):
    choice = select(data())
    graph = dict(**choice.graph, time_columns={'Sales': 'Sold'})
    with described(source, choice.tables, graph, tmp_path) as schema:
        schema['Products']['BrandName'].stype = 'text'
        choice.apply_categories(schema)
        request = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 1, days) FOR EACH Categories.ID',
            schema,
        ).materialize(
            indices=[2, 1],
            anchor_time=pd.Timestamp('2024-03-01'),
            context_anchor_time=pd.Timestamp('2024-02-29'),
            num_context_samples=2,
            num_neighbors=[12, 12],
            random_seed=42,
            data_coverage={'Sales': [['2024-02-27', '2024-03-03']]},
        )
        choice.check_request(request)
        choice.check_request(request, max_tables=3)
        with pytest.raises(ValueError, match='3 tables'):
            choice.check_request(request, max_tables=2)
        assert labels_of(request).set_index('entity').label.to_dict() == {
            1: 50,
            2: 10,
        }
        assert instances(request, 'predict').__kumo_entity_ref_0.tolist() == [
            2,
            1,
        ]
        rows = related(request, 'predict', 'Products')
        assert sorted(zip(rows.BrandCode, rows.BrandName, strict=True)) == [
            ('01', 'Acme'),
            ('01', 'Acme'),
            ('02', 'Bay'),
        ]
        spec = request.payloads[0]['schema']['related_tables']
        assert set(spec) == {'Products', 'Categories', 'Sales'}
        for col in ('BrandCode', 'BrandName'):
            assert spec['Products']['columns'][col]['stype'] == 'categorical'


def test_lookup_codes_must_match_exactly_across_integer_types():
    tables = data()
    tables['Products']['BrandCode'] = pd.Series(
        [2**53, 3, 2**53], dtype='UInt64'
    )
    tables['Brands']['Code'] = [3, 2**53 + 1]
    with pytest.raises(ValueError, match='Brands'):
        select(tables)
