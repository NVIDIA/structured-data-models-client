# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The table of requested entities determines who gets a prediction."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from linked_dates import described
from test_per_value_entities import labels_of

from sdm_client import PredictiveQuery, Relationship

Population = runpy.run_path(
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_population.py'
)['Population']


def test_replacement_compares_whole_keys_once_per_snapshot():
    keys = pd.DataFrame(
        {'Store': ['01', '01', '02'], 'ID': [2**53, 2**53 + 1, 2**53 + 1]}
    )
    other = keys.copy()
    other.loc[0, 'Store'] = '02'
    population = Population(
        keys, profiles={'Other': other, 'Same': keys.iloc[::-1]}
    )
    assert population.coverage['Other'].missing == 1
    assert population.coverage['Other'].extra == 1
    requested = keys.iloc[[2, 0, 0]]
    keys.loc[0, 'Store'] = '03'
    with pytest.raises(ValueError, match='Other'):
        population.indices(requested, replace_with='Other')
    expected = [('02', 2**53 + 1), ('01', 2**53), ('01', 2**53)]
    assert population.indices(requested, replace_with='Same') == expected
    with pytest.raises(ValueError, match='requested'):
        population.indices(other)


def test_ambiguous_profile_keys_are_rejected_before_sampling():
    accounts = pd.Series(['A', 'B'])
    for parent, invalid in [
        (accounts, pd.Series(['A', 'A'])),
        (accounts, pd.Series(['A', None])),
        (accounts, pd.Series([1, 2])),
        (pd.Series([1], dtype=object), pd.Series([True], dtype=object)),
        (
            pd.Series([2**53], dtype='Int64'),
            pd.Series([2**53 + 1], dtype='UInt64'),
        ),
        (
            pd.Series([2**63 - 1], dtype=object),
            pd.Series([2**63], dtype=object),
        ),
    ]:
        with pytest.raises(ValueError, match='Profiles'):
            Population(parent, profiles={'Profiles': invalid})
    with pytest.raises(ValueError, match='duplicate'):
        Population(accounts.iloc[[0, 0]], profiles={})


@pytest.mark.parametrize('source', SOURCES)
def test_parent_keeps_accounts_without_profiles_and_repeated_requests(
    source, tmp_path
):
    tables = {
        'Accounts': pd.DataFrame({'ID': ['A', 'B', 'C']}),
        'People': pd.DataFrame({'AccountRef': ['A'], 'Region': ['West']}),
        'Businesses': pd.DataFrame(
            {'AccountRef': ['B'], 'Industry': ['Retail']}
        ),
        'Orders': pd.DataFrame(
            {
                'ID': range(10),
                'Buyer': list('AABCABCABC'),
                'Sold': pd.to_datetime(['2024-03-01'] * 4 + ['2024-02-28'] * 6),
                'Amount': [20, 30, 10, 5, 5, 2, 8, 17, 42, 90],
            }
        ),
    }
    profiles = {n: tables[n].AccountRef for n in ('People', 'Businesses')}
    population = Population(tables['Accounts'].ID, profiles=profiles)
    requested = pd.Series(['C', 'A', 'A', 'B', 'C'])
    graph = dict(
        primary_keys={
            'Orders': 'ID',
            'Accounts': 'ID',
            'People': 'AccountRef',
            'Businesses': 'AccountRef',
        },
        time_columns={'Orders': 'Sold'},
        relationships=[
            Relationship('Orders', 'Buyer', 'Accounts', 'ID'),
            Relationship('People', 'AccountRef', 'Accounts', 'ID'),
            Relationship('Businesses', 'AccountRef', 'Accounts', 'ID'),
        ],
    )
    with described(source, tables, graph, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Orders.Amount, 0, 1, days) FOR EACH Accounts.ID',
            schema,
        )
        request = query.materialize(
            indices=population.indices(requested),
            rows_per_call=2,
            context_anchor_time=pd.Timestamp('2024-02-29'),
            anchor_time=pd.Timestamp('2024-03-01'),
            num_context_samples=3,
            data_coverage={'Orders': [['2024-02-01', '2024-03-03']]},
        )
    assert labels_of(request).set_index('entity').label.to_dict() == {
        'A': 50,
        'B': 10,
        'C': 5,
    }

    scored = []
    for batch in request.payloads:
        data = batch['predict']
        rows = frame(data['instance_table'])
        for table, attribute in [
            ('People', 'Region'),
            ('Businesses', 'Industry'),
        ]:
            profile = frame(data['related_tables'][table])
            rows = rows.merge(
                profile[['instance_id', attribute]],
                how='left',
                on='instance_id',
                validate='one_to_one',
            )
        scored.extend(
            rows[['__kumo_entity_ref_0', 'Region', 'Industry']]
            .fillna('-')
            .itertuples(index=False, name=None)
        )
    assert scored == [
        ('C', '-', '-'),
        ('A', 'West', '-'),
        ('A', 'West', '-'),
        ('B', '-', 'Retail'),
        ('C', '-', '-'),
    ]
