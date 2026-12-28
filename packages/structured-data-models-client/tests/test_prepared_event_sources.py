# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare event copies before assigning any new row IDs."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from linked_dates import described
from test_per_value_entities import instances, labels_of, related

from sdm_client import PredictiveQuery, Relationship

EventSources = runpy.run_path(
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_event_sources.py'
)['EventSources']


def review(sources, *, key=('OrderID',), customer='Buyer', **options):
    return EventSources(
        sources,
        key=key,
        customer=customer,
        date='Day',
        amount='Amount',
        **options,
    )


def orders():
    return pd.DataFrame(
        {
            'OrderID': [6, 7, 8],
            'Buyer': ['C1', 'C1', 'C2'],
            'Day': pd.to_datetime(['2024-01-05', '2024-02-05', '2024-02-29']),
            'Amount': [30, 80, 15],
        }
    )


def test_partial_overlap_keeps_equal_purchases_and_only_visible_corrections():
    raw = orders().assign(Store='A', Published=pd.Timestamp('2024-03-01'))
    raw.loc[1, 'Amount'] = 100
    update = (
        orders()
        .iloc[[2, 1]]
        .assign(Store='A', Published=pd.Timestamp('2024-03-05'))
    )
    update.loc[2, 'Day'] = pd.Timestamp('2024-03-02')
    another = raw.iloc[[1]].assign(Store='B')
    copies = {'raw': pd.concat([raw, another]), 'update': update}

    def at(day):
        return review(
            copies,
            key=('Store', 'OrderID'),
            customer=('Store', 'Buyer'),
            known_at='Published',
            as_of=pd.Timestamp(day),
        )

    before = at('2024-03-04')
    assert before.compare('raw', 'update')[0].empty
    assert before.select(priority=['update', 'raw']).Amount.sum() == 245
    after = at('2024-03-05')
    shared, changes = after.compare('raw', 'update')
    assert set(shared) == {('A', 7), ('A', 8)}
    assert changes.columns.get_level_values(0).unique().tolist() == [
        'Day',
        'Amount',
    ]
    chosen = after.select(priority=['update', 'raw']).set_index(
        ['Store', 'OrderID']
    )
    assert chosen.Amount.to_dict() == {
        ('A', 6): 30,
        ('A', 7): 80,
        ('A', 8): 15,
        ('B', 7): 100,
    }
    assert chosen.loc[('A', 8), 'Day'] == pd.Timestamp('2024-03-02')


def test_no_implicit_winner_or_silent_loss_of_history():
    data = orders()
    view = data[data.Buyer == 'C1']
    copies = review(
        {'all': data, 'view': view, 'backup': data.iloc[::-1]},
        origins={'view': ('view', 'all filtered to C1')},
    )
    assert copies.summary.loc['view', ['kind', 'origin', 'rows']].tolist() == [
        'view',
        'all filtered to C1',
        2,
    ]
    assert copies.compare('all', 'backup')[1].empty
    chosen = copies.select(priority=['view', 'all', 'backup'])
    pd.testing.assert_frame_equal(chosen, data)
    with pytest.raises(ValueError, match='priority'):
        copies.select(priority=[])
    with pytest.raises(ValueError, match='all.*1 event'):
        copies.select(priority=['view'])
    with pytest.raises(ValueError, match='align'):
        review(
            {'all': data, 'view': view.assign(OrderID=view.OrderID.astype(str))}
        )
    with pytest.raises(ValueError, match='together'):
        review({'raw': data}, known_at='Day')
    with pytest.raises(ValueError, match='OrderID'):
        review({'view': data.drop(columns='OrderID')})
    with pytest.raises(ValueError, match='missing'):
        review({'raw': data.assign(Buyer=None)})
    with pytest.raises(ValueError, match='duplicate'):
        review({'join': pd.concat([data, view])})


@pytest.fixture(scope='module')
def corrected_orders():
    clean = orders()
    clean.loc[3] = [5, 'C1', pd.Timestamp('2023-12-31'), 500]
    clean.loc[4] = [9, 'C2', pd.Timestamp('2024-03-01'), 800]
    raw = clean.iloc[::-1].copy()
    raw.loc[1, 'Buyer'] = 'C2'
    copies = review({'raw': raw, 'clean': clean})
    _, changes = copies.compare('raw', 'clean')
    assert changes.to_dict() == {
        ('Buyer', 'raw'): {7: 'C2'},
        ('Buyer', 'clean'): {7: 'C1'},
    }
    return copies.select(priority=['clean'])


@pytest.mark.parametrize('source', SOURCES)
def test_same_orders_and_amounts_but_different_owners(
    source, tmp_path, corrected_orders
):
    graph = dict(
        primary_keys={'Customers': 'ID', 'Orders': 'OrderID'},
        time_columns={'Orders': 'Day'},
        relationships=[Relationship('Orders', 'Buyer', 'Customers', 'ID')],
    )
    tables = {
        'Customers': pd.DataFrame({'ID': ['C1', 'C2']}),
        'Orders': corrected_orders,
    }
    with described(source, tables, graph, tmp_path) as schema:
        q = PredictiveQuery(
            'PREDICT SUM(Orders.Amount, 0, 60, days) FOR EACH Customers.ID',
            schema,
        )
        request = q.materialize(
            indices=['C2', 'C1'],
            context_anchor_time=pd.Timestamp('2023-12-31'),
            anchor_time=pd.Timestamp('2024-02-29'),
            num_context_samples=2,
            random_seed=42,
            data_coverage={'Orders': [['2023-12-01', '2024-03-01']]},
        )
        totals = labels_of(request).set_index('entity').label.to_dict()
        assert totals == {'C1': 110, 'C2': 15}
        scoring = instances(request, 'predict')
        assert scoring['__kumo_entity_ref_0'].tolist() == ['C2', 'C1']
        history = related(request, 'predict', 'Orders')
        assert sorted(history.Amount) == [15, 30, 80, 500]
