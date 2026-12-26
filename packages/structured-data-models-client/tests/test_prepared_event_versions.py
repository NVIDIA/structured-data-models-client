# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An order can have different values in the two halves of one request."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from linked_dates import described
from test_per_value_entities import related

from sdm_client import RelationalTask, Relationship

EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_event_sources.py'
)


def revisions(last=90):
    order = pd.DataFrame(
        {
            'Store': 'A',
            'OrderID': [7, 6, 7, 7],
            'Buyer': 'C1',
            'Sold': pd.to_datetime(
                ['2024-03-01', '2024-03-02'] + ['2024-03-01'] * 2
            ),
            'Published': pd.to_datetime(
                ['2024-03-10', '2024-03-02', '2024-03-01', '2024-03-05']
            ),
            'Amount': [last, 30, 100, 120],
        }
    )
    return {'archive': order.iloc[1:], 'current': order.iloc[[0, 3]]}


def examples():
    return pd.DataFrame(
        {
            'ExampleID': [1, 3, 7],
            'Store': 'A',
            'Buyer': 'C1',
            'AsOf': pd.to_datetime(['2024-03-11', '2024-03-03', '2024-03-07']),
            'Complete': True,
        }
    )


def prepare(sources, rows):
    return runpy.run_path(EXAMPLE)['events_by_cutoff'](
        sources,
        rows,
        key=['Store', 'OrderID'],
        customer=['Store', 'Buyer'],
        date='Sold',
        known_at='Published',
        amount='Amount',
    )


def test_version_follows_owner_and_publication_instant():
    src = revisions()
    src['current'] = src['current'].iloc[:1].assign(Buyer='C2')
    other = src['archive'].iloc[[1]].assign(Store='B', Amount=15)
    scheduled = other.assign(OrderID=8, Sold=pd.Timestamp('2024-04-01'))
    src['archive'] = pd.concat([other, scheduled, src['archive']])
    change = pd.Timestamp('2024-03-10 10:00', tz='UTC')
    src['current']['Published'] = change.tz_convert('Asia/Tokyo')
    rows = examples().loc[[0, 1, 2, 2]].copy()
    rows['ExampleID'] = [1, 2, 3, 4]
    rows['Buyer'] = ['C1', 'C1', 'C2', 'C1']
    rows['Store'] = ['A', 'A', 'A', 'B']
    rows['AsOf'] = pd.DatetimeIndex(
        [change - pd.Timedelta(1, 'ns'), change, change, change]
    ).tz_convert('America/Los_Angeles')
    actual = prepare(src, rows)
    assert len(actual) == 5
    assert actual.set_index(['ExampleID', 'OrderID']).Amount.to_dict() == {
        (1, 6): 30,
        (1, 7): 120,
        (2, 6): 30,
        (3, 7): 90,
        (4, 7): 15,
    }
    assert actual.loc[actual.ExampleID == 4, 'Store'].item() == 'B'


def test_reject_ambiguous_or_unconfirmed_history():
    src = revisions()
    conflicting = src['current'].assign(Amount=999)
    with pytest.raises(ValueError, match='conflict'):
        prepare({**src, 'current': conflicting}, examples())
    with pytest.raises(ValueError, match='history'):
        prepare(src, examples().assign(Complete=[True, False, True]))
    with pytest.raises(ValueError, match='Published'):
        prepare(
            {'archive': src['archive'].assign(Published=pd.NaT)}, examples()
        )
    with pytest.raises(ValueError, match='ExampleID'):
        prepare(src, examples().assign(ExampleID=1))
    late = prepare({'current': src['current']}, examples())
    assert 3 not in late.ExampleID.values


@pytest.mark.parametrize('source', SOURCES)
def test_future_corrections_leave_past_model_inputs_unchanged(source, tmp_path):
    rows = examples()
    ids = rows.set_index('ExampleID').AsOf
    context = pd.DataFrame({'ENTITY': [3, 7], 'TARGET': [10, 20]})
    predict = pd.DataFrame({'ENTITY': [1]})
    for part in (context, predict):
        part['ANCHOR_TIMESTAMP'] = part.ENTITY.map(ids)
    graph = dict(
        primary_keys={
            'Examples': 'ExampleID',
            'Orders': ('ExampleID', 'Store', 'OrderID'),
        },
        relationships=[
            Relationship('Orders', 'ExampleID', 'Examples', 'ExampleID')
        ],
        time_columns={'Orders': 'Sold'},
    )
    previous = None
    for last, owner, expected in [
        (90, 'C1', [30, 90]),
        (999, 'C1', [30, 999]),
        (90, 'C2', [30]),
    ]:
        src = revisions(last)
        src['current'].loc[0, 'Buyer'] = owner
        history = prepare(src, rows)
        tables = {
            'Examples': rows[['ExampleID']],
            'Orders': history[
                ['ExampleID', 'Store', 'OrderID', 'Sold', 'Amount']
            ],
        }
        with described(source, tables, graph, tmp_path) as schema:
            request = schema.materialize_examples(
                RelationalTask('regression', 'Examples'), context, predict
            )
            past = related(request, 'context', 'Orders')
            assert past.groupby('ExampleID').Amount.sum().to_dict() == {
                3: 130,
                7: 150,
            }
            assert (
                sorted(related(request, 'predict', 'Orders').Amount) == expected
            )
            payload = request.payloads[0]
            current = payload['schema'], payload['context']
            if previous is not None:
                assert current == previous
            previous = current
