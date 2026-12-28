# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A customer can have a different tier in each example of one request."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from linked_dates import described
from test_per_value_entities import instances, related

from sdm_client import RelationalTask, Relationship

LOCAL = Path(__file__).resolve().parents[3] / 'examples/local'
profiles_by_cutoff = runpy.run_path(LOCAL / 'prepared_features.py')[
    'profiles_by_cutoff'
]
events_by_cutoff = runpy.run_path(LOCAL / 'prepared_event_sources.py')[
    'events_by_cutoff'
]
MARCH = pd.Timestamp('2024-03-01')
DAY = pd.Timedelta(days=1)


def changes():
    return pd.DataFrame(
        [
            (1, 'Gold', MARCH, MARCH),
            (1, 'Bronze', MARCH - 3 * DAY, MARCH - 3 * DAY),
            (1, 'Gold', MARCH, MARCH),
            (1, 'Silver', MARCH - DAY, MARCH + DAY),
            (1, 'Platinum', MARCH + 4 * DAY, MARCH),
        ],
        columns=['EntityId', 'Tier', 'ValidFrom', 'KnownAt'],
    )


def test_changes_use_effective_and_publication_time():
    rows = changes()
    rows.loc[5] = [1, 'Corrected', MARCH, MARCH + 2 * DAY]
    rows.loc[6] = [1, None, MARCH + 3 * DAY, MARCH]
    rows['KnownAt'] = rows.KnownAt.dt.tz_localize('UTC').dt.tz_convert(
        'Asia/Tokyo'
    )
    keys = pd.DataFrame(
        {
            'EntityId': 1,
            'ExampleID': range(6),
            'AsOf': pd.date_range(MARCH - DAY, periods=6),
        }
    ).iloc[::-1]

    def prepare(profiles):
        return profiles_by_cutoff(keys, profiles, customer_ids=pd.Index([1]))

    result = prepare(rows.iloc[::-1])
    assert result.ExampleID.tolist() == keys.ExampleID.tolist()
    assert result.Tier.fillna('?').tolist() == [
        'Platinum',
        '?',
        'Corrected',
        'Gold',
        'Gold',
        'Bronze',
    ]
    empty = prepare(pd.DataFrame(columns=rows.columns)).Tier
    assert empty.isna().all() and isinstance(empty.dtype, pd.StringDtype)
    with pytest.raises(ValueError, match='ExampleID'):
        profiles_by_cutoff(
            keys.assign(ExampleID=1), rows, customer_ids=pd.Index([1])
        )
    rows.loc[2, 'Tier'] = 'Other'
    with pytest.raises(ValueError, match='conflicting'):
        prepare(rows)


def test_check_profile_ownership_and_expiry():
    keys = pd.DataFrame(
        {'EntityId': 1, 'ExampleID': [11, 21], 'AsOf': [MARCH, MARCH + DAY]}
    )
    rows = changes().iloc[:1].assign(ValidTo=MARCH + DAY, ValidToKnownAt=MARCH)

    def prepare(ids, profiles=rows):
        return profiles_by_cutoff(keys, profiles, customer_ids=pd.Index(ids))

    tier = prepare([1], rows.assign(Tier=2**53 + 1)).Tier
    assert int(tier.iloc[0]) == 2**53 + 1 and pd.isna(tier.iloc[1])
    for ids in ([1, 1], [2]):
        with pytest.raises(ValueError, match='customer'):
            prepare(ids)
    with pytest.raises(ValueError, match='customer'):
        prepare([1], rows.assign(EntityId=2))
    with pytest.raises(ValueError, match='KnownAt'):
        prepare([1], rows.assign(KnownAt=pd.NaT))


@pytest.mark.parametrize('source', SOURCES)
def test_one_tier_per_example_keeps_all_eligible_orders(source, tmp_path):
    keys = pd.DataFrame(
        {
            'ExampleID': [11, 12, 21, 22],
            'EntityId': [1, 2, 1, 2],
            'AsOf': [MARCH - DAY] * 2 + [MARCH] * 2,
            'Complete': True,
        }
    )
    examples = profiles_by_cutoff(
        keys, changes(), customer_ids=pd.Index([1, 2])
    )
    orders = pd.DataFrame(
        {
            'OrderID': [1, 2, 3, 4],
            'EntityId': [1, 1, 1, 2],
            'Sold': [MARCH - 2 * DAY, MARCH - 2 * DAY, MARCH, MARCH],
            'Amount': [5, 5, 50, 10],
        }
    )
    history = events_by_cutoff(
        {'Orders': orders.assign(Published=orders.Sold)},
        keys,
        key=['OrderID'],
        customer='EntityId',
        date='Sold',
        known_at='Published',
        amount='Amount',
    )
    tables = {
        'Examples': examples,
        'Orders': history[['ExampleID', 'OrderID', 'Sold', 'Amount']],
    }
    graph = dict(
        primary_keys={
            'Examples': 'ExampleID',
            'Orders': ('ExampleID', 'OrderID'),
        },
        time_columns={'Orders': 'Sold'},
        relationships=[
            Relationship('Orders', 'ExampleID', 'Examples', 'ExampleID')
        ],
    )
    train = pd.DataFrame(
        {
            'ENTITY': [11, 12],
            'TARGET': [50, 10],
            'ANCHOR_TIMESTAMP': MARCH - DAY,
        }
    )
    score = pd.DataFrame({'ENTITY': [22, 21], 'ANCHOR_TIMESTAMP': MARCH})
    with described(source, tables, graph, tmp_path) as schema:
        schema['Examples']['Tier'].stype = 'categorical'
        request = schema.materialize_examples(
            RelationalTask('regression', 'Examples'),
            train,
            score,
            num_neighbors=[10, 10, 10],
        )
        scored = instances(request, 'predict')
        assert scored.__kumo_entity_ref_0.tolist() == [22, 21]
        for part, tiers, ids in [
            ('context', {11: 'Bronze', 12: '?'}, [1, 2]),
            ('predict', {21: 'Gold', 22: '?'}, [1, 2, 3, 4]),
        ]:
            rows = related(request, part, 'Examples').set_index('ExampleID')
            assert rows.index.is_unique
            assert rows.Tier.fillna('?').to_dict() == tiers
            assert sorted(related(request, part, 'Orders').OrderID) == ids
