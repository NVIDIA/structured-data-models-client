# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmatched complete pairs are visible without weakening exact tuple joins."""

import warnings
from dataclasses import replace

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource, frame
from generated_sources import arrow
from test_linked_dates import described

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client.provider import Fallback

QUERY = (
    'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Budget.(StoreKey, Month)'
)
ANCHOR = pd.Timestamp('2024-03-01')


def world():
    data = {
        'Budget': pd.DataFrame(
            {
                'StoreKey': ['S1', 'S1', 'S2'],
                'Month': [3, 4, 3],
                'Target': [1.0, 2.0, 3.0],
            }
        ),
        'Sales': pd.DataFrame(
            {
                'SaleKey': range(7),
                'StoreKey': ['S1', 'S1', 'S2', 'UNKNOWN', 'S1', 'S1', 'S1'],
                'Month': pd.Series([3, 4, 3, 3, 3, None, 5], dtype='Int64'),
                'Amount': [10.0, 20.0, 30.0, 999.0, 1.0, 500.0, 700.0],
                'At': pd.to_datetime(
                    ['2024-03-03'] * 4
                    + ['2024-01-01', '2024-03-03', '2024-03-03']
                ),
            }
        ),
    }
    options = dict(
        primary_keys={'Budget': ('StoreKey', 'Month'), 'Sales': 'SaleKey'},
        time_columns={'Sales': 'At'},
        relationships=[
            Relationship(
                'Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}, 'Budget'
            )
        ],
    )
    return data, options


def notices(caught):
    return [
        str(w.message) for w in caught if 'unmatched' in str(w.message).lower()
    ]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_unmatched_and_missing_pairs_are_reported_without_partial_matches(
    source, operation, tmp_path
):
    data, options = world()
    with described(source, data, options, tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            q = PredictiveQuery(QUERY, schema)
            if operation == 'labels':
                labels = q.labels(30, anchor_time=ANCHOR)
                actual = dict(zip(labels.ENTITY, labels.TARGET, strict=True))
                assert actual == {
                    ('S1', 3): 10.0,
                    ('S1', 4): 20.0,
                    ('S2', 3): 30.0,
                }
            else:
                request = q.materialize(
                    indices=[('S1', 3)],
                    model=KumoRelational(),
                    anchor_time=ANCHOR + pd.Timedelta(days=30),
                    context_anchor_time=ANCHOR,
                    num_context_samples=3,
                )
                context = frame(
                    request.payloads[0]['context']['instance_table']
                )
                assert sorted(context.TARGET) == [10.0, 20.0, 30.0]
    found = notices(caught)
    assert len(found) == 1, [str(w.message) for w in caught]
    assert '1 missing' in found[0] and '2 unmatched' in found[0]
    assert 'StoreKey' in found[0] and 'Month' in found[0]
    assert 'Sales' in found[0] and 'Budget' in found[0]
    assert '__kumo' not in found[0]


def test_composite_diagnostic_reads_current_source_pairs():
    data, options = world()
    source = PartialPartnerSource({n: arrow(t) for n, t in data.items()})
    schema = Schema.from_source(source, **options)
    q = PredictiveQuery(QUERY, schema)
    for unmatched in (2, 0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            q.labels(30, anchor_time=ANCHOR)
        assert len(notices(caught)) == 1
        assert f'{unmatched} unmatched' in notices(caught)[0]
        data['Sales'].loc[[3, 6], ['StoreKey', 'Month']] = ['S2', 3]
        source.tables['Sales'] = arrow(data['Sales'])


def test_composite_diagnostic_respects_scan_limits():
    data, options = world()

    class Limited(PartialPartnerSource):
        limit = 1000

        def capabilities(self):
            return replace(
                super().capabilities(), fallback=Fallback(self.limit, 1_000_000)
            )

    source = Limited({n: arrow(t) for n, t in data.items()})
    schema = Schema.from_source(source, **options)
    source.limit = 5
    with pytest.raises(StructuredDataError, match='(?i)limit|max_rows'):
        PredictiveQuery(QUERY, schema).labels(30, anchor_time=ANCHOR)


def test_composite_diagnostic_respects_frame_memory(monkeypatch):
    from sdm_client._rust import facts

    data, options = world()
    schema = Schema.from_data(data, **options)
    monkeypatch.setattr(
        facts, 'memory', lambda: {'available': 1, 'read_from': 'meminfo'}
    )
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(QUERY, schema).labels(30, anchor_time=ANCHOR)
    assert caught.value.details['rule'] == 'relationship_validation_limit'
    assert caught.value.details['limit'] == 'max_bytes'
