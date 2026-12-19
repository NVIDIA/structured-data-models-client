# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmatched complete pairs are visible without weakening exact tuple joins."""

import warnings
from dataclasses import replace

import pandas as pd
import pyarrow as pa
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
    """The reports of a link whose unlinked rows were counted."""
    return [
        str(w.message)
        for w in caught
        if str(w.message).startswith('[UNLINKED_ROWS]')
        and 'not counted' not in str(w.message)
    ]


def uncounted(caught):
    """The reports of a link whose unlinked rows were not counted."""
    return [str(w.message) for w in caught if 'not counted' in str(w.message)]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_unmatched_and_missing_pairs_are_reported_without_partial_matches(
    source, operation, tmp_path
):
    """A sale whose pair is empty or names no budget counts for no budget,
    even where its store matches one. The run reports them once, naming
    the link by its columns.

    Assumptions:
    - Sale 5 has no month; sales 3 and 6 name no budget, though sale 6's
      store holds budgets.
    - Sale 4 is outside the window.
    """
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
    assert '1 row has no value' in found[0]
    assert '2 rows match no row' in found[0]
    assert 'StoreKey' in found[0] and 'Month' in found[0]
    assert 'Sales' in found[0] and 'Budget' in found[0]
    assert '__kumo' not in found[0]


def test_composite_diagnostic_reads_current_source_pairs():
    """Each request counts the pairs the source holds then: once the two
    sales naming no budget name one, only the empty pair is reported.

    Assumptions:
    - The source's `Sales` changes between the two requests.
    """
    data, options = world()
    source = PartialPartnerSource({n: arrow(t) for n, t in data.items()})
    schema = Schema.from_source(source, **options)
    q = PredictiveQuery(QUERY, schema)
    for said in (
        (
            '[UNLINKED_ROWS] Sales.(StoreKey, Month): 1 row has no value and '
            '2 rows match no row of Budget.(StoreKey, Month). These rows '
            'count for no entity.'
        ),
        (
            '[UNLINKED_ROWS] Sales.(StoreKey, Month): 1 row has no value. '
            'This row counts for no entity.'
        ),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            q.labels(30, anchor_time=ANCHOR)
        assert notices(caught) == [said]
        data['Sales'].loc[[3, 6], ['StoreKey', 'Month']] = ['S2', 3]
        source.tables['Sales'] = arrow(data['Sales'])


def test_composite_diagnostic_respects_scan_limits():
    """Where reading the sales' pairs would pass the rows the source can
    read a request, the report says the link was not counted, once, and
    the run goes on. The next read past that limit, the neighbors of each
    budget, then stops it, named by its own rule and request.

    Assumptions:
    - The source declares at most 5 rows a request once the schema is
      described; `Sales` holds 7.
    """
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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(StructuredDataError) as stopped:
            PredictiveQuery(QUERY, schema).labels(30, anchor_time=ANCHOR)
    assert uncounted(caught) == [
        '[UNLINKED_ROWS] Sales.(StoreKey, Month): the rows that match no row '
        'of Budget.(StoreKey, Month) were not counted, because reading them '
        'would pass max_rows (5). Such rows count for no entity.'
    ]
    assert stopped.value.code == 'UNSUPPORTED_REQUEST'
    details = stopped.value.details
    assert (details['rule'], details['request'], details['limit']) == (
        'fallback_limit',
        'neighbors',
        'max_rows',
    )


def test_composite_diagnostic_respects_frame_memory(monkeypatch):
    """With memory the report of unlinked pairs cannot fit in but the rest
    of the run can, the run answers with its labels unchanged and says the
    link was not counted, once.

    Assumptions:
    - The run may use the least the report's read of the sales' pairs
      needs: four copies of their values' Arrow bytes, and 64 bytes for
      each sale and each budget key it holds (1,168 bytes here). The rest
      of the run needs less (537 bytes on this world).
    """
    from sdm_client._rust import facts

    data, options = world()
    pairs = pa.Table.from_pandas(
        data['Sales'][['StoreKey', 'Month']], preserve_index=False
    )
    least = 4 * pairs.nbytes + 64 * (len(data['Sales']) + len(data['Budget']))
    schema = Schema.from_data(data, **options)
    monkeypatch.setattr(
        facts, 'memory', lambda: {'available': least, 'read_from': 'meminfo'}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        labels = PredictiveQuery(QUERY, schema).labels(30, anchor_time=ANCHOR)
    assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
        ('S1', 3): 10.0,
        ('S1', 4): 20.0,
        ('S2', 3): 30.0,
    }
    assert notices(caught) == []
    assert uncounted(caught) == [
        '[UNLINKED_ROWS] Sales.(StoreKey, Month): the rows that match no row '
        'of Budget.(StoreKey, Month) were not counted, because reading them '
        f'would pass max_bytes ({least:,}). Such rows count for no entity.'
    ]
