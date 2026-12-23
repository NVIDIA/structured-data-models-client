# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schema discovery must not depend on the order of storage or pages."""

import warnings
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from test_linked_dates import described
from test_source_streaming import BatchedSource

from sdm_client import (
    PredictiveQuery,
    RelationalTask,
    Schema,
    StructuredDataError,
)
from sdm_client import provider as p

GRAPH = dict(
    primary_keys={'Sales': 'SaleKey'},
    relationships=[],
    time_columns={'Sales': None},
)


def readings():
    return pd.DataFrame(
        {
            'SaleKey': range(2000),
            'Reading': [None] * 1000 + list(range(1000)),
            'Units': [1.0] * 1999 + [3.5],
            'Rare': [None] * 1999 + [8.0],
            'Blank': pd.Series([None] * 2000, dtype='Float64'),
        }
    )


def check_readings(schema, caught):
    sales = schema['Sales']
    assert sales['Reading'].stype == 'numerical'
    assert sales['Blank'].dtype == 'float64'
    notes = [str(w.message) for w in caught]
    assert any('Blank' in note and 'empty' in note for note in notes)
    assert not any('Rare' in note and 'empty' in note for note in notes)
    query = PredictiveQuery(
        'PREDICT Sales.Units FOR EACH Sales.SaleKey', schema
    )
    labels = query.labels(2000)
    assert labels.set_index('ENTITY').loc[1999, 'TARGET'] == 3.5


@pytest.mark.parametrize('backend', ['frames', 'duckdb', 'sqlite', 'postgres'])
def test_late_values_and_blank_columns(backend, tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with described(
            backend, {'Sales': readings()}, GRAPH, tmp_path
        ) as schema:
            check_readings(schema, caught)
            if backend != 'frames':
                assert any(
                    '1000' in str(w.message) and 'seed 42' in str(w.message)
                    for w in caught
                )


@pytest.mark.parametrize('partial', [False, True])
def test_one_shared_sample_and_exact_counts_across_pages(partial):
    data = pa.Table.from_pandas(readings(), preserve_index=False).append_column(
        'Unknown', pa.nulls(2000)
    )
    source = BatchedSource(
        {'Sales': data}, partial=partial, shuffled=partial, max_bytes=2**20
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = Schema.from_source(source, **GRAPH)
    scans = [
        r for r in source.asked if isinstance(r, p.Scan) and r.limit != 1000
    ]
    assert len(scans) == 1
    assert schema['Sales']['Unknown'].untyped
    check_readings(schema, caught)
    request = schema.materialize_examples(
        RelationalTask('regression', 'Sales'),
        pd.DataFrame({'ENTITY': [1, 2, 3], 'TARGET': [10.0, 20.0, 30.0]}),
        pd.DataFrame({'ENTITY': [4]}),
    )
    sales = request.payloads[0]['predict']['related_tables']['Sales']
    assert sales['rows'][0][sales['columns'].index('Unknown')] is None
    with pytest.raises(
        StructuredDataError, match='Sales.Unknown has no known type'
    ):
        PredictiveQuery(
            'PREDICT Sales.Unknown FOR EACH Sales.SaleKey', schema
        ).labels(1)


@pytest.mark.parametrize('max_rows', [1100, 2000])
def test_optional_sampling_needs_no_text_order_and_respects_limits(max_rows):
    class Partial(BatchedSource):
        def capabilities(self):
            return replace(
                super().capabilities(),
                optional=frozenset(
                    {p.OptionalRequest.PREVIEW, p.OptionalRequest.LOOKUP}
                ),
                fallback_text_order=None,
            )

    data = pa.table(
        {'name': ['a', 'b'] * 1000, 'units': [1] * 1000 + list(range(1000))}
    )
    source = Partial({'sales': data}, max_rows=max_rows, max_bytes=2**20)
    with pytest.warns(
        match='preview rows' if max_rows < len(data) else 'shared sample'
    ):
        sales = Schema.from_source(source, primary_keys={'sales': None})[
            'sales'
        ]
    assert 'name' in sales


def test_distinct_numbers_outside_the_sample_match_a_distinct_preview():
    values = list(range(1000)) + [0] * 39000
    data = pa.table(
        {
            'SaleKey': range(len(values)),
            'Early': values,
            'Late': values[::-1],
        }
    )
    source = BatchedSource(
        {'Sales': data}, partial=True, shuffled=True, max_bytes=2**20
    )
    with pytest.warns(match='shared sample'):
        sales = Schema.from_source(source, check_keys=False, **GRAPH)['Sales']
    assert sales['Early'].stype == sales['Late'].stype == 'numerical'
    scans = [r.columns for r in source.asked if isinstance(r, p.Scan)]
    assert scans == [('SaleKey', 'Late')]


@pytest.mark.parametrize('counts', [False, True])
def test_blank_sample_requires_evidence_before_reporting_empty(counts):
    class Seeded(BatchedSource):
        def capabilities(self):
            options = {
                p.OptionalRequest.PREVIEW,
                p.OptionalRequest.SAMPLE_ENTITIES,
            }
            if counts:
                options.add(p.OptionalRequest.COUNT_ROWS)
            return replace(super().capabilities(), optional=frozenset(options))

        def answer(self, request, expected):
            if isinstance(request, p.SampleEntities):
                self.asked.append(request)
                assert request.key == ('SaleKey',)
                assert request.seed.value == 42
                sample = data.select(request.columns).slice(1, request.n)
                # This sample misses the fractional value in the preview.
                sample = sample.set_column(
                    3, 'Units', sample['Units'].cast(pa.int64())
                )
                # Some drivers assign no physical type to all-null results.
                return sample.set_column(2, 'Blank', pa.nulls(len(sample)))
            if isinstance(request, p.CountRows):
                self.asked.append(request)
                (condition,) = request.filters
                assert isinstance(condition, p.NotNull)
                return pa.table(
                    {'rows': [len(data) - data[condition.column].null_count]}
                )
            return super().answer(request, expected)

    data = pa.Table.from_pandas(
        readings()[['SaleKey', 'Rare', 'Blank']], preserve_index=False
    )
    data = data.append_column('Units', pa.array([3.5] + [1.0] * 1999))
    source = Seeded({'Sales': data})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = Schema.from_source(source, check_keys=False, **GRAPH)
    assert schema['Sales']['Blank'].dtype == 'float64'
    assert schema['Sales']['Units'].dtype == 'float64'
    requests = [r.name for r in source.asked if not isinstance(r, p.Describe)]
    assert requests == ['preview', 'sample_entities'] + (
        ['count_rows'] * 2 if counts else []
    )
    notes = [str(w.message) for w in caught]
    assert not any('Rare is empty' in note for note in notes)
    assert any('Blank is empty' in note for note in notes) == counts
    assert sum('could not be confirmed' in note for note in notes) == (
        0 if counts else 2
    )


@pytest.mark.parametrize(
    ('saved', 'incoming'),
    [
        ([1, 2, 3], [1.0, 2.0, 3.5]),
        ([1.0, 2.0, 3.0], [1, 2, 2**53 + 1]),
    ],
)
def test_a_later_numeric_read_must_round_trip(saved, incoming):
    data = pa.table({'SaleKey': [1, 2, 3], 'Units': saved})
    source = BatchedSource({'Sales': data})
    schema = Schema.from_source(source, **GRAPH)
    source.tables['Sales'] = data.set_column(1, 'Units', pa.array(incoming))
    query = PredictiveQuery(
        'PREDICT Sales.Units FOR EACH Sales.SaleKey', schema
    )
    with pytest.raises(
        StructuredDataError, match='Units.*without losing values'
    ):
        query.labels(3)
