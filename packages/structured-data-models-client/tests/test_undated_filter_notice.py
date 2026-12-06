# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Undated filters keep their labels and give one suppressible historical notice."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from generated_sources import InMemorySource, arrow, opened

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client import provider as p
from sdm_client.core.warnings import SDMWarning

ANCHOR = pd.Timestamp('2024-03-01')
SOURCES = ['frames', 'duckdb', 'sqlite', 'postgres', 'custom', 'partial']
NOTICE = (
    '[UNDATED_FILTER_VALUES] This filter uses supplied values for all dates. '
    'Historical values are not reconstructed.'
)
QUERY = (
    'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.id '
    "WHERE stores.status = 'Open'"
)


class PartialSource(InMemorySource):
    """A non-SQL Source overreturns optional filters, but honors NotNull."""

    def capabilities(self):
        return p.Capabilities(
            fallback=p.Fallback(max_rows=10_000, max_bytes=2**24),
            filters=frozenset({p.FilterKind.IN, p.FilterKind.COMPARE}),
        )

    def answer(self, request, expected):
        if not isinstance(request, p.Scan):
            return super().answer(request, expected)
        rows = self.tables[request.table.table]
        for condition in request.filters:
            if isinstance(condition, p.NotNull):
                rows = rows.filter(pc.is_valid(rows[condition.column]))
        rows = rows.select(list(request.columns))
        rows = rows.take(pa.array(range(rows.num_rows - 1, -1, -1)))
        if request.limit is not None:
            rows = rows.slice(0, request.limit)
        return pa.Table.from_batches(rows.to_batches(max_chunksize=2))


def tables():
    sales = [
        (i, customer, amount, ANCHOR + pd.Timedelta(days=day))
        for i, (customer, day, amount) in enumerate(
            (customer, day, amount + customer)
            for customer in range(6)
            for day, amount in [(-60, 0.0), (1, 10.0), (30, 20.0), (90, 0.0)]
        )
    ]
    return {
        'stores': pd.DataFrame(
            {'id': [0, 1, 2], 'status': ['Open', 'Closed', None]}
        ),
        'customers': pd.DataFrame(
            {
                'id': range(6),
                'store_id': pd.Series([0, 0, 1, 1, 2, None], dtype='Int64'),
            }
        ),
        'sales': pd.DataFrame(
            sales, columns=['id', 'customer_id', 'amount', 'at']
        ),
    }


@contextmanager
def described(kind, tmp_path, *, inferred_clock=False):
    data = tables()
    links = [
        Relationship('sales', 'customer_id', 'customers', 'id'),
        Relationship('customers', 'store_id', 'stores', 'id'),
    ]
    times = {'sales': 'at'}
    if inferred_clock:
        data['orders'] = data['sales'][['id', 'customer_id', 'at']].copy()
        data['sales'] = data['sales'][['id', 'amount']].assign(
            order_id=data['sales'].id
        )
        times = {'orders': 'at'}
        links = [
            Relationship('sales', 'order_id', 'orders', 'id'),
            Relationship('orders', 'customer_id', 'customers', 'id'),
            Relationship('customers', 'store_id', 'stores', 'id'),
        ]
    with opened(
        'custom' if kind == 'partial' else kind, data, tmp_path
    ) as source:
        if kind == 'partial':
            source = PartialSource(
                {name: arrow(frame) for name, frame in data.items()}
            )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            describe = (
                Schema.from_data if source is None else Schema.from_source
            )
            schema = describe(
                data if source is None else source,
                primary_keys={name: 'id' for name in data},
                time_columns=times,
                relationships=links,
            )
        yield schema


def materialize(query, **options):
    return query.materialize(
        indices=[4, 5],
        context_indices=list(range(6)),
        num_context_samples=2,
        anchor_time=ANCHOR + pd.Timedelta(days=60),
        context_anchor_time=ANCHOR,
        **options,
    )


def labels(request):
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    return dict(
        zip(
            frame['__kumo_entity_ref_0'].astype(int),
            frame['TARGET'],
            strict=True,
        )
    )


def notices(caught):
    return [
        str(w.message)
        for w in caught
        if 'UNDATED_FILTER_VALUES' in str(w.message)
    ]


@pytest.mark.parametrize('kind', SOURCES)
def test_undated_filter_notice_is_once_across_batches_and_reruns(
    kind, tmp_path
):
    with described(kind, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            first = materialize(query, rows_per_call=1)
            again = materialize(query, rows_per_call=2)
        assert labels(first) == labels(again) == {0: 30.0, 1: 32.0}
        assert len(first.payloads) == 2
        assert notices(caught) == [NOTICE]


def test_changed_filter_configuration_gets_a_new_notice(tmp_path):
    with described('frames', tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            materialize(query)
            query.text = QUERY.replace("'Open'", "'Closed'")
            closed = materialize(query)
            materialize(query)
        assert labels(closed) == {2: 34.0, 3: 36.0}
        assert notices(caught) == [NOTICE, NOTICE]


def test_notice_can_be_suppressed_without_changing_results(tmp_path):
    with described('partial', tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.filterwarnings(
                'ignore',
                message=r'\[UNDATED_FILTER_VALUES\]',
                category=SDMWarning,
            )
            request = materialize(query)
            warnings.simplefilter('always')
            materialize(query)
        assert labels(request) == {0: 30.0, 1: 32.0}
        assert notices(caught) == []


def test_an_independent_query_gets_its_own_notice(tmp_path):
    with described('frames', tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            materialize(PredictiveQuery(QUERY, schema))
            materialize(PredictiveQuery(QUERY, schema))
        assert notices(caught) == [NOTICE, NOTICE]


def test_changed_clock_configuration_gets_a_new_notice(tmp_path):
    with described('frames', tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            first = materialize(query)
            query.window_on = 'sales'
            changed = materialize(query)
            materialize(query)
        assert labels(first) == labels(changed) == {0: 30.0, 1: 32.0}
        assert notices(caught) == [NOTICE, NOTICE]


def test_concurrent_custom_source_calls_share_the_notice(tmp_path):
    with described('partial', tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        start = Barrier(4)

        def run():
            start.wait()
            return query.labels(2, anchor_time=ANCHOR)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: run(), range(4)))
        for frame in results:
            assert dict(zip(frame.ENTITY, frame.TARGET, strict=True)) == {
                0: 30.0,
                1: 32.0,
            }
        assert notices(caught) == [NOTICE]


@pytest.mark.parametrize('kind', SOURCES)
def test_labels_and_materialize_share_the_query_notice_lifetime(kind, tmp_path):
    with described(kind, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            first = query.labels(2, anchor_time=ANCHOR)
            again = query.labels(2, anchor_time=ANCHOR)
            materialize(query)
        pd.testing.assert_frame_equal(first, again)
        assert dict(zip(first.ENTITY, first.TARGET, strict=True)) == {
            0: 30.0,
            1: 32.0,
        }
        assert notices(caught) == [NOTICE]


@pytest.mark.parametrize('kind', SOURCES)
def test_an_inferred_clock_keeps_the_same_notice_configuration(kind, tmp_path):
    with described(kind, tmp_path, inferred_clock=True) as schema:
        query = PredictiveQuery(QUERY, schema)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            extracted = query.labels(2, anchor_time=ANCHOR)
            request = materialize(query)
        assert (
            dict(zip(extracted.ENTITY, extracted.TARGET, strict=True))
            == labels(request)
            == {0: 30.0, 1: 32.0}
        )
        assert notices(caught) == [NOTICE]


def test_the_table_of_an_inferred_clock_is_treated_as_dated(tmp_path):
    with described('partial', tmp_path, inferred_clock=True) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(sales.amount WHERE sales.amount >= 0, 0, 30, days) FOR EACH customers.id',
            schema,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            query.labels(2, anchor_time=ANCHOR)
            materialize(query)
        assert notices(caught) == []


@pytest.mark.parametrize(
    'text',
    [
        'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.id',
        "PREDICT sales.amount FOR EACH sales.id WHERE stores.status = 'Open'",
        'PREDICT SUM(sales.amount WHERE sales.amount > 5, 0, 30, days) FOR EACH customers.id',
    ],
)
def test_unaffected_queries_do_not_get_the_notice(text, tmp_path):
    with described('frames', tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            PredictiveQuery(text, schema).labels(2, anchor_time=ANCHOR)
        assert notices(caught) == []
