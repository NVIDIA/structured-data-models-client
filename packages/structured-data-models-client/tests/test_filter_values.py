# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A filter value is checked against its column, independently of the sample."""

import pandas as pd
import pytest
from shop_on_three_sources import ANCHOR, KEYS, LINKS, SOURCES, asked, tables
from test_linked_dates import described

from sdm_client import PredictiveQuery, Schema, StructuredDataError

GRAPH = dict(
    primary_keys=KEYS, relationships=LINKS, time_columns={'orders': 'at'}
)
SUM = 'PREDICT SUM(orders.amount WHERE orders.item {}, 0, 30, days) FOR EACH users.user_id'


@pytest.mark.parametrize('source', [*SOURCES, 'partner', 'sqlite', 'postgres'])
def test_validate_each_literal_outside_the_target_window(source, tmp_path):
    data = tables()
    data['orders'].loc[0, 'item'] = 'Paid'
    with described(source, data, GRAPH, tmp_path) as schema:

        def labels(clause):
            return PredictiveQuery(SUM.format(clause), schema).labels(
                30, anchor_time=ANCHOR
            )

        frame = labels("= 'Paid'")
        assert len(frame) == 30
        assert (frame.TARGET == 0).all()
        exclusion = SUM.replace(
            'orders.item {}', "NOT (orders.item = 'absent')"
        )
        negated = PredictiveQuery(exclusion, schema).labels(
            30, anchor_time=ANCHOR
        )
        assert negated.equals(labels("!= 'absent'"))
        positive = SUM.replace(
            'orders.item {}', "NOT (orders.item != 'absent')"
        )
        with pytest.raises(StructuredDataError, match='Unknown value'):
            PredictiveQuery(positive, schema).labels(30, anchor_time=ANCHOR)
        for clause in ["= 'paid'", "IN ('x', ' PAID ')"]:
            with pytest.raises(
                StructuredDataError, match='[Uu]nknown value'
            ) as caught:
                labels(clause)
            assert caught.value.details['suggestions'] == ['Paid']
            assert 'orders.item' in str(caught.value)
        with pytest.raises(StructuredDataError) as typo:
            labels("= 'Piad'")
        assert typo.value.details['suggestions'] == []
        with pytest.raises(StructuredDataError) as several:
            labels("IN ('Pendng', 'Refundd', 'Paid')")
        assert several.value.details['values'] == ['Pendng', 'Refundd']
        assert all(v in str(several.value) for v in ('Pendng', 'Refundd'))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partner'])
def test_nested_filters_and_suggestion_limit(source, tmp_path):
    data = tables()
    values = ['x', ' X', 'x ', ' X ', ' x', 'x  ', 'xx', None]
    data['orders'].loc[:7, 'item'] = values
    got = asked(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id '
        "WHERE COUNT(orders.* WHERE orders.item = 'X', -INF, 0) > 0",
        source,
        tmp_path,
        data=data,
    )
    assert got.error is not None
    assert got.error.details['suggestions'] == sorted(values[:6])[:5]


@pytest.mark.parametrize('source', [*SOURCES, 'partner'])
def test_numeric_categories_are_checked_but_measures_are_not(source, tmp_path):
    data = tables()
    data['orders']['code'] = data['orders'].item.map({'x': 1, 'y': 2, 'z': 3})
    for column in ['code', 'amount']:
        got = asked(
            f'PREDICT COUNT(orders.* WHERE orders.{column} IN (1, 99), '
            '0, 30, days) FOR EACH users.user_id',
            source,
            tmp_path,
            data=data,
            stypes={
                ('orders', 'code'): 'categorical',
                ('orders', 'amount'): 'numerical',
            },
        )
        if column == 'code':
            assert got.error is not None
            assert got.error.details['value'] == '99'
            assert 'case' not in str(got.error)
        else:
            assert got.error is None, got.error


@pytest.mark.parametrize('membership', [True, False])
def test_duplicate_rows_do_not_force_a_full_column_read(membership):
    from dataclasses import replace

    from generated_sources import arrow
    from test_source_optimized import OptimizedSource

    from sdm_client import provider as p

    class Filtered(OptimizedSource):
        def capabilities(self):
            kinds = {p.FilterKind.COMPARE}
            if membership:
                kinds.update({p.FilterKind.IN, p.FilterKind.ALL_OF})
            return replace(super().capabilities(), filters=frozenset(kinds))

    data = tables()
    data['orders']['item'] = 'x'
    data['orders'].loc[[101, 202], 'item'] = ['y', 'z']
    data['orders']['code'] = data['orders'].item.map(
        {'x': 1.5, 'y': 2.5, 'z': 3.5}
    )
    source = Filtered({k: arrow(v) for k, v in data.items()})
    schema = Schema.from_source(source, **GRAPH)
    schema['orders']['code'].stype = 'categorical'
    source.requests.clear()
    query = PredictiveQuery(SUM.format("IN ('x', 'y', 'z')"), schema)
    assert len(query.labels(30, anchor_time=ANCHOR)) == 30
    probes = [
        read
        for read in source.requests
        if isinstance(read, p.Scan)
        and 'item' in read.columns
        and 'amount' not in read.columns
    ]
    assert probes and all(
        read.filters and 0 < read.limit <= 3 for read in probes
    )
    source.limit = 75
    clause, absent = (
        ('orders.code IN (2.5, 8.5, 9.5)', ['8.5', '9.5'])
        if membership
        else (
            "orders.item IN ('absent', 'other', 'y', 'z')",
            ['absent', 'other'],
        )
    )
    missing = PredictiveQuery(SUM.replace('orders.item {}', clause), schema)
    with pytest.raises(StructuredDataError, match='Unknown value') as caught:
        missing.labels(30, anchor_time=ANCHOR)
    assert caught.value.details['values'] == absent
    if membership:
        ranges = [
            read.filters
            for read in source.requests
            if isinstance(read, p.Scan)
            and 'code' in read.columns
            and read.limit == 1
        ]
        assert len(ranges) == 3  # One comparison per literal without AnyOf.


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_filter_validation_preserves_the_first_row_of_a_repeated_key(
    source, tmp_path
):
    data = tables()
    orders = data['orders']
    orders['item'] = 'Pending'
    orders.loc[2, 'at'] = ANCHOR + pd.Timedelta(days=1)
    duplicate = orders.iloc[[2]].assign(item='Paid', amount=100.0)
    hidden = orders.iloc[[1]].assign(item='Duplicate')
    orders.loc[4, ['item', 'at']] = ['Undated', pd.NaT]
    # A separate, older order makes Paid a valid value.
    orders.loc[3, 'item'] = 'Paid'
    data['orders'] = pd.concat(
        [orders.iloc[:3], duplicate, hidden, orders.iloc[3:]], ignore_index=True
    )
    with described(source, data, GRAPH, tmp_path) as schema:
        invalid = PredictiveQuery(
            SUM.format("IN ('Duplicate', 'Undated')"), schema
        )
        with pytest.raises(
            StructuredDataError, match='Unknown value'
        ) as caught:
            invalid.labels(30, anchor_time=ANCHOR)
        assert caught.value.details['values'] == ['Duplicate', 'Undated']
        for clause in ["= 'Paid'", "!= 'Pending'"]:
            query = PredictiveQuery(SUM.format(clause), schema)
            assert query.labels(30, anchor_time=ANCHOR).TARGET.sum() == 0


@pytest.mark.parametrize('extra', [False, True])
def test_only_a_complete_read_can_prove_absence(extra):
    from generated_sources import arrow
    from test_source_streaming import BatchedSource

    data = tables()
    data['orders'].loc[202, 'item'] = 'Paid'
    source = BatchedSource(
        {k: arrow(v) for k, v in data.items()},
        partial=True,
        shuffled=True,
        extra=extra,
        max_bytes=1_000_000,
    )
    schema = Schema.from_source(source, **GRAPH)
    query = PredictiveQuery(SUM.format("= 'paid'"), schema)
    with pytest.raises(StructuredDataError) as caught:
        query.labels(5, anchor_time=ANCHOR)
    assert caught.value.details['suggestions'] == ['Paid']
    source.max_rows = 75
    with pytest.raises(StructuredDataError, match='max_rows'):
        query.labels(5, anchor_time=ANCHOR)


def test_missing_ids_survive_a_failed_suggestion_read():
    from generated_sources import arrow
    from test_source_optimized import OptimizedSource

    from sdm_client import KumoRelational
    from sdm_client import provider as p

    class RefusesHints(OptimizedSource):
        fail = False
        refused = False

        def answer(self, request, expected):
            if (
                self.fail
                and isinstance(request, p.Scan)
                and request.columns == ('id',)
                and not request.filters
                and request.limit
            ):
                self.refused = True
                raise RuntimeError('suggestions unavailable')
            return super().answer(request, expected)

    source = RefusesHints(
        {
            'users': arrow(
                pd.DataFrame({'id': ['a', 'b', 'c'], 'amount': [1, 2, 3]})
            )
        }
    )
    schema = Schema.from_source(source, primary_keys={'users': 'id'})
    source.fail = True
    query = PredictiveQuery('PREDICT users.amount FOR EACH users.id', schema)
    with pytest.raises(StructuredDataError, match='missing.*do not exist'):
        query.materialize(indices=['missing'], model=KumoRelational())
    assert source.refused
    with pytest.raises(StructuredDataError, match='A.*B.*do not exist'):
        query.materialize(indices=['A', 'B'], model=KumoRelational())


@pytest.mark.parametrize('repeated', [False, True])
def test_late_filter_values_survive_dropped_rows(repeated, tmp_path):
    data = tables()
    size = 70_000
    orders = data['orders'].iloc[[0] * size].reset_index(drop=True)
    orders['order_id'] = range(size)
    orders['item'] = 'Pending'
    orders.loc[[5000, size - 1], 'item'] = 'Paid'
    orders.loc[5000, 'at'] = pd.NaT
    orders.loc[size - 1, ['at', 'amount']] = [
        ANCHOR + pd.Timedelta(days=1),
        31.0,
    ]
    if repeated:
        orders.loc[1, 'order_id'] = 0
    data['orders'] = orders
    with described(
        'duckdb', data, {**GRAPH, 'check_keys': repeated}, tmp_path
    ) as schema:
        query = PredictiveQuery(SUM.format("= 'Paid'"), schema)
        assert query.labels(30, anchor_time=ANCHOR).TARGET.sum() == 31
        typo = PredictiveQuery(
            SUM.format("IN ('Pending', 'Pendng', 'Refundd')"), schema
        )
        with pytest.raises(StructuredDataError) as caught:
            typo.labels(30, anchor_time=ANCHOR)
        assert caught.value.details['values'] == ['Pendng', 'Refundd']


@pytest.mark.parametrize('decimal', [False, True])
def test_numeric_range_probes_stop_when_no_value_matches(
    decimal, monkeypatch, tmp_path
):
    from decimal import Decimal

    from sdm_client._rust import providers

    data = tables()
    codes = data['orders'].item.map({'x': 1.5, 'y': 2.5, 'z': 3.5})
    data['orders']['code'] = codes.map(Decimal) if decimal else codes

    class CountScans(providers.DuckDBProvider):
        scans = 0

        def __call__(self, step, keys=None):
            if step['request']['request'] == 'scan':
                type(self).scans += 1
                assert self.scans <= 3, 'repeated a probe without progress'
            return super().__call__(step, keys)

    with described('duckdb', data, GRAPH, tmp_path) as schema:
        schema['orders']['code'].stype = 'categorical'
        query = PredictiveQuery(
            SUM.replace('orders.item {}', 'orders.code IN (8.5, 9.5)'), schema
        )
        monkeypatch.setattr(providers, 'DuckDBProvider', CountScans)
        with pytest.raises(
            StructuredDataError, match='Unknown value'
        ) as caught:
            query.labels(5, anchor_time=ANCHOR)
        assert caught.value.details['values'] == ['8.5', '9.5']
        assert 0 < CountScans.scans <= 3
