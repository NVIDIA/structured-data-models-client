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
                kinds.add(p.FilterKind.IN)
            return replace(super().capabilities(), filters=frozenset(kinds))

    data = tables()
    data['orders']['item'] = 'x'
    data['orders'].loc[[101, 202], 'item'] = ['y', 'z']
    source = Filtered({k: arrow(v) for k, v in data.items()})
    schema = Schema.from_source(source, **GRAPH)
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


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_filter_validation_preserves_the_first_row_of_a_repeated_key(
    source, tmp_path
):
    data = tables()
    orders = data['orders']
    orders['item'] = 'Pending'
    orders.loc[2, 'at'] = ANCHOR + pd.Timedelta(days=1)
    duplicate = orders.iloc[[2]].assign(item='Paid', amount=100.0)
    # A separate, older order makes Paid a valid value.
    orders.loc[3, 'item'] = 'Paid'
    data['orders'] = pd.concat(
        [orders.iloc[:3], duplicate, orders.iloc[3:]], ignore_index=True
    )
    with described(source, data, GRAPH, tmp_path) as schema:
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
