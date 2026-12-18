# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A filter value is checked against its column, independently of the sample."""

import pytest
from generated_sources import opened
from shop_on_three_sources import ANCHOR, KEYS, LINKS, SOURCES, asked, tables

from sdm_client import PredictiveQuery, Schema, StructuredDataError

SUM = 'PREDICT SUM(orders.amount WHERE orders.item {}, 0, 30, days) FOR EACH users.user_id'


@pytest.mark.parametrize('source', [*SOURCES, 'partner', 'sqlite', 'postgres'])
def test_validate_each_literal_outside_the_target_window(source, tmp_path):
    data = tables()
    data['orders'].loc[0, 'item'] = 'Paid'
    with opened(source, data, tmp_path) as db:
        options = dict(
            primary_keys=KEYS,
            relationships=LINKS,
            time_columns={'orders': 'at'},
        )
        schema = (
            Schema.from_data(data, **options)
            if db is None
            else Schema.from_source(db, **options)
        )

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


@pytest.mark.parametrize('source', [*SOURCES, 'partner', 'sqlite', 'postgres'])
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
    schema = Schema.from_source(
        source,
        primary_keys=KEYS,
        relationships=LINKS,
        time_columns={'orders': 'at'},
    )
    query = PredictiveQuery(SUM.format("= 'paid'"), schema)
    with pytest.raises(StructuredDataError) as caught:
        query.labels(5, anchor_time=ANCHOR)
    assert caught.value.details['suggestions'] == ['Paid']
    source.max_rows = 75
    with pytest.raises(StructuredDataError, match='max_rows'):
        query.labels(5, anchor_time=ANCHOR)
