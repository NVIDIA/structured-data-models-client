# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spending uses only order versions and conversion rates known at each cutoff."""

import runpy
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path

import pandas as pd
import pytest
from linked_dates import described
from test_per_value_entities import related

from sdm_client import RelationalTask, Relationship

EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_event_sources.py'
)
DAY = pd.Timestamp('2024-03-01')


def sales():
    orders = pd.DataFrame(
        {
            'Order': list('ABCD'),
            'Buyer': 1,
            'Sold': DAY,
            'Published': DAY,
            'Amount': [10, 10, 10, 1000],
            'Currency': ['USD', 'USD', 'EUR', 'USD'],
            'Unit': ['dollar', 'dollar', 'euro', 'cent'],
            'RateDate': DAY,
            'IsTest': [False, True, False, False],
            'DeletedAt': pd.to_datetime([None] * 3 + ['2024-03-04']),
            'DeletionKnownAt': pd.to_datetime([None] * 3 + ['2024-03-06']),
        }
    )
    cutoffs = pd.DataFrame(
        {
            'ExampleID': [3, 5, 7],
            'Buyer': 1,
            'AsOf': pd.to_datetime(['2024-03-03', '2024-03-05', '2024-03-07']),
            'Complete': True,
        }
    )
    rates = pd.DataFrame(
        {
            'Currency': ['USD', 'EUR', 'USD'],
            'Unit': ['dollar', 'euro', 'cent'],
            'RateDate': DAY,
            'Published': DAY,
            'TargetCurrency': 'USD',
            'TargetUnit': 'cent',
            'Rate': [Decimal('100'), Decimal('110'), Decimal('1')],
        }
    )
    return orders, cutoffs, rates


def prepare(orders, cutoffs, rates, **options):
    rules = dict(
        include_tests=False,
        include_deleted=False,
        target_currency='USD',
        target_unit='cent',
        rounding=ROUND_HALF_EVEN,
    )
    return runpy.run_path(EXAMPLE)['spending_by_cutoff'](
        {'orders': orders},
        cutoffs,
        rates,
        key=['Order'],
        customer='Buyer',
        **(rules | options),
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_later_deletions_rate_and_test_changes_leave_training_intact(
    source, tmp_path
):
    orders, dates, rates = sales()
    history, counts = prepare(orders, dates, rates)
    assert counts.to_dict('list') == {
        'tests': [1, 1, 1],
        'deleted': [0, 0, 1],
        'included': [3, 3, 2],
    }
    assert history.groupby('ExampleID').ConvertedAmount.sum().to_dict() == {
        3: 3100,
        5: 3100,
        7: 2100,
    }
    change = dates.AsOf.iloc[-1]
    orders.loc[3, 'DeletionKnownAt'] = change + pd.Timedelta(days=1)
    updated, _ = prepare(
        pd.concat(
            [orders, orders.iloc[:1].assign(Published=change, IsTest=True)]
        ),
        dates,
        pd.concat(
            [
                rates,
                rates.iloc[[1]].assign(Published=change, Rate=Decimal('120')),
            ]
        ),
    )
    graph = dict(
        primary_keys={
            'Examples': 'ExampleID',
            'Orders': ('ExampleID', 'Order'),
        },
        relationships=[
            Relationship('Orders', 'ExampleID', 'Examples', 'ExampleID')
        ],
        time_columns={'Orders': 'Sold'},
    )
    examples = dates[['ExampleID', 'AsOf']].rename(
        columns={'ExampleID': 'ENTITY', 'AsOf': 'ANCHOR_TIMESTAMP'}
    )
    original = None
    for rows, expected in [(history, [1000, 1100]), (updated, [1000, 1200])]:
        tables = {'Examples': dates[['ExampleID']], 'Orders': rows}
        with described(source, tables, graph, tmp_path) as schema:
            request = schema.materialize_examples(
                RelationalTask('regression', 'Examples'),
                examples.iloc[:2].assign(TARGET=[1, 2]),
                examples.iloc[2:],
            )
        assert (
            sorted(related(request, 'predict', 'Orders').ConvertedAmount)
            == expected
        )
        payload = request.payloads[0]
        inputs = payload['schema'], payload['context']
        if original is not None:
            assert inputs == original
        original = inputs


def test_effective_and_known_boundaries_and_exact_rounding():
    orders, dates, rates = sales()
    orders['Currency'] = orders.Currency.astype('category')
    dates['ExampleID'] = dates.ExampleID.astype('category')
    orders.loc[3, ['DeletionKnownAt', 'DeletedAt']] = dates.AsOf.iloc[1:].array
    orders['Amount'] = [
        Decimal('90071992547409.93'),
        Decimal(0),
        Decimal('-0.05'),
        Decimal(1000),
    ]
    rates.loc[1, 'Rate'] = Decimal('10')
    with localcontext() as ctx:
        ctx.prec = 5
        rows, _ = prepare(orders, dates, rates)
    assert rows[rows.ExampleID == 5].set_index(
        'Order'
    ).ConvertedAmount.to_dict() == {
        'A': 9007199254740993,
        'C': 0,
        'D': 1000,
    }
    assert 'D' not in rows[rows.ExampleID == 7].Order.values
    all_rows, _ = prepare(
        orders,
        dates,
        rates,
        include_tests=True,
        include_deleted=True,
        rounding=ROUND_HALF_UP,
    )
    assert sorted(all_rows[all_rows.ExampleID == 7].ConvertedAmount) == [
        -1,
        0,
        1000,
        9007199254740993,
    ]


def test_missing_or_ambiguous_rules_stop_preparation():
    orders, dates, rates = sales()
    for invalid in [
        rates.assign(Published=dates.AsOf.max()),
        rates.assign(TargetUnit='dollar'),
        rates.assign(Unit='other'),
        rates.assign(Rate=0),
        rates.assign(Rate=1.1),
        pd.concat([rates, rates.iloc[:1].assign(Rate=Decimal('90'))]),
    ]:
        with pytest.raises(ValueError, match='rate|Rate'):
            prepare(orders, dates, invalid)
    for bad in [
        orders.assign(IsTest=None),
        orders.assign(DeletionKnownAt=pd.NaT),
        orders.assign(Currency=''),
        orders.assign(Currency=123),
        orders.assign(Amount=Decimal('1e19')),
        orders.assign(Amount=0.1),
    ]:
        with pytest.raises(ValueError):
            prepare(bad, dates, rates)
    with pytest.raises(ValueError, match='round'):
        prepare(orders, dates, rates, rounding=None)
