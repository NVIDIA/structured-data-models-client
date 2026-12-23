# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A late monthly total must never become the following month's answer."""

import runpy
import warnings
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship

EXAMPLE = (
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_monthly_totals.py'
)
QUERY = (
    'PREDICT LAST(Sales.Amount, 0, 1, months) FOR EACH Customers.CustomerKey'
)
GRAPH = dict(
    primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleID'},
    relationships=[
        Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
    ],
    time_columns={'Sales': 'Cutoff'},
)
CUTOFFS = {
    'sales_2024_02': pd.Timestamp('2024-03-01'),
    'sales_2024_03': pd.Timestamp('2024-04-01'),
    'sales_2024_04': pd.Timestamp('2024-05-01'),
}


def reports():
    totals = pd.DataFrame(
        {
            'CustomerKey': ['C1', '007', 'C3'],
            'sales_2024_02': [20, 8, 9],
            'sales_2024_03': [30, 7, 8],
            'sales_2024_04': [None, 0, 40],
        }
    )
    published = pd.DataFrame(
        {
            'CustomerKey': ['007', 'C3', 'C1'],
            'sales_2024_04': pd.Timestamp('2024-05-01'),
            'sales_2024_03': pd.to_datetime(
                ['2024-04-01', None, '2024-04-03'], utc=True
            ).tz_convert('America/Los_Angeles'),
            'sales_2024_02': pd.Timestamp('2024-03-01'),
        }
    )
    return totals, published


def prepared_data():
    totals, published = reports()
    sales = runpy.run_path(EXAMPLE)['prepare_monthly_totals'](
        totals, published, confirmed_cutoffs=CUTOFFS
    )
    assert set(sales) == {'SaleID', 'CustomerKey', 'Cutoff', 'Amount'}
    return {'Customers': totals[['CustomerKey']], 'Sales': sales}


def check_answers(schema):
    query = PredictiveQuery(QUERY, schema)
    for start, expected in [
        ('2024-03-01', {'007': 7}),
        ('2024-04-01', {'007': 0, 'C3': 40}),
    ]:
        labels = query.labels(10, anchor_time=pd.Timestamp(start))
        assert labels.ENTITY.is_unique
        assert labels.set_index('ENTITY').TARGET.to_dict() == expected


@pytest.mark.parametrize('source', SOURCES)
def test_monthly_answers_use_their_own_cutoff(source, tmp_path):
    with described(source, prepared_data(), GRAPH, tmp_path) as schema:
        check_answers(schema)


def test_preview_and_confirmation_protect_the_source():
    example = runpy.run_path(EXAMPLE)
    preview = example['preview_monthly_totals']
    prepare = example['prepare_monthly_totals']
    totals, published = reports()
    original = totals.copy()
    sample = preview(totals)
    assert sample.CustomerKey.tolist() == ['C1'] * 3
    assert sample.SalesMonth.tolist() == list(
        pd.date_range('2024-02-01', periods=3, freq='MS')
    )
    assert sample.set_index('Field').Cutoff.to_dict() == CUTOFFS
    assert sample.Amount.iloc[:2].tolist() == [20, 30] and pd.isna(
        sample.Amount.iloc[2]
    )
    with pytest.raises(ValueError, match='2024-04-01.*is supported'):
        prepare(
            totals,
            published,
            confirmed_cutoffs={
                **CUTOFFS,
                'sales_2024_03': pd.Timestamp('2024-04-03'),
            },
        )
    with pytest.raises(ValueError, match='cutoff'):
        prepare(totals, published, confirmed_cutoffs={})
    with pytest.raises(ValueError, match='publication'):
        prepare(
            totals,
            published.drop(columns='sales_2024_03'),
            confirmed_cutoffs=CUTOFFS,
        )
    with pytest.raises(ValueError, match='three'):
        preview(totals.iloc[:, :3])
    with pytest.raises(ValueError, match='sales_03_04'):
        preview(totals.assign(sales_03_04=10))
    for bad in [
        published.iloc[:2],
        published.assign(CustomerKey=['C1', 'C1', 'C3']),
        published.assign(CustomerKey=['C1', '007', None]),
    ]:
        with pytest.raises(ValueError, match='CustomerKey'):
            prepare(totals, bad, confirmed_cutoffs=CUTOFFS)
    prepare(totals, published, confirmed_cutoffs=CUTOFFS)
    pd.testing.assert_frame_equal(totals, original)
    pd.testing.assert_frame_equal(published, reports()[1])


def test_blanked_totals_are_counted_by_month():
    totals, published = reports()
    prepare = runpy.run_path(EXAMPLE)['prepare_monthly_totals']
    late = published.assign(
        sales_2024_03=pd.Timestamp('2024-04-03'),
        sales_2024_04=pd.Timestamp('2024-05-03'),
    )
    with pytest.warns(
        UserWarning, match=r': sales_2024_03 \(3\), sales_2024_04 \(2\)\.$'
    ):
        prepare(totals, late, confirmed_cutoffs=CUTOFFS)
    on_time = published.assign(sales_2024_03=pd.Timestamp('2024-04-01'))
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        prepare(totals, on_time, confirmed_cutoffs=CUTOFFS)


def test_sale_ids_survive_new_customers_and_reordered_rows():
    totals, published = reports()
    prepare = runpy.run_path(EXAMPLE)['prepare_monthly_totals']
    before = prepare(totals, published, confirmed_cutoffs=CUTOFFS)
    assert before.SaleID.is_unique
    grown = [
        pd.concat([table.iloc[1:2].assign(CustomerKey='A0'), table.iloc[::-1]])
        for table in (totals, published)
    ]
    after = prepare(*grown, confirmed_cutoffs=CUTOFFS)
    keys = ['CustomerKey', 'Cutoff']
    pd.testing.assert_frame_equal(
        after.set_index('SaleID').loc[before.SaleID, keys],
        before.set_index('SaleID')[keys],
    )


def test_masking_a_late_integer_keeps_other_amounts_exact():
    totals, published = reports()
    prepare = runpy.run_path(EXAMPLE)['prepare_monthly_totals']
    totals['sales_2024_04'] = [1, 0, 40]
    totals.loc[1, 'sales_2024_03'] = 2**53 + 1
    rows = prepare(totals, published, confirmed_cutoffs=CUTOFFS)
    march = rows[rows.Cutoff == pd.Timestamp('2024-04-01')].Amount
    assert march.isna().sum() == 2
    assert int(march.dropna().item()) == 2**53 + 1
    totals['sales_2024_04'] = [0.5, 0, 40]
    with pytest.raises(ValueError, match='precision'):
        prepare(totals, published, confirmed_cutoffs=CUTOFFS)
