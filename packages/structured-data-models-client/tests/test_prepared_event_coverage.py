# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check source coverage before interpreting a daily sales total."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from linked_dates import described
from test_source_streaming import GeneratedSource

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

example = runpy.run_path(
    Path(__file__).resolve().parents[3]
    / 'examples/local/prepared_event_coverage.py'
)
review = example['review_event_tables']
checked_history = example['checked_history']
require_history = example['require_history']
day_end = example['calendar_day_end']
DAY = pd.Timestamp('2024-03-01')


def test_review_uses_existing_statistics_then_one_shared_read_budget():
    orders = pd.DataFrame(
        {'Sold': [DAY, DAY - pd.Timedelta(days=1)], 'Amount': [20, 30]}
    )
    catalog = {
        'CurrentOrders': dict(
            kind='view',
            columns=['UnitsOnHand'],
            rows=500,
            last=pd.Timestamp('2023-12-31'),
        ),
        'paid': dict(
            kind='view',
            origin='orders where paid',
            estimated_rows=0,
            columns=orders.columns,
        ),
        'archive': dict(first=orders.Sold.min(), last=DAY, rows=2),
        'remote': dict(columns=orders.columns),
    }
    frames = {
        'recent': orders.iloc[:0],
        'archive': orders,
        'a': orders,
        'b': orders,
    }
    report = review(
        catalog,
        frames=frames,
        date='Sold',
        required=['Amount'],
        since=DAY,
        max_rows=2,
    )
    assert set(report.index) == set(catalog) | set(frames)
    assert 'empty' in report.at['recent', 'review']
    assert 'Amount' in report.at['CurrentOrders', 'review']
    assert 'before' in report.at['CurrentOrders', 'review']
    assert report.at['paid', 'origin'] == 'orders where paid'
    assert report.at['paid', 'rows'] == 'estimated 0'
    assert 'empty' not in report.at['paid', 'review']
    assert report.at['remote', 'rows'] == 'unknown'
    assert report.at['archive', 'last'] == report.at['a', 'last'] == DAY
    assert pd.isna(report.at['b', 'last'])
    assert report.at['b', 'rows'] == '2'
    # A filtered copy cannot reuse the unfiltered table's bounds.
    filtered = review(
        catalog,
        frames={'archive': orders.iloc[1:]},
        date='Sold',
        required=['Amount'],
        since=DAY,
    )
    assert pd.isna(filtered.at['archive', 'last'])
    assert 'snapshot' in filtered.at['archive', 'review']


def spending(catalog, intervals):
    return checked_history(
        'March 1 spending',
        catalog=catalog,
        entities=['Customers'],
        required={'Orders': (DAY, DAY + pd.DateOffset(days=1))},
        confirmed={'Orders': intervals},
        excluded=['Profiles'],
    )


def test_stop_before_reading_incomplete_or_missing_history():
    before, after = DAY - pd.Timedelta(days=2), DAY + pd.Timedelta(days=2)
    catalog = {
        'Customers': {},
        'Orders': {'rows': 100, 'first': before, 'last': after},
    }
    complete = [(before, after)]
    for sources, coverage, reason in [
        ({'Customers': {}}, complete, 'Orders is missing'),
        ({**catalog, 'Orders': {'rows': 0}}, complete, 'Orders is empty'),
        (catalog, [], 'unconfirmed history'),
        (
            catalog,
            [(before, DAY), (DAY + pd.Timedelta(days=1), after)],
            'unconfirmed history',
        ),
    ]:
        with pytest.raises(ValueError) as error, spending(sources, coverage):
            pytest.fail('Must stop before fetching labels')
        for text in (
            'March 1 spending',
            'Orders',
            reason,
            'Profiles',
            'another schema or source',
        ):
            assert text in str(error.value)


def test_source_failure_preserves_sdk_error_without_claiming_empty_data():
    source = GeneratedSource(fail=True)
    end = DAY + pd.DateOffset(days=1)
    with (
        pytest.raises(StructuredDataError) as error,
        checked_history(
            'March 1 spending',
            catalog={'events': {'estimated_rows': 0}},
            required={'events': (DAY, end)},
            confirmed={'events': [(DAY, end)]},
        ),
    ):
        Schema.from_source(
            source, primary_keys={'events': 'id'}, check_keys=False
        )
    assert error.value.code == 'PROVIDER_ERROR'
    assert error.value.details == error.value.__cause__.details
    assert 'March 1 spending' in str(error.value)
    assert 'empty' not in str(error.value)


def test_confirm_each_source_and_interval_independently_of_row_dates():
    jan, feb, gap = map(
        pd.Timestamp, ['2024-01-01', '2024-02-01', '2024-02-02']
    )
    needed = {'archive': (jan, DAY)}
    confirmed = {'archive': [(feb, DAY), (jan, feb)]}
    require_history(['archive'], required=needed, confirmed=confirmed)
    with pytest.raises(ValueError, match='archive'):
        require_history(['paid'], required=needed, confirmed=confirmed)
    for intervals in [
        [],
        [(jan, feb), (gap, DAY)],
        [(jan, pd.NaT)],
        [(jan, DAY.tz_localize('UTC'))],
    ]:
        with pytest.raises(ValueError, match='archive'):
            require_history(
                ['archive'], required=needed, confirmed={'archive': intervals}
            )
    with pytest.raises(ValueError, match='once'):
        require_history(
            ['archive', 'archive'], required=needed, confirmed=confirmed
        )
    with pytest.raises(ValueError, match='paid'):
        require_history(
            ['paid'], required={'paid': (jan, DAY)}, confirmed=confirmed
        )


def test_local_day_ends_follow_the_calendar_across_both_clock_changes():
    stamps = pd.Series(
        pd.to_datetime(
            [
                '2024-03-10 08:00',
                '2024-03-11 06:59',
                '2024-03-11 07:00',
                '2024-11-03 08:30',
                '2024-11-03 09:30',
                '2024-11-04 07:59',
                '2024-11-04 08:00',
            ],
            utc=True,
        )
    )
    days = pd.Series(
        pd.to_datetime(
            ['2024-03-10'] * 2
            + ['2024-03-11']
            + ['2024-11-03'] * 3
            + ['2024-11-04']
        )
    )
    ends = day_end(stamps, zone='America/Los_Angeles')
    assert ends.tolist() == day_end(days, zone=None).tolist()
    assert ends.tolist() == (days + pd.Timedelta(days=1)).tolist()
    with pytest.raises(ValueError, match='zone'):
        day_end(days, zone='UTC')
    with pytest.raises(ValueError, match='date'):
        day_end(stamps.dt.tz_localize(None), zone=None)


@pytest.mark.parametrize('source', SOURCES)
def test_whole_day_includes_midnight_and_afternoon_only(source, tmp_path):
    sold = pd.Series(
        pd.to_datetime(
            [
                '2024-02-29 13:00',
                '2024-03-01 00:00',
                '2024-03-01 15:00',
                '2024-03-02 00:00',
            ]
            + ['2024-02-28 00:00'] * 6,
            utc=True,
        )
    )
    orders = pd.DataFrame(
        {
            'ID': range(len(sold)),
            'Buyer': [1] * 4 + [2] * 6,
            'Closed': day_end(sold, zone='UTC'),
            'Amount': [75, 20, 30, 100] + [1] * 6,
        }
    )
    graph = dict(
        primary_keys={'Customers': 'ID', 'Orders': 'ID'},
        time_columns={'Orders': 'Closed'},
        relationships=[Relationship('Orders', 'Buyer', 'Customers', 'ID')],
    )
    tables = {'Customers': pd.DataFrame({'ID': [1, 2]}), 'Orders': orders}
    with described(source, tables, graph, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Orders.Amount, 0, 1, days) FOR EACH Customers.ID',
            schema,
        )
        catalog = {t.name: {} for t in schema.metadata_report().tables}
        with spending(catalog, [(DAY, DAY + pd.DateOffset(days=1))]):
            labels = query.labels(10, anchor_time=DAY)
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 50, 2: 0}
