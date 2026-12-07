# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit duration and promotion preparation feeds ordinary numeric targets."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship


@pytest.fixture(scope='module')
def prepare():
    return runpy.run_path(
        Path(__file__).resolve().parents[3]
        / 'examples/local/prepared_targets.py'
    )


@pytest.mark.parametrize('source', SOURCES)
def test_prepared_durations_preserve_units_missing_and_signed_values(
    prepare, source, tmp_path
):
    values = pd.Series(
        pd.to_timedelta([7200, -0.5, None, 0, 1.25], unit='s'), name='Duration'
    )
    seconds = prepare['duration_seconds'](values)
    assert seconds.dropna().tolist() == [7200.0, -0.5, 0.0, 1.25]
    assert seconds.isna().tolist() == values.isna().tolist()
    with described(
        source,
        {
            'Events': pd.DataFrame(
                {
                    'EventID': range(5),
                    'DurationSeconds': seconds,
                    'CustomerKey': [0] * 5,
                    'RecordedAt': pd.to_datetime(
                        [
                            '2024-03-02',
                            '2024-03-03',
                            '2024-03-01',
                            '2024-03-05',
                            '2024-03-06',
                        ]
                    ),
                }
            ),
            'Customers': pd.DataFrame({'CustomerKey': [0]}),
        },
        {
            'primary_keys': {'Events': 'EventID', 'Customers': 'CustomerKey'},
            'time_columns': {'Events': 'RecordedAt'},
            'relationships': [
                Relationship(
                    'Events', 'CustomerKey', 'Customers', 'CustomerKey'
                )
            ],
        },
        tmp_path,
    ) as schema:
        labels = PredictiveQuery(
            'PREDICT Events.DurationSeconds FOR EACH Events.EventID', schema
        ).labels(100)
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            0: 7200.0,
            1: -0.5,
            3: 0.0,
            4: 1.25,
        }
        totals = PredictiveQuery(
            'PREDICT SUM(Events.DurationSeconds, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
        ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
        assert totals.set_index('ENTITY').TARGET.to_dict() == {0: 7200.75}


def test_duration_conversion_refuses_unknown_units_by_column_name(prepare):
    for values in [['2 months'], [7200], ['two hours']]:
        with pytest.raises(ValueError, match='Duration'):
            prepare['duration_seconds'](pd.Series(values, name='Duration'))


def promotion_data():
    promotions = pd.DataFrame(
        {
            'PromotionID': range(6),
            'ProductKey': [1, 1, 2, 3, 1, 4],
            'StartDate': pd.to_datetime(
                [
                    '2024-03-01',
                    '2024-03-05',
                    '2024-03-01',
                    '2024-03-01',
                    '2024-04-01',
                    '2024-03-01',
                ]
            ),
            'EndDate': pd.to_datetime(
                [
                    '2024-03-07',
                    '2024-03-09',
                    '2024-03-07',
                    '2024-03-07',
                    '2024-04-07',
                    '2024-03-07',
                ]
            ),
        }
    )
    sales = pd.DataFrame(
        {
            'SaleKey': range(8),
            'ProductKey': [1, 1, 1, 1, 1, 1, 2, 4],
            'PurchasedAt': pd.to_datetime(
                [
                    '2024-02-28',
                    '2024-03-01',
                    '2024-03-05',
                    '2024-03-07',
                    '2024-03-09',
                    '2024-04-05',
                    '2024-03-05',
                    '2024-03-05',
                ]
            ),
            'Amount': [2.0, 10.0, 20.0, 30.0, 40.0, 500.0, 7.0, None],
        }
    )
    return promotions, sales


@pytest.mark.parametrize('source', SOURCES)
def test_prepared_promotion_totals_and_history_are_independent(
    prepare, source, tmp_path
):
    promotions, sales = promotion_data()
    # EndDate is a calendar date: purchases later on that date still count.
    sales.loc[3, 'PurchasedAt'] += pd.Timedelta(hours=12)
    promotions = prepare['promotion_totals'](
        promotions, sales, observed_through=pd.Timestamp('2024-03-31')
    )
    assert promotions.TotalSales[:4].tolist() == [60.0, 90.0, 7.0, 0.0]
    assert promotions.TotalSales[4:].isna().all()
    data = {
        'Promotions': promotions,
        'Sales': sales,
        'Products': pd.DataFrame({'ProductKey': [1, 2, 3, 4]}),
    }
    options = {
        'primary_keys': {
            'Promotions': 'PromotionID',
            'Sales': 'SaleKey',
            'Products': 'ProductKey',
        },
        'time_columns': {'Promotions': 'StartDate', 'Sales': 'PurchasedAt'},
        'relationships': [
            Relationship(table, 'ProductKey', 'Products', 'ProductKey')
            for table in ['Promotions', 'Sales']
        ],
    }
    with described(source, data, options, tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT Promotions.TotalSales FOR EACH Promotions.PromotionID',
            schema,
        ).materialize(
            indices=[4],
            context_indices=[0, 1, 2, 3],
            anchor_time='entity',
            num_context_samples=10,
        )
    context = {}
    for payload in request.payloads:
        table = frame(payload['context']['instance_table'])
        context.update(
            zip(table['__kumo_entity_ref_0'], table.TARGET, strict=True)
        )
        for half in ['context', 'predict']:
            instances = frame(payload[half]['instance_table']).set_index(
                'instance_id'
            )
            past = frame(payload[half]['related_tables']['Sales'])
            for row in past.itertuples():
                assert pd.Timestamp(row.PurchasedAt) <= pd.Timestamp(
                    instances.loc[row.instance_id, '__kumo_anchor_time']
                )
            assert (
                'TotalSales'
                not in payload[half]['related_tables']['Promotions']['columns']
            )
    assert context == {0: 60.0, 1: 90.0, 2: 7.0, 3: 0.0}


@pytest.mark.parametrize(
    'timezone,start,next_day',
    [
        (None, '2024-03-10', '2024-03-11'),
        (
            'America/Los_Angeles',
            '2024-03-10T00:00-08:00',
            '2024-03-11T00:00-07:00',
        ),
        (
            'America/Sao_Paulo',
            '2018-11-03T00:00-03:00',
            '2018-11-04T01:00-02:00',
        ),
        ('America/Havana', '2015-10-31T00:00-04:00', '2015-11-01T00:00-04:00'),
        ('America/Havana', '2015-11-01T00:00-04:00', '2015-11-02T00:00-05:00'),
        ('Pacific/Apia', '2011-12-29T00:00-10:00', '2011-12-31T00:00+14:00'),
    ],
)
def test_promotion_end_date_includes_whole_calendar_day(
    prepare, timezone, start, next_day
):
    start, next_day = pd.Timestamp(start), pd.Timestamp(next_day)
    if timezone is not None:
        start, next_day = (
            start.tz_convert(timezone),
            next_day.tz_convert(timezone),
        )
    promotions = pd.DataFrame(
        {
            'PromotionID': [0],
            'ProductKey': [1],
            'StartDate': [start],
            'EndDate': [start],
        }
    )
    sales = pd.DataFrame(
        {
            'ProductKey': [1, 1, 1, 1],
            'PurchasedAt': [
                start - pd.Timedelta(seconds=1),
                start,
                next_day - pd.Timedelta(nanoseconds=1),
                next_day,
            ],
            'Amount': [100.0, 10.0, 20.0, 200.0],
        }
    )
    result = prepare['promotion_totals'](
        promotions,
        sales,
        observed_through=next_day.tz_convert('UTC') if timezone else next_day,
    )
    assert result.TotalSales.tolist() == [30.0]
    incomplete = prepare['promotion_totals'](
        promotions, sales, observed_through=start + pd.Timedelta(hours=12)
    )
    assert incomplete.TotalSales.isna().all()


@pytest.mark.parametrize('column', ['StartDate', 'EndDate'])
def test_promotion_boundaries_require_calendar_dates(prepare, column):
    promotions, sales = promotion_data()
    promotions.loc[0, column] += pd.Timedelta(hours=12)
    with pytest.raises(ValueError, match=f'Promotions.{column}'):
        prepare['promotion_totals'](
            promotions, sales, observed_through=pd.Timestamp('2024-03-31')
        )


@pytest.mark.parametrize('broken', ['missing', 'reversed'])
def test_promotion_dates_are_validated_before_totals(prepare, broken):
    promotions, sales = promotion_data()
    promotions.loc[0, 'EndDate'] = (
        pd.NaT if broken == 'missing' else pd.Timestamp('2024-02-01')
    )
    with pytest.raises(ValueError, match='Promotions.EndDate'):
        prepare['promotion_totals'](
            promotions, sales, observed_through=pd.Timestamp('2024-03-31')
        )
