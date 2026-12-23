# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit duration preparation feeds ordinary numeric targets."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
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


def test_opposite_durations_cancel_exactly(prepare):
    values = pd.Series(pd.to_timedelta([177_463, -177_463], unit='ns'))
    seconds = prepare['duration_seconds'](values)
    assert seconds.tolist() == [0.000177463, -0.000177463]


def test_each_cutoff_uses_the_latest_answer_known_by_then(prepare):
    split = prepare['examples_by_cutoff']
    answers = pd.DataFrame(
        {
            'ENTITY': [1, 1, 1, 2, 2],
            'ANCHOR_TIMESTAMP': pd.Timestamp('2024-01-01'),
            'WINDOW_END': pd.Timestamp('2024-01-31'),
            'KNOWN_AT': pd.to_datetime(
                [
                    '2024-03-10',
                    '2024-02-05',
                    '2024-03-03',
                    '2024-02-05',
                    '2024-03-20',
                ]
            ),
            'TARGET': [55, 40, 50, 7, None],
        }
    )
    scoring = pd.DataFrame(
        {
            'ENTITY': 9,
            'ANCHOR_TIMESTAMP': pd.to_datetime(
                ['2024-04-01', '2024-03-01', '2024-03-03']
            ),
        }
    )
    answers.loc[4, 'WINDOW_END'] = pd.NaT
    used = [
        list(zip(training.ENTITY, training.TARGET, strict=True))
        for training, _ in split(answers, scoring)
    ]
    assert used == [[(1, 55)], [(1, 40), (2, 7)], [(1, 50), (2, 7)]]
    with pytest.raises(ValueError, match='one answer per'):
        next(split(pd.concat([answers, answers.iloc[:1]]), scoring))
    with pytest.raises(ValueError, match='known by 2024-04-01'):
        next(split(answers[answers.ENTITY == 2], scoring.iloc[[1, 0]]))
