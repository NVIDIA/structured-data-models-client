# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplied outcomes must be complete and published at each scoring cutoff."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from test_linked_dates import described

from sdm_client import RelationalTask, Relationship

MARCH = pd.Timestamp('2024-03-01')
APRIL = pd.Timestamp('2024-04-01')
GRAPH = dict(
    primary_keys={'Customers': 'id', 'Orders': 'id', 'Results': 'id'},
    time_columns={'Customers': None, 'Orders': 'OrderedAt', 'Results': None},
    relationships=[
        Relationship(name, 'CustomerId', 'Customers', 'id')
        for name in ('Orders', 'Results')
    ],
)

prepare = runpy.run_path(
    Path(__file__).resolve().parents[3] / 'examples/local/prepared_targets.py'
)['examples_by_cutoff']


def examples():
    answers = pd.DataFrame(
        [
            (7, '2024-01-01', '2024-01-31', 10),
            (8, '2024-01-31', '2024-03-01', 0),
            (7, '2024-02-20', '2024-03-21', 30),
            (5, '2024-01-01', '2024-03-02', 40),
            (4, '2024-01-01', None, 50),
            (7, '2024-03-01', '2024-03-31', 60),
            (6, '2024-02-20', '2024-02-23', 70),
        ],
        columns=['ENTITY', 'ANCHOR_TIMESTAMP', 'KNOWN_AT', 'TARGET'],
    )
    answers['ANCHOR_TIMESTAMP'] = pd.to_datetime(answers.ANCHOR_TIMESTAMP)
    answers['WINDOW_END'] = answers.ANCHOR_TIMESTAMP + pd.Timedelta(days=30)
    answers['KNOWN_AT'] = pd.to_datetime(answers.KNOWN_AT)
    scores = pd.DataFrame(
        {
            'ENTITY': [9, 7, 8, 7],
            'ANCHOR_TIMESTAMP': [MARCH, APRIL, MARCH, MARCH],
            'TARGET': [20, 25, 30, 60],
            'Split': 'test',
        }
    )
    return answers, scores


def test_hold_out_all_scored_pairs_and_split_by_actual_availability():
    answers, scores = examples()
    answers['KNOWN_AT'] = answers.KNOWN_AT.astype('datetime64[ns]')
    answers.loc[3, 'KNOWN_AT'] = MARCH + pd.Timedelta(1, 'ns')
    scores['ANCHOR_TIMESTAMP'] = scores.ANCHOR_TIMESTAMP.dt.tz_localize(
        'UTC'
    ).dt.tz_convert('America/Los_Angeles')
    scores.index = [5] * len(scores)
    (march, first), (april, second) = prepare(answers, scores)
    assert march.TARGET.tolist() == [10, 0]
    assert april.TARGET.tolist() == [10, 0, 30, 40]
    assert first.index.tolist() == [0, 2, 3] and second.index.tolist() == [1]
    assert first.ANCHOR_TIMESTAMP.eq(MARCH).all()
    assert list(first) == ['ENTITY', 'ANCHOR_TIMESTAMP']
    assert list(march) == [*first, 'TARGET']
    assert scores.TARGET.tolist() == [20, 25, 30, 60]


def test_no_usable_history_fails_before_sending_any_group():
    answers, scores = examples()
    for training, scoring, reason in [
        (answers.iloc[2:], scores.iloc[[1, 0]], 'known by'),
        (answers.assign(KNOWN_AT=None), scores, 'known dates'),
        (answers, scores.assign(ANCHOR_TIMESTAMP=pd.NaT), 'ANCHOR_TIMESTAMP'),
        (answers, scores.astype({'ENTITY': str}), 'matching.*ENTITY'),
        (answers.drop(columns='KNOWN_AT'), scores, 'Missing.*KNOWN_AT'),
        (answers.assign(WINDOW_END='2024-01-31'), scores, 'parsed timestamps'),
        (answers, scores.rename(columns={'Split': 'ENTITY'}), 'unique'),
    ]:
        with pytest.raises(ValueError, match=reason):
            next(prepare(training, scoring))


def tables():
    ids = list(range(1, 11))
    rows = [(i, '2023-12-20', 10) for i in ids] + [
        (7, '2024-01-10', 10),
        (5, '2024-01-10', 40),
        (4, '2024-01-10', 50),
        (7, '2024-02-20', 50),
        (8, '2024-02-20', 0),
        (9, '2024-02-20', 50),
        (7, '2024-03-08', 30),
        (6, '2024-03-08', 70),
        (8, '2024-03-08', 30),
        (9, '2024-03-08', 20),
        (7, '2024-03-25', 30),
        (7, '2024-04-10', 25),
    ]
    orders = pd.DataFrame(rows, columns=['CustomerId', 'OrderedAt', 'Amount'])
    orders['OrderedAt'] = pd.to_datetime(orders.OrderedAt)
    return {
        'Customers': pd.DataFrame({'id': ids, 'City': 'Denver'}),
        'Orders': orders.assign(id=range(len(orders))),
        'Results': pd.DataFrame(
            {
                'id': [1],
                'CustomerId': [7],
                'Next30Days': [60],
                'Split': ['test'],
            }
        ),
    }


def check_batches(schema):
    schema = schema.without_table('Results')
    restored = {}
    for training, scoring in prepare(*examples()):
        request = schema.materialize_examples(
            RelationalTask('regression', 'Customers'),
            training,
            scoring,
            rows_per_call=2,
            num_neighbors=[1],
        )
        march = scoring.ANCHOR_TIMESTAMP.iloc[0] == MARCH
        expected = [10, 0] if march else [10, 0, 30, 40]
        latest = {9: 50, 8: 0, 7: 50} if march else {7: 30}
        assert len(request.payloads) == (2 if march else 1)
        ids = []
        for payload in request.payloads:
            context = frame(payload['context']['instance_table'])
            assert context.TARGET.tolist() == expected
            predict = frame(payload['predict']['instance_table'])
            assert 'TARGET' not in predict
            ids.extend(predict['__kumo_entity_ref_0'])
            rows = frame(payload['predict']['related_tables']['Orders'])
            assert rows.set_index('CustomerId').Amount.to_dict() == {
                i: latest[i] for i in predict['__kumo_entity_ref_0']
            }
            for side in ('context', 'predict'):
                assert 'Results' not in payload[side]['related_tables']
            history = frame(payload['context']['related_tables']['Orders'])
            times = context.set_index('instance_id')['__kumo_anchor_time']
            assert (
                pd.to_datetime(history.OrderedAt, utc=True)
                <= pd.to_datetime(history.instance_id.map(times), utc=True)
            ).all()
        restored.update(zip(scoring.index, ids, strict=True))
    assert [restored[i] for i in range(4)] == [9, 7, 8, 7]


@pytest.mark.parametrize('source', SOURCES)
def test_supplied_answers_stay_out_of_earlier_batches(source, tmp_path):
    with described(source, tables(), GRAPH, tmp_path) as schema:
        check_batches(schema)
