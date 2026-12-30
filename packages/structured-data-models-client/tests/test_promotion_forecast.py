# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sales and quantities stay independent even when one answer is missing."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_decomposition_is_faithful import predict_parts
from test_linked_dates import described
from test_per_value_entities import labels_of

from sdm_client import PredictiveQuery, Relationship, StructuredDataError

EXAMPLE = (
    Path(__file__).resolve().parents[3] / 'examples/local/promotion_forecast.py'
)
GRAPH = dict(
    primary_keys={'Promotions': 'id', 'Sales': 'id'},
    relationships=[Relationship('Sales', 'promotion_id', 'Promotions', 'id')],
    time_columns={'Sales': 'month'},
)
ANCHOR = pd.Timestamp('2026-06-01')
COVERAGE = {'Sales': [['2024-10-01', '2026-07-01']]}


def data():
    orders = [
        (7, 'Paid', 60.0, 3),
        (7, 'Pending', 9000.0, 990),
        (8, 'Paid', 25.0, 5),
    ]
    sales = pd.DataFrame(
        [
            (month, *order)
            for month in pd.date_range('2024-10-01', '2026-07-01', freq='MS')
            for order in orders
        ],
        columns=['month', 'promotion_id', 'status', 'amount', 'units'],
    )
    sales['id'] = range(len(sales))
    return {
        'Sales': sales,
        'Promotions': pd.DataFrame(
            {'id': [7, 8], 'name': ['Summer', 'Clearance']}
        ),
    }


def report(client, schema, ids=(8, 7), anchor=ANCHOR):
    forecast = runpy.run_path(EXAMPLE)['promotion_forecast']
    return forecast(
        client, schema, ids, last_closed_month=anchor, data_coverage=COVERAGE
    )


class Replies:
    def __init__(self, *responses, drop_missing=False):
        self.responses = iter(responses)
        self.requests = []
        self.drop_missing = drop_missing

    def predict(self, request, *, model):
        self.requests.append(request)
        scores = next(self.responses)
        if isinstance(scores, Exception):
            raise scores
        result = predict_parts(request, [scores], probabilities=False)
        if len(self.requests) == 1:
            result.items = result.items[::-1]
        if self.drop_missing:
            result.items = tuple(
                i for i in result.items if i.prediction is not None
            )
        return result


def check_report(schema):
    client = Replies([32.0, 70.0], [0.0, 4.0])
    rows = report(client, schema)
    assert len(client.requests) == 2
    assert rows.month.tolist() == [pd.Timestamp('2026-07-01', tz='UTC')] * 4
    assert rows.error.isna().all()
    assert rows.set_index(
        ['promotion_id', 'measure', 'unit']
    ).prediction.to_dict() == {
        (7, 'Sales', 'USD'): 70,
        (7, 'Units', 'items'): 4,
        (8, 'Sales', 'USD'): 32,
        (8, 'Units', 'items'): 0,
    }
    for request, totals in zip(
        client.requests, [{7: 60, 8: 25}, {7: 3, 8: 5}], strict=True
    ):
        labels = labels_of(request)
        assert set(labels.entity) == set(totals)
        assert (labels.label == labels.entity.map(totals)).all()
        assert labels.anchor.max() < ANCHOR


@pytest.mark.parametrize('source', SOURCES)
def test_paid_amount_and_units_by_promotion(source, tmp_path):
    with described(source, data(), GRAPH, tmp_path) as schema:
        check_report(schema)


@pytest.mark.parametrize('drop_missing', [False, True], ids=['null', 'absent'])
def test_missing_prediction_is_local_to_its_group_and_measure(
    tmp_path, drop_missing
):
    client = Replies([32.0, 70.0], [0.0, None], drop_missing=drop_missing)
    with described('frames', data(), GRAPH, tmp_path) as schema:
        chart = report(client, schema)
    rows = chart.set_index(['promotion_id', 'measure'])
    assert rows.loc[(7, 'Sales'), 'prediction'] == 70
    assert rows.loc[(8, 'Units'), 'prediction'] == 0
    assert pd.isna(rows.loc[(7, 'Units'), 'prediction'])
    assert rows.error.dropna().index.tolist() == [(7, 'Units')]
    assert 'Units unavailable' in rows.loc[(7, 'Units'), 'error']


def test_both_requests_are_checked_before_sending_a_valid_one(
    tmp_path, monkeypatch
):
    tables = data()
    del tables['Sales']['units']
    client = Replies([32.0, 70.0])
    materialize = PredictiveQuery.materialize

    def before_send(query, **options):
        assert not client.requests
        return materialize(query, **options)

    monkeypatch.setattr(PredictiveQuery, 'materialize', before_send)
    with described('frames', tables, GRAPH, tmp_path) as schema:
        rows = report(client, schema)
    assert len(client.requests) == 1
    assert rows[rows.measure == 'Sales'].prediction.tolist() == [32, 70]
    failed = rows[rows.measure == 'Units']
    assert failed.prediction.isna().all()
    assert failed.error.str.contains('INVALID_REQUEST').all()


def test_failure_of_the_first_measure_does_not_hide_the_second(tmp_path):
    client = Replies(StructuredDataError('Model timed out'), [5.0, 2.0])
    with described('frames', data(), GRAPH, tmp_path) as schema:
        rows = report(client, schema, anchor=pd.Timestamp('2025-12-01'))
    assert (rows.month == pd.Timestamp('2026-01-01', tz='UTC')).all()
    assert rows[rows.measure == 'Units'].prediction.tolist() == [5, 2]
    failed = rows[rows.measure == 'Sales']
    assert failed.prediction.isna().all()
    assert failed.error.str.contains('Model timed out').all()


def test_invalid_group_or_month_stops_both_calls(tmp_path):
    client = Replies()
    with described('frames', data(), GRAPH, tmp_path) as schema:
        for keys in ([], [7, 7], [7, None]):
            with pytest.raises(ValueError, match='promotion'):
                report(client, schema, keys)
        with pytest.raises(ValueError, match='month'):
            report(client, schema, anchor=pd.Timestamp('2026-06-30'))
    assert not client.requests
