# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monthly actuals and predictions must agree on group, filter and calendar."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_decomposition_is_faithful import predict_parts
from test_linked_dates import described
from test_per_value_entities import labels_of, related

from sdm_client import PredictiveQuery, Relationship

EXAMPLE = (
    Path(__file__).resolve().parents[3] / 'examples/local/monthly_forecast.py'
)
QUERY = (
    'PREDICT SUM(Sales.amount WHERE Sales.paid = 1, 0, 1, months) '
    'FORECAST 3 TIMEFRAMES FOR EACH Customers.gender'
)
GRAPH = dict(
    primary_keys={'Customers': 'id', 'Sales': 'id'},
    relationships=[Relationship('Sales', 'customer_id', 'Customers', 'id')],
    time_columns={'Sales': 'month'},
)
GROUPS = ['M', 'F']


def data():
    months = pd.date_range('2024-10-01', '2026-07-01', freq='MS')
    rows = [
        (key, month, base + i, 1)
        for i, month in enumerate(months)
        for key, base in [(42, 80.0), (43, 30.0), (44, 0.0), (45, 10.0)]
    ]
    rows.append((42, months[-2], 9000.0, 0))
    sales = pd.DataFrame(
        rows, columns=['customer_id', 'month', 'amount', 'paid']
    )
    sales.insert(0, 'id', range(len(sales)))
    return {
        'Customers': pd.DataFrame(
            {'id': [42, 43, 44, 45], 'gender': ['F', 'M', 'F', 'M']}
        ),
        'Sales': sales,
    }


def ask(schema, query=QUERY):
    return PredictiveQuery(query, schema).materialize(
        indices=GROUPS,
        anchor_time=pd.Timestamp('2026-06-01'),
        data_coverage={'Sales': [['2024-10-01', '2026-07-01']]},
    )


def scores_for(request):
    return predict_parts(
        request,
        [[91.0, 123.0], [92.0, 124.0], [93.0, 125.0]],
        probabilities=False,
    ).to_pandas()


def check_chart(schema, tables):
    example = runpy.run_path(EXAMPLE)
    request = ask(schema)
    actuals = example['sales_totals'](
        tables['Sales'].query('paid == 1'), tables['Customers'], group='gender'
    )
    chart = example['monthly_chart'](
        actuals, request, scores_for(request).iloc[::-1], groups=GROUPS
    )
    actual = chart[chart.kind == 'actual']
    forecast = chart[chart.kind == 'forecast']
    assert len(actual) == 36 and len(forecast) == 6
    for group, start, expected in [
        ('M', 46, [91, 92, 93]),
        ('F', 86, [123, 124, 125]),
    ]:
        history = actual[actual.group == group]
        future = forecast[forecast.group == group]
        assert history.month.tolist() == list(
            pd.date_range('2025-01-01', '2026-06-01', freq='MS', tz='UTC')
        )
        assert history.amount.tolist() == list(range(start, start + 36, 2))
        assert future.month.tolist() == list(
            pd.date_range('2026-07-01', '2026-09-01', freq='MS', tz='UTC')
        )
        assert future.amount.tolist() == expected
    for part in request.parts:
        labels = labels_of(part)
        assert labels.anchor.min() < pd.Timestamp('2025-01-01')
        assert labels.groupby('entity').label.max().to_dict() == {
            'M': 80,
            'F': 120,
        }
        history = related(part, 'predict', 'Sales')
        assert pd.to_datetime(history.month, utc=True).max() == pd.Timestamp(
            '2026-06-01', tz='UTC'
        )


@pytest.mark.parametrize('source', SOURCES)
def test_grouped_history_and_forecast(source, tmp_path):
    tables = data()
    with described(source, tables, GRAPH, tmp_path) as schema:
        check_chart(schema, tables)


def test_supplied_totals_keep_gaps_and_zero_across_new_year(tmp_path):
    tables = data()
    sales = tables['Sales']
    december = pd.Timestamp('2025-12-01')
    sales.loc[sales.month == december, 'amount'] = 0
    tables['Sales'] = sales[
        (sales.month != december) | (sales.customer_id == 42)
    ]
    with described('frames', tables, GRAPH, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=GROUPS,
            anchor_time=december,
            data_coverage={'Sales': [['2024-10-01', '2025-12-01']]},
        )
    for part in request.parts:
        assert (labels_of(part).label > 0).all()
    supplied = pd.DataFrame(
        {
            'group': ['F', 'M', 'F', 'F'],
            'month': ['2025-12-01', '2025-11-01', '2025-11-01', '2026-01-01'],
            'amount': [0.0, 66.0, 106.0, 110.0],
        }
    )
    result = predict_parts(
        request, [[11.0, 21.0], [12.0, 22.0], [13.0, 23.0]], probabilities=False
    ).to_pandas()
    chart = runpy.run_path(EXAMPLE)['monthly_chart'](
        supplied, request, result, groups=GROUPS, history_months=2
    )
    assert len(chart) == 10
    rows = chart.pivot(index='month', columns='group', values='amount')
    assert rows.index.tolist() == list(
        pd.date_range('2025-11-01', '2026-03-01', freq='MS', tz='UTC')
    )
    assert rows.F.tolist() == [106, 0, 21, 22, 23]
    assert pd.isna(rows.M.iloc[1]) and rows.M.dropna().tolist() == [
        66,
        11,
        12,
        13,
    ]


def test_chart_refuses_an_unconfirmed_date_or_a_quarterly_total(tmp_path):
    tables = data()
    with described('frames', tables, GRAPH, tmp_path) as schema:
        monthly = PredictiveQuery(QUERY, schema).materialize(indices=GROUPS)
        quarter = ask(
            schema,
            query='PREDICT SUM(Sales.amount, 0, 3, months) FOR EACH Customers.gender',
        )
    assert len(quarter.prediction_windows) == 1
    assert quarter.prediction_windows[0].end_inclusive == pd.Timestamp(
        '2026-09-01', tz='UTC'
    )
    chart = runpy.run_path(EXAMPLE)['monthly_chart']
    for request in (monthly, quarter):
        with pytest.raises(ValueError, match='month'):
            chart(pd.DataFrame(), request, pd.DataFrame(), groups=GROUPS)


def test_chart_never_silently_loses_or_duplicates_a_value(tmp_path):
    with described('frames', data(), GRAPH, tmp_path) as schema:
        request = ask(schema)
    totals = pd.DataFrame(
        {'group': ['M'], 'month': ['2026-06-01'], 'amount': [80.0]}
    )
    scores = scores_for(request)
    chart = runpy.run_path(EXAMPLE)['monthly_chart']
    for groups in [[], ['M', 'M'], ['F', None]]:
        with pytest.raises(ValueError, match='group'):
            chart(totals, request, scores, groups=groups)
    with pytest.raises(ValueError, match='month'):
        chart(totals, request, scores, groups=GROUPS, history_months=0)
    for bad in [pd.concat([totals, totals]), totals.assign(month='2026-06-15')]:
        with pytest.raises(ValueError, match='month'):
            chart(bad, request, scores, groups=GROUPS)
    for bad in [
        scores.iloc[1:],
        pd.concat([scores, scores.iloc[:1]]),
        scores.assign(forecast_step=9),
        scores.assign(id='other'),
        scores.drop(columns='forecast_step'),
    ]:
        with pytest.raises(ValueError, match='forecast'):
            chart(totals, request, bad, groups=GROUPS)
