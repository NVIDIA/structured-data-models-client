# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Date diagnostics must describe the requested target, never the training cutoff."""

import warnings

import pandas as pd
import pytest
from linked_dates import described, linked_data
from linked_dates import query as linked_query
from test_complete_context_windows import QUERY, sales_data, schema_options

from sdm_client import PredictiveQuery, Relationship
from sdm_client._rust import facts


def _clock(monkeypatch, now):
    original = facts.host_facts

    def at(native):
        return {
            **original(native),
            'now': facts.codec.timestamp(pd.Timestamp(now).value, 'ns', 'UTC'),
        }

    monkeypatch.setattr(facts, 'host_facts', at)


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'partial', 'partner', 'custom']
)
def test_only_target_dates_set_the_prediction_window(
    source, tmp_path, monkeypatch
):
    _clock(monkeypatch, '2024-08-05')
    data, options = sales_data(), schema_options()
    data['Visits'] = pd.DataFrame(
        {
            'id': [1, 2],
            'CustomerKey': [0, 0],
            'at': pd.to_datetime(['2024-01-01', '2024-08-01']),
        }
    )
    options['primary_keys']['Visits'] = 'id'
    options['relationships'].append(
        Relationship('Visits', 'CustomerKey', 'Customers', 'CustomerKey')
    )
    options['time_columns']['Visits'] = 'at'
    with described(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(
            QUERY + ' WHERE COUNT(Visits.*, -INF, 0) > 0', schema
        )
        with pytest.warns(
            Warning,
            match=r'PREDICTION_IN_PAST.*Sales.PurchasedAt.*2024-08-04.*anchor_time',
        ):
            request = query.materialize(indices=[0])
    [window] = request.prediction_windows
    assert window.inferred_from == 'Sales.PurchasedAt'
    assert (
        window.anchor_time
        == window.start_exclusive
        == pd.Timestamp('2024-07-05', tz='UTC')
    )
    assert window.end_inclusive == pd.Timestamp('2024-08-04', tz='UTC')


@pytest.mark.parametrize('source', ['custom', 'duckdb'])
def test_inferred_anchor_keeps_the_last_nanosecond(
    source, tmp_path, monkeypatch
):
    _clock(monkeypatch, '2024-11-03')
    data = sales_data()
    latest = pd.Timestamp('2024-11-03T06:30:00.123456789Z')
    times = data['Sales']['PurchasedAt'].dt.as_unit('ns').dt.tz_localize('UTC')
    times.iloc[-1] = latest
    # DuckDB stores timestamps with a zone at microsecond precision.
    data['Sales']['PurchasedAt'] = times.dt.tz_convert(
        'America/New_York' if source == 'custom' else None
    )
    with described(source, data, schema_options(), tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(indices=[0])
    assert request.prediction_windows[0].anchor_time == latest


@pytest.mark.parametrize(
    ('today', 'expected'),
    [
        ('2024-07-04', 'PREDICTION_IN_FUTURE'),
        ('2024-08-15', None),
        ('2024-09-05', None),
        ('2024-09-06', 'PREDICTION_IN_PAST'),
    ],
)
def test_one_warning_for_the_whole_inferred_forecast(
    today, expected, monkeypatch, tmp_path
):
    _clock(monkeypatch, today)
    text = QUERY.replace('30, days)', '1, months) FORECAST 2 TIMEFRAMES')
    with described(
        'frames', sales_data(), schema_options(), tmp_path
    ) as schema:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            request = PredictiveQuery(text, schema).materialize(indices=[0])
    notices = [
        str(w.message) for w in emitted if '[PREDICTION_IN_' in str(w.message)
    ]
    assert len(notices) == int(expected is not None)
    if expected:
        assert expected in notices[0] and '2024-07-05' in notices[0]
    first, second = request.prediction_windows
    assert (
        first.end_inclusive
        == second.start_exclusive
        == pd.Timestamp('2024-08-05', tz='UTC')
    )
    assert second.end_inclusive == pd.Timestamp('2024-09-05', tz='UTC')
    assert request.parts[1].prediction_windows == (second,)


def test_explicit_backtest_retains_the_instant_and_existing_gap_warning(
    tmp_path, monkeypatch
):
    _clock(monkeypatch, '2025-01-01')
    with described(
        'frames', sales_data(), schema_options(), tmp_path
    ) as schema:
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            request = PredictiveQuery(QUERY, schema).materialize(
                indices=[0],
                anchor_time=pd.Timestamp('2024-07-30 20:00:00.000000123-04:00'),
            )
    [window] = request.prediction_windows
    assert window.anchor_time == pd.Timestamp('2024-07-31T00:00:00.000000123Z')
    assert window.inferred_from is None
    assert any('ANCHOR_AFTER_DATA' in str(w.message) for w in emitted)
    assert not any('PREDICTION_IN_PAST' in str(w.message) for w in emitted)


def test_linked_clock_names_the_public_path_and_uses_only_linked_sales(
    tmp_path, monkeypatch
):
    _clock(monkeypatch, '2024-07-01')
    data, options = linked_data(hops=2)
    with described('partial', data, options, tmp_path) as schema:
        with pytest.warns(
            Warning,
            match=r'PREDICTION_IN_PAST.*Sales\.OrderDateKey\.DateKey\.Date',
        ):
            request = PredictiveQuery(linked_query(2), schema).materialize(
                indices=[0]
            )
    [window] = request.prediction_windows
    assert window.inferred_from == 'Sales.OrderDateKey.DateKey.Date'
    assert window.anchor_time == pd.Timestamp('2024-05-30', tz='UTC')


def test_explicit_future_month_end_preserves_the_leap_day(
    tmp_path, monkeypatch
):
    _clock(monkeypatch, '2024-01-30')
    text = QUERY.replace('30, days)', '1, months)')
    data = sales_data()
    data['Sales'].loc[0, 'PurchasedAt'] = pd.Timestamp('2023-09-01')
    with described('frames', data, schema_options(), tmp_path) as schema:
        with pytest.warns(
            Warning, match=r'PREDICTION_IN_FUTURE.*supplied.*2024-01-31'
        ):
            request = PredictiveQuery(text, schema).materialize(
                indices=[0], anchor_time=pd.Timestamp('2024-01-31')
            )
    [window] = request.prediction_windows
    assert window.inferred_from is None
    assert window.anchor_time == pd.Timestamp('2024-01-31', tz='UTC')
    assert window.end_inclusive == pd.Timestamp('2024-02-29', tz='UTC')


def test_streamed_ranking_warns_once_when_the_first_candidate_cannot_score(
    tmp_path, monkeypatch
):
    from customer_journeys import described as shop
    from customer_journeys import purchases
    from test_candidate_prediction import CandidateEndpoint, query
    from test_tabular_direct_core import client

    _clock(monkeypatch, '2024-07-01')
    endpoint = CandidateEndpoint()
    with (
        shop('duckdb', purchases(), tmp_path) as schema,
        client(endpoint) as sdk,
    ):
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            result = sdk.predict_candidates(
                query(schema),
                indices=[1],
                candidates=[999, 101, 202],
                model='kumo-relational',
            )
    assert result.unscored_candidates == (999,)
    assert len(endpoint.calls) == 2
    assert sum('PREDICTION_IN_PAST' in str(w.message) for w in emitted) == 1
