# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Forecast limits, request identity and lag types through the current client."""

import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml
from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Schema,
    SDMClient,
    StructuredDataError,
    decompose,
)

ROOT = Path(__file__).resolve().parents[2]


def _endpoint():
    name = 'forecast_contract_endpoint'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / 'tests/support/scripted_endpoint.py'
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].serve()


@pytest.fixture
def schema():
    statements = yaml.safe_load((ROOT / 'contract/bases.yaml').read_text())[
        'bases'
    ]['shop']
    with duckdb.connect() as connection:
        for statement in statements:
            connection.execute(statement)
        yield Schema.from_source(DuckDBSource(connection))


def _forecast(schema, steps, **options):
    return PredictiveQuery(
        f'PREDICT SUM(orders.price, 0, 1, hours) FORECAST {steps} '
        'TIMEFRAMES FOR EACH users.user_id',
        schema,
    ).materialize(
        indices=[0, 1],
        anchor_time=pd.Timestamp('2024-03-01'),
        num_context_samples=3,
        **options,
    )


def _predict(request):
    with _endpoint() as (url, received), SDMClient(url) as client:
        # This fixture models stateless prediction replies, not session creation.
        client._transport.serves_sessions = False
        client.predict(request, model=KumoRelational())
    return [json.loads(body) for _, _, body in received.requests]


def test_forecast_calls_have_distinct_request_ids(schema):
    with pytest.warns(
        UserWarning, match=r'\[FORECAST_CALLS\].*3 model calls'
    ) as said:
        request = _forecast(schema, 3)
    assert sum('[FORECAST_CALLS]' in str(w.message) for w in said) == 1
    bodies = _predict(request)
    ids = [body['metadata']['request_id'] for body in bodies]
    assert len(ids) == 3
    assert all(isinstance(value, str) and value for value in ids)
    assert len(set(ids)) == 3


def test_caller_can_lower_and_raise_forecast_limit(schema, monkeypatch):
    monkeypatch.setattr(decompose, 'MOST_PARTS', 2)
    with pytest.raises(StructuredDataError) as refused:
        _forecast(schema, 3)
    assert refused.value.code == 'INVALID_REQUEST'
    assert '3 forecast steps means 3 calls' in str(refused.value)
    assert refused.value.details['limit'] == 2
    monkeypatch.setattr(decompose, 'MOST_PARTS', 3)
    assert len(_predict(_forecast(schema, 3))) == 3


@pytest.mark.parametrize('steps', [200, 201])
def test_default_forecast_admits_steps_beyond_the_old_limit(schema, steps):
    with pytest.warns(UserWarning) as said:
        assert len(_forecast(schema, steps).parts) == steps
    [notice] = [
        str(w.message) for w in said if '[FORECAST_CALLS]' in str(w.message)
    ]
    assert f'{steps} model calls' in notice


def test_maximum_forecast_passes_step_limit_before_batch_guard(schema):
    with pytest.raises(StructuredDataError) as refused:
        _forecast(schema, 10_000, rows_per_call=1)
    assert refused.value.code == 'UNSUPPORTED_REQUEST'
    assert refused.value.details['parts'] == 10_000


@pytest.mark.parametrize('steps', [10_001, 1_000_000_000])
def test_excessive_forecast_is_refused_before_materialization(schema, steps):
    with pytest.raises(StructuredDataError) as refused:
        _forecast(schema, steps, rows_per_call=1)
    assert refused.value.code == 'INVALID_REQUEST'
    assert 'maximum of 10000' in str(refused.value)


def test_lag_types_are_declared_on_each_call(schema):
    request = PredictiveQuery(
        'PREDICT AVG(orders.price, 0, 28, days) > 20 FOR EACH users.user_id',
        schema,
    ).materialize(
        indices=[0, 1],
        anchor_time=pd.Timestamp('2023-03-01'),
        lag_timesteps=2,
        rows_per_call=1,
    )
    types = [
        {
            name: column['dtype']
            for name, column in body['schema']['instance_table'][
                'columns'
            ].items()
            if name.startswith('__kumo_arl')
        }
        for body in _predict(request)
    ]
    assert types == [{'__kumo_arl0__': 'bool', '__kumo_arl1__': 'bool'}] * 2
