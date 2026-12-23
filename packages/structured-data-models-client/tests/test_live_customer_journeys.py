# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in endpoint checks of synthetic customer queries and held-out accuracy.

Set SDM_RELATIONAL_URL and select ``-m live_nim``. The categorical score is
a measurement on six future customer windows held out from the context,
not an accuracy promise or a substitute for the local label assertions.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest
from customer_journeys import (
    LAST,
    PREDICT_AT,
    SUM,
    assert_past_only,
    described,
    frame,
    materialized,
    purchases,
)
from product_journeys import CLASSES, PICKED, product_request

from sdm_client import KumoRelational, PredictiveQuery, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
#: Each customer's web purchases' categories, along the written path.
WEB_CATEGORIES = (
    'Sales.CustomerKey -> Sales.ProductKey -> Products.ProductKey -> '
    'Products.CategoryKey WHERE Sales.Channel="web"'
)
#: Products have no date: the window counts by the purchase's.
BY_PURCHASE = 'ON Sales.PurchasedAt'
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.fixture(scope='module')
def client():
    with SDMClient(url=URL, timeout=600.0) as client:
        assert client.health_ready()
        assert 'kumo-relational' in client.models()
        yield client


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('target', ['Color', 'Size', 'Style'])
def test_product_attributes_preserve_all_context_classes(
    source, target, tmp_path, client
):
    request = product_request(source, target, tmp_path)
    result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == PICKED
    for item in result.items:
        assert item.prediction in CLASSES[target]
        assert set(item.probabilities) == set(CLASSES[target])
        assert all(0 <= value <= 1 for value in item.probabilities.values())
        assert sum(item.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    data = result.to_pandas()
    assert data.id.tolist() == PICKED
    assert set(data.prediction) <= set(CLASSES[target])
    assert set(data.filter(regex='^probability_').columns) == {
        f'probability_{label}' for label in CLASSES[target]
    }
    print(
        json.dumps(
            {
                'scenario': 'product-attribute',
                'source': source,
                'target': target,
                'classes': len(CLASSES[target]),
                'predictions': len(result),
            }
        )
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partner', 'partial'])
@pytest.mark.parametrize(
    'scenario', ['sales-only', 'extension', 'last-product']
)
def test_customer_query_returns_each_id_and_measures_holdout(
    source, scenario, tmp_path, client, record_property
):
    tables = purchases()
    query = (
        LAST if scenario == 'last-product' else SUM + 'Customers.CustomerKey'
    )
    if scenario == 'sales-only':
        tables = {'Sales': tables['Sales']}
        query = SUM + 'Sales.CustomerKey'
    asked = [23, 20, 22, 19, 21, 18]
    with described(source, tables, tmp_path) as schema:
        if scenario == 'sales-only':
            schema['Sales']['CustomerKey'].stype = 'categorical'
        request = materialized(query, schema, asked)
    assert_past_only(request)
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        # The same customer's earlier labels are valid history; the scored
        # future window must never appear among those examples.
        ends = pd.to_datetime(
            context['__kumo_anchor_time'], utc=True
        ) + pd.Timedelta(days=30)
        assert (ends <= PREDICT_AT.tz_localize('UTC')).all()
    result = client.predict(request, model=KumoRelational()).to_pandas()
    assert result.id.astype(int).tolist() == asked
    assert len(result) == len(asked)
    assert result.prediction.notna().all()
    receipt = {
        'scenario': scenario,
        'source': source,
        'predictions': len(result),
    }
    if scenario == 'last-product':
        assert request.task.kind == 'multiclass_classification'
        expected = pd.Series(
            {23: 303, 20: 303, 22: 202, 19: 202, 21: 101, 18: 101}
        )
        predicted = result.set_index(result.id.astype(int)).prediction.astype(
            int
        )
        assert set(predicted) <= {101, 202, 303}
        correct = int((predicted == expected.reindex(predicted.index)).sum())
        receipt.update(
            correct=correct, accuracy=correct / 6, majority_baseline=1 / 3
        )
        probabilities = result.filter(regex='^probability_')
        assert probabilities.shape[1] == 3
        assert (
            probabilities.ge(0).all().all() and probabilities.le(1).all().all()
        )
        assert (probabilities.sum(axis=1) - 1).abs().lt(1e-5).all()
    record_property('customer_journey', json.dumps(receipt, sort_keys=True))
    print(json.dumps(receipt, sort_keys=True))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_category_id_predictions_use_only_hidden_context_answers(
    source, tmp_path, client
):
    from test_static_id_targets import QUERY, catalog, described

    with described(source, catalog(), tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[23, 24, 25],
            model=KumoRelational(),
            num_context_samples=100,
            num_neighbors=[100, 100, 100],
        )
    result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == [23, 24, 25]
    for item in result.items:
        assert int(item.prediction) in {1, 2, 3}
        assert {str(key) for key in item.probabilities} == {'1', '2', '3'}
        assert all(0 <= value <= 1 for value in item.probabilities.values())
        assert sum(item.probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_purchase_category_ranking_returns_scored_candidates(tmp_path, client):
    from customer_journeys import ANCHOR
    from test_event_rankings import shop

    with described('partial', shop(), tmp_path) as schema:
        request = PredictiveQuery(
            f'PREDICT LIST_DISTINCT({WEB_CATEGORIES}, 0, 30, days {BY_PURCHASE}) '
            'RANK TOP 2 FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[2, 1],
            candidates=[1, '01', 'missing'],
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == [2, 1]
    assert result.unscored_candidates == ('missing',)
    for item in result.items:
        assert set(item.prediction) == {1, '01'}
        assert item.prediction == [
            entry['candidate'] for entry in item.rankings
        ]
        scores = [entry['score'] for entry in item.rankings]
        assert scores == sorted(scores, reverse=True)
        assert all(0 <= score <= 1 for score in scores)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_streamed_multilabel_uses_hosted_binary_probabilities(
    source, tmp_path, client
):
    from customer_journeys import ANCHOR
    from test_event_rankings import shop

    candidates = [1, '01', 'missing']
    with described(source, shop(), tmp_path) as schema:
        result = client.predict_candidates(
            PredictiveQuery(
                f'PREDICT LIST_DISTINCT({WEB_CATEGORIES}, 0, 30, days {BY_PURCHASE}) '
                'FOR EACH Customers.CustomerKey',
                schema,
            ),
            indices=[2, 1],
            candidates=candidates,
            threshold=0.5,
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    assert [item.id for item in result.items] == [2, 1]
    assert result.unscored_candidates == ('missing',)
    assert result.metadata['model_calls'] == 2
    for item in result.items:
        scores = {entry['candidate']: entry['score'] for entry in item.rankings}
        assert set(scores) == {1, '01'}
        assert all(0 <= score <= 1 for score in scores.values())
        assert item.prediction == [
            candidate
            for candidate in candidates[:2]
            if scores[candidate] >= 0.5
        ]
