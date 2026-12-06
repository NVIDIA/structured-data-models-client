# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Callers select the labelled examples independently of the rows to score."""

import os
from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import (
    KumoRelational,
    KumoTabular,
    PredictiveQuery,
    Schema,
    SDMClient,
)
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT Customers.Segment FOR EACH Customers.CustomerKey'
SCORED = [95, 80, 12]


def customers():
    data = pd.DataFrame(
        {
            'CustomerKey': range(120),
            'Segment': ['Gold', 'Silver'] * 60,
            'Age': [20 + i % 50 for i in range(120)],
        }
    )
    data.loc[[82, 84], 'Segment'] = None
    return data


@contextmanager
def described(source, scratch, data=None):
    data = customers() if data is None else data
    connection = (
        nullcontext(PartialPartnerSource({'Customers': arrow(data)}))
        if source == 'partial'
        else opened(source, {'Customers': data}, scratch)
    )
    with connection as db:
        options = dict(
            primary_keys={'Customers': 'CustomerKey'},
            time_columns={'Customers': None},
        )
        schema = (
            Schema.from_data({'Customers': data}, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        yield schema


@pytest.mark.parametrize('source', SOURCES)
def test_context_ids_are_selected_before_sampling_and_scored_ids_are_excluded(
    source, tmp_path
):
    with described(source, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=[76, 77, 80, 82, 83],
            num_context_samples=100,
            model=KumoRelational(),
            rows_per_call=2,
        )
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert dict(
            zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
        ) == {76: 'Gold', 77: 'Silver', 83: 'Silver'}
        assert 'TARGET' not in payload['predict']['instance_table']['columns']
        for half in ('context', 'predict'):
            assert (
                'Segment'
                not in payload[half]['related_tables']['Customers']['columns']
            )
    assert request.predict_rows == len(SCORED)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('selected', [[], SCORED, [82, 84]])
def test_no_usable_selected_context_is_explained(source, selected, tmp_path):
    with (
        described(source, tmp_path) as schema,
        pytest.raises(
            StructuredDataError, match='(?i)(context|label)'
        ) as error,
    ):
        PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED, context_indices=selected, model=KumoRelational()
        )
    assert error.value.code in ('INVALID_REQUEST', 'UNSUPPORTED_REQUEST')
    assert (
        error.value.details.get('context_rows') == 0
        or error.value.details.get('reason') == 'no_label'
    ), error.value.details


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_omitting_context_selection_keeps_the_existing_default(
    source, tmp_path
):
    with described(source, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        before = query.materialize(
            indices=SCORED, model=KumoRelational(), num_context_samples=8
        )
        after = query.materialize(
            indices=SCORED,
            context_indices=None,
            model=KumoRelational(),
            num_context_samples=8,
        )
    assert before.payloads == after.payloads


@pytest.mark.parametrize('model', [None, KumoTabular()])
def test_context_selection_keeps_single_table_tabular_dispatch(model):
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        indices=SCORED,
        context_indices=[76, 77, 80, 82, 83],
        model=model,
    )
    assert not request.is_relational
    assert dict(
        zip(
            request.context.instance_table.CustomerKey,
            request.context.instance_table.Segment,
            strict=True,
        )
    ) == {76: 'Gold', 77: 'Silver', 83: 'Silver'}
    assert request.predict.instance_table.CustomerKey.tolist() == SCORED
    assert 'Segment' not in request.predict.instance_table


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_small_allowlist_is_not_lost_in_a_large_table_sample(source, tmp_path):
    data = pd.DataFrame(
        {
            'CustomerKey': range(12000),
            'Segment': ['Gold', 'Silver'] * 6000,
        }
    )
    with described(source, tmp_path, data) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[11999],
            context_indices=[11000, 11001, 11002],
            model=KumoRelational(),
            max_pq_iterations=1,
            num_context_samples=100,
            random_seed=38,
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert set(context.__kumo_entity_ref_0) == {11000, 11001, 11002}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'target',
    [
        'Customers.Segment',
        "Customers.Segment = 'Gold'",
        "NOT Customers.Segment = 'Gold'",
        "Customers.Segment = 'Gold' OR Customers.Age > 60",
    ],
)
def test_default_draw_retries_after_excluding_scored_rows(
    source, target, tmp_path
):
    data = pd.DataFrame(
        {
            'CustomerKey': range(2000),
            'Segment': ['Gold', 'Silver'] * 1000,
            'Age': [20 + i % 50 for i in range(2000)],
        }
    )
    with described(source, tmp_path, data) as schema:
        query = PredictiveQuery(
            f'PREDICT {target} FOR EACH Customers.CustomerKey', schema
        )
        options = dict(
            model=KumoRelational(),
            num_context_samples=1000,
            max_pq_iterations=1,
            random_seed=38,
            rows_per_call=500,
        )
        first = query.materialize(indices=[1999], **options)
        picked = frame(first.payloads[0]['context']['instance_table'])
        scored = picked.__kumo_entity_ref_0.tolist() + [1999]
        request = query.materialize(indices=scored, **options)
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert len(context) == 999
        assert set(context.__kumo_entity_ref_0) == set(range(2000)) - set(
            scored
        )


def test_explicit_context_still_obeys_sample_cap():
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        indices=SCORED,
        context_indices=list(range(60)),
        num_context_samples=7,
        model=KumoRelational(),
    )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert len(context) == 7
    assert set(context.__kumo_entity_ref_0) <= set(range(60)) - set(SCORED)


def test_tabular_supplied_rows_use_the_explicit_context_selection():
    data = customers()
    schema = Schema.from_data(
        {'Customers': data}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        predict=data.iloc[SCORED].drop(columns='Segment'),
        context_indices=[76, 77, 80, 82, 83],
    )
    assert not request.is_relational
    assert set(request.context.instance_table.CustomerKey) == {76, 77, 83}


@pytest.mark.parametrize('selected', [[], SCORED, [82, 84]])
def test_tabular_empty_selection_is_refused(selected):
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=selected,
        )
    assert error.value.details.get('context_rows') == 0


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_complete_tuple_context_keys_keep_both_identity_parts(source, tmp_path):
    data = pd.DataFrame(
        {
            'StoreKey': ['a', 'a', 'b', 'b', 'c', 'c'],
            'Month': [1, 2, 1, 2, 1, 2],
            'Target': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    connection = (
        nullcontext(PartialPartnerSource({'Budget': arrow(data)}))
        if source == 'partial'
        else opened(source, {'Budget': data}, tmp_path)
    )
    with connection as db:
        options = dict(primary_keys={'Budget': ['StoreKey', 'Month']})
        schema = (
            Schema.from_data({'Budget': data}, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            'PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)',
            schema,
        ).materialize(
            indices=[('a', 2), ('b', 1)],
            context_indices=[('a', 1), ('a', 2), ('b', 2), ('a', 1)],
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert sorted(context.TARGET.tolist()) == [10.0, 40.0]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_timestamp_context_ids_use_the_same_precision_as_scoring(
    source, tmp_path
):
    data = customers()
    data['CustomerKey'] = pd.date_range(
        '2024-01-01', periods=len(data), freq='us'
    )
    with described(source, tmp_path, data) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[data.CustomerKey.iloc[80]],
            context_indices=data.CustomerKey.iloc[
                [76, 77, 80, 82, 83]
            ].tolist(),
            model=KumoRelational(),
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert len(context) == 3
    assert sorted(context.TARGET) == ['Gold', 'Silver', 'Silver']


@pytest.mark.live_nim
@pytest.mark.skipif(
    not os.environ.get('SDM_RELATIONAL_URL'), reason='set SDM_RELATIONAL_URL'
)
@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_selected_customer_context_predicts_each_requested_id(source, tmp_path):
    with described(source, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=[76, 77, 80, 82, 83],
            model=KumoRelational(),
            rows_per_call=2,
        )
    with SDMClient(
        os.environ['SDM_RELATIONAL_URL'], timeout=600, max_retries=0
    ) as client:
        result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == SCORED
    for item in result.items:
        assert item.prediction in {'Gold', 'Silver'}
        assert set(item.probabilities) == {'Gold', 'Silver'}
        assert all(0 <= p <= 1 for p in item.probabilities.values())
        assert sum(item.probabilities.values()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_selected_temporal_context_keeps_scored_entities_past_windows(
    source, tmp_path
):
    from customer_journeys import ANCHOR, PREDICT_AT, SUM, purchases
    from customer_journeys import described as described_purchases

    with described_purchases(source, purchases(), tmp_path) as schema:
        request = PredictiveQuery(
            SUM + 'Customers.CustomerKey', schema
        ).materialize(
            indices=[19, 20],
            context_indices=[19, 20, 21],
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=48,
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert set(context.__kumo_entity_ref_0) == {19, 20, 21}
    assert (
        pd.to_datetime(context.__kumo_anchor_time, utc=True)
        <= ANCHOR.tz_localize('UTC')
    ).all()
