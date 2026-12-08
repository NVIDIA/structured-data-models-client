# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded candidate inference preserves the ordinary binary task."""

import copy
import json
import time

import numpy as np
import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, described, purchases
from test_tabular_direct_core import Endpoint, client

from sdm_client import PredictiveQuery, StructuredDataError


class CandidateEndpoint(Endpoint):
    def __init__(self, scores=(0.8, 0.5, 0.1), delay=0):
        super().__init__()
        self.scores = scores
        self.delay = delay
        self.on_call = lambda: None

    def predict_body(self, body):
        payload = json.loads(body)
        score = self.scores[len(self.calls) % len(self.scores)]
        self.calls.append(payload)
        self.on_call()
        time.sleep(self.delay)
        table = payload['predict']['instance_table']
        key = table['columns'].index('instance_id')
        return json.dumps(
            {
                'model': 'kumo-relational',
                'id': 'candidate-answer',
                'metadata': {},
                'predictions': [
                    {
                        'row_index': i,
                        'id': str(row[key]),
                        'probabilities': {'true': score, 'false': 1 - score},
                    }
                    for i, row in reversed(list(enumerate(table['rows'])))
                ],
            }
        ).encode()


def query(schema, ranked=True):
    return PredictiveQuery(
        'PREDICT LIST_DISTINCT(Sales.ProductKey, 0, 30, days) '
        + ('RANK TOP 2 ' if ranked else '')
        + 'FOR EACH Customers.CustomerKey',
        schema,
    )


OPTIONS = dict(
    indices=[2, 1],
    anchor_time=PREDICT_AT,
    context_anchor_time=ANCHOR,
    num_context_samples=24,
)


@pytest.mark.parametrize(
    'source,candidates',
    [
        ('frames', np.array([101, 202, 303, 101])),
        ('duckdb', pd.Series([101, 202, 303, 101])),
        ('sqlite', pd.Index([101, 202, 303, 101])),
        ('custom', (101, 202, 303, 101)),
        ('partial', [101, 202, 303, 101]),
    ],
)
def test_streamed_candidates_preserve_payloads_and_answers(
    source, candidates, tmp_path
):
    with described(source, purchases(), tmp_path) as schema:
        q = query(schema)
        request = q.materialize(candidates=[101, 202, 303], **OPTIONS)
        memo = copy.deepcopy(q._relational_materializer._core_sampler_state)
        ordinary, streamed = CandidateEndpoint(), CandidateEndpoint()
        reads = []
        if source == 'partial':
            streamed.on_call = lambda: reads.append(len(schema.source.asked))
        with client(ordinary) as sdk:
            expected = sdk.predict(request, model='kumo-relational')
        with client(streamed) as sdk:
            actual = sdk.predict_candidates(
                q,
                candidates=candidates,
                model='kumo-relational',
                **OPTIONS,
            )
        assert q._relational_materializer._core_sampler_state == memo
    assert len(streamed.calls) == 3
    for before, after in zip(ordinary.calls, streamed.calls, strict=True):
        before['metadata'].pop('request_id')
        after['metadata'].pop('request_id')
        assert before == after
    assert actual.to_pandas().equals(expected.to_pandas())
    assert actual.unscored_candidates == ()
    if source == 'partial':
        assert len(reads) == 3 and reads[0] < reads[1] < reads[2]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_multilabel_threshold_keeps_independent_scores_and_unknowns(
    source, tmp_path
):
    with described(source, purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint()
        with client(endpoint) as sdk:
            result = sdk.predict_candidates(
                query(schema, ranked=False),
                candidates=[101, 202, 303, 999],
                threshold=0.5,
                model='kumo-relational',
                **OPTIONS,
            )
        with pytest.raises(StructuredDataError):
            query(schema, ranked=False).materialize(candidates=[101], **OPTIONS)
    assert len(endpoint.calls) == 3
    assert result.unscored_candidates == (999,)
    for item in result.items:
        assert item.prediction == [101, 202]
        assert [(r['candidate'], r['score']) for r in item.rankings] == [
            (101, 0.8),
            (202, 0.5),
            (303, 0.1),
        ]


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_candidate_budget_refuses_before_any_inference(source, tmp_path):
    with described(
        source, purchases(), tmp_path, expect_time_bounds=False
    ) as schema:
        reads = len(schema.source.asked) if source == 'partial' else None
        endpoint = CandidateEndpoint()
        with (
            client(endpoint) as sdk,
            pytest.raises(StructuredDataError) as error,
        ):
            sdk.predict_candidates(
                query(schema),
                candidates=list(range(201)),
                model='kumo-relational',
                **OPTIONS,
            )
        if source == 'partial':
            assert len(schema.source.asked) == reads
    assert error.value.details['limit'] == 200
    assert endpoint.calls == []


def test_all_unscorable_candidates_keep_the_existing_refusal(tmp_path):
    from sdm_client.errors import UnsupportedRequestError

    with described('frames', purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint()
        with (
            client(endpoint) as sdk,
            pytest.raises(UnsupportedRequestError) as error,
        ):
            sdk.predict_candidates(
                query(schema),
                candidates=[999],
                model='kumo-relational',
                **OPTIONS,
            )
        assert error.value.details['rule'] == 'ranking_unscored'
        assert error.value.details['candidates'] == [999]
        assert endpoint.calls == []


def test_candidate_deadline_never_returns_partial_success(tmp_path):
    with described('frames', purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint(delay=0.1)
        with (
            client(endpoint) as sdk,
            pytest.raises(StructuredDataError, match='time budget'),
        ):
            sdk.predict_candidates(
                query(schema),
                candidates=[101, 202, 303],
                time_limit=0.05,
                model='kumo-relational',
                **OPTIONS,
            )
    assert len(endpoint.calls) <= 1


def test_candidate_deadline_includes_local_work_without_model_calls(tmp_path):
    with described('frames', purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint()
        with (
            client(endpoint) as sdk,
            pytest.raises(StructuredDataError, match='time budget'),
        ):
            sdk.predict_candidates(
                query(schema),
                candidates=list(range(10000, 10200)),
                time_limit=0.001,
                model='kumo-relational',
                **OPTIONS,
            )
    assert endpoint.calls == []


@pytest.mark.parametrize('indices', ['12', {1: 2}, 123, [[1]], None])
def test_invalid_indices_are_refused_before_reads(indices, tmp_path):
    with described(
        'partial', purchases(), tmp_path, expect_time_bounds=False
    ) as schema:
        reads = len(schema.source.asked)
        endpoint = CandidateEndpoint()
        with client(endpoint) as sdk, pytest.raises(StructuredDataError):
            sdk.predict_candidates(
                query(schema),
                candidates=[101, 202],
                model='kumo-relational',
                **{**OPTIONS, 'indices': indices},
            )
        assert len(schema.source.asked) == reads
        assert endpoint.calls == []


def test_merged_candidate_metadata_counts_all_calls_and_incomplete_parts(
    tmp_path,
):
    from sdm_client import PredictionResult

    with described('frames', purchases(), tmp_path) as schema:
        with client(CandidateEndpoint()) as sdk:
            parts = [
                sdk.predict_candidates(
                    query(schema),
                    candidates=candidates,
                    model='kumo-relational',
                    **OPTIONS,
                )
                for candidates in ([101, 202], [101, 999])
            ]
            ordinary = sdk.predict(
                query(schema).materialize(candidates=[101, 202], **OPTIONS),
                model='kumo-relational',
            )
    merged = PredictionResult.merge(parts)
    assert merged.metadata['model_calls'] == 3
    assert merged.metadata['candidate_count'] == 4
    assert merged.metadata['complete'] is False
    assert merged.unscored_candidates == (999,)
    nested = PredictionResult.merge([parts[0], merged])
    assert nested.metadata['model_calls'] == 5
    assert nested.metadata['candidate_count'] == 6
    assert nested.metadata['complete'] is False
    mixed = PredictionResult.merge([parts[0], ordinary])
    assert mixed.metadata['model_calls'] is None
    assert mixed.metadata['candidate_count'] is None
    assert mixed.metadata['complete'] is False


@pytest.mark.parametrize(
    'threshold,expected', [(0.5, [101, 202]), (1.0, []), (0.0, [101, 202, 303])]
)
def test_label_selection_survives_result_merge(threshold, expected, tmp_path):
    from sdm_client import PredictionResult

    with described('frames', purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint()
        with client(endpoint) as sdk:
            selected = sdk.predict_candidates(
                query(schema, False),
                candidates=[101, 202, 303],
                threshold=threshold,
                model='kumo-relational',
                **OPTIONS,
            )
    merged = PredictionResult.merge([selected, selected])
    assert len(merged.items) == 4
    assert all(item.prediction == expected for item in merged.items)


@pytest.mark.parametrize(
    'options',
    [
        {'max_candidates': 0},
        {'max_candidates': 5001},
        {'max_candidates': True},
        {'threshold': float('nan')},
        {'threshold': -0.1},
        {'threshold': True},
        {'time_limit': 0},
        {'time_limit': float('inf')},
        {'threshold': 0.5},
        {'threshold': 10**1000},
        {'time_limit': 10**1000},
        {'candidates': '101'},
        {'candidates': 101},
        {'candidates': {101: 202}},
    ],
)
def test_invalid_candidate_options_make_no_calls(options, tmp_path):
    with described(
        'partial', purchases(), tmp_path, expect_time_bounds=False
    ) as schema:
        reads = len(schema.source.asked)
        endpoint = CandidateEndpoint()
        with client(endpoint) as sdk, pytest.raises(StructuredDataError):
            sdk.predict_candidates(
                query(schema),
                model='kumo-relational',
                **OPTIONS,
                **{'candidates': [101, 202], **options},
            )
        assert len(schema.source.asked) == reads
    assert endpoint.calls == []


@pytest.mark.parametrize('bad_scores', [(0.8, -0.1), (0.8, float('nan'))])
def test_bad_probability_after_a_good_answer_is_not_a_partial_result(
    bad_scores, tmp_path
):
    with described('frames', purchases(), tmp_path) as schema:
        endpoint = CandidateEndpoint(bad_scores)
        with (
            client(endpoint) as sdk,
            pytest.raises(StructuredDataError) as error,
        ):
            sdk.predict_candidates(
                query(schema),
                candidates=[101, 202],
                model='kumo-relational',
                **OPTIONS,
            )
    assert error.value.code == 'INVALID_RESPONSE'
    assert len(endpoint.calls) == 2


def catalog(count):
    data = purchases()
    candidates = list(range(10000, 10000 + count))
    data['Products'] = pd.DataFrame(
        {'ProductKey': [101, 202, 303, *candidates]}
    )
    sales = data['Sales']
    data['Sales'] = pd.concat(
        [
            sales,
            pd.DataFrame(
                {
                    'SaleKey': range(len(sales), len(sales) + count),
                    'CustomerKey': pd.array([0] * count, dtype='Int64'),
                    'ProductKey': candidates,
                    'Amount': 1.0,
                    'PurchasedAt': ANCHOR + pd.Timedelta(days=10),
                }
            ),
        ],
        ignore_index=True,
    )
    return data, candidates


@pytest.mark.parametrize('source,count', [('frames', 5000), ('partial', 201)])
def test_large_catalog_scores_every_candidate_with_bounded_payloads(
    source, count, tmp_path
):
    data, candidates = catalog(count)

    class CountingEndpoint(Endpoint):
        def __init__(self):
            super().__init__()
            self.count = 0
            self.largest_payload = 0

        def predict_body(self, body):
            self.count += 1
            self.largest_payload = max(self.largest_payload, len(body))
            payload = json.loads(body)
            ctx = payload['context']['instance_table']
            key, label = (
                ctx['columns'].index('__kumo_entity_ref_0'),
                ctx['columns'].index('TARGET'),
            )
            assert {row[key]: row[label] for row in ctx['rows']} == {
                0: True,
                1: False,
            }
            table = payload['predict']['instance_table']
            key = table['columns'].index('instance_id')
            score = self.count / count
            return json.dumps(
                {
                    'model': 'kumo-relational',
                    'id': str(self.count),
                    'metadata': {},
                    'predictions': [
                        {
                            'row_index': 0,
                            'id': str(table['rows'][0][key]),
                            'probabilities': {
                                'true': score,
                                'false': 1 - score,
                            },
                        }
                    ],
                }
            ).encode()

    endpoint = CountingEndpoint()
    with described(source, data, tmp_path) as schema, client(endpoint) as sdk:
        result = sdk.predict_candidates(
            query(schema),
            indices=[2],
            candidates=candidates,
            context_indices=[0, 1],
            num_context_samples=2,
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_neighbors=[2, 2],
            model='kumo-relational',
            max_candidates=count,
            time_limit=1800,
        )
    assert endpoint.count == count
    assert endpoint.largest_payload < 100000
    assert result.items[0].prediction == candidates[-2:][::-1]
    assert result.unscored_candidates == ()
    assert result.metadata['model_calls'] == count
