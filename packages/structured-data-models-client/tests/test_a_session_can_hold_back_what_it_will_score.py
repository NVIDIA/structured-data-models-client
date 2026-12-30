# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A session's context is chosen once, so what it must exclude is known once.

`fit()` pins a context and every later call scores against it. The request
that opened the session excludes only the rows *it* names, so every call after
the first scores rows sitting in that context with their answers. Unlike the
one-shot path there is no remedy afterwards: the context cannot be changed
once pinned.

Naming the population up front is what lets it be excluded while there is
still a context to exclude it from.
"""

from __future__ import annotations

import copy
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client.wire.keys import _named_by, keys_in

RNG = np.random.default_rng(9)


def tabular_session():
    frame = pd.DataFrame(
        {
            'rid': range(600),
            'a': RNG.normal(0, 1, 600),
            'label': RNG.choice([*'ab'], 600),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data({'t': frame}, primary_keys={'t': 'rid'})
        request = PredictiveQuery(
            'PREDICT t.label FOR EACH t.rid', schema
        ).materialize(indices=[1, 2], num_context_samples=600)
    return request


def relational_session():
    users = pd.DataFrame({'uid': range(200), 'seg': RNG.choice([*'xy'], 200)})
    events = pd.DataFrame(
        {
            'eid': range(900),
            'uid': RNG.integers(0, 200, 900),
            'amt': RNG.gamma(2.0, 10.0, 900),
            'ts': pd.to_datetime('2023-01-01')
            + pd.to_timedelta(RNG.integers(0, 150, 900), 'D'),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'users': users, 'events': events},
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'ts'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
        )
        request = PredictiveQuery(
            'PREDICT users.seg FOR EACH users.uid', schema
        ).materialize(indices=[1, 2], model=KumoRelational())
    return request


def pin(request, model, holdout=None):
    from sdm_client import SDMClient

    class Transport:
        url = 'http://localhost'

        def create_session(self, payload):
            self.created = payload
            return {'session_id': 'test-session'}

        def delete_session(self, session_id):
            assert session_id == 'test-session'
            self.deleted = True

        def close(self):
            pass

    transport = Transport()
    with SDMClient(url=transport.url) as client:
        client._transport.close()
        client._transport = transport
        with client.fit(request, model=model, holdout=holdout):
            pass
    assert transport.deleted
    return transport.created


@pytest.fixture(params=['kumo-tabular', 'kumo-relational'])
def session_input(request):
    factory = (
        tabular_session
        if request.param == 'kumo-tabular'
        else relational_session
    )
    return factory(), request.param


def test_fit_excludes_holdout_and_does_not_mutate_request(session_input):
    request, model = session_input
    population = list(range(50, 90))
    original = (
        copy.deepcopy(request.payloads) if model == 'kumo-relational' else None
    )
    baseline = pin(request, model)
    first_id = baseline['metadata']['request_id']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        held = pin(request, model, population)
    before = keys_in(baseline, 'context')
    after = keys_in(held, 'context')
    excluded = frozenset(_named_by([key]) for key in population)
    assert before & excluded == excluded
    assert after == before - excluded
    assert (
        len(held['context']['instance_table']['rows'])
        == len(baseline['context']['instance_table']['rows']) - 40
    )
    assert any(
        '40 of the rows named as holdout' in str(w.message) for w in caught
    )
    if model == 'kumo-relational':
        for name, table in baseline['context']['related_tables'].items():
            assert len(held['context']['related_tables'][name]['rows']) < len(
                table['rows']
            )
    retried = pin(request, model)
    assert retried['context'] == baseline['context']
    assert retried['schema'] == baseline['schema']
    assert retried['metadata']['request_id'] != first_id
    assert baseline['metadata']['request_id'] == first_id
    if original is not None:
        assert request.payloads == original


@pytest.mark.parametrize('holdout', [None, []])
def test_empty_holdout_preserves_context(session_input, holdout):
    request, model = session_input
    assert (
        pin(request, model, holdout)['context']
        == pin(request, model)['context']
    )


def test_nonmatching_holdout_reports_no_match(session_input):
    request, model = session_input
    baseline = pin(request, model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        held = pin(request, model, [10_000, 10_001])
    assert held['context'] == baseline['context']
    assert any('matched a row' in str(w.message) for w in caught)


@pytest.mark.parametrize(
    'groups, key, expected',
    [
        (['0.2', '0.20000000298023224', 'other'], np.float32(0.2), '0.2'),
        (
            [Decimal('0.2'), Decimal('0.20000000298023224'), Decimal('1E-8')],
            np.float32(0.2),
            '0.2',
        ),
        (
            np.array([1e-8, 0.2, 0.3], dtype='float32'),
            '1e-8',
            float(np.float32(1e-8)),
        ),
        (['007', '7', 'other'], '007', '007'),
    ],
)
def test_holdout_removes_exactly_the_scored_group(groups, key, expected):
    sales = pd.DataFrame(
        {
            'id': range(18),
            'cohort': np.tile(groups, 6),
            'stamp': pd.date_range('2024-01-01', periods=6).repeat(3),
        }
    )
    schema = Schema.from_data(
        {'sales': sales},
        primary_keys={'sales': 'id'},
        time_columns={'sales': 'stamp'},
    )
    schema['sales']['cohort'].stype = 'categorical'
    request = PredictiveQuery(
        'PREDICT COUNT(sales.*, 0, 1, days) FOR EACH sales.cohort', schema
    ).materialize(
        model=KumoRelational(),
        indices=[key],
        context_indices=groups,
        num_context_samples=3,
        anchor_time=pd.Timestamp('2024-01-06'),
        context_anchor_time=pd.Timestamp('2024-01-05'),
    )
    context = pin(request, 'kumo-relational', [key])['context'][
        'instance_table'
    ]
    at = context['columns'].index('__kumo_entity_ref_0')
    prediction = request.payloads[0]['predict']['instance_table']
    assert prediction['rows'][0][at] == expected
    original = request.payloads[0]['context']['instance_table']
    before = {row[at] for row in original['rows']}
    assert len(before) == 3 and expected in before
    assert {row[at] for row in context['rows']} == before - {expected}


@pytest.mark.parametrize(
    'storage',
    [
        pa.decimal128(35, 17),
        pa.decimal256(50, 17),
        pa.decimal128(26, 0),
        pa.decimal128(12, 0),
    ],
)
def test_decimal_primary_key_keeps_its_type_only_for_local_matching(storage):
    if storage.scale:
        ids = [Decimal('0.2'), Decimal('0.20000000298023224'), Decimal('0.3')]
        held = Decimal('0.20')
        column = pd.array(ids, dtype=pd.ArrowDtype(storage))
        schema = Schema.from_data(
            {'sales': pd.DataFrame({'id': column, 'price': [2.0, 5.0, 7.0]})},
            primary_keys={'sales': 'id'},
        )
    else:
        # A wide whole number makes the entire batch use text keys.
        wide = storage.precision > 18
        ids = [Decimal(5), Decimal(2**63 + 5 if wide else 7), Decimal(6)]
        held = Decimal('5.00') if wide else '5.00'
        table = pa.table(
            {'id': pa.array(ids, type=storage), 'price': [2.0, 5.0, 7.0]}
        )
        schema = Schema.from_source(
            InMemorySource({'sales': table}), primary_keys={'sales': 'id'}
        )
    schema['sales']['price'].stype = 'numerical'
    request = PredictiveQuery(
        'PREDICT sales.price FOR EACH sales.id', schema
    ).materialize(
        model=KumoRelational(),
        indices=ids[-1:],
        context_indices=ids[:2],
    )
    uploaded = pin(request, 'kumo-relational', [held])
    assert 'client_entity_key' not in uploaded
    table = uploaded['context']['instance_table']
    at = table['columns'].index('__kumo_entity_ref_0')
    assert [str(row[at]) for row in table['rows']] == [str(ids[1])]


@pytest.mark.parametrize(
    'held, expected, keep',
    [
        ([10_000_000_000, 0.3], ['1e+10', '0.3'], '10000000000'),
        ([Decimal('1E+2'), 'other'], ['1E+2', 'other'], '100'),
        ([Decimal('5.0'), Decimal('6.00')], ['5.00', '6.00'], '5.0'),
        ([np.float32(0.2), 0.3], ['0.20000000298023224', '0.3'], '0.2'),
    ],
)
def test_ambiguous_text_holdout_requires_the_exact_scoring_ids(
    held, expected, keep
):
    sales = pd.DataFrame(
        {'id': [*expected, keep, 'new'], 'price': [1.0, 2.0, 3.0, 4.0]}
    )
    schema = Schema.from_data({'sales': sales}, primary_keys={'sales': 'id'})
    schema['sales']['price'].stype = 'numerical'
    query = PredictiveQuery('PREDICT sales.price FOR EACH sales.id', schema)
    request = query.materialize(
        model=KumoRelational(),
        indices=['new'],
        context_indices=[*expected, keep],
    )
    scored = query.materialize(model=KumoRelational(), indices=held)
    prediction = scored.payloads[0]['predict']['instance_table']
    at = prediction['columns'].index('__kumo_entity_ref_0')
    assert [row[at] for row in prediction['rows']] == expected
    single = query.materialize(model=KumoRelational(), indices=held[:1])
    assert (
        single.payloads[0]['predict']['instance_table']['rows'][0][at] == keep
    )
    with pytest.raises(StructuredDataError, match='holdout ID changes'):
        pin(request, 'kumo-relational', held)
    context = pin(request, 'kumo-relational', expected)['context'][
        'instance_table'
    ]
    at = context['columns'].index('__kumo_entity_ref_0')
    assert [row[at] for row in context['rows']] == [keep]
