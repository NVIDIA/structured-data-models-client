# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routing consumes shared query facts without speculative token matching."""

import warnings
from contextlib import nullcontext

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import KumoTabular, PredictiveQuery, Schema
from sdm_client._rust import s0
from sdm_client.errors import StructuredDataError


@pytest.fixture
def validations(monkeypatch):
    profiles = []
    original = s0.validate

    def observed(*args, **kwargs):
        profiles.append(args[2])
        return original(*args, **kwargs)

    monkeypatch.setattr(s0, 'validate', observed)
    return profiles


def plain():
    return Schema.from_data(
        {
            't': pd.DataFrame(
                {'id': range(8), 'y': range(8), 'label': ['.(', 'other'] * 4}
            )
        },
        primary_keys={'t': 'id'},
    )


def test_quoted_composite_token_keeps_tabular_refusal_with_one_validation(
    validations,
):
    with pytest.raises(StructuredDataError, match='does not exist') as error:
        PredictiveQuery('PREDICT t.`y.(` FOR EACH t.id', plain()).materialize(
            indices=[7]
        )
    assert error.value.code == 'INVALID_REQUEST'
    assert validations == ['TABULAR']


@pytest.mark.parametrize(
    'suffix,message',
    [
        (" WHERE t.label = '.('", 'filters the entities'),
        (' -- .(', 'Unexpected character'),
        (' /* .( */', 'Unexpected character'),
    ],
)
def test_tokens_in_literals_or_unsupported_comments_keep_the_original_refusal(
    suffix, message, validations
):
    with pytest.raises(StructuredDataError, match=message) as error:
        PredictiveQuery(
            'PREDICT t.y FOR EACH t.id' + suffix, plain()
        ).materialize(indices=[7])
    assert error.value.code == 'INVALID_REQUEST'
    assert validations == ['TABULAR']


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_static_tuple_routing_validates_once_and_preserves_both_key_parts(
    source, tmp_path, validations
):
    data = pd.DataFrame(
        {
            'Store': ['a', 'a', 'b', 'b', 'c', 'c'],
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
        options = dict(primary_keys={'Budget': ('Store', 'Month')})
        schema = (
            Schema.from_data({'Budget': data}, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            'PREDICT Budget.Target FOR EACH Budget.(Store, Month)', schema
        ).materialize(
            indices=[('a', 2), ('b', 1)],
            context_indices=[('a', 1), ('b', 2), ('a', 2)],
        )
    assert request.is_relational
    assert sorted(
        frame(request.payloads[0]['context']['instance_table']).TARGET
    ) == [10.0, 40.0]
    assert validations == ['TABULAR' if source == 'frames' else 'RELATIONAL']


def composite():
    return Schema.from_data(
        {
            't': pd.DataFrame(
                {
                    'a': [1, 1, 2, 2, 3, 3],
                    'b': [10, 20] * 3,
                    'y': [1.5 + i for i in range(6)],
                    'At': pd.to_datetime(['2024-01-01'] * 6),
                }
            )
        },
        primary_keys={'t': ('a', 'b')},
        time_columns={'t': 'At'},
    )


def test_explicit_tabular_still_refuses_a_composite_entity(validations):
    with pytest.raises(
        StructuredDataError, match='requires KumoRelational'
    ) as error:
        PredictiveQuery(
            'PREDICT t.y FOR EACH t.(a,b)', composite()
        ).materialize(
            indices=[(3, 10)],
            model=KumoTabular(),
        )
    assert error.value.code == 'UNSUPPORTED_REQUEST'
    assert validations == ['TABULAR']


def test_relational_only_tuple_expression_retries_the_required_profile(
    validations,
):
    request = PredictiveQuery(
        'PREDICT t.y > 3 FOR EACH t.(a,b)', composite()
    ).materialize(
        indices=[(3, 10)],
        num_context_samples=6,
    )
    assert request.is_relational
    assert sorted(
        frame(request.payloads[0]['context']['instance_table']).TARGET
    ) == [False, False, True, True, True]
    assert validations == ['TABULAR', 'RELATIONAL']


def test_ordinary_tabular_argument_errors_still_precede_query_validation(
    validations,
):
    with pytest.raises(StructuredDataError, match='needs the rows to score'):
        PredictiveQuery('not a query', plain()).materialize()
    assert validations == []


def test_tabular_refusal_names_the_model_that_scores_ids_in_the_query(
    validations,
):
    with pytest.raises(
        StructuredDataError, match=r'model=KumoRelational\(\)'
    ) as error:
        PredictiveQuery('PREDICT t.y FOR t.id IN (1, 2)', plain()).materialize()
    assert error.value.code == 'INVALID_REQUEST'
    assert validations == []


def test_tuple_capable_schema_keeps_tabular_argument_refusal_order():
    with pytest.raises(
        StructuredDataError, match='gathering options apply only'
    ):
        PredictiveQuery(
            'PREDICT missing.y FOR EACH t.a', composite()
        ).materialize(
            indices=[1],
            num_neighbors=[1],
        )


def test_profile_retry_emits_a_date_literal_warning_once(validations):
    schema = composite()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            'PREDICT t.y FOR EACH t.(a,b) WHERE t.At < 13/01/2024', schema
        ).materialize(indices=[(3, 10)], num_context_samples=6)
    assert request.is_relational
    assert validations == ['TABULAR', 'RELATIONAL']
    assert (
        len([w for w in caught if 'DATE_LITERAL_DAY_FIRST' in str(w.message)])
        == 1
    )
