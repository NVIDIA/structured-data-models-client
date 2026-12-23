# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoring rows must preserve the training column's meaning and entity identity."""

import pickle

import numpy as np
import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_linked_dates import described
from test_tabular_direct_core import Endpoint, client

from sdm_client import (
    KumoTabular,
    PredictiveQuery,
    RelationalTask,
    Request,
    Schema,
    StructuredDataError,
)

GRAPH = dict(
    primary_keys={'Customers': 'id'},
    relationships=[],
    time_columns={'Customers': None},
)
WIDE = 2**53 + 1


def customers(wide=WIDE):
    ids = [*range(1, 25), wide - 1, wide]
    return {'Customers': pd.DataFrame({'id': ids, 'Visits': range(len(ids))})}


def check_ids(schema, *, persist=False, wide=WIDE, dtype='float64'):
    context = pd.DataFrame({'ENTITY': [1, 2, 3], 'TARGET': [20.0, 30.0, 40.0]})

    def materialize(ids):
        return schema.materialize_examples(
            RelationalTask('regression', 'Customers'),
            context,
            pd.DataFrame({'ENTITY': ids}),
            rows_per_call=1,
        )

    with pytest.raises(StructuredDataError) as caught:
        materialize(pd.Series([4, wide], dtype=dtype))
    assert caught.value.code == 'INVALID_REQUEST'
    message = str(caught.value)
    assert 'ENTITY' in message and dtype in message and 'integer' in message
    request = materialize([4, wide])
    if persist:
        request = pickle.loads(pickle.dumps(request))
    selected = []
    for payload in request.payloads:
        table = payload['predict']['related_tables']['Customers']
        (row,) = table['rows']
        selected.append(int(row[table['columns'].index('id')]))
    assert selected == [4, wide]


@pytest.mark.parametrize('source', SOURCES)
def test_later_batch_cannot_score_the_adjacent_customer(source, tmp_path):
    with described(source, customers(), GRAPH, tmp_path) as schema:
        check_ids(schema, persist=source == 'frames')


def test_mixed_supplied_ids_cannot_widen_a_rounded_single():
    schema = Schema.from_data(customers(2**24 + 1), **GRAPH)
    mixed = pd.Series([4.0, np.float32(2**24 + 1)], dtype=object)
    with pytest.raises(StructuredDataError, match='ENTITY.*float32'):
        schema.materialize_examples(
            RelationalTask('regression', 'Customers'),
            pd.DataFrame({'ENTITY': [1, 2, 3], 'TARGET': [1.0, 2.0, 3.0]}),
            pd.DataFrame({'ENTITY': mixed}),
        )


@pytest.mark.parametrize(
    'dtype, value',
    [('float32', -(2**24)), ('Float64', WIDE - 1), ('float64', 1.5)],
)
def test_supplied_integer_key_requires_a_safe_whole_number(dtype, value):
    schema = Schema.from_data(customers(), **GRAPH)
    with pytest.raises(StructuredDataError, match='id.*integer.*float'):
        PredictiveQuery(
            'PREDICT Customers.Visits FOR EACH Customers.id', schema
        ).materialize(
            predict=pd.DataFrame({'id': pd.Series([None, value], dtype=dtype)})
        )


@pytest.mark.parametrize('dtype,primary', [('uint64', True), ('int16', False)])
def test_integer_identifiers_are_checked_before_nullable_conversion(
    dtype, primary
):
    context = training()
    last = 2**63 + 9 if primary else 4
    context['StoreId'] = pd.Series([1, 2, 3, last], dtype=dtype)
    schema = Schema.from_data(
        {'Sales': context},
        primary_keys={'Sales': 'StoreId' if primary else None},
    )
    if not primary:
        schema['Sales']['StoreId'].stype = 'ID'
    scoring = context.drop(columns='Spend').iloc[:2].copy()
    scoring['StoreId'] = [None, float(WIDE)]
    with pytest.raises(StructuredDataError, match='StoreId.*integer.*float64'):
        Request(
            context,
            scoring,
            target='Spend',
            task='regression',
            schema=schema,
            entity_table='Sales',
        )


def training():
    return pd.DataFrame(
        {
            'Active': [True, False, True, False],
            'Joined': pd.date_range('2026-01-01', periods=4, tz='UTC'),
            'Amount': [1, 2, 3, 4],
            'Spend': [16.0, 8.0, 20.0, 24.0],
        }
    )


@pytest.mark.parametrize(
    'column, text, expected',
    [
        ('Active', 'false', 'bool'),
        ('Joined', '2026-01-04', 'timestamp'),
        ('Amount', '12.50', 'int64'),
    ],
)
def test_scoring_text_requires_an_explicit_conversion(column, text, expected):
    context = training()
    scoring = context.drop(columns='Spend').iloc[:2].copy()
    scoring[column] = [None, text]
    with pytest.raises(StructuredDataError) as caught:
        Request(context, scoring, target='Spend', task='regression')
    message = str(caught.value)
    assert column in message and expected in message and 'string' in message
    assert 'pd.to_numeric' not in message
    if column != 'Amount':
        assert 'NumericConversion' not in message


def test_preserve_nulls_instants_and_cents_and_recheck_edited_requests():
    scoring = pd.DataFrame(
        {
            'Active': pd.Series([False, None], dtype='boolean'),
            'Joined': [
                pd.Timestamp('2026-01-01', tz='America/Los_Angeles'),
                pd.NaT,
            ],
            'Amount': [1.5, None],
        }
    )
    request = Request(training(), scoring, target='Spend', task='regression')
    api = Endpoint()
    with client(api) as instance:
        instance.predict(request, model=KumoTabular())
        assert api.calls[0]['predict']['instance_table']['rows'] == [
            [False, '2026-01-01T08:00:00.000000Z', 1.5],
            [None, None, None],
        ]
        request.predict.instance_table['Active'] = ['false', None]
        with pytest.raises(StructuredDataError, match='Active'):
            instance.predict(request, model=KumoTabular())
    assert len(api.calls) == 1


@pytest.mark.parametrize('model', ['kumo-relational', 'kumo-tabular'])
def test_integer_id_lookup_checks_scoring_and_context_before_selecting_rows(
    model,
):
    data = customers()
    data['Customers'].loc[23, 'id'] = 2**24
    schema = Schema.from_data(data, **GRAPH)
    query = PredictiveQuery(
        'PREDICT Customers.Visits FOR EACH Customers.id', schema
    )
    for args in [
        dict(indices=[float(WIDE)]),
        dict(indices=[1], context_indices=[float(WIDE)]),
    ]:
        with pytest.raises(StructuredDataError, match='integer.*float64'):
            query.materialize(model=model, **args)
    with pytest.raises(StructuredDataError, match='integer.*float32'):
        query.materialize(model=model, indices=[1, np.float32(2**24 + 1)])


@pytest.mark.parametrize('dtype', ['string', 'float64'])
def test_entirely_missing_scoring_columns_keep_the_training_types(dtype):
    from test_adapter_and_result import envelope

    scoring = pd.DataFrame(
        {
            name: pd.Series([None], dtype=dtype)
            for name in ('Active', 'Joined', 'Amount')
        }
    )
    payload = envelope(
        Request(training(), scoring, target='Spend', task='regression')
    )
    columns = payload['schema']['instance_table']['columns']
    assert [columns[k]['dtype'] for k in scoring] == [
        'bool',
        'timestamp[us]',
        'int64',
    ]
    assert payload['predict']['instance_table']['rows'] == [[None, None, None]]
