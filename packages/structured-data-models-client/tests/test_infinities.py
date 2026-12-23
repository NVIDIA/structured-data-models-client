# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numeric inputs are checked after row selection and before encoding."""

import json

import numpy as np
import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_linked_dates import described
from test_tabular_direct_core import Endpoint, client

import sdm_client
from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    StructuredDataError,
)

GRAPH = dict(
    primary_keys={'Stores': 'id'},
    time_columns={'Stores': None},
    relationships=[],
)
QUERY = 'PREDICT Stores.NextMonthSales FOR EACH Stores.id'


def stores():
    return pd.DataFrame(
        {
            'id': range(1, 13),
            'ProfitPerHour': [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                12.5,
                np.inf,
                -np.inf,
                np.nan,
                0.0,
                np.inf,
            ],
            'NextMonthSales': np.arange(12, dtype=float) + 10,
        }
    )


def request(schema, ids):
    return PredictiveQuery(QUERY, schema).materialize(
        indices=ids,
        context_indices=list(range(1, 7)),
        model=KumoRelational(),
        num_context_samples=6,
    )


def check_error(error, table, column, count):
    assert error.code == 'INVALID_REQUEST'
    assert f'{table}.{column}' in str(error) and str(count) in str(error)
    assert error.details['table'] == table and error.details['column'] == column
    assert error.details['count'] == count
    assert error.details['reason'] == 'not_finite'


def sent_values(schema, ids):
    payload = request(schema, ids).payloads[0]
    json.dumps(payload, allow_nan=False)
    table = payload['predict']['related_tables']['Stores']
    column = table['columns'].index('ProfitPerHour')
    return [row[column] for row in table['rows']]


def check_features(schema):
    with pytest.raises(StructuredDataError) as error:
        request(schema, [7, 8, 9, 10, 11])
    check_error(error.value, 'Stores', 'ProfitPerHour', 2)
    # An over-returned row from the source is not part of the batch.
    assert sent_values(schema, [7, 10, 11]) == [12.5, None, 0.0]


@pytest.mark.parametrize('source', SOURCES)
def test_count_only_sampled_values(source, tmp_path):
    with described(source, {'Stores': stores()}, GRAPH, tmp_path) as schema:
        check_features(schema)


def test_cleaned_values_reach_the_model_as_nulls(tmp_path):
    data = stores()
    data['ProfitPerHour'], _ = sdm_client.replace_infinities(data.ProfitPerHour)
    with described('partial', {'Stores': data}, GRAPH, tmp_path) as schema:
        assert sent_values(schema, [7, 8, 9, 10, 11]) == [
            12.5,
            None,
            None,
            None,
            0.0,
        ]


@pytest.mark.parametrize('dtype', ['float32', 'Float64', 'double[pyarrow]'])
def test_replace_infinities_preserves_index_dtype_and_source(dtype):
    source = pd.Series(
        [1.0, -np.inf, 0.0, np.nan, np.inf],
        index=['a', 'b', 'c', 'd', 'b'],
        dtype=dtype,
    )
    before = source.copy()
    clean, changes = sdm_client.replace_infinities(source)
    pd.testing.assert_series_equal(changes, source.iloc[[1, 4]])
    pd.testing.assert_series_equal(
        clean,
        pd.Series(
            [1.0, None, 0.0, None, None], index=source.index, dtype=dtype
        ),
    )
    pd.testing.assert_series_equal(source, before)


def test_cleanup_rejects_non_floating_columns():
    with pytest.raises(TypeError, match='floating-point'):
        sdm_client.replace_infinities(pd.Series(['inf', 'NA']))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_infinite_amounts_cannot_cancel_or_escape_as_labels(source, tmp_path):
    events = pd.DataFrame(
        {
            'id': range(6),
            'store': [1] * 6,
            'at': pd.to_datetime(
                [
                    '2023-12-01',
                    '2024-01-02',
                    '2024-01-03',
                    '2024-01-04',
                    '2024-01-05',
                    '2024-02-10',
                ]
            ),
            'amount': [10.0, np.inf, -np.inf, 1.5, np.inf, -np.inf],
            'paid': [True, True, True, True, False, True],
        }
    )
    graph = dict(
        primary_keys={'Stores': 'id', 'Sales': 'id'},
        time_columns={'Stores': None, 'Sales': 'at'},
        relationships=[Relationship('Sales', 'store', 'Stores', 'id')],
    )
    with described(
        source,
        {'Stores': pd.DataFrame({'id': [1]}), 'Sales': events},
        graph,
        tmp_path,
    ) as schema:
        q = PredictiveQuery(
            'PREDICT SUM(Sales.amount WHERE Sales.paid = TRUE, 0, 4, days) FOR EACH Stores.id',
            schema,
        )
        with pytest.raises(StructuredDataError) as error:
            q.labels(1, anchor_time=pd.Timestamp('2024-01-01'))
        check_error(error.value, 'Sales', 'amount', 2)
        assert q.labels(
            1, anchor_time=pd.Timestamp('2024-01-03')
        ).TARGET.tolist() == [1.5]


@pytest.mark.parametrize('dtype', ['float64', 'object'])
def test_direct_prediction_stops_before_transport(dtype):
    data = stores()
    scoring = (
        data.iloc[6:11]
        .drop(columns='NextMonthSales')
        .astype({'ProfitPerHour': dtype})
    )
    endpoint = Endpoint()
    with client(endpoint) as instance:
        with pytest.raises(StructuredDataError) as error:
            batch = sdm_client.Request(
                context=data.iloc[:6],
                predict=scoring,
                target='NextMonthSales',
                task='regression',
            )
            instance.predict(batch, model=sdm_client.KumoTabular())
        check_error(error.value, 'input', 'ProfitPerHour', 2)
        assert not endpoint.calls


def test_static_and_supplied_targets_are_checked():
    schema = sdm_client.Schema.from_data({'Stores': stores()}, **GRAPH)
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(
            'PREDICT Stores.ProfitPerHour FOR EACH Stores.id', schema
        ).labels(12)
    check_error(error.value, 'Stores', 'ProfitPerHour', 3)
    with pytest.raises(StructuredDataError) as error:
        schema.materialize_examples(
            sdm_client.RelationalTask('regression', 'Stores'),
            pd.DataFrame(
                {'ENTITY': [1, 2, 3], 'TARGET': [0.0, np.inf, -np.inf]}
            ),
            pd.DataFrame({'ENTITY': [4]}),
        )
    check_error(error.value, 'context', 'TARGET', 2)


def test_static_range_counts_a_sale_shared_by_two_windows_once(tmp_path):
    import test_static_range_labels as ranges

    data = ranges.tables()
    data['Promotions'].loc[1, 'ProductKey'] = 10
    data['Sales']['Amount'] = [np.inf, -np.inf, 10.0, np.inf, np.inf]
    with ranges.described('partial', data, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as error:
            schema.static_range_labels(ranges.target())
        check_error(error.value, 'Sales', 'Amount', 2)
