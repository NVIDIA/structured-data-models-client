# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`FOR t.c IN (...)` beside `indices` (D6, owner, 3 Dec).

Both name the entities to score. The list is a filter, as `WHERE` is: the
entities scored are the indices it names, and the indices it drops are
said. It was overridden by `indices` without a word.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from shop_on_three_sources import SOURCES, asked, tables
from test_linked_dates import described

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Schema,
    SDMClient,
    StructuredDataError,
)

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR {} '


@pytest.mark.parametrize('source', [*SOURCES, 'partner'])
def test_the_indices_the_list_names_are_scored_and_the_rest_said(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2)'),
        source,
        tmp_path,
        indices=[2, 3],
    )

    assert got.scored() == [2]
    assert got.request.indices == [2]
    said = [s for s in got.said if 'FOR users.user_id IN' in s]
    assert len(said) == 1, got.said
    assert '1 of the 2 entities in indices' in said[0]
    assert 'among them 3' in said[0]


def test_one_entity_named_with_equals_is_a_list_of_one(tmp_path: Path) -> None:
    got = asked(
        COUNT.format('users.user_id = 2'), 'frames', tmp_path, indices=[2, 5]
    )

    assert got.scored() == [2]


@pytest.mark.parametrize('source', ['duckdb', 'partner'])
def test_indices_the_list_names_none_of_are_refused(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2)'),
        source,
        tmp_path,
        indices=[7, 8],
    )

    assert got.error is not None
    assert got.error.code == 'INVALID_REQUEST'
    text = str(got.error)
    assert 'none of the 2 entities in indices' in text
    assert 'FOR users.user_id IN (1, 2)' in text


@pytest.mark.parametrize('source', ['duckdb', 'partner'])
def test_indices_all_in_the_list_say_nothing(
    source: str, tmp_path: Path
) -> None:
    got = asked(
        COUNT.format('users.user_id IN (1, 2, 3)'),
        source,
        tmp_path,
        indices=[1, 2],
    )

    assert got.scored() == [1, 2]
    assert not [s for s in got.said if 'FOR users.user_id IN' in s]


@pytest.mark.parametrize('source', ['duckdb', 'partner'])
def test_a_long_list_preserves_index_order_duplicates_and_batches(
    source, tmp_path
):
    written = ', '.join(str(i) for i in range(1, 1002))
    got = asked(
        COUNT.format(f'users.user_id IN ({written})'),
        source,
        tmp_path,
        indices=[3, 2, 0, 2, 1],
        rows_per_call=2,
    )
    assert got.error is None, got.error
    assert scored_batches(got.request) == [[3, 2], [2, 1]]


def scored_batches(request):
    batches = []
    for payload in request.payloads:
        table = payload['predict']['instance_table']
        at = table['columns'].index('__kumo_entity_ref_0')
        batches.append([row[at] for row in table['rows']])
    return batches


@pytest.mark.parametrize('source', ['duckdb', 'partner'])
@pytest.mark.parametrize(
    'keys, clause, dtype',
    [
        (
            [2**53, 2**53 + 1, 2**53 + 2],
            '9007199254740993, 9007199254740995',
            None,
        ),
        pytest.param(
            [2**53, 2**53 + 1, 2**53 + 2],
            '9007199254740993.0, 9007199254740994.25',
            None,
            id='decimal-literals-on-integer-key',
        ),
        pytest.param(
            [
                Decimal('9007199254740992.00'),
                Decimal('9007199254740993.25'),
                Decimal('9007199254740994.00'),
            ],
            '9007199254740993.25, 9007199254740994.001',
            None,
            id='decimal-literals-on-decimal-key',
        ),
        pytest.param(
            [1.0, 1.0000001192092896, 1.25],
            '1.000000059604644775390625000001, 2.0',
            'float32',
            id='decimal-literals-on-float32-key',
        ),
        (['001', '1', '01'], "'1', '000'", None),
        (
            list(pd.date_range('2024-01-01', periods=3).date),
            "'2024-01-02', '2024-01-04'",
            None,
        ),
    ],
)
@pytest.mark.parametrize('query_only', [False, True])
def test_selection_uses_the_exact_key_type(
    source, keys, clause, dtype, tmp_path, requests_mock, query_only
):
    selection = f'= {clause.split(",")[0]}' if query_only else f'IN ({clause})'
    got = asked(
        f'PREDICT users.age FOR users.user_id {selection}',
        source,
        tmp_path,
        data={
            'users': pd.DataFrame(
                {
                    'user_id': pd.Series(keys, dtype=dtype),
                    'age': [17.0, 21.0, 27.0],
                }
            )
        },
        keys={'users': 'user_id'},
        links=[],
        times={'users': 'user_id'} if isinstance(keys[0], date) else {},
        indices=None if query_only else keys,
    )
    assert got.error is None, got.error
    assert got.request.predict_rows == 1
    assert got.request.indices == [keys[1]]

    def response(posted, _context):
        [row] = posted.json()['predict']['instance_table']['rows']
        return {
            'id': 'selection-response',
            'model': 'kumo-relational',
            'metadata': {},
            'predictions': [
                {'id': str(row[0]), 'row_index': 0, 'prediction': 20.0}
            ],
        }

    requests_mock.post('http://localhost/v1/predictions', json=response)
    with SDMClient('http://localhost', max_retries=0) as client:
        result = client.predict(got.request, model=KumoRelational())
    [item] = result.items
    expected_id = str(keys[1]) if isinstance(keys[1], Decimal) else keys[1]
    assert item.id == expected_id
    assert type(item.id) is type(expected_id)
    if isinstance(keys[0], date) and not query_only:
        assert any(
            'FOR users.user_id IN' in warning and '2024-01-01' in warning
            for warning in got.said
        ), got.said


def test_frame_date_ids_keep_their_type_in_labels_and_selection():
    days = pd.date_range('2024-01-01', periods=20).date
    daily = pd.DataFrame({'day': days, 'sales': range(len(days))})
    schema = Schema.from_data(
        {'daily': daily},
        primary_keys={'daily': 'day'},
        time_columns={'daily': 'day'},
    )
    query = PredictiveQuery(
        "PREDICT daily.sales FOR daily.day = '2024-01-17'", schema
    )
    request = query.materialize(
        model=KumoRelational(), anchor_time=pd.Timestamp('2024-01-19')
    )
    assert request.indices == [date(2024, 1, 17)]
    labels = query.labels(3)
    assert len(labels) == 3
    expected = daily.set_index('day').sales.to_dict()
    for row in labels.itertuples():
        assert expected[row.ENTITY] == row.TARGET


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_offset_selects_the_right_occurrence_of_a_repeated_hour(
    source, tmp_path
):
    clock = pd.date_range(
        '2024-11-02', periods=60, freq='h', tz='America/New_York'
    )
    data = {'hourly': pd.DataFrame({'at': clock, 'sales': range(len(clock))})}
    graph = dict(primary_keys={'hourly': 'at'}, time_columns={'hourly': 'at'})
    with described(source, data, graph, tmp_path) as schema:

        def select(clause, indices=None):
            query = PredictiveQuery(
                f'PREDICT hourly.sales FOR hourly.at {clause}', schema
            )
            request = query.materialize(
                model=KumoRelational(),
                anchor_time=pd.Timestamp('2024-11-06'),
                indices=indices,
            )
            return pd.to_datetime(request.indices, utc=True).tolist()

        first = pd.Timestamp('2024-11-03T05:00:00Z')
        second = pd.Timestamp('2024-11-03T06:00:00Z')
        assert select(
            "IN ('2024-11-03T01:00:00-05:00', '2024-11-03T01:00:00-04:00')"
        ) == [second, first]
        with pytest.warns(UserWarning, match='2024-11-03T05:00:00Z'):
            assert select(
                "= '2024-11-03T06:00:00Z'", [clock[25], clock[26]]
            ) == [second]
        with pytest.raises(StructuredDataError, match='offset'):
            select("= '2024-11-03T01:00:00'")


@pytest.mark.parametrize('source', ['duckdb', 'partner'])
def test_forecast_row_limit_counts_only_matching_indices(source, tmp_path):
    got = asked(
        'PREDICT COUNT(orders.*, 0, 1, days) FORECAST 2 TIMEFRAMES '
        'FOR users.user_id IN (1, 2)',
        source,
        tmp_path,
        indices=[2, 3],
        rows_per_call=1,
    )
    assert got.error is None, got.error
    assert [part.payloads[0]['task']['kind'] for part in got.request.parts] == [
        'regression',
        'regression',
    ]
    assert all(part.predict_rows == 1 for part in got.request.parts)


@pytest.mark.parametrize('source', [*SOURCES, 'partner', 'sqlite'])
def test_query_alone_selects_scored_ids_but_keeps_context(source, tmp_path):
    check_query_ids_and_context(source, tmp_path)


def test_query_ids_and_context_on_postgres(tmp_path):
    check_query_ids_and_context('postgres', tmp_path)


def check_query_ids_and_context(source, tmp_path):
    got = asked(
        COUNT.format('users.user_id IN (3, 2, 3)'),
        source,
        tmp_path,
        indices=None,
        rows_per_call=2,
    )
    assert got.error is None, got.error
    assert got.request.indices == [3, 2, 3]
    assert scored_batches(got.request) == [[3, 2], [3]]
    assert set(got.context()['__kumo_entity_ref_0']) - {2, 3}


def test_missing_and_empty_indices_have_distinct_errors(tmp_path):
    missing = asked(
        COUNT.format('EACH users.user_id'), 'frames', tmp_path, indices=None
    )
    empty = asked(
        COUNT.format('users.user_id = 2'), 'frames', tmp_path, indices=[]
    )
    for error in (missing.error, empty.error):
        assert error is not None and error.code == 'INVALID_REQUEST'
        assert error.details['field'] == 'indices'
    assert 'Pass indices for FOR EACH' in str(missing.error)
    assert empty.error.details['reason'] == 'empty'


@pytest.mark.parametrize('source', [*SOURCES, 'partner', 'sqlite', 'postgres'])
def test_unknown_text_id_suggests_only_existing_variants(source, tmp_path):
    data = tables()
    for name in ('users', 'orders'):
        data[name]['user_id'] = data[name].user_id.map(lambda n: f'K-{n}')
    for written in ('K-2', ' k-2 '):
        got = asked(
            COUNT.format(f"users.user_id = '{written}'"),
            source,
            tmp_path,
            data=data,
            indices=None,
        )
        if written == 'K-2':
            assert got.scored() == ['K-2']
        else:
            assert got.error is not None
            assert 'K-2' in str(got.error)
            assert 'K-20' not in str(got.error)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partner'])
def test_large_integer_id_in_forecast_never_rounds(source, tmp_path):
    data = tables()
    for name in ('orders', 'users'):
        data[name]['user_id'] += 2**53
    got = asked(
        'PREDICT COUNT(orders.*, 0, 1, days) FORECAST 2 TIMEFRAMES '
        'FOR users.user_id = 9007199254740993.0',
        source,
        tmp_path,
        data=data,
        indices=None,
    )
    assert got.error is None, got.error
    assert [part.indices for part in got.request.parts] == [[2**53 + 1]] * 2
