# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A predictive query that builds a single-table request.

Five things make this look impossible, one of them fatal at first reading:
a query resolves against a schema, so it can only ever name rows that
are already there, while a single-table model exists to score rows that are
not. The resolution is that the rows are an argument. The query still earns its
place by saying which column is the target and what kind of question it is.
"""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sdm_client import PredictiveQuery
from sdm_client.errors import StructuredDataError


def users(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            'user_id': range(n),
            'age': [20.0 + i for i in range(n)],
            'churn': ['yes' if i % 2 else 'no' for i in range(n)],
        }
    )


def new_rows() -> pd.DataFrame:
    return pd.DataFrame({'user_id': [900, 901], 'age': [31.0, 45.0]})


def query(text: str = 'PREDICT users.churn FOR EACH users.user_id'):
    return PredictiveQuery(text, {'users': users()})


def test_a_query_can_score_rows_the_tables_never_contained():
    """The blocker that looks fatal, and how it is answered."""
    request = query().materialize(predict=new_rows())
    assert request.predict_rows == 2
    assert request.context_rows == 30
    assert not request.is_relational


@pytest.mark.parametrize(
    ('target', 'expected_task'),
    [
        pytest.param(
            ['yes' if i % 2 else 'no' for i in range(30)],
            'classification',
            id='classification',
        ),
        pytest.param(
            [float(i) for i in range(30)],
            'regression',
            id='regression',
        ),
    ],
)
@pytest.mark.parametrize('path', ['table', 'indices'])
def test_each_tabular_path_infers_the_task(target, expected_task, path):
    frame = users().assign(churn=target)
    predictive_query = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id', {'users': frame}
    )
    arguments = (
        {'predict': new_rows()} if path == 'table' else {'indices': [1, 2]}
    )

    request = predictive_query.materialize(**arguments)

    assert request.task.kind == expected_task
    assert request.task.target.column_name == 'churn'


def test_the_targets_dtype_still_comes_from_the_schema():
    request = query().materialize(predict=new_rows())
    column = request.schema[request.entity_table]['churn']
    assert request.task.target.dtype == column.dtype


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('storage', ['float64', 'object'])
def test_supplied_float_and_decimal_ids_exclude_rounded_matches(
    reverse, storage
):
    exact = Decimal.from_float(0.2)
    rounded = Decimal('0.2')
    other = Decimal('0.20000000000000004')
    ids = (
        pd.Series([0.2, float(other), 0.5, 2], dtype=storage)
        if reverse
        else [exact, rounded, other, Decimal('0.5')]
    )
    frame = users(4).assign(user_id=ids)
    q = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id', {'users': frame}
    )
    supplied = new_rows().assign(
        user_id=[rounded, Decimal(1)]
        if reverse
        else pd.Series([0.2, 1], dtype=storage)
    )
    expected = list(ids[1:] if reverse else ids[2:])
    for allowed in (None, ids):
        result = q.materialize(predict=supplied, context_indices=allowed)
        assert result.context.instance_table.user_id.tolist() == expected
        assert (
            result.predict.instance_table.user_id.tolist()
            == supplied.user_id.tolist()
        )
    assert q.materialize(
        indices=[0.2]
    ).context.instance_table.user_id.tolist() == list(ids[1:])


def test_supplied_mixed_ids_exclude_the_transmitted_id_only():
    ids = [Decimal.from_float(0.2), Decimal('0.2'), Decimal('0.21'), Decimal(4)]
    q = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id',
        {'users': users(4).assign(user_id=ids)},
    )
    supplied = new_rows().assign(user_id=[0.2, 'A7'])
    for allowed in (None, ids):
        result = q.materialize(predict=supplied, context_indices=allowed)
        assert result.context.instance_table.user_id.tolist() == [
            ids[0],
            *ids[2:],
        ]


@pytest.mark.parametrize(
    ('dtype', 'other_ids'),
    [('int64', ['3']), ('int64[pyarrow]', ['3', 'A7'])],
)
def test_supplied_mixed_ids_preserve_adjacent_large_integers(dtype, other_ids):
    key = 2**53
    ids = pd.Series([key, key + 1, 3, 4, 5], dtype=dtype)
    q = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id',
        {'users': users(5).assign(user_id=ids)},
    )
    supplied = pd.DataFrame({'user_id': [float(key), *other_ids], 'age': 42.0})
    result = q.materialize(predict=supplied)
    assert result.context.instance_table.user_id.tolist() == [key + 1, 4, 5]


def test_numeric_ids_sent_as_text_match_the_supplied_spelling():
    held = np.float32(123456789)
    native = Decimal(int(held))
    rounded = Decimal('123456790.0')
    # The wide integer makes the training IDs travel as text.
    ids = [rounded, native, Decimal(2**64), Decimal(4)]
    q = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id',
        {'users': users(4).assign(user_id=ids)},
    )
    supplied = (
        new_rows().iloc[:1].assign(user_id=pd.Series([held], dtype=object))
    )
    result = q.materialize(predict=supplied)
    # Older NumPy writes the rounded ID. Exponent notation has no
    # matching fixed-point spelling, so the native ID applies.
    kept = native if str(held) == '123456790.0' else rounded
    assert result.context.instance_table.user_id.tolist() == [kept, *ids[2:]]


def test_indices_and_predict_are_mutually_exclusive():
    with pytest.raises(StructuredDataError) as error:
        query().materialize(indices=[1], predict=new_rows())
    assert 'not both' in str(error.value)


def test_neither_one_is_refused_rather_than_scoring_everything():
    with pytest.raises(StructuredDataError) as error:
        query().materialize()
    assert 'indices' in str(error.value)


def test_supplying_rows_for_a_multi_table_schema_is_refused():
    """Scoring supplied rows is the single-table path, and says so."""
    schema = {
        'users': users(),
        'orders': pd.DataFrame({'order_id': [1], 'user_id': [0]}),
    }
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(
            'PREDICT users.churn FOR EACH users.user_id', schema
        ).materialize(predict=new_rows())
    assert 'single-table' in str(error.value)


@pytest.mark.parametrize(
    ('argument', 'tables', 'relational'),
    [('predict', 1, False), ('indices', 1, False), ('indices', 2, True)],
)
def test_materialize_selects_the_model_from_the_call_shape(
    argument, tables, relational
):
    data = {'users': users()}
    if tables == 2:
        data['orders'] = pd.DataFrame({'order_id': [1], 'user_id': [0]})
    predictive_query = PredictiveQuery(
        'PREDICT users.churn FOR EACH users.user_id', data
    )
    arguments = (
        {'predict': new_rows()} if argument == 'predict' else {'indices': [1]}
    )
    request = predictive_query.materialize(**arguments)
    assert request.is_relational is relational
    assert request.predict_rows == (2 if argument == 'predict' else 1)


@pytest.mark.parametrize(
    ('text', 'advice'),
    [
        (
            'PREDICT users.churn FOR EACH users.user_id WHERE users.age > 30',
            'Filter the rows before constructing the query.',
        ),
        (
            "PREDICT users.churn = 'yes' FOR EACH users.user_id",
            "Add the derived value as a column of 'users' and predict that "
            'column.',
        ),
    ],
)
def test_a_query_a_tabular_model_cannot_answer_says_what_to_do(text, advice):
    with pytest.raises(StructuredDataError) as raised:
        query(text).materialize(indices=[0, 1], model='kumo-tabular')
    assert str(raised.value).endswith(advice)


def test_a_query_predicting_a_column_that_is_not_there_is_refused():
    with pytest.raises((StructuredDataError, ValueError)):
        PredictiveQuery(
            'PREDICT users.nope FOR EACH users.user_id',
            {'users': users()},
        ).materialize(predict=new_rows())


@pytest.mark.parametrize('path', ['predict', 'indices'])
@pytest.mark.parametrize('bad', [0, -1, 5.5, '5', True])
def test_a_bad_context_count_is_refused_before_dispatch(path, bad):
    arguments = (
        {'predict': new_rows()} if path == 'predict' else {'indices': [1]}
    )
    with pytest.raises(StructuredDataError):
        query().materialize(**arguments, num_context_samples=bad)


@pytest.mark.parametrize('count', [1, 500, 10_000])
def test_tabular_context_budget_limits_actual_rows(count):
    request = query().materialize(indices=[1], num_context_samples=count)
    assert request.context_rows == min(count, 29)
    assert request.predict_rows == 1


def test_tabular_context_budget_past_10_000_is_taken():
    # The client sets no most: more than the rows there takes them all.
    request = query().materialize(indices=[1], num_context_samples=10_001)
    assert request.context_rows > 0


@pytest.mark.parametrize('count', [500, 10_001])
def test_predict_does_not_accept_a_context_count(count):
    with pytest.raises(StructuredDataError) as error:
        query().materialize(
            predict=new_rows(),
            num_context_samples=count,
        )

    message = str(error.value)
    assert 'cannot be used with predict=<frame>' in message
    assert 'build the schema from the rows you want' in message


@pytest.mark.parametrize('path', ['predict', 'indices'])
@pytest.mark.parametrize('option', ['num_neighbors', 'num_neighbours'])
def test_single_table_requests_do_not_accept_options(path, option):
    arguments = (
        {'predict': new_rows()} if path == 'predict' else {'indices': [1]}
    )
    with pytest.raises(StructuredDataError) as error:
        query().materialize(**arguments, **{option: [8, 8]})

    message = str(error.value)
    assert 'apply only to relational materialization' in message
    assert option in message
    assert 'KumoRelational' in message


@pytest.mark.parametrize(
    'text',
    [
        'PREDICT users.churn FOR EACH users.user_id WHERE users.age > 45',
        'PREDICT users.churn FOR EACH users.user_id ASSUMING users.age > 65',
        'PREDICT users.age > 30 FOR EACH users.user_id',
        'PREDICT COUNT(users.*, 0, 30, days) FOR EACH users.user_id',
        'PREDICT SUM(users.age, 0, 30, days) FOR EACH users.user_id',
    ],
)
@pytest.mark.parametrize('path', ['predict', 'indices'])
def test_a_query_the_tabular_path_would_ignore_is_refused(text, path):
    arguments = (
        {'predict': new_rows()} if path == 'predict' else {'indices': [1]}
    )
    with pytest.raises(StructuredDataError) as error:
        query(text).materialize(**arguments)

    assert error.value.code == 'INVALID_REQUEST'
    assert 'a tabular model' in str(error.value)


# --- a quoted name resolves to the column the data has ----------------------


def airfoil(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            'Row ID': range(n),
            'attack-angle': [float(i) for i in range(n)],
            'scaled-sound-pressure': [100.0 + i for i in range(n)],
        }
    )


QUOTED = (
    'PREDICT `air foil`.`scaled-sound-pressure` FOR EACH `air foil`.`Row ID`'
)


def test_a_quoted_target_is_dropped_from_the_rows_to_score():
    """`target_column` once returned the query's spelling, backticks and all,
    and the drop of the target from the scored rows missed the column. The
    table and entity are quoted too, so the whole name path is exercised."""
    request = PredictiveQuery(QUOTED, {'air foil': airfoil()}).materialize(
        indices=[28, 29]
    )
    assert request.task.target.column_name == 'scaled-sound-pressure'
    assert 'scaled-sound-pressure' not in request.predict.instance_table.columns
    assert 'attack-angle' in request.predict.instance_table.columns


def test_a_quoted_target_names_the_column_rows_supplied_separately_lack():
    rows = airfoil().iloc[:2].drop(columns=['scaled-sound-pressure'])
    request = PredictiveQuery(QUOTED, {'air foil': airfoil()}).materialize(
        predict=rows
    )
    assert request.task.target.column_name == 'scaled-sound-pressure'
    assert request.task.kind == 'regression'
