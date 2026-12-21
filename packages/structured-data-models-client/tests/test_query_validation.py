# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public PQL metadata is available before choosing the rows to score."""

import pytest
from customer_journeys import PartialPartnerSource
from generated_sources import arrow
from test_composite_entities import QUERY, budgets
from test_groups_across_tables import (
    ANCHOR,
    SWAPPED,
    labels_at,
    options,
    tables,
)
from test_linked_dates import described

from sdm_client import (
    PredictiveQuery,
    QueryColumn,
    QueryEntity,
    QueryExpression,
    QueryValidationResult,
    QueryWindow,
    Schema,
)


@pytest.mark.parametrize('source', ['frames', 'sqlite', 'duckdb', 'partial'])
def test_preview_matches_the_actual_group_ids(source, tmp_path):
    with described(source, tables(False), options(False), tmp_path) as schema:
        result = PredictiveQuery(SWAPPED, schema).validate()
        assert isinstance(result, QueryValidationResult)
        assert result.valid and not result.errors
        assert isinstance(result.entity, QueryEntity)
        assert isinstance(result.target, QueryExpression)
        assert result.entity.columns == (
            QueryColumn('promotions', 'promotion_id'),
            QueryColumn('customers', 'gender'),
        )
        assert result.target.operation == 'SUM'
        assert result.target.column == QueryColumn('sales', 'amount')
        assert result.target.window == QueryWindow(0, 30, 'days')
        assert labels_at(SWAPPED, schema, ANCHOR) == {
            (1, 'F'): 160,
            (2, 'M'): 0,
        }


def test_validation_never_reads_the_source():
    source = PartialPartnerSource(
        {n: arrow(t) for n, t in tables(False).items()}
    )
    schema = Schema.from_source(source, **options(False))
    source.asked.clear()
    query = PredictiveQuery(
        'PREDICT AVG(sales.amount WHERE sales.amount > 10, 0, 7, days) >= 20 '
        "FOR EACH customers.gender WHERE customers.gender = 'F'",
        schema,
    )
    result = query.validate()
    assert result.valid, result.errors
    assert result.entity.columns == (QueryColumn('customers', 'gender'),)
    assert (
        result.entity.condition.arguments[0].column == result.entity.columns[0]
    )
    assert result.entity.condition.arguments[1].value == 'F'
    assert result.target.operation == '>='
    average, threshold = result.target.arguments
    assert average.operation == 'AVG'
    assert average.condition.operation == '>'
    assert average.condition.arguments[0].column == QueryColumn(
        'sales', 'amount'
    )
    assert average.condition.arguments[1].value == '10'
    assert threshold.value == '20'
    assert query.validate() == result
    for bad in (
        'PREDICT',
        SWAPPED.replace('sales.amount', 'sales.unknown'),
        'PREDICT COUNT(sales.* WHERE sales.sold_at > 20240101/00/123456, '
        '0, 30, days) FOR EACH customers.customer_id',
    ):
        refused = PredictiveQuery(bad, schema).validate()
        assert not refused.valid and refused.errors
        assert refused.entity is None and refused.target is None
    assert source.asked == []


def test_composite_ids_are_in_scoring_order():
    schema = Schema.from_data(
        {'Budget': budgets()}, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    result = PredictiveQuery(
        QUERY.replace('(StoreKey, Month)', '(Month, StoreKey)'), schema
    ).validate()
    assert result.valid, result.errors
    assert result.entity.columns == (
        QueryColumn('Budget', 'StoreKey'),
        QueryColumn('Budget', 'Month'),
    )
    assert result.target.operation == 'COLUMN'
    assert result.target.column == QueryColumn('Budget', 'Target')


@pytest.mark.parametrize(
    'group, first',
    [
        ('sales.(customer_id, promotion_id)', ('sales', 'customer_id')),
        ('(customers.gender, sales.promotion_id)', ('customers', 'gender')),
    ],
)
def test_forecast_group_uses_original_columns_in_the_filter(group, first):
    schema = Schema.from_data(tables(False), **options(False))
    result = PredictiveQuery(
        'PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES '
        f'FOR EACH {group} WHERE sales.promotion_id = 1',
        schema,
    ).validate()
    assert result.valid, result.errors
    assert result.entity.columns == (
        QueryColumn(*first),
        QueryColumn('sales', 'promotion_id'),
    )
    assert (
        result.entity.condition.arguments[0].column == result.entity.columns[1]
    )
    assert result.target.window == QueryWindow(0, 30, 'days')
