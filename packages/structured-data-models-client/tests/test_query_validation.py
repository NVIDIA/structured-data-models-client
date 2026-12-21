# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public PQL metadata is available before choosing the rows to score."""

import pytest
from customer_journeys import ANCHOR, PartialPartnerSource
from generated_sources import arrow
from linked_dates import described
from query_fixtures import (
    SPEND,
    SWAPPED,
    budgets,
    labels_at,
    options,
    tables,
)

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
    query = PredictiveQuery(SWAPPED, schema)
    result = query.validate()
    assert result.valid, result.errors
    assert query.validate() == result
    assert not PredictiveQuery('PREDICT', schema).validate().valid
    assert source.asked == []


def test_preview_separates_target_and_entity_filters(shop):
    query = PredictiveQuery(
        'PREDICT AVG(sales.amount WHERE sales.amount > 10, 0, 7, days) >= 20 '
        "FOR EACH customers.gender WHERE customers.gender = 'F'",
        shop,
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


@pytest.mark.parametrize(
    'bad',
    (
        'PREDICT',
        SWAPPED.replace('sales.amount', 'sales.unknown'),
        'PREDICT COUNT(sales.* WHERE sales.sold_at > 20240101/00/123456, '
        '0, 30, days) FOR EACH customers.customer_id',
        'PREDICT SUM(sales.amount, 0, 30, days) FORECAST 3 TIMEFRAMES '
        'FOR EACH customers.customer_id ASSUMING COUNT(sales.*, 0, 30, days) > 0',
    ),
)
def test_refused_query_returns_only_errors(bad):
    refused = PredictiveQuery(
        bad, Schema.from_data(tables(False), **options(False))
    ).validate()
    assert not refused.valid and refused.errors
    assert refused.entity is None and refused.target is None
    assert refused.resolved_text is None and refused.forecast_steps is None
    if 'ASSUMING' in bad:
        assert 'FORECAST and ASSUMING' in refused.errors[0]


def test_validation_reports_an_unsupported_date_link():
    config = options(False, dated=True)
    config['primary_keys']['returns'] = 'sale_id'
    config['time_columns']['sales'] = None
    result = PredictiveQuery(
        'PREDICT SUM(sales.amount, 0, 30, days ON returns.returned_at) '
        'FOR EACH customers.customer_id',
        Schema.from_data(tables(False, dated=True), **config),
    ).validate()
    assert not result.valid and result.target is None
    assert 'on_date_through_link' in result.errors[0]
    assert 'materializing' not in result.errors[0]


def test_composite_ids_are_in_scoring_order():
    schema = Schema.from_data(
        {'Budget': budgets()}, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    result = PredictiveQuery(
        'PREDICT Budget.Target FOR EACH Budget.(Month, StoreKey)', schema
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
    assert result.forecast_steps == 3


@pytest.fixture
def shop():
    return Schema.from_data(tables(False), **options(False))


def test_preview_preserves_the_target_path_and_date():
    shop = Schema.from_data(
        tables(False, dated=True), **options(False, dated=True)
    )
    path = 'customers.customer_id -> sales.customer_id -> sales.amount'
    text = f'PREDICT SUM({path}, 0, 30, days) FOR EACH customers.customer_id'
    assert not PredictiveQuery(text, shop).validate().valid
    normal = PredictiveQuery(
        text.replace('days)', 'days ON sales.sold_at)'), shop
    ).validate()
    paid = PredictiveQuery(
        text.replace('days)', 'days ON sales.paid_at)'), shop
    ).validate()
    assert normal.target.time_column == QueryColumn('sales', 'sold_at')
    assert paid.target.time_column == QueryColumn('sales', 'paid_at')
    assert (
        path in paid.resolved_text and 'ON sales.paid_at' in paid.resolved_text
    )


def test_resolved_text_distinguishes_two_paths_to_the_same_column():
    schema = Schema.from_data(tables(True), **options(True))
    direct = 'sales.promotion_id -> promotions.promotion_id -> promotions.name'
    bridge = (
        'sales.sale_id -> sale_promotions.sale_id -> sale_promotions.promotion_id '
        '-> promotions.promotion_id -> promotions.name'
    )
    query = PredictiveQuery(f'{SPEND}({direct}, {bridge})', schema)
    result = query.validate()
    assert result.valid, result.errors
    assert result.entity.columns == (QueryColumn('promotions', 'name'),) * 2
    assert result.resolved_text.index(direct) < result.resolved_text.index(
        bridge
    )


def test_preview_preserves_assumption_and_unbounded_history(shop):
    query = (
        SPEND + 'customers.customer_id WHERE COUNT(sales.*, -INF, 0, days) > 0 '
        'ASSUMING COUNT(sales.*, 0, 30, days) > 0'
    )
    result = PredictiveQuery(query, shop).validate()
    assert result.entity.condition.arguments[0].window == QueryWindow(
        None, 0, 'days'
    )
    assert result.assuming.operation == '>'
    assert result.assuming.arguments[0].window == QueryWindow(0, 30, 'days')


def test_preview_preserves_explicit_scoring_ids(shop):
    text = 'PREDICT SUM(sales.amount, 0, 30, days) FOR customers.customer_id IN (2, 1)'
    result = PredictiveQuery(text, shop).validate()
    assert result.entity.ids.operation == 'IN'
    assert [x.value for x in result.entity.ids.arguments[1].arguments] == [
        '2',
        '1',
    ]


def test_preview_preserves_rank_limit(shop):
    text = (
        'PREDICT LIST_DISTINCT(sales.promotion_id, 0, 30, days) '
        'RANK TOP 2 FOR EACH customers.customer_id'
    )
    assert PredictiveQuery(text, shop).validate().top_k == '2'


def test_preview_shows_the_normalized_like_condition(shop):
    query = SPEND.replace(
        'sales.amount,', "sales.amount WHERE customers.gender LIKE 'F%',"
    )
    result = PredictiveQuery(query + 'customers.customer_id', shop).validate()
    assert result.target.condition.operation == 'STARTS WITH'
    assert result.target.condition.arguments[1].value == 'F'


def test_preview_reports_day_first_literals(shop):
    query = SPEND.replace(
        'sales.amount,', 'sales.amount WHERE sales.sold_at > 13/01/2024,'
    )
    with pytest.warns(UserWarning, match='DATE_LITERAL_DAY_FIRST'):
        result = PredictiveQuery(
            query + 'customers.customer_id', shop
        ).validate()
    assert result.target.condition.arguments[1].value == '13/01/2024'
