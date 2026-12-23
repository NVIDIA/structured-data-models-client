# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each ranked value is reached on the filtered purchase inside its window."""

import pickle

import pandas as pd
import pytest
from customer_journeys import (
    ANCHOR,
    PREDICT_AT,
    SOURCES,
    described,
    frame,
    purchases,
)

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)


def shop():
    data = purchases()
    sales = data['Sales']
    # A repeated purchase, a second product in the same category, and sales
    # at both window boundaries. The same product is sold on both channels.
    data['Products']['CategoryKey'] = ['01', '01', '1']
    day = (sales.PurchasedAt - ANCHOR).dt.days
    sales['Channel'] = 'store'
    sales.loc[day.isin([0, 10, 30]), 'Channel'] = 'web'
    sales.loc[day == 0, 'ProductKey'] = 303
    sales.loc[(day == 30) & (sales.CustomerKey % 3 == 1), 'ProductKey'] = 303
    sales.loc[day == 1, 'ProductKey'] = 303
    sales.loc[(day == 10) & (sales.CustomerKey == 0), 'ProductKey'] = pd.NA
    return data


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'custom', 'partial'])
def test_ranking_does_not_treat_list_cells_as_scalar_candidates(
    source, tmp_path
):
    data = shop()
    data['Sales']['Tags'] = [['web', 'store']] * len(data['Sales'])
    # LIST_DISTINCT ranks the distinct scalar values across event rows. A
    # nested input column has no scalar equality or membership interpretation.
    with pytest.raises(StructuredDataError) as error:
        with described(source, data, tmp_path) as schema:
            PredictiveQuery(
                'PREDICT LIST_DISTINCT(Sales.Tags, 0, 30, days) '
                'RANK TOP 2 FOR EACH Customers.CustomerKey',
                schema,
            ).materialize(indices=[1], candidates=['web', 'store'])
    assert error.value.code in {'INVALID_REQUEST', 'UNSUPPORTED_REQUEST'}
    assert 'Tags' in str(error.value)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    ('path', 'column', 'condition', 'candidates'),
    [
        ('', 'Sales.Channel', '', ['store', 'web', 'missing', 'store']),
        (
            'Sales.CustomerKey -> Sales.ProductKey -> Products.ProductKey -> ',
            'Products.CategoryKey',
            ' WHERE Sales.Channel="web"',
            [1, '01', 'missing', '01'],
        ),
    ],
)
def test_ranking_questions_use_the_matching_purchase(
    source, path, column, condition, candidates, tmp_path
):
    """Each candidate's part counts the purchases along the written path
    that match it, filtered on the purchase, inside its window.

    Assumptions:
    - A category is reached from a customer through Sales, written as the
      path; a channel is a column of Sales itself.
    - Products have no date: along the path, the window counts by the
      purchase's (`ON Sales.PurchasedAt`).
    """
    dated = ' ON Sales.PurchasedAt' if path else ''
    data = shop()
    sales = data['Sales'].merge(data['Products'], on='ProductKey', how='left')
    in_window = sales[
        (sales.PurchasedAt > ANCHOR)
        & (sales.PurchasedAt <= ANCHOR + pd.Timedelta(days=30))
    ]
    if condition:
        in_window = in_window[in_window.Channel == 'web']
    with described(source, data, tmp_path) as schema:
        query = PredictiveQuery(
            f'PREDICT LIST_DISTINCT({path}{column}{condition}, 0, 30, '
            f'days{dated}) RANK TOP 3 FOR EACH Customers.CustomerKey',
            schema,
        )
        request = query.materialize(
            indices=[2, 1],
            candidates=candidates,
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    distinct = list(dict.fromkeys(candidates))
    assert len(request.parts) == len(distinct)
    for candidate, part in zip(distinct, request.parts, strict=True):
        assert f'COUNT({path}{column.split(".")[0]}.* WHERE' in part.query
        assert f'{column} = "{candidate}"' in part.query
        ctx = frame(part.payloads[0]['context']['instance_table'])
        positive = set(
            in_window.loc[
                in_window[column.split('.')[1]] == str(candidate), 'CustomerKey'
            ]
        )
        expected = {i: i in positive for i in range(24)}
        assert (
            dict(zip(ctx.__kumo_entity_ref_0, ctx.TARGET, strict=True))
            == expected
        )
    if condition:
        from test_decomposition_is_faithful import predict_parts

        result = predict_parts(request, [[0.2, 0.2], [0.9, 0.9]])
        assert result.unscored_candidates == ('missing',)
        for item in result.items:
            assert item.prediction == ['01', 1]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_ranking_limits_apply_after_entity_list_intersection(source, tmp_path):
    with described(source, shop(), tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT LIST_DISTINCT(Sales.Channel, 0, 30, days) '
            'RANK TOP 2 FOR Customers.CustomerKey IN (1, 2)',
            schema,
        )
        options = dict(
            rows_per_call=1, candidates=['web', 'store'], anchor_time=PREDICT_AT
        )
        request = query.materialize(indices=[2, 0], **options)
        for part in request.parts:
            assert part.predict_rows == 1
            assert frame(
                part.payloads[0]['predict']['instance_table']
            ).__kumo_entity_ref_0.tolist() == [2]
        with pytest.raises(StructuredDataError) as caught:
            query.materialize(indices=[2, 0, 1], **options)
        assert caught.value.code == 'UNSUPPORTED_REQUEST'
        assert caught.value.details['entities'] == 2
        assert caught.value.details['parts'] == 2


def test_each_ranking_candidate_keeps_its_window_through_pickling(tmp_path):
    with described('frames', shop(), tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT LIST_DISTINCT(Sales.Channel, 0, 30, days) '
            'RANK TOP 2 FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[1], candidates=['web', 'store'], anchor_time=PREDICT_AT
        )
    restored = pickle.loads(pickle.dumps(request))
    assert restored.prediction_windows == request.prediction_windows
    for held in (request, restored):
        assert len(held.parts) == 2
        assert [part.prediction_windows for part in held.parts] == [
            (window,) for window in held.prediction_windows
        ]


def competing_events():
    data = shop()
    del data['CustomerDetails']
    data['Returns'] = data['Sales'].copy()
    data['Returns']['ProductKey'] = 303
    return data, dict(
        primary_keys={
            'Sales': 'SaleKey',
            'Returns': 'SaleKey',
            'Products': 'ProductKey',
            'Customers': 'CustomerKey',
        },
        relationships=[
            Relationship(table, key, parent, key)
            for table in ('Sales', 'Returns')
            for key, parent in [
                ('CustomerKey', 'Customers'),
                ('ProductKey', 'Products'),
            ]
        ],
        time_columns={table: 'PurchasedAt' for table in ('Sales', 'Returns')},
    )


def test_ranking_distinguishes_two_purchase_paths():
    """Sales and Returns both join customers to products: with no path the
    ranking is refused; each written path ranks along its own events.

    Assumptions:
    - Every return names product 303, outside the ranked category.
    - Products have no date: each window counts by its event's date.
    """
    data, definition = competing_events()
    schema = Schema.from_data(data, **definition)
    text = (
        'PREDICT LIST_DISTINCT(Products.CategoryKey, 0, 30, days '
        'ON Sales.PurchasedAt) RANK TOP 2 FOR EACH Customers.CustomerKey'
    )
    options = dict(
        indices=[1, 2],
        candidates=['01'],
        context_anchor_time=ANCHOR,
        anchor_time=PREDICT_AT,
    )
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(text, schema).labels(10, anchor_time=ANCHOR)
    assert caught.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    for table in ('Sales', 'Returns'):
        written = text.replace(
            'Products.CategoryKey',
            f'{table}.CustomerKey -> {table}.ProductKey -> '
            'Products.ProductKey -> Products.CategoryKey',
        ).replace('ON Sales.', f'ON {table}.')
        (part,) = PredictiveQuery(written, schema).materialize(**options).parts
        assert frame(
            part.payloads[0]['context']['instance_table']
        ).TARGET.any() == (table == 'Sales')


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'postgres', 'partial'])
def test_filtered_ranking_uses_both_links_of_the_selected_event(
    source, tmp_path
):
    """A ranking written through Sales, filtered on Sales, labels each
    customer by its web purchases in the ranked category.

    Assumptions:
    - Returns also join customers to products; the path writes Sales.
    - Products have no date: the window counts by the purchase's.
    """
    from test_linked_dates import described as event_schema

    data, definition = competing_events()
    query = (
        'PREDICT LIST_DISTINCT(Sales.CustomerKey -> Sales.ProductKey -> '
        'Products.ProductKey -> Products.CategoryKey WHERE Sales.Channel="web", '
        '0, 30, days ON Sales.PurchasedAt) RANK TOP 1 FOR EACH '
        'Customers.CustomerKey'
    )
    sales = data['Sales'].merge(data['Products'], on='ProductKey')
    positive = set(
        sales.loc[
            (sales.Channel == 'web')
            & (sales.CategoryKey == '1')
            & (sales.PurchasedAt > ANCHOR)
            & (sales.PurchasedAt <= ANCHOR + pd.Timedelta(days=30)),
            'CustomerKey',
        ]
    )
    options = dict(
        indices=[0, 1],
        candidates=['1'],
        context_anchor_time=ANCHOR,
        anchor_time=PREDICT_AT,
        num_context_samples=24,
    )
    with event_schema(source, data, definition, tmp_path) as schema:
        (part,) = PredictiveQuery(query, schema).materialize(**options).parts
        ctx = frame(part.payloads[0]['context']['instance_table'])
        assert dict(zip(ctx.__kumo_entity_ref_0, ctx.TARGET, strict=True)) == {
            i: i in positive for i in range(24)
        }


def test_ranking_items_reads_their_orders_clock():
    from test_window_on import KEYS, LINKS, world

    data = world()
    schema = Schema.from_data(
        data,
        primary_keys=KEYS,
        relationships=LINKS,
        time_columns={'orders': 'order_date'},
    )
    (part,) = (
        PredictiveQuery(
            'PREDICT LIST_DISTINCT(orders.customer_id -> orders.order_id -> '
            'order_items.order_id -> order_items.product_id -> '
            'products.product_id -> products.category, 0, 30, days '
            'ON orders.order_date) RANK TOP 1 FOR EACH customers.customer_id',
            schema,
        )
        .materialize(indices=[1], candidates=['c1'])
        .parts
    )
    rows = data['order_items'].merge(data['orders']).merge(data['products'])
    ctx = frame(part.payloads[0]['context']['instance_table'])
    for customer, anchor, actual in zip(
        ctx.__kumo_entity_ref_0, ctx.__kumo_anchor_time, ctx.TARGET, strict=True
    ):
        anchor = pd.Timestamp(anchor).tz_localize(None)
        assert (
            actual
            == (
                (rows.customer_id == customer)
                & (rows.category == 'c1')
                & (rows.order_date > anchor)
                & (rows.order_date <= anchor + pd.Timedelta(days=30))
            ).any()
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'custom', 'partial'])
@pytest.mark.parametrize('count', [199, 200])
def test_ranking_candidate_limit_counts_distinct_values(
    source, count, tmp_path
):
    from test_decomposition_is_faithful import predict_parts

    data = purchases()
    data['Sales']['Channel'] = data['Sales'].CustomerKey.astype('string')
    candidates = [str(i) for i in range(count)]
    with described(source, data, tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT LIST_DISTINCT(Sales.Channel, 0, 30, days) RANK TOP 24 '
            'FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[2],
            candidates=candidates + candidates,
            num_context_samples=24,
            context_anchor_time=ANCHOR,
            anchor_time=PREDICT_AT,
            num_neighbors=[1],
        )
    assert len(request.parts) == count
    answer = predict_parts(request, [[0.5]] * 24)
    assert answer.items[0].prediction == candidates[:24]
    assert list(answer.unscored_candidates) == candidates[24:]


@pytest.mark.parametrize('source', ['duckdb', 'custom', 'partner', 'partial'])
def test_over_limit_ranking_fails_before_candidate_reads(
    source, tmp_path, monkeypatch
):
    # Removing/moving the shared guard would read and build candidate requests.
    # Record real Source calls rather than replacing their execution.
    with described(
        source, shop(), tmp_path, expect_time_bounds=False
    ) as schema:
        if source == 'duckdb':
            schema.source.connection.execute('SET enable_logging = true')
            schema.source.connection.execute("SET logging_level = 'INFO'")
            schema.source.connection.execute('CALL truncate_duckdb_logs()')
        reads = []
        answer = schema.source.answer

        def recording(request, expected):
            reads.append(request.name)
            return answer(request, expected)

        monkeypatch.setattr(schema.source, 'answer', recording)
        with pytest.raises(StructuredDataError) as error:
            PredictiveQuery(
                'PREDICT LIST_DISTINCT(Sales.Channel, 0, 30, days) RANK TOP 25 '
                'FOR EACH Customers.CustomerKey',
                schema,
            ).materialize(
                indices=[2],
                candidates=[str(i) for i in range(201)],
                num_context_samples=3,
                context_anchor_time=ANCHOR,
                anchor_time=PREDICT_AT,
                num_neighbors=[1],
            )
        assert error.value.code == 'INVALID_REQUEST'
        assert error.value.details['field'] == 'candidates'
        assert error.value.details['count'] == 201
        assert error.value.details['limit'] == 200
        assert '201' in str(error.value) and '200' in str(error.value)
        assert reads == []
        if source == 'duckdb':
            # Built-in SQL kits own per-operation answers, so instrument
            # the connection as well as custom Source.answer callbacks.
            queries = schema.source.connection.execute(
                "SELECT count(*) FROM duckdb_logs() WHERE type = 'QueryLog'"
            ).fetchone()[0]
            assert queries == 0


@pytest.mark.parametrize('source', ['duckdb', 'partial'])
def test_every_candidate_at_the_limit_is_scored_once_despite_small_samples(
    source, tmp_path
):
    from test_decomposition_is_faithful import predict_parts

    data = purchases()
    sales = data['Sales']
    sales['Channel'] = 'other'
    candidates = [str(i) for i in range(200)]
    # Every candidate has a positive customer 0 and negative customers 1..23.
    # Label extraction must see all purchases despite num_neighbors=[1].
    extra = pd.DataFrame(
        {
            'SaleKey': range(len(sales), len(sales) + 200),
            'CustomerKey': 0,
            'ProductKey': 101,
            'Amount': 1.0,
            'PurchasedAt': ANCHOR + pd.Timedelta(days=1),
            'Channel': candidates,
        }
    )
    data['Sales'] = pd.concat([sales, extra], ignore_index=True)
    with described(source, data, tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT LIST_DISTINCT(Sales.Channel, 0, 30, days) RANK TOP 25 '
            'FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[2],
            candidates=candidates,
            num_context_samples=24,
            context_anchor_time=ANCHOR,
            anchor_time=PREDICT_AT,
            num_neighbors=[1],
        )
    assert len(request.parts) == 200
    for part in request.parts:
        context = frame(part.payloads[0]['context']['instance_table'])
        assert dict(
            zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
        ) == {i: i == 0 for i in range(24)}
    # The test endpoint records and requires exactly 200 model calls.
    answer = predict_parts(request, [[0.5]] * 200)
    assert answer.items[0].prediction == candidates[:25]
    assert answer.unscored_candidates == ()


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_calendar_routes_keep_sales_and_returns_separate(source, tmp_path):
    from linked_dates import described as opened

    data, definition = competing_events()
    dates = pd.date_range(ANCHOR - pd.Timedelta(days=120), periods=241)
    data['Dates'] = pd.DataFrame(
        {'DateKey': range(len(dates)), 'DateStamp': dates}
    )
    definition['primary_keys']['Dates'] = 'DateKey'
    definition['time_columns']['Dates'] = 'DateStamp'
    data['Returns'] = (
        data['Returns'].loc[data['Returns'].CustomerKey < 12].copy()
    )
    sales = data['Sales']
    expected = (
        sales.loc[
            (sales.CustomerKey < 12)
            & (sales.PurchasedAt > ANCHOR)
            & (sales.PurchasedAt <= ANCHOR + pd.Timedelta(days=30))
        ]
        .groupby('CustomerKey')
        .ProductKey.nunique()
        .to_dict()
    )
    for name in ('Sales', 'Returns'):
        events = data[name]
        events['DateKey'] = (events.pop('PurchasedAt') - dates[0]).dt.days
        definition['time_columns'][name] = None
        definition['relationships'].append(
            Relationship(name, 'DateKey', 'Dates', 'DateKey')
        )
    sales['ShipDateKey'] = sales.DateKey + 1
    definition['relationships'].append(
        Relationship('Sales', 'ShipDateKey', 'Dates', 'DateKey')
    )
    text = (
        'PREDICT COUNT(Sales.CustomerKey -> Sales.ProductKey -> Products.ProductKey -> '
        'Products.*, 0, 30, days ON Sales.DateKey -> Dates.DateKey -> Dates.DateStamp) '
        'FOR EACH Customers.CustomerKey WHERE COUNT(Returns.CustomerKey -> '
        'Returns.ProductKey -> Products.ProductKey -> Products.*, -30, 0, days ON Dates.DateStamp) > 0'
    )
    with opened(source, data, definition, tmp_path) as schema:
        query = PredictiveQuery(text, schema)
        assert query.validate().valid
        labels = query.labels(100, anchor_time=ANCHOR)
        assert labels.set_index('ENTITY').TARGET.to_dict() == expected
        request = query.materialize(
            indices=[1], anchor_time=PREDICT_AT, context_anchor_time=ANCHOR
        )
        assert request.payloads
        conflicting = text.replace('Returns.', 'Sales.').replace(
            'days ON Dates.DateStamp',
            'days ON Sales.ShipDateKey -> Dates.DateKey -> Dates.DateStamp',
        )
        refusal = PredictiveQuery(conflicting, schema).validate()
        assert not refusal.valid and 'one date path' in refusal.errors[0]
