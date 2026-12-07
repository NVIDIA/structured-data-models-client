# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An order's nested item count never reads another order's items."""

import warnings

import pandas as pd
import pytest
from customer_journeys import ANCHOR, SOURCES, frame, purchases
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship
from sdm_client.errors import StructuredDataError

INNER = "COUNT(OrderItems.* WHERE OrderItems.ProductKey = 'X', -INF, 0)"
FILTER = (
    f"COUNT(Orders.* WHERE Orders.Status = 'paid' AND {INNER} > 0, -INF, 0)"
)
QUERY = (
    'PREDICT SUM(Sales.Amount, 0, 30, days) '
    f'FOR EACH Customers.CustomerKey WHERE {FILTER} > 0'
)


def shop():
    data = purchases()
    data.pop('Products')
    data.pop('CustomerDetails')
    # Customer 0 splits the conditions over two orders. Customer 1 has
    # two matching items in one paid order, customer 2 two paid orders.
    data['Orders'] = pd.DataFrame(
        {
            'OrderKey': [10, 11, 12, 13, 14, 15, 16],
            'CustomerKey': [0, 0, 1, 2, 2, 3, 4],
            'Status': ['paid', 'open', 'paid', 'paid', 'paid', 'paid', 'open'],
            'OrderDate': [ANCHOR - pd.Timedelta(days=10)] * 7,
        }
    )
    data['OrderItems'] = pd.DataFrame(
        {
            'ItemKey': range(8),
            'OrderKey': pd.Series(
                [10, 11, 12, 12, 13, 14, 16, None], dtype='Int64'
            ),
            'ProductKey': ['Y', 'X', 'X', 'X', 'X', 'X', 'X', 'X'],
            'ItemDate': [ANCHOR - pd.Timedelta(days=10)] * 8,
        }
    )
    data['Orders'] = (
        data['Orders'].iloc[[5, 2, 0, 6, 1, 4, 3]].reset_index(drop=True)
    )
    data['OrderItems'] = (
        data['OrderItems'].iloc[[6, 3, 0, 7, 2, 5, 1, 4]].reset_index(drop=True)
    )
    return data, dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Sales': 'SaleKey',
            'Orders': 'OrderKey',
            'OrderItems': 'ItemKey',
        },
        time_columns={
            'Sales': 'PurchasedAt',
            'Orders': 'OrderDate',
            'OrderItems': 'ItemDate',
        },
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('OrderItems', 'OrderKey', 'Orders', 'OrderKey'),
        ],
    )


@pytest.mark.parametrize('source', SOURCES)
def test_nested_count_matches_items_within_each_paid_order(source, tmp_path):
    data, options = shop()
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(QUERY, schema).labels(100, anchor_time=ANCHOR)
        two = PredictiveQuery(
            QUERY.rsplit(' > 0', 1)[0] + ' > 1', schema
        ).labels(100, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 26.0, 2: 39.0}
    assert two.set_index('ENTITY').TARGET.to_dict() == {2: 39.0}
    with described(source, data, options, tmp_path) as schema:
        for inner_test, expected in [
            ('= 0', {0: 13.0, 3: 52.0}),
            ('> 1', {1: 26.0}),
        ]:
            text = QUERY.replace(f'{INNER} > 0', f'{INNER} {inner_test}')
            labels = PredictiveQuery(text, schema).labels(
                100, anchor_time=ANCHOR
            )
            assert labels.set_index('ENTITY').TARGET.to_dict() == expected
        independent = (
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey '
            "WHERE COUNT(Orders.* WHERE Orders.Status = 'paid', -INF, 0) > 0 "
            f'AND {INNER} > 0'
        )
        labels = PredictiveQuery(independent, schema).labels(
            100, anchor_time=ANCHOR
        )
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            0: 13.0,
            1: 26.0,
            2: 39.0,
        }


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_nested_count_of_a_column_ignores_missing_values(source, tmp_path):
    data, options = shop()
    data['Orders']['Amount'] = [
        None if key == 12 else 1.0 for key in data['Orders'].OrderKey
    ]
    data['OrderItems']['Amount'] = 1.0
    data['OrderItems'].loc[
        data['OrderItems'].OrderKey.isin([13, 14]), 'Amount'
    ] = float('nan')
    with described(source, data, options, tmp_path) as schema:
        for text, expected in [
            (QUERY.replace('COUNT(Orders.*', 'COUNT(Orders.Amount'), {2: 39.0}),
            (
                QUERY.replace('COUNT(OrderItems.*', 'COUNT(OrderItems.Amount'),
                {1: 26.0},
            ),
        ]:
            labels = PredictiveQuery(text, schema).labels(
                100, anchor_time=ANCHOR
            )
            assert labels.set_index('ENTITY').TARGET.to_dict() == expected


@pytest.mark.parametrize('source', SOURCES)
def test_nested_windows_keep_the_example_cutoff(source, tmp_path):
    data, options = shop()
    orders = pd.DataFrame(
        {
            'OrderKey': range(17, 22),
            'CustomerKey': range(5, 10),
            'Status': 'paid',
            'OrderDate': [
                ANCHOR - pd.Timedelta(days=d) for d in (70, 10, 10, 10, 10)
            ],
        }
    )
    items = pd.DataFrame(
        {
            'ItemKey': range(8, 13),
            'OrderKey': range(17, 22),
            'ProductKey': 'X',
            'ItemDate': [
                ANCHOR - pd.Timedelta(days=5),
                ANCHOR,
                ANCHOR + pd.Timedelta(microseconds=1),
                ANCHOR - pd.Timedelta(days=7),
                ANCHOR - pd.Timedelta(days=7) + pd.Timedelta(microseconds=1),
            ],
        }
    )
    data['Orders'] = pd.concat([data['Orders'], orders], ignore_index=True)
    data['OrderItems'] = pd.concat(
        [data['OrderItems'], items], ignore_index=True
    )
    data['Orders'].loc[data['Orders'].CustomerKey == 2, 'OrderDate'] = (
        ANCHOR - pd.Timedelta(days=70)
    )
    data['OrderItems'].loc[data['OrderItems'].OrderKey == 13, 'ItemDate'] = (
        ANCHOR - pd.Timedelta(days=65)
    )
    with described(source, data, options, tmp_path) as schema:
        for start, customers in [
            ('-INF', [1, 2, 5, 6, 8, 9]),
            ('-7', [5, 6, 9]),
        ]:
            text = QUERY.replace(INNER, INNER.replace('-INF', start))
            labels = PredictiveQuery(text, schema).labels(
                100, anchor_time=ANCHOR
            )
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                c: 13.0 * (c + 1) for c in customers
            }
        request = PredictiveQuery(QUERY, schema).materialize(
            model=KumoRelational(),
            indices=[1, 2],
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    seen = 0
    anchors = set()
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        for customer, at, total in zip(
            context.__kumo_entity_ref_0,
            context.__kumo_anchor_time,
            context.TARGET,
            strict=True,
        ):
            at = pd.Timestamp(at).tz_localize(None)
            anchors.add(at)
            eligible_items = data['OrderItems'][
                (data['OrderItems'].ProductKey == 'X')
                & (data['OrderItems'].ItemDate <= at)
            ]
            eligible_orders = data['Orders'][
                (data['Orders'].Status == 'paid')
                & (data['Orders'].OrderDate <= at)
                & data['Orders'].OrderKey.isin(eligible_items.OrderKey)
            ]
            assert customer in set(eligible_orders.CustomerKey)
            sales = data['Sales']
            assert (
                total
                == sales.loc[
                    (sales.CustomerKey == customer)
                    & (sales.PurchasedAt > at)
                    & (sales.PurchasedAt <= at + pd.Timedelta(days=30)),
                    'Amount',
                ].sum()
            )
            seen += 1
    assert seen > 0
    assert ANCHOR - pd.Timedelta(days=30) in anchors
    for payload in request.payloads:
        for half in ('context', 'predict'):
            instances = frame(payload[half]['instance_table']).set_index(
                'instance_id'
            )
            for table, clock in options['time_columns'].items():
                related = frame(payload[half]['related_tables'][table])
                for instance, timestamp in zip(
                    related.instance_id, related[clock], strict=True
                ):
                    assert pd.Timestamp(timestamp) <= pd.Timestamp(
                        instances.loc[instance, '__kumo_anchor_time']
                    )


@pytest.mark.parametrize('source', SOURCES)
def test_next_weeks_purchase_cannot_qualify_this_weeks_example(
    source, tmp_path
):
    data, options = shop()
    next_week = ANCHOR + pd.Timedelta(days=7)
    data['Orders'] = pd.concat(
        [
            data['Orders'],
            pd.DataFrame(
                {
                    'OrderKey': [17, 18, 19],
                    'CustomerKey': [5, 6, 7],
                    'Status': 'paid',
                    'OrderDate': [next_week, ANCHOR, next_week],
                }
            ),
        ],
        ignore_index=True,
    )
    data['OrderItems'] = pd.concat(
        [
            data['OrderItems'],
            pd.DataFrame(
                {
                    'ItemKey': [8, 9, 10],
                    'OrderKey': [17, 18, 19],
                    'ProductKey': 'X',
                    'ItemDate': [next_week, next_week, ANCHOR],
                }
            ),
        ],
        ignore_index=True,
    )
    with described(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        for at, expected in [
            (ANCHOR, {1: 26.0, 2: 39.0}),
            (next_week, {1: 26.0, 2: 39.0, 5: 78.0, 6: 91.0, 7: 104.0}),
        ]:
            labels = query.labels(100, anchor_time=at)
            assert len(labels) == len(expected)
            assert labels.set_index('ENTITY').TARGET.to_dict() == expected
        request = query.materialize(
            model=KumoRelational(),
            indices=[5, 6, 7],
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
            num_context_samples=24,
        )
    context = request.context.instance_table
    assert set(context.__kumo_entity_ref_0) == {1, 2}
    assert set(pd.to_datetime(context.__kumo_anchor_time, utc=True)) == {
        ANCHOR.tz_localize('UTC')
    }


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_nested_count_requires_clocks_and_explicit_windows(source, tmp_path):
    data, options = shop()
    for missing in ('Orders', 'OrderItems'):
        without_clock = {
            **options,
            'time_columns': {
                t: c for t, c in options['time_columns'].items() if t != missing
            },
        }
        with described(source, data, without_clock, tmp_path) as schema:
            with pytest.raises(StructuredDataError, match='[Tt]ime|date'):
                PredictiveQuery(QUERY, schema).labels(100, anchor_time=ANCHOR)
    with described(source, data, options, tmp_path) as schema:
        text = QUERY.replace(
            INNER, "COUNT(OrderItems.* WHERE OrderItems.ProductKey = 'X')"
        )
        with pytest.raises(StructuredDataError, match='time range'):
            PredictiveQuery(text, schema).labels(100, anchor_time=ANCHOR)
        text = (
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey '
            "WHERE Orders.Status = 'paid' AND OrderItems.ProductKey = 'X'"
        )
        with pytest.raises(StructuredDataError):
            PredictiveQuery(text, schema).labels(100, anchor_time=ANCHOR)


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_nested_filter_checks_its_recording_coverage(source, tmp_path):
    data, options = shop()
    text = QUERY.replace('-INF', '-30')
    coverage = {
        t: [['2023-01-01', '2025-01-01']]
        for t in ('Sales', 'Orders', 'OrderItems')
    }
    coverage['OrderItems'] = [['2023-01-01', '2024-02-29']]
    with described(source, data, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='[Cc]overage|complete'):
            PredictiveQuery(text, schema).materialize(
                model=KumoRelational(),
                indices=[1, 2],
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
                num_context_samples=24,
                data_coverage=coverage,
            )


def test_nested_filter_accounts_for_retained_rows(monkeypatch, tmp_path):
    from sdm_client._rust import facts

    data, options = shop()
    with described('frames', data, options, tmp_path) as schema:
        monkeypatch.setattr(
            facts, 'memory', lambda: {'available': 1, 'read_from': 'meminfo'}
        )
        with pytest.raises(StructuredDataError, match='memory'):
            PredictiveQuery(QUERY, schema).labels(100, anchor_time=ANCHOR)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_nested_counts_can_follow_another_nested_level(source, tmp_path):
    data, options = shop()
    data['ItemFlags'] = pd.DataFrame(
        {
            'FlagKey': range(5),
            'ItemKey': [2, 3, 4, 5, 5],
            'Flag': 'x',
            'FlagDate': [ANCHOR - pd.Timedelta(days=1)] * 4 + [pd.NaT],
        }
    )
    options['primary_keys']['ItemFlags'] = 'FlagKey'
    options['time_columns']['ItemFlags'] = 'FlagDate'
    options['relationships'].append(
        Relationship('ItemFlags', 'ItemKey', 'OrderItems', 'ItemKey')
    )
    text = QUERY.replace(
        "OrderItems.ProductKey = 'X'",
        "COUNT(ItemFlags.* WHERE ItemFlags.Flag = 'x', -INF, 0) > 0",
    )
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(text, schema).labels(100, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 26.0, 2: 39.0}


def test_other_nested_aggregations_remain_refused(tmp_path):
    data, options = shop()
    data['OrderItems']['Value'] = range(len(data['OrderItems']))
    nested_target = (
        f'PREDICT COUNT(Orders.* WHERE {INNER} > 0, 0, 30) '
        'FOR EACH Customers.CustomerKey'
    )
    with described('frames', data, options, tmp_path) as schema:
        for text in [
            QUERY.replace(
                INNER,
                INNER.replace('COUNT(OrderItems.*', 'SUM(OrderItems.Value'),
            ),
            nested_target,
        ]:
            with pytest.raises(
                StructuredDataError, match='[Nn]ested|[Nn]esting'
            ):
                PredictiveQuery(text, schema).materialize(
                    model=KumoRelational(),
                    indices=[1, 2],
                    anchor_time=ANCHOR,
                    lag_timesteps=2,
                )


def test_nested_count_refuses_an_outer_table_without_row_identity(tmp_path):
    data, options = shop()
    data['Sales'] = data['Sales'].drop(columns='SaleKey')
    options['primary_keys'].pop('Sales')
    text = (
        'PREDICT COUNT(Orders.*, 0, 30, days) FOR EACH Customers.CustomerKey '
        'WHERE COUNT(Sales.* WHERE COUNT(Orders.*, -INF, 0) > 0, -INF, 0) > 0'
    )
    with described('frames', data, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='primary key') as error:
            PredictiveQuery(text, schema).labels(100, anchor_time=ANCHOR)
    assert error.value.code != 'INTERNAL_ERROR'


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_nested_shared_parent_reports_distinct_broken_outer_rows(
    source, tmp_path
):
    data, options = shop()
    data['Hubs'] = pd.DataFrame({'HubKey': [1]})
    data['Orders']['HubKey'] = [
        999 if key == 13 else 1 for key in data['Orders'].OrderKey
    ]
    data['Orders']['OrderDate'] = ANCHOR - pd.Timedelta(days=70)
    data['OrderItems']['HubKey'] = 1
    data['OrderItems']['ItemDate'] = ANCHOR - pd.Timedelta(days=70)
    options['primary_keys']['Hubs'] = 'HubKey'
    options['relationships'] = options['relationships'][:-1] + [
        Relationship('Orders', 'HubKey', 'Hubs', 'HubKey'),
        Relationship('OrderItems', 'HubKey', 'Hubs', 'HubKey'),
    ]
    with described(source, data, options, tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = PredictiveQuery(QUERY, schema).materialize(
                model=KumoRelational(),
                indices=[1, 2],
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
                num_context_samples=24,
            )
    context = request.context.instance_table
    assert set(context.__kumo_entity_ref_0) == {0, 1, 2, 3}
    assert context.__kumo_anchor_time.nunique() > 1
    notices = [
        str(w.message) for w in caught if 'ROUTE_CHOSEN' in str(w.message)
    ]
    broken = [text for text in notices if "reach no 'Hubs' row" in text]
    assert len(broken) == 1
    assert "1 'Orders' rows" in broken[0], broken
