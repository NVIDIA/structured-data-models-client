# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared event rows keep their original identity, grain and availability."""

import runpy
import warnings
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow
from test_linked_dates import described

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import Scan


@pytest.fixture(scope='module')
def prepare():
    return runpy.run_path(
        Path(__file__).resolve().parents[3]
        / 'examples/local/prepared_event_history.py'
    )


def region_data():
    sales = pd.DataFrame(
        {
            'SaleKey': range(6),
            'StoreKey': pd.Series([7, 7, 7, 8, 9, None], dtype='Int64'),
            'PurchasedAt': pd.to_datetime(
                ['2024-03-02', '2024-03-15', '2024-03-16'] * 2
            ),
            'Amount': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    history = pd.DataFrame(
        {
            'StoreKey': [7, 7, 8, 10],
            'ValidFrom': pd.to_datetime(
                ['2024-01-01', '2024-03-15', '2024-01-01', '2024-01-01']
            ),
            'ValidTo': pd.to_datetime(
                ['2024-03-15', '2024-04-01', '2024-04-01', '2024-04-01']
            ),
            'Region': ['West', 'East', 'West', 'East'],
        }
    )
    sales = pd.concat(
        [
            sales,
            pd.DataFrame(
                {
                    'SaleKey': [6, 7],
                    'StoreKey': [7, 10],
                    'PurchasedAt': [pd.Timestamp('2024-02-01')] * 2,
                    'Amount': [0.0, 0.0],
                }
            ),
        ],
        ignore_index=True,
    )
    return sales, history


@pytest.mark.parametrize('source', SOURCES)
def test_region_at_sale_does_not_replace_current_region(
    prepare, source, tmp_path
):
    sales, history = region_data()
    prepared = prepare['region_at_sale'](sales, history)
    assert prepared.RegionAtSale[:4].tolist() == [
        'West',
        'East',
        'East',
        'West',
    ]
    assert prepared.RegionAtSale[4:6].isna().all()
    assert 'RegionAtSale' not in sales
    data = {
        'Sales': prepared,
        'Stores': pd.DataFrame(
            {
                'StoreKey': [7, 8, 9, 10],
                'Region': ['East', 'West', 'East', 'East'],
            }
        ),
    }
    options = dict(
        primary_keys={'Sales': 'SaleKey', 'Stores': 'StoreKey'},
        time_columns={'Sales': 'PurchasedAt'},
        relationships=[Relationship('Sales', 'StoreKey', 'Stores', 'StoreKey')],
    )
    with described(source, data, options, tmp_path) as schema:
        for entity, want in [
            ('Stores.Region', {'East': 110.0, 'West': 40.0}),
            ('Sales.RegionAtSale', {'East': 50.0, 'West': 50.0}),
        ]:
            labels = PredictiveQuery(
                f'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH {entity}',
                schema,
            ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
            assert labels.set_index('ENTITY').TARGET.to_dict() == want


@pytest.mark.parametrize(
    'dtype,idtype,base',
    [
        ('Float64', 'Int64', 2**53),
        ('float64', 'uint64', 2**63),
        ('longdouble', 'int64', 2**53),
    ],
)
def test_lookups_distinguish_adjacent_integer_and_float_ids(
    prepare, dtype, idtype, base
):
    sale_date = pd.Timestamp('2024-03-02')
    ids = pd.Series([float(base), 5.0], dtype=dtype)
    sales = pd.DataFrame({'StoreKey': ids, 'PurchasedAt': sale_date})
    history = pd.DataFrame(
        {
            'StoreKey': pd.Series([base + 1, 5], dtype=idtype),
            'Region': ['East', 'West'],
            'ValidFrom': sale_date,
            'ValidTo': sale_date + pd.Timedelta(days=1),
        }
    )
    regions = prepare['region_at_sale'](sales, history)
    assert pd.isna(regions.RegionAtSale.iloc[0])
    assert regions.RegionAtSale.iloc[1] == 'West'
    products = pd.DataFrame({'ProductKey': history.StoreKey, 'Price': [34, 56]})
    items = prepare['attach_purchase_prices'](
        pd.DataFrame({'ProductKey': ids}), products
    )
    assert pd.isna(items.Price.iloc[0])
    assert items.Price.iloc[1] == 56
    pd.testing.assert_series_equal(items.ProductKey, ids.rename('ProductKey'))


def test_history_rejects_overlaps_and_invalid_intervals(prepare):
    sales, history = region_data()
    for column, value in [
        ('ValidFrom', pd.NaT),
        ('ValidTo', pd.Timestamp('2023-01-01')),
    ]:
        broken = history.copy()
        broken.loc[0, column] = value
        with pytest.raises(ValueError, match=column):
            prepare['region_at_sale'](sales, broken)
    history.loc[0, 'ValidTo'] = pd.Timestamp('2024-03-16')
    with pytest.raises(ValueError, match='overlap'):
        prepare['region_at_sale'](sales, history)


def test_recorded_region_is_not_replaced_by_missing_history(prepare):
    sales, history = region_data()
    sales['RegionAtSale'] = 'Recorded'
    with pytest.raises(ValueError, match='RegionAtSale'):
        prepare['region_at_sale'](sales, history)
    assert sales.RegionAtSale.tolist() == ['Recorded'] * len(sales)


def list_orders():
    return pd.DataFrame(
        {
            'OrderKey': [11, 12, 13, 14],
            'CreatedAt': pd.to_datetime(['2024-01-01'] * 4),
            'ProductKeys': [[5, None, 5, 7], [], None, [7]],
            'ObservedAt': pd.to_datetime(['2024-03-02'] * 3 + ['2024-04-02']),
        }
    )


@pytest.mark.parametrize('source', SOURCES)
def test_item_lists_keep_positions_missing_entries_and_availability(
    prepare, source, tmp_path
):
    orders = list_orders()
    parents, items = prepare['expand_item_lists'](
        orders, availability_column='ObservedAt'
    )
    assert parents.ItemsKnown.tolist() == [True, True, False, True]
    assert parents.ItemCount.iloc[[0, 1, 3]].tolist() == [4, 0, 1]
    assert pd.isna(parents.ItemCount.iloc[2])
    assert items[['OrderKey', 'Position']].values.tolist() == [
        [11, 0],
        [11, 1],
        [11, 2],
        [11, 3],
        [14, 0],
    ]
    assert items.ProductKey.isna().tolist() == [
        False,
        True,
        False,
        False,
        False,
    ]
    assert items.AvailableAt.tolist() == [pd.Timestamp('2024-03-02')] * 4 + [
        pd.Timestamp('2024-04-02')
    ]
    _, shuffled = prepare['expand_item_lists'](
        orders.iloc[::-1], availability_column='ObservedAt'
    )
    pd.testing.assert_frame_equal(
        items.sort_values(['OrderKey', 'Position']).reset_index(drop=True),
        shuffled.sort_values(['OrderKey', 'Position']).reset_index(drop=True),
    )
    prior = pd.DataFrame(
        {
            'OrderKey': [10],
            'ProductKeys': [[7]],
            'CreatedAt': [pd.Timestamp('2024-01-01')],
            'ObservedAt': [pd.Timestamp('2024-02-01')],
        }
    )
    all_orders = pd.concat([prior, orders], ignore_index=True)
    snapshots, items = prepare['expand_item_lists'](
        all_orders,
        availability_column='ObservedAt',
    )
    data = {
        'Orders': all_orders.drop(columns=['ProductKeys', 'ObservedAt']),
        'ItemLists': snapshots,
        'Items': items,
        'Products': pd.DataFrame({'ProductKey': [5, 7], 'Price': [10.0, 20.0]}),
    }
    options = dict(
        primary_keys={
            'Orders': 'OrderKey',
            'ItemLists': 'OrderKey',
            'Items': ['OrderKey', 'Position'],
            'Products': 'ProductKey',
        },
        time_columns={
            'Orders': 'CreatedAt',
            'ItemLists': 'AvailableAt',
            'Items': 'AvailableAt',
        },
        relationships=[
            Relationship('ItemLists', 'OrderKey', 'Orders', 'OrderKey'),
            Relationship('Items', 'OrderKey', 'Orders', 'OrderKey'),
            Relationship('Items', 'ProductKey', 'Products', 'ProductKey'),
        ],
    )
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(
            'PREDICT COUNT(Items.*, 0, 30, days) FOR EACH Orders.OrderKey',
            schema,
        ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            10: 0,
            11: 4,
            12: 0,
            13: 0,
            14: 0,
        }
        for day, visible in [('2024-03-10', False), ('2024-04-03', True)]:
            request = PredictiveQuery(
                'PREDICT COUNT(Items.*, 0, 30, days) FOR EACH Orders.OrderKey',
                schema,
            ).materialize(
                indices=[14],
                context_indices=[10, 11, 12, 13],
                anchor_time=pd.Timestamp(day),
                context_anchor_time=pd.Timestamp('2024-02-01'),
                num_context_samples=4,
            )
            related = request.payloads[0]['predict']['related_tables']
            assert len(frame(related['Orders'])) == 1
            assert not {'ObservedAt', 'ItemsKnown', 'ItemCount'} & set(
                frame(related['Orders']).columns
            )
            assert bool(len(frame(related['ItemLists']))) == visible
            assert bool(len(frame(related['Items']))) == visible
            if visible:
                assert frame(related['ItemLists']).ItemCount.tolist() == [1]
                assert frame(related['Items']).Position.tolist() == [0]
        request = PredictiveQuery(
            'PREDICT COUNT(Items.*, 0, 30, days) FOR EACH Orders.OrderKey',
            schema,
        ).materialize(
            indices=[11],
            context_indices=[10, 12, 13],
            anchor_time=pd.Timestamp('2024-03-10'),
            context_anchor_time=pd.Timestamp('2024-02-01'),
            num_context_samples=3,
        )
        sampled = frame(
            request.payloads[0]['predict']['related_tables']['Items']
        )
        assert sorted(sampled.Position) == [0, 1, 2, 3]
        assert sampled.ProductKey.isna().sum() == 1


def test_list_preparation_rejects_unstable_parents_and_non_lists(prepare):
    for change, message in [
        ([11, 11, 13, 14], 'OrderKey'),
        ([11, None, 13, 14], 'OrderKey'),
    ]:
        bad = list_orders().assign(OrderKey=change)
        with pytest.raises(ValueError, match=message):
            prepare['expand_item_lists'](bad, availability_column='ObservedAt')
    bad = list_orders()
    bad.at[0, 'ProductKeys'] = '5,7'
    with pytest.raises(ValueError, match='ProductKeys'):
        prepare['expand_item_lists'](bad, availability_column='ObservedAt')


def test_empty_and_missing_lists_preserve_unknown_counts(prepare):
    orders = list_orders()
    orders['ProductKeys'] = [[], None, pd.NA, float('nan')]
    parents, items = prepare['expand_item_lists'](
        orders, availability_column='ObservedAt'
    )
    assert parents.ItemsKnown.tolist() == [True, False, False, False]
    assert parents.ItemCount.iloc[0] == 0
    assert parents.ItemCount.iloc[1:].isna().all()
    assert items.empty
    assert items.OrderKey.dtype == orders.OrderKey.dtype
    assert items.AvailableAt.dtype == orders.ObservedAt.dtype


@pytest.mark.parametrize('source', ['duckdb', 'partial'])
@pytest.mark.parametrize('missing', [None, pd.NA, float('nan')])
@pytest.mark.parametrize(
    'ids,dtype',
    [
        ([2**53 + 1, 2**53 + 2], 'Int64'),
        ([-(2**63), 2**63 - 1], 'Int64'),
        ([2**63 + 1, 2**63 + 2], 'UInt64'),
        ([0, 2**64 - 1], 'UInt64'),
    ],
)
def test_list_expansion_does_not_round_large_product_ids(
    prepare, source, missing, ids, dtype, tmp_path
):
    orders = list_orders().iloc[:2].copy()
    orders['ProductKeys'] = [[ids[0], missing, ids[1]], ids]
    orders.loc[1, 'ObservedAt'] = pd.Timestamp('2024-02-01')
    _, items = prepare['expand_item_lists'](
        orders, availability_column='ObservedAt'
    )
    assert items.ProductKey.iloc[[0, 2]].tolist() == ids
    assert pd.isna(items.ProductKey.iloc[1])
    assert str(items.ProductKey.dtype) == dtype
    options = dict(
        primary_keys={'Items': ['OrderKey', 'Position']},
        time_columns={'Items': 'AvailableAt'},
        relationships=[],
    )
    with described(source, {'Items': items}, options, tmp_path) as schema:
        labels = PredictiveQuery(
            'PREDICT COUNT(Items.*, 0, 2, days) FOR EACH Items.ProductKey',
            schema,
        ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
    assert sorted(zip(labels.ENTITY, labels.TARGET, strict=True)) == [
        (ids[0], 1),
        (ids[1], 1),
    ]


@pytest.mark.parametrize(
    'left,right',
    [(2**53 + 1, 5.0), (2**63 + 1, -1), (2**64, 0), (-(2**63) - 1, 0)],
)
def test_list_expansion_refuses_rounding_mixed_numeric_ids(
    prepare, left, right
):
    orders = list_orders().iloc[:2].copy()
    orders['ProductKeys'] = [[left, None], [right]]
    with pytest.raises(ValueError, match='ProductKeys.*exact.*type'):
        prepare['expand_item_lists'](orders, availability_column='ObservedAt')


@pytest.mark.parametrize(
    'source,dtype,base',
    [
        ('frames', 'int64', 2**53),
        ('duckdb', 'uint64', 2**63),
        ('partial', 'int64', 2**53),
    ],
)
def test_unmatched_items_preserve_exact_integer_prices(
    prepare, source, dtype, base, tmp_path
):
    products = pd.DataFrame(
        {
            'ProductKey': [5, 7],
            'Price': pd.Series([base + 1, base + 2], dtype=dtype),
        }
    )
    items = pd.DataFrame(
        {
            'ItemKey': range(6),
            'ProductKey': [5, 5, 99, 7, 5, 7],
            'PurchasedAt': pd.to_datetime(
                ['2024-03-02'] * 4 + ['2024-02-01'] * 2
            ),
        }
    )
    priced = prepare['attach_purchase_prices'](items, products)
    assert str(priced.Price.dtype) == (
        'Int64' if dtype == 'int64' else 'UInt64'
    )
    assert priced.Price.iloc[:4].tolist() == [
        base + 1,
        base + 1,
        pd.NA,
        base + 2,
    ]
    assert str(products.Price.dtype) == dtype
    options = dict(
        primary_keys={'Items': 'ItemKey'},
        time_columns={'Items': 'PurchasedAt'},
        relationships=[],
    )
    with described(source, {'Items': priced}, options, tmp_path) as schema:
        labels = PredictiveQuery(
            'PREDICT COUNT(Items.*, 0, 2, days) FOR EACH Items.Price', schema
        ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        base + 1: 2,
        base + 2: 1,
    }


@pytest.mark.parametrize('source', SOURCES)
def test_purchase_prices_count_items_without_deduplicating_products(
    prepare, source, tmp_path
):
    items = pd.DataFrame(
        {
            'ItemKey': range(6),
            'OrderKey': [1, 1, 1, 2, 3, 0],
            'ProductKey': [5, 5, 7, 7, 5, 7],
        }
    )
    products = pd.DataFrame({'ProductKey': [5, 7], 'Price': [10.0, None]})
    priced = prepare['attach_purchase_prices'](items, products)
    assert priced.Price.iloc[[0, 1, 4]].tolist() == [10.0, 10.0, 10.0]
    assert priced.Price.isna().tolist() == [
        False,
        False,
        True,
        True,
        False,
        True,
    ]
    assert 'Price' not in items
    data = {
        'Customers': pd.DataFrame({'CustomerKey': [1, 2]}),
        'Orders': pd.DataFrame(
            {
                'OrderKey': [1, 2, 3, 0],
                'CustomerKey': [1, 2, 1, 1],
                'OrderDate': pd.to_datetime(
                    ['2024-03-02', '2024-03-03', '2024-04-02', '2024-02-01']
                ),
            }
        ),
        'Items': priced,
        'Products': products,
    }
    options = dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Orders': 'OrderKey',
            'Items': 'ItemKey',
            'Products': 'ProductKey',
        },
        time_columns={'Orders': 'OrderDate', 'Items': 'OrderKey.OrderDate'},
        relationships=[
            Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Items', 'OrderKey', 'Orders', 'OrderKey'),
            Relationship('Items', 'ProductKey', 'Products', 'ProductKey'),
        ],
    )
    with described(source, data, options, tmp_path) as schema:
        for expression, want in [
            ('SUM(Items.Price, 0, 30, days)', {1: 20.0, 2: 0.0}),
            ('AVG(Items.Price, 0, 30, days)', {1: 10.0}),
            ('COUNT(Items.Price, 0, 30, days)', {1: 2, 2: 0}),
            ('COUNT(Items.*, 0, 30, days)', {1: 3, 2: 1}),
        ]:
            labels = PredictiveQuery(
                f'PREDICT {expression} FOR EACH Customers.CustomerKey',
                schema,
                window_on='Orders',
            ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
            assert labels.set_index('ENTITY').TARGET.to_dict() == want

    data['Items']['AvailableAt'] = pd.to_datetime(
        [
            '2024-03-02',
            '2024-04-02',
            '2024-03-02',
            '2024-03-03',
            '2024-04-02',
            '2024-02-01',
        ]
    )
    options['time_columns']['Items'] = 'AvailableAt'
    with described(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Items.Price, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
            window_on='Orders',
        )
        with pytest.raises(
            StructuredDataError, match='another time than their own'
        ):
            query.labels(100, anchor_time=pd.Timestamp('2024-03-01'))
        query = PredictiveQuery(
            'PREDICT SUM(Items.Price, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
            window_on='Items',
        )
        labels = query.labels(100, anchor_time=pd.Timestamp('2024-03-01'))
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 10.0, 2: 0.0}
        for day, known_prices in [('2024-03-10', 1), ('2024-04-03', 3)]:
            request = query.materialize(
                indices=[1],
                context_indices=[2],
                num_context_samples=1,
                num_neighbors=[32, 32, 32],
                anchor_time=pd.Timestamp(day),
                context_anchor_time=pd.Timestamp('2024-02-01'),
            )
            sampled = frame(
                request.payloads[0]['predict']['related_tables']['Items']
            )
            assert sampled.Price.dropna().tolist() == [10.0] * known_prices
            assert (
                pd.to_datetime(sampled.AvailableAt, utc=True)
                <= pd.Timestamp(day, tz='UTC')
            ).all()


@pytest.mark.parametrize('source', SOURCES)
def test_product_totals_count_distinct_products_along_repeated_item_links(
    source, tmp_path
):
    data = {
        'Customers': pd.DataFrame({'CustomerKey': [1, 2]}),
        'Items': pd.DataFrame(
            {
                'ItemKey': [1, 2, 3],
                'CustomerKey': [1, 1, 2],
                'ProductKey': [5, 5, 7],
            }
        ),
        'Products': pd.DataFrame(
            {
                'ProductKey': [5, 7, 9],
                'Price': [10.0, 20.0, 0.0],
                'IntroducedAt': pd.to_datetime(
                    ['2024-03-02', '2024-03-03', '2024-02-01']
                ),
            }
        ),
    }
    options = dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Items': 'ItemKey',
            'Products': 'ProductKey',
        },
        time_columns={'Products': 'IntroducedAt'},
        relationships=[
            Relationship('Items', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Items', 'ProductKey', 'Products', 'ProductKey'),
        ],
    )
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(
            'PREDICT SUM(Products.Price, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
            window_on='Products',
        ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 10.0, 2: 20.0}


def test_price_lookup_requires_unique_nonmissing_product_keys(prepare):
    items = pd.DataFrame({'ItemKey': [1], 'ProductKey': [5]})
    for keys in [[5, 5], [5, None]]:
        with pytest.raises(ValueError, match='ProductKey'):
            prepare['attach_purchase_prices'](
                items, pd.DataFrame({'ProductKey': keys, 'Price': [10.0, 20.0]})
            )


def test_fixed_snapshot_ids_keep_duplicate_rows_and_do_not_renumber(prepare):
    data = pd.DataFrame(
        {'CustomerKey': [7, 7, 8], 'Amount': [10.0, 10.0, 20.0]}
    )
    snapshot = prepare['fixed_snapshot_ids'](data, key='SaleKey')
    assert snapshot.SaleKey.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(snapshot.drop(columns='SaleKey'), data)
    assert 'SaleKey' not in data
    with pytest.raises(ValueError, match='SaleKey'):
        prepare['fixed_snapshot_ids'](snapshot.iloc[::-1], key='SaleKey')


@pytest.mark.parametrize('source', SOURCES)
def test_weather_warning_distinguishes_disconnected_and_unreached(
    source, tmp_path
):
    data = {
        'Customers': pd.DataFrame(
            {'CustomerKey': [1, 2, 3], 'Spend': [10.0, 20.0, 30.0]}
        ),
        'Weather': pd.DataFrame(
            {
                'WeatherKey': [1, 2, 3],
                'CustomerKey': [1, 2, 3],
                'Rain': [1.0, 0.0, 2.0],
            }
        ),
    }
    options = dict(
        primary_keys={'Customers': 'CustomerKey', 'Weather': 'WeatherKey'},
        relationships=[],
    )
    for state in ['disconnected', 'connected', 'unreached']:
        if state != 'disconnected':
            options['relationships'] = [
                Relationship(
                    'Weather', 'CustomerKey', 'Customers', 'CustomerKey'
                )
            ]
        if state == 'unreached':
            data['Weather'] = data['Weather'].assign(CustomerKey=[10, 20, 30])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with described(source, data, options, tmp_path) as schema:
                request = PredictiveQuery(
                    'PREDICT Customers.Spend FOR EACH Customers.CustomerKey',
                    schema,
                ).materialize(
                    indices=[1],
                    context_indices=[2, 3],
                    num_context_samples=2,
                )
        messages = [
            str(w.message) for w in caught if 'Weather' in str(w.message)
        ]
        if state == 'disconnected':
            assert any('no relationship connects it' in m for m in messages)
            assert all(
                'Weather' not in payload[side]['related_tables']
                for payload in request.payloads
                for side in ['context', 'predict']
            )
        elif state == 'unreached':
            assert any(
                'TABLES_UNREACHED' in m and 'sampler reached no row' in m
                for m in messages
            )
            assert not any('no relationship connects it' in m for m in messages)
        else:
            assert not any(
                'TABLES_UNREACHED' in m or 'not in this request' in m
                for m in messages
            )
            assert frame(
                request.payloads[0]['predict']['related_tables']['Weather']
            ).Rain.tolist() == [1.0]


@pytest.mark.parametrize('source', SOURCES)
def test_saved_sale_ids_and_country_totals_survive_repeated_source_reads(
    prepare, source, tmp_path
):
    sales = prepare['fixed_snapshot_ids'](
        pd.concat(
            [
                pd.DataFrame(
                    {
                        'CustomerKey': [1, 1, 2, 3, 4, 1, 2],
                        'Amount': [10.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0],
                        'OrderDate': pd.to_datetime(
                            ['2024-03-02'] * 5 + ['2024-02-01'] * 2
                        ),
                    }
                )
            ]
            * 3,
            ignore_index=True,
        ),
        key='SaleKey',
    )
    data = {
        'Sales': sales.iloc[::-1],
        'Customers': pd.DataFrame(
            {'CustomerKey': [1, 2, 3, 4], 'Country': ['US', 'US', 'CA', None]}
        ),
    }
    options = dict(
        primary_keys={'Sales': 'SaleKey', 'Customers': 'CustomerKey'},
        time_columns={'Sales': 'OrderDate'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
    )

    class TracedSource(PartialPartnerSource):
        def __init__(self, tables):
            super().__init__(tables)
            self.sale_reads = []

        def answer(self, request, expected):
            result = super().answer(request, expected)
            if (
                isinstance(request, Scan)
                and request.table.table == 'Sales'
                and 'SaleKey' in request.columns
            ):
                self.sale_reads.append(
                    (len(result.to_batches()), result['SaleKey'].to_pylist())
                )
            return result

    traced = (
        TracedSource({name: arrow(table) for name, table in data.items()})
        if source == 'partial'
        else None
    )
    manager = (
        nullcontext(Schema.from_source(traced, **options))
        if traced
        else described(source, data, options, tmp_path)
    )
    with manager as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.Country',
            schema,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for _ in range(2):
                labels = query.labels(
                    100, anchor_time=pd.Timestamp('2024-03-01')
                )
                assert labels.set_index('ENTITY').TARGET.to_dict() == {
                    'US': 120.0,
                    'CA': 90.0,
                }
        assert any(
            'Customers.Country' in str(w.message) and 'null' in str(w.message)
            for w in caught
        )
        asked = [2, 0, 1]
        for _ in range(2):
            request = PredictiveQuery(
                'PREDICT Sales.Amount FOR EACH Sales.SaleKey', schema
            ).materialize(
                indices=asked,
                context_indices=[3, 4],
                rows_per_call=2,
                num_context_samples=2,
                anchor_time=pd.Timestamp('2024-04-01'),
            )
            actual = [
                key
                for payload in request.payloads
                for key in frame(payload['predict']['instance_table'])[
                    '__kumo_entity_ref_0'
                ]
            ]
            assert actual == asked
            assert sales.set_index('SaleKey').loc[
                actual, 'Amount'
            ].tolist() == [20.0, 10.0, 10.0]
    if traced:
        assert {'scan', 'preview', 'time_bounds'} <= set(traced.asked)
        assert len(traced.sale_reads) > 1
        assert any(
            batches >= 3
            and len(keys) == len(data['Sales'])
            and keys != data['Sales'].SaleKey.tolist()
            for batches, keys in traced.sale_reads
        )


@pytest.mark.parametrize('source', SOURCES)
def test_separate_shipping_schema_preserves_order_dates_and_pending_orders(
    source, tmp_path
):
    anchor = pd.Timestamp('2024-03-01')
    sales = pd.DataFrame(
        {
            'SaleKey': range(6),
            'CustomerKey': [1] * 6,
            'OrderDate': pd.to_datetime(
                [
                    '2024-02-01',
                    '2024-02-15',
                    '2024-03-02',
                    '2024-03-03',
                    '2024-04-02',
                    '2024-02-20',
                ]
            ),
            'ShipDate': pd.to_datetime(
                [
                    '2024-02-02',
                    '2024-03-01',
                    '2024-03-31',
                    '2024-04-01',
                    '2024-04-03',
                    None,
                ]
            ),
        }
    )
    original_sales = sales.copy(deep=True)
    data = {'Customers': pd.DataFrame({'CustomerKey': [1, 2]}), 'Sales': sales}
    options = dict(
        primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
    )
    text = 'PREDICT COUNT(Sales.*, 0, 30, days) FOR EACH Customers.CustomerKey'
    with described(
        source,
        data,
        {**options, 'time_columns': {'Sales': 'OrderDate'}},
        tmp_path,
    ) as ordered:
        with described(
            source,
            data,
            {**options, 'time_columns': {'Sales': 'ShipDate'}},
            tmp_path,
        ) as shipped:
            for schema, expected in [(ordered, 2), (shipped, 1), (ordered, 2)]:
                labels = PredictiveQuery(text, schema).labels(
                    100, anchor_time=anchor
                )
                assert labels.set_index('ENTITY').TARGET.to_dict() == {
                    1: expected,
                    2: 0,
                }
        assert ordered['Sales'].time_column == 'OrderDate'
    pd.testing.assert_frame_equal(data['Sales'], original_sales)

    separate = {
        'Customers': data['Customers'],
        'Orders': sales.drop(columns='ShipDate'),
        'Shipments': sales[['SaleKey', 'ShipDate']].dropna(),
    }
    options = dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Orders': 'SaleKey',
            'Shipments': 'SaleKey',
        },
        time_columns={'Orders': 'OrderDate', 'Shipments': 'ShipDate'},
        relationships=[
            Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Shipments', 'SaleKey', 'Orders', 'SaleKey'),
        ],
    )
    with described(source, separate, options, tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT COUNT(Shipments.*, 0, 30, days) FOR EACH Customers.CustomerKey',
            schema,
            window_on='Shipments',
        ).materialize(
            indices=[1],
            context_indices=[2],
            num_context_samples=1,
            anchor_time=anchor,
            context_anchor_time=anchor,
        )
        related = request.payloads[0]['predict']['related_tables']
        assert set(
            pd.to_datetime(
                frame(related['Orders']).OrderDate, utc=True
            ).dt.strftime('%Y-%m-%d')
        ) == {'2024-02-01', '2024-02-15', '2024-02-20'}
        assert set(
            pd.to_datetime(
                frame(related['Shipments']).ShipDate, utc=True
            ).dt.strftime('%Y-%m-%d')
        ) == {'2024-02-02', '2024-03-01'}
