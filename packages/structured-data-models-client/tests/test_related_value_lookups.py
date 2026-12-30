# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scalar related values require unique keys; a filter on a value many
related rows hold is refused."""

from dataclasses import replace

import pandas as pd
import pytest
from customer_journeys import (
    ANCHOR,
    SOURCES,
    PartialPartnerSource,
    assert_past_only,
    frame,
    purchases,
)
from generated_sources import InMemorySource, arrow
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import Fallback, Scan

#: A region two links up from its customer, read along the path written.
TARGET = (
    'PREDICT Customers.ReferenceKey -> References.ReferenceKey -> '
    'References.RegionKey -> Regions.RegionKey -> Regions.RegionName '
    'FOR EACH Customers.CustomerKey'
)
FILTER = (
    "PREDICT SUM(Sales.Amount WHERE Products.Color = 'red', 0, 30, days) "
    'FOR EACH Customers.CustomerKey'
)


def world(composite=False):
    data = purchases()
    data.pop('CustomerDetails')
    data['Products']['Color'] = ['red', 'blue', 'red']
    data['Customers']['ReferenceKey'] = pd.Series(range(24), dtype='Int64')
    data['References'] = pd.DataFrame(
        {
            'ReferenceKey': range(240),
            'RegionKey': pd.Series(range(240), dtype='Int64'),
        }
    )
    data['Regions'] = pd.DataFrame(
        {'RegionKey': range(240), 'RegionName': ['north', 'south', 'west'] * 80}
    )
    # Missing first and intermediate hops, and a present row with no answer.
    data['Customers'].loc[20, 'ReferenceKey'] = pd.NA
    data['Customers'].loc[21, 'ReferenceKey'] = 9999
    data['References'].loc[19, 'RegionKey'] = pd.NA
    data['References'].loc[22, 'RegionKey'] = 9999
    data['Regions'].loc[23, 'RegionName'] = None
    keys = {
        'Customers': 'CustomerKey',
        'Sales': 'SaleKey',
        'Products': 'ProductKey',
        'References': 'ReferenceKey',
        'Regions': 'RegionKey',
    }
    to_region = Relationship('References', 'RegionKey', 'Regions', 'RegionKey')
    if composite:
        for name in ('References', 'Regions'):
            data[name]['Tenant'] = pd.Series(
                [i % 2 for i in range(240)], dtype='Int64'
            )
            data[name]['RegionKey'] = data[name].RegionKey // 2
        keys['Regions'] = ('Tenant', 'RegionKey')
        to_region = Relationship(
            'References',
            {'Tenant': 'Tenant', 'RegionKey': 'RegionKey'},
            'Regions',
        )
    return data, dict(
        primary_keys=keys,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
            Relationship(
                'Customers', 'ReferenceKey', 'References', 'ReferenceKey'
            ),
            to_region,
        ],
    )


@pytest.mark.parametrize('source', SOURCES)
def test_related_labels_filters_and_hidden_answers(source, tmp_path):
    """A region read along its written path labels each customer whose
    links reach one; a product's color filters the sums; the model input
    holds regions without their names.

    Assumptions:
    - Customers 19 to 23 miss a link or reach a region with no name.
    """
    data, options = world()
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(TARGET, schema).labels(100)
        assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
            i: ['north', 'south', 'west'][i % 3] for i in range(19)
        }
        sums = PredictiveQuery(FILTER, schema).labels(100, anchor_time=ANCHOR)
        assert dict(zip(sums.ENTITY, sums.TARGET, strict=True)) == {
            i: 13.0 * (i + 1) if i % 3 != 1 else 0.0 for i in range(24)
        }
        filtered = PredictiveQuery(FILTER, schema).materialize(
            model=KumoRelational(),
            indices=[0, 1],
            num_context_samples=24,
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
        )
        context = frame(filtered.payloads[0]['context']['instance_table'])
        assert dict(
            zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
        ) == {i: 13.0 * (i + 1) if i % 3 != 1 else 0.0 for i in range(24)}
        assert_past_only(filtered)
        request = PredictiveQuery(TARGET, schema).materialize(
            model=KumoRelational(),
            indices=list(range(18, 24)),
            num_context_samples=24,
        )
    assert request.predict_rows == 6
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert dict(
            zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
        ) == {i: ['north', 'south', 'west'][i % 3] for i in range(18)}
        for half in ('context', 'predict'):
            tables = payload[half]['related_tables']
            assert 'Regions' in tables and tables['Regions']['rows']
            assert 'RegionName' not in tables['Regions']['columns']
            instance = frame(payload[half]['instance_table'])
            if half == 'predict':
                assert 'TARGET' not in instance or instance.TARGET.isna().all()


def test_a_region_keyed_by_two_columns_is_read_along_its_one_route():
    """A region whose key has two columns is read as a target along the
    one route to it, with no path written, as with the path written over
    both columns; a path written over one of them names no link.

    Assumptions:
    - Regions are keyed by `Tenant` and `RegionKey`; References point at
      them by both, to the region of the same position.
    - Customers 19 to 23 miss a link or reach a region with no name.
    """
    data, options = world(composite=True)
    schema = Schema.from_data(data, **options)
    bare = 'PREDICT Regions.RegionName FOR EACH Customers.CustomerKey'
    written = (
        'PREDICT Customers.ReferenceKey -> References.ReferenceKey -> '
        'References.(Tenant, RegionKey) -> Regions.(Tenant, RegionKey) -> '
        'Regions.RegionName FOR EACH Customers.CustomerKey'
    )
    labels = [
        PredictiveQuery(query, schema).labels(100) for query in (bare, written)
    ]
    for got in labels:
        assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == {
            i: ['north', 'south', 'west'][i % 3] for i in range(19)
        }
    pd.testing.assert_frame_equal(*labels)
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(TARGET, schema).labels(100)
    assert error.value.details['reason'] == 'PQL_JOIN_PATH_NOT_A_LINK'


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('parent', ['Products', 'References', 'Regions'])
def test_scalar_lookup_rejects_rare_duplicate_parent_keys(
    source, parent, tmp_path
):
    data, options = world()
    if parent == 'Products':
        data[parent] = pd.concat(
            [
                data[parent],
                pd.DataFrame(
                    {
                        'ProductKey': range(1000, 1237),
                        'Kind': ['unused'] * 237,
                        'Color': ['unused'] * 237,
                    }
                ),
            ],
            ignore_index=True,
        )
    # One repeated key among 241 rows, beyond the source's initial preview.
    data[parent] = pd.concat(
        [data[parent], data[parent].iloc[[0]]], ignore_index=True
    )
    with pytest.raises(
        StructuredDataError, match='unique|more than one row'
    ) as error:
        with described(
            source, data, {**options, 'check_keys': False}, tmp_path
        ) as schema:
            PredictiveQuery(
                FILTER if parent == 'Products' else TARGET, schema
            ).labels(100, anchor_time=ANCHOR)
    assert parent in str(error.value)


def test_scalar_lookup_checks_current_source_keys():
    data, options = world()
    source = InMemorySource(
        {name: arrow(table) for name, table in data.items()}
    )
    schema = Schema.from_source(source, **options)
    source.tables['Regions'] = arrow(
        pd.concat([data['Regions'], data['Regions'].iloc[[0]]])
    )
    with pytest.raises(StructuredDataError, match='unique|more than one row'):
        PredictiveQuery(TARGET, schema).materialize(
            model=KumoRelational(), indices=[18, 19]
        )


@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_inferred_clock_does_not_hide_duplicate_lookup_keys(operation):
    data, options = world()
    data['Products'] = pd.concat(
        [
            data['Products'],
            pd.DataFrame(
                {
                    'ProductKey': range(1000, 1237),
                    'Kind': 'unused',
                    'Color': 'unused',
                }
            ),
            data['Products'].iloc[[0]],
        ],
        ignore_index=True,
    )
    data['Orders'] = data['Sales'][
        ['SaleKey', 'CustomerKey', 'PurchasedAt']
    ].rename(columns={'SaleKey': 'OrderKey'})
    data['Sales']['OrderKey'] = data['Sales'].SaleKey
    data['Sales'] = data['Sales'].drop(columns=['PurchasedAt', 'CustomerKey'])
    options['primary_keys']['Orders'] = 'OrderKey'
    options['time_columns'] = {'Orders': 'PurchasedAt'}
    options['relationships'] = [
        Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
        Relationship('Sales', 'OrderKey', 'Orders', 'OrderKey'),
        Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey'),
    ]
    schema = Schema.from_data(data, **options)
    # Sales have no date of their own: each counts by its order's.
    query = PredictiveQuery(
        FILTER.replace(
            'SUM(Sales.Amount',
            'SUM(Orders.CustomerKey -> Orders.OrderKey -> Sales.OrderKey -> '
            'Sales.Amount',
        ).replace(', 0, 30, days)', ', 0, 30, days ON Orders.PurchasedAt)'),
        schema,
    )
    with pytest.raises(StructuredDataError, match='unique|more than one row'):
        if operation == 'labels':
            query.labels(24, anchor_time=ANCHOR)
        else:
            query.materialize(
                indices=[0, 1],
                model=KumoRelational(),
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
            )


def test_lookup_validation_respects_source_scan_limit():
    class Limited(PartialPartnerSource):
        def capabilities(self):
            return replace(
                super().capabilities(),
                fallback=Fallback(max_rows=100, max_bytes=2**20),
            )

        def answer(self, request, expected):
            if isinstance(request, Scan):
                assert request.table.table == 'References'
                assert request.columns == ('ReferenceKey',)
                assert request.limit == 101
            return super().answer(request, expected)

    data, options = world()
    source = Limited({name: arrow(table) for name, table in data.items()})
    schema = Schema.from_source(source, check_keys=False, **options)
    with pytest.raises(StructuredDataError, match='total max_rows') as error:
        PredictiveQuery(TARGET, schema).labels(100)
    assert error.value.details['request'] == 'key_counts'
    assert error.value.details['limit'] == 'max_rows'
    assert error.value.details['most'] == 100


def test_lookup_validation_respects_frame_memory(monkeypatch):
    from sdm_client._rust import facts

    data, options = world()
    schema = Schema.from_data(data, **options)
    monkeypatch.setattr(
        facts, 'memory', lambda: {'available': 1, 'read_from': 'meminfo'}
    )
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(TARGET, schema).labels(100)
    assert error.value.details['rule'] == 'lookup_validation_limit'


@pytest.mark.parametrize('source', SOURCES)
def test_a_plural_filter_is_refused(source, tmp_path):
    """A filter on the color of a product's tags, many for one sale, is
    refused.

    Assumptions:
    - Each product has two tags.
    """
    data, options = world()
    data['Tags'] = pd.DataFrame(
        {
            'TagKey': range(6),
            'ProductKey': [101, 101, 202, 202, 303, 303],
            'Color': ['red', 'red', 'blue', 'green', 'red', 'blue'],
        }
    )
    options['primary_keys']['Tags'] = 'TagKey'
    options['relationships'].append(
        Relationship('Tags', 'ProductKey', 'Products', 'ProductKey')
    )
    with described(source, data, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as error:
            PredictiveQuery(
                FILTER.replace('Products.Color', 'Tags.Color'), schema
            ).labels(100, anchor_time=ANCHOR)
    assert error.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
