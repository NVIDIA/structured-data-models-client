# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A complete multi-hop target cannot silently discard in-window facts."""

import pandas as pd
import pytest
from customer_journeys import ANCHOR
from test_chain_aggregation_integrity import (
    BRIDGE_QUERY,
    LINKS,
    QUERY,
    described,
    tables,
)

from sdm_client import PredictiveQuery, Relationship, StructuredDataError

SOURCES = ['frames', 'duckdb', 'postgres', 'partial']
#: Parked features, refused until they land.
NOT_A_KEY = (
    'Waits for a link to a column that is not a primary key to be allowed '
    'as a step of a written route.'
)
SEVERAL_COLUMNS = (
    'Waits for a route of two or more links to cross a link of several columns.'
)


def query_for(broken: str) -> str:
    """The category totals along the route `fixture(broken)` links."""
    return BRIDGE_QUERY if broken.startswith('bridge') else QUERY


@pytest.mark.xfail(strict=True, reason=NOT_A_KEY)
@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('broken', [False, True])
@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_final_alternate_key_parent_remains_a_required_forward_link(
    source, broken, operation, tmp_path
):
    from customer_journeys import frame
    from test_linked_dates import described as described_with_options

    data = {
        'Sales': pd.DataFrame(
            {
                'SaleKey': [0, 1, 2],
                'ProductKey': [1, 1, 2],
                'Amount': [0.0, 10.0, 20.0],
                'At': ANCHOR + pd.to_timedelta([-1, 1, 1], unit='D'),
            }
        ),
        'Products': pd.DataFrame(
            {
                'ProductKey': [1, 2],
                'CategoryCode': ['a', 'missing' if broken else 'b'],
            }
        ),
        # A plain alternate-key relationship may reach several entities.
        'Categories': pd.DataFrame(
            {'CategoryKey': [10, 20, 30], 'Code': ['a', 'a', 'b']}
        ),
    }
    options = dict(
        primary_keys={
            'Sales': 'SaleKey',
            'Products': 'ProductKey',
            'Categories': 'CategoryKey',
        },
        time_columns={'Sales': 'At'},
        relationships=[
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
            Relationship('Products', 'CategoryCode', 'Categories', 'Code'),
        ],
    )
    with described_with_options(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Categories.CategoryKey',
            schema,
        )

        def read():
            if operation == 'labels':
                return (
                    query.labels(10, anchor_time=ANCHOR)
                    .set_index('ENTITY')
                    .TARGET.to_dict()
                )
            request = query.materialize(
                indices=[10],
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
                num_context_samples=10,
            )
            return (
                frame(request.payloads[0]['context']['instance_table'])
                .set_index('__kumo_entity_ref_0')
                .TARGET.to_dict()
            )

        if broken:
            with pytest.raises(StructuredDataError, match='reach'):
                read()
        else:
            assert read() == {10: 10.0, 20: 10.0, 30: 20.0}


def final_reverse(source, extension, alternate, operation, amount, scratch):
    """The labels the Details entities get, and the ones they must get."""
    from customer_journeys import frame
    from test_linked_dates import described as described_with_options

    data = {
        'Products': pd.DataFrame({'ProductKey': [1, 2, 3]}),
        'Sales': pd.DataFrame(
            {
                'SaleKey': [0, 1, 2, 3],
                'ProductKey': [1, 1, 2, 3],
                'Amount': [0.0, 10.0, 20.0, 100.0],
                'At': ANCHOR + pd.to_timedelta([-1, 1, 1, 31], unit='D'),
            }
        ),
        # Product 2 has sales but no optional entity row; product 3 has an
        # entity but no in-window sales. The final entity has no parent.
        'Details': pd.DataFrame(
            {
                'DetailKey': [101, 102, 103, 104],
                'ProductKey': [1, 1, 3, 999],
            }
        ),
    }
    if extension:
        data['Details'] = (
            data['Details'].iloc[[0, 2, 3]].drop(columns='DetailKey')
        )
    parent_join = 'Code' if alternate else 'ProductKey'
    if alternate:
        for name in ['Products', 'Details']:
            data[name]['Code'] = data[name].ProductKey + 1000
    entity_key = 'ProductKey' if extension else 'DetailKey'
    expected = (
        {1: 10.0, 3: 0.0} if extension else {101: 10.0, 102: 10.0, 103: 0.0}
    )
    if alternate:
        # Alternate-key joins retain the union of endpoint values. The
        # detail's own Code is therefore a valid value with no matching sale.
        expected[999 if extension else 104] = 0.0
    options = dict(
        primary_keys={
            'Products': 'ProductKey',
            'Sales': 'SaleKey',
            'Details': entity_key,
        },
        time_columns={'Sales': 'At'},
        relationships=[
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
            Relationship('Details', parent_join, 'Products', parent_join),
        ],
    )
    with described_with_options(source, data, options, scratch) as schema:
        query = PredictiveQuery(
            f'PREDICT SUM({amount}, 0, 30, days) FOR EACH Details.{entity_key}',
            schema,
        )
        if operation == 'labels':
            labels = query.labels(10, anchor_time=ANCHOR)
            actual = labels.set_index('ENTITY').TARGET.to_dict()
        else:
            request = query.materialize(
                indices=[next(iter(expected))],
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
                num_context_samples=10,
            )
            labels = frame(request.payloads[0]['context']['instance_table'])
            actual = labels.set_index('__kumo_entity_ref_0').TARGET.to_dict()
    return actual, expected


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_final_reverse_entity_link_does_not_require_a_child_for_every_parent(
    source, operation, tmp_path
):
    actual, expected = final_reverse(
        source,
        extension=True,
        alternate=False,
        operation=operation,
        amount='Products.ProductKey -> Sales.ProductKey -> Sales.Amount',
        scratch=tmp_path,
    )
    assert actual == expected


@pytest.mark.xfail(strict=True, reason=NOT_A_KEY)
@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('extension', [False, True])
@pytest.mark.parametrize('operation', ['labels', 'materialize'])
def test_final_reverse_alternate_key_link_does_not_require_a_child(
    source, extension, operation, tmp_path
):
    actual, expected = final_reverse(
        source,
        extension=extension,
        alternate=True,
        operation=operation,
        amount='Sales.Amount',
        scratch=tmp_path,
    )
    assert actual == expected


def fixture(broken):
    bridge = broken.startswith('bridge')
    data = tables(bridge=bridge)
    data['Sales'] = data['Sales'][data['Sales'].ProductKey != 999].copy()
    links = LINKS
    if bridge:
        links = [
            LINKS[0],
            Relationship(
                'ProductCategories', 'ProductKey', 'Products', 'ProductKey'
            ),
            Relationship(
                'ProductCategories', 'CategoryKey', 'Categories', 'CategoryKey'
            ),
        ]
        if broken == 'bridge':
            data['ProductCategories'] = data['ProductCategories'][
                data['ProductCategories'].ProductKey != 4
            ]
        else:
            data['ProductCategories'] = pd.concat(
                [
                    data['ProductCategories'],
                    pd.DataFrame({'ProductKey': [4], 'CategoryKey': [999]}),
                ],
                ignore_index=True,
            )
    elif broken in {'sale', 'sale-null'}:
        at = data['Sales'].PurchasedAt == ANCHOR + pd.Timedelta(days=10)
        data['Sales']['ProductKey'] = data['Sales'].ProductKey.astype('Int64')
        data['Sales'].loc[at, 'ProductKey'] = (
            None if broken == 'sale-null' else 999
        )
    elif broken in {'product', 'product-null'}:
        data['Products']['CategoryKey'] = data['Products'].CategoryKey.astype(
            'Int64'
        )
        data['Products'].loc[
            data['Products'].ProductKey == 4, 'CategoryKey'
        ] = None if broken == 'product-null' else 999
    elif broken == 'duplicate':
        data['Products'] = pd.concat(
            [data['Products'], data['Products'].iloc[[0]]]
        )
    return data, links


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'broken',
    [
        'sale',
        'sale-null',
        'product',
        'product-null',
        'bridge',
        'bridge-extra',
        'duplicate',
    ],
)
def test_multi_hop_labels_refuse_incomplete_or_ambiguous_paths(
    source, broken, tmp_path
):
    data, links = fixture(broken)
    with pytest.raises(StructuredDataError) as raised:
        with described(
            source,
            data,
            tmp_path,
            links=links,
            check_keys=broken != 'duplicate',
        ) as schema:
            PredictiveQuery(query_for(broken), schema).labels(
                4, anchor_time=ANCHOR
            )
    assert raised.value.code == 'INVALID_REQUEST'
    assert any(
        word in str(raised.value).lower()
        for word in ('reach', 'unique', 'repeated')
    )


@pytest.mark.parametrize('source', SOURCES)
def test_materialization_checks_complete_targets_before_small_graph_samples(
    source, tmp_path
):
    data, links = fixture('bridge')
    with described(source, data, tmp_path, links=links) as schema:
        with pytest.raises(StructuredDataError, match='reach'):
            PredictiveQuery(BRIDGE_QUERY, schema).materialize(
                indices=[10],
                anchor_time=ANCHOR + pd.Timedelta(days=60),
                context_anchor_time=ANCHOR,
                num_context_samples=4,
                num_neighbors=[1, 1, 1],
            )


@pytest.mark.parametrize('source', SOURCES)
def test_outside_window_unlinked_sales_do_not_invalidate_totals(
    source, tmp_path
):
    data, links = fixture('valid')
    outside = (data['Sales'].PurchasedAt <= ANCHOR) | (
        data['Sales'].PurchasedAt > ANCHOR + pd.Timedelta(days=30)
    )
    data['Sales'].loc[outside, 'ProductKey'] = 999
    with described(source, data, tmp_path, links=links) as schema:
        labels = PredictiveQuery(QUERY, schema).labels(4, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        10: 39.0,
        20: 39.0,
        30: 52.0,
        40: 0.0,
    }


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('matches_filter', [False, True])
def test_target_where_does_not_waive_required_link_integrity(
    source, matches_filter, tmp_path
):
    data, links = fixture('sale')
    data['Sales']['Included'] = True
    data['Sales'].loc[data['Sales'].ProductKey == 999, 'Included'] = (
        matches_filter
    )
    text = QUERY.replace(
        'Sales.Amount,', 'Sales.Amount WHERE Sales.Included = TRUE,'
    )
    with described(source, data, tmp_path, links=links) as schema:
        with pytest.raises(StructuredDataError, match='reach'):
            PredictiveQuery(text, schema).labels(4, anchor_time=ANCHOR)


@pytest.mark.parametrize('source', SOURCES)
def test_single_hop_keeps_permissive_unlinked_fact_behavior(source, tmp_path):
    data, links = fixture('sale')
    with described(source, data, tmp_path, links=links) as schema:
        labels = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Products.ProductKey',
            schema,
        ).labels(4, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        1: 7.0,
        2: 14.0,
        3: 21.0,
        4: 28.0,
    }


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('value_table', ['Products', 'Categories'])
def test_missing_grouping_values_do_not_create_a_required_relationship(
    source, value_table, tmp_path
):
    data, links = fixture('valid')
    data[value_table]['Group'] = pd.Series(
        ['a', 'a', 'b', None]
        if value_table == 'Products'
        else ['a', 'b', None, 'c'],
        dtype='string',
    )
    amount = 'Sales.Amount'
    if value_table == 'Categories':
        amount = (
            'Products.CategoryKey -> Products.ProductKey -> '
            'Sales.ProductKey -> Sales.Amount'
        )
    with described(source, data, tmp_path, links=links) as schema:
        labels = PredictiveQuery(
            f'PREDICT SUM({amount}, 0, 30, days) FOR EACH {value_table}.Group',
            schema,
        ).labels(10, anchor_time=ANCHOR)
    expected = {'a': 39.0, 'b': 39.0}
    if value_table == 'Categories':
        expected['c'] = 0.0
    assert labels.set_index('ENTITY').TARGET.to_dict() == expected


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_multi_hop_entity_filter_does_not_inherit_target_integrity(
    source, tmp_path
):
    data, links = fixture('sale')
    data['Sales'].loc[data['Sales'].ProductKey == 999, 'PurchasedAt'] = (
        ANCHOR - pd.Timedelta(days=20)
    )
    data['Categories']['Score'] = [1.0, 2.0, 3.0, 4.0]
    with described(source, data, tmp_path, links=links) as schema:
        labels = PredictiveQuery(
            'PREDICT Categories.Score FOR EACH Categories.CategoryKey '
            'WHERE COUNT(Products.CategoryKey -> Products.ProductKey -> '
            'Sales.ProductKey -> Sales.*, -30, 0, days) > 0',
            schema,
        ).labels(4, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        10: 1.0,
        20: 2.0,
        30: 3.0,
    }


def test_target_path_validation_is_fresh_for_the_next_request():
    from customer_journeys import PartialPartnerSource
    from generated_sources import arrow
    from test_chain_aggregation_integrity import KEYS

    from sdm_client import Schema

    data, links = fixture('valid')
    source = PartialPartnerSource(
        {name: arrow(table) for name, table in data.items()}
    )
    schema = Schema.from_source(
        source,
        primary_keys=KEYS,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=links,
    )
    query = PredictiveQuery(QUERY, schema)
    assert len(query.labels(4, anchor_time=ANCHOR)) == 4
    changed = data['Products'].copy()
    changed.loc[changed.ProductKey == 4, 'CategoryKey'] = 999
    source.tables['Products'] = arrow(changed)
    with pytest.raises(StructuredDataError, match='reach'):
        query.labels(4, anchor_time=ANCHOR)


def test_target_operators_sharing_a_window_reuse_integrity_reads():
    from customer_journeys import PartialPartnerSource
    from generated_sources import arrow
    from test_chain_aggregation_integrity import KEYS

    from sdm_client import Schema
    from sdm_client.provider import Scan

    class Observed(PartialPartnerSource):
        validation_reads = 0

        def answer(self, request, expected):
            if (
                isinstance(request, Scan)
                and request.table.table == 'Sales'
                and set(request.columns) == {'ProductKey', 'PurchasedAt'}
                and request.limit == self.capabilities().fallback.max_rows + 1
            ):
                self.validation_reads += 1
            return super().answer(request, expected)

    data, links = fixture('valid')
    source = Observed({name: arrow(table) for name, table in data.items()})
    schema = Schema.from_source(
        source,
        primary_keys=KEYS,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=links,
    )
    source.validation_reads = 0
    path = 'Products.CategoryKey -> Products.ProductKey -> Sales.ProductKey'
    labels = PredictiveQuery(
        f'PREDICT SUM({path} -> Sales.Amount, 0, 30, days) > 0 '
        f'AND COUNT({path} -> Sales.*, 0, 30, days) > 0 '
        'FOR EACH Categories.CategoryKey',
        schema,
    ).labels(1000, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        10: True,
        20: True,
        30: True,
        40: False,
    }
    assert source.validation_reads == 1


@pytest.mark.xfail(strict=True, reason=SEVERAL_COLUMNS)
@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('broken_downstream', [False, True])
def test_permitted_composite_gaps_do_not_hide_required_downstream_gaps(
    source, broken_downstream, tmp_path
):
    from test_composite_unlinked import world
    from test_linked_dates import described as described_pairs

    data, options = world()
    data['Budget']['CategoryKey'] = [999 if broken_downstream else 10, 10, 20]
    data['Categories'] = pd.DataFrame({'CategoryKey': [10, 20, 30]})
    options['primary_keys']['Categories'] = 'CategoryKey'
    options['relationships'].append(
        Relationship('Budget', 'CategoryKey', 'Categories', 'CategoryKey')
    )
    with described_pairs(source, data, options, tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 30, days) '
            'FOR EACH Categories.CategoryKey',
            schema,
        )
        if broken_downstream:
            with pytest.raises(StructuredDataError, match='reach'):
                query.labels(30, anchor_time=ANCHOR)
        else:
            with pytest.warns(UserWarning, match='unmatched'):
                labels = query.labels(30, anchor_time=ANCHOR)
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                10: 30.0,
                20: 30.0,
                30: 0.0,
            }
