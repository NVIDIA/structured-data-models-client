# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An explicit date relationship controls answers, not the sampled graph."""

import pandas as pd
import pytest
from customer_journeys import ANCHOR, PREDICT_AT, SOURCES, purchases
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Dates.DateKey'


def dated_sales():
    sales = purchases()['Sales'].copy()
    sales['OrderDateKey'] = sales.CustomerKey
    sales['ShipDateKey'] = (sales.CustomerKey + 1) % 24
    sales.loc[0, 'OrderDateKey'] = 999
    sales.loc[1, 'ShipDateKey'] = pd.NA
    data = {
        'Sales': sales,
        'Dates': pd.DataFrame(
            {
                'DateKey': range(24),
                'Weekend': [int(i % 7 > 4) for i in range(24)],
            }
        ),
    }
    options = dict(
        primary_keys={'Sales': 'SaleKey', 'Dates': 'DateKey'},
        time_columns={'Sales': 'PurchasedAt'},
        relationships=[
            Relationship('Sales', column, 'Dates', 'DateKey')
            for column in ('OrderDateKey', 'ShipDateKey')
        ],
    )
    return data, options


@pytest.mark.parametrize('source', SOURCES)
def test_parallel_links_require_a_choice(source, tmp_path):
    data, options = dated_sales()
    with described(source, data, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError) as caught:
            PredictiveQuery(QUERY, schema).labels(100, anchor_time=ANCHOR)
    message = str(caught.value)
    assert 'via' in message
    assert 'Sales.OrderDateKey' in message and 'Sales.ShipDateKey' in message


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('column', ['OrderDateKey', 'ShipDateKey'])
def test_choice_controls_labels_and_filters_but_keeps_both_graph_links(
    source, column, tmp_path
):
    data, options = dated_sales()
    with described(source, data, options, tmp_path) as schema:
        for filtered in (False, True):
            text = QUERY.replace(
                'Sales.Amount,',
                'Sales.Amount WHERE Dates.Weekend = 1,'
                if filtered
                else 'Sales.Amount,',
            )
            query = PredictiveQuery(text, schema, via=[f'Sales.{column}'])
            labels = query.labels(100, anchor_time=ANCHOR)
            sales = data['Sales']
            sales = sales[
                (sales.PurchasedAt > ANCHOR)
                & (sales.PurchasedAt <= ANCHOR + pd.Timedelta(days=30))
            ]
            expected = (
                sales.groupby(column)
                .Amount.sum()
                .reindex(range(24), fill_value=0)
            )
            if filtered:
                expected *= data['Dates'].Weekend.to_numpy()
            actual = {
                entity: label
                for entity, _, label in labels.itertuples(index=False)
            }
            assert actual == expected.to_dict()
        request = PredictiveQuery(
            QUERY, schema, via=[f'Sales.{column}']
        ).materialize(
            indices=[23, 0, 12],
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=ANCHOR,
        )
    for payload in request.payloads:
        links = {
            (link.get('source_table'), tuple(link['source_columns']))
            for link in payload['schema']['relationships']
        }
        assert {
            ('Sales', ('OrderDateKey',)),
            ('Sales', ('ShipDateKey',)),
        } <= links


@pytest.mark.parametrize('source', SOURCES)
def test_schema_with_one_link_needs_no_query_choice(source, tmp_path):
    data, options = dated_sales()
    options['relationships'] = options['relationships'][:1]
    with described(source, data, options, tmp_path) as schema:
        ordinary = PredictiveQuery(QUERY, schema).labels(
            100, anchor_time=ANCHOR
        )
        explicit = PredictiveQuery(
            QUERY, schema, via=['Sales.OrderDateKey']
        ).labels(100, anchor_time=ANCHOR)
    pd.testing.assert_frame_equal(ordinary, explicit)


def test_a_choice_must_resolve_every_parallel_step(tmp_path):
    data, options = dated_sales()
    # This target has two required hops. Remove only sales the selected
    # OrderDateKey route never assigned to any date/region.
    data['Sales'] = data['Sales'][
        data['Sales'].OrderDateKey.isin(data['Dates'].DateKey)
    ].copy()
    data['Regions'] = pd.DataFrame({'RegionKey': [0, 1]})
    data['Dates']['RegionKey'] = data['Dates'].DateKey % 2
    data['Dates']['OtherRegionKey'] = (data['Dates'].DateKey + 1) % 2
    options['primary_keys']['Regions'] = 'RegionKey'
    options['relationships'] += [
        Relationship('Dates', column, 'Regions', 'RegionKey')
        for column in ('RegionKey', 'OtherRegionKey')
    ]
    with described('frames', data, options, tmp_path) as schema:
        text = QUERY.replace('Dates.DateKey', 'Regions.RegionKey')
        with pytest.raises(StructuredDataError, match='Dates.OtherRegionKey'):
            PredictiveQuery(text, schema, via=['Sales.OrderDateKey']).labels(
                100, anchor_time=ANCHOR
            )
        labels = PredictiveQuery(
            text, schema, via=['Sales.OrderDateKey', 'Dates.RegionKey']
        ).labels(100, anchor_time=ANCHOR)
    sales = data['Sales']
    sales = sales[
        (sales.PurchasedAt > ANCHOR)
        & (sales.PurchasedAt <= ANCHOR + pd.Timedelta(days=30))
    ]
    expected = sales.groupby(sales.OrderDateKey % 2).Amount.sum().to_dict()
    assert {
        entity: value for entity, _, value in labels.itertuples(index=False)
    } == expected


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_named_entity_link_also_controls_its_reverse_filter(source, tmp_path):
    data, options = dated_sales()
    # Details reach Dates through Sales. Unlinked date facts contributed to no
    # original date total; completeness failures are tested independently.
    data['Sales'] = data['Sales'][
        data['Sales'].OrderDateKey.isin(data['Dates'].DateKey)
    ].copy()
    data['Details'] = data['Sales'][
        ['SaleKey', 'Amount', 'PurchasedAt']
    ].rename(columns={'SaleKey': 'DetailKey'})
    data['Details']['SaleKey'] = data['Details'].DetailKey
    options['primary_keys']['Details'] = 'DetailKey'
    options['time_columns']['Details'] = 'PurchasedAt'
    options['relationships'].append(
        Relationship('Details', 'SaleKey', 'Sales', 'SaleKey')
    )
    with described(source, data, options, tmp_path) as schema:
        query = (
            'PREDICT SUM(Details.Amount, 0, 30, days) '
            'FOR EACH Sales.OrderDateKey WHERE Details.Amount > 10'
        )
        implicit = PredictiveQuery(query, schema, window_on='Details').labels(
            100, anchor_time=ANCHOR
        )
        explicit = PredictiveQuery(
            query, schema, window_on='Details', via=['Sales.OrderDateKey']
        ).labels(100, anchor_time=ANCHOR)
    pd.testing.assert_frame_equal(implicit, explicit)
    assert implicit.set_index('ENTITY').TARGET.to_dict() == {
        i: 13.0 * (i + 1) for i in range(2, 24)
    }


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_named_self_link_filters_the_reporting_employees(source, tmp_path):
    from test_ambiguous_links import ANCHOR as anchor
    from test_ambiguous_links import SELF_LINKS, employees, events

    data = {'employees': employees(), 'events': events()}
    options = dict(
        primary_keys={'employees': 'employee_id', 'events': 'event_id'},
        time_columns={'events': 'at'},
        relationships=SELF_LINKS,
    )
    with described(source, data, options, tmp_path) as schema:
        labels = PredictiveQuery(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH employees.manager_id '
            'WHERE events.employee_id > 3',
            schema,
        ).labels(100, anchor_time=anchor)
    rows = data['events'].merge(data['employees'], on='employee_id')
    eligible = set(
        rows.loc[
            (rows['at'] <= anchor) & (rows.employee_id > 3), 'manager_id'
        ].dropna()
    )
    future = rows[
        (rows['at'] > anchor) & (rows['at'] <= anchor + pd.Timedelta(days=30))
    ]
    expected = (
        future.groupby('manager_id')
        .size()
        .reindex(sorted(eligible), fill_value=0)
    )
    assert labels.set_index('ENTITY').TARGET.to_dict() == expected.to_dict()
