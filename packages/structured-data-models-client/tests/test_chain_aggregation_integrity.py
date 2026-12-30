# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full category totals survive graph sampling and repeated bridge links.

These tests use the supplied product mappings at every anchor; no mapping
history can be inferred from a current snapshot. Custom Sources exercise
scan fallback, partial capabilities, shuffled batches and extra filter rows.
"""

from contextlib import contextmanager
from dataclasses import replace

import pandas as pd
import pytest
from customer_journeys import ANCHOR, SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import (
    Fallback,
    NotNull,
    OptionalRequest,
    SampleEntities,
)

#: Category totals along `LINKS`, the written path from a category to its
#: products' sales.
QUERY = (
    'PREDICT SUM(Products.CategoryKey -> Products.ProductKey -> '
    'Sales.ProductKey -> Sales.Amount, 0, 30, days) '
    'FOR EACH Categories.CategoryKey'
)
#: The same totals through the product-category bridge.
BRIDGE_QUERY = (
    'PREDICT SUM(ProductCategories.CategoryKey -> ProductCategories.ProductKey '
    '-> Products.ProductKey -> Sales.ProductKey -> Sales.Amount, 0, 30, days) '
    'FOR EACH Categories.CategoryKey'
)
KEYS = {
    'Categories': 'CategoryKey',
    'Products': 'ProductKey',
    'Sales': 'SaleKey',
}
LINKS = [
    Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
    Relationship('Products', 'CategoryKey', 'Categories', 'CategoryKey'),
]
BRIDGE_LINKS = [
    LINKS[0],
    Relationship('ProductCategories', 'ProductKey', 'Products', 'ProductKey'),
    Relationship(
        'ProductCategories', 'CategoryKey', 'Categories', 'CategoryKey'
    ),
]


def tables(*, bridge=False, amount_type='float64'):
    # Every product contributes (2 + 3 + 3 + 5) * its key in each window.
    # The equal purchases on day 10 are distinct sales and both must count.
    rows = [
        (product, amount * product, period + day)
        for product in (1, 2, 3, 4)
        for period in (-60, -30, 0, 30, 60)
        for day, amount in ((1, 2), (10, 3), (10, 3), (30, 5))
    ]
    # A source may return an unreachable sale outside every requested window.
    # It must not invalidate these totals or become another category's label.
    rows += [(999, 99999, 1000)]
    sales = pd.DataFrame(rows, columns=['ProductKey', 'Amount', 'day'])
    sales.insert(0, 'SaleKey', range(len(sales)))
    sales['Amount'] = sales.Amount.astype(amount_type)
    sales['PurchasedAt'] = ANCHOR + pd.to_timedelta(sales.pop('day'), unit='D')
    data = {
        'Categories': pd.DataFrame({'CategoryKey': [10, 20, 30, 40]}),
        'Products': pd.DataFrame(
            {'ProductKey': [1, 2, 3, 4], 'CategoryKey': [10, 10, 20, 30]}
        ),
        'Sales': sales,
    }
    if bridge:
        data['Products'] = data['Products'].drop(columns='CategoryKey')
        data['ProductCategories'] = pd.DataFrame(
            # Product 1 is repeated; product 2 belongs to two categories.
            [(1, 10), (1, 10), (2, 10), (2, 20), (3, 20), (4, 30)],
            columns=['ProductKey', 'CategoryKey'],
        )
    return data


@contextmanager
def described(source, data, scratch, *, links=None, check_keys=True):
    options = dict(
        primary_keys=KEYS,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=links or LINKS,
    )
    if source == 'partial':
        db = PartialPartnerSource({n: arrow(f) for n, f in data.items()})
        yield Schema.from_source(db, check_keys=check_keys, **options)
        assert {'preview', 'time_bounds', 'scan'} <= set(db.asked)
        return
    with opened(source, data, scratch) as db:
        yield (
            Schema.from_data(data, **options)
            if db is None
            else Schema.from_source(db, check_keys=check_keys, **options)
        )


def materialized(schema, neighbors, query=QUERY):
    return PredictiveQuery(query, schema).materialize(
        model=KumoRelational(),
        indices=[10, 20],
        anchor_time=ANCHOR + pd.Timedelta(days=60),
        context_anchor_time=ANCHOR,
        num_context_samples=4,
        num_neighbors=neighbors,
    )


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('bridge', [False, True], ids=['chain', 'bridge'])
@pytest.mark.parametrize('amount_type', ['int64', 'float64'])
def test_complete_totals_ignore_feature_limits_and_duplicate_links(
    source, bridge, amount_type, tmp_path
):
    links = BRIDGE_LINKS if bridge else LINKS
    # Hand totals: each sale once per category, including both equal sales.
    want = {10: 39.0, 20: 65.0 if bridge else 39.0, 30: 52.0, 40: 0.0}
    sampled = []
    with described(
        source,
        tables(bridge=bridge, amount_type=amount_type),
        tmp_path,
        links=links,
    ) as schema:
        for limit in (1, 32):
            request = materialized(
                schema,
                [limit] * (3 if bridge else 2),
                BRIDGE_QUERY if bridge else QUERY,
            )
            context = request.payloads[0]['context']
            labels = frame(context['instance_table'])
            assert (
                labels.set_index('__kumo_entity_ref_0').TARGET.to_dict() == want
            )
            sampled.append(len(context['related_tables']['Sales']['rows']))
    assert sampled[0] < sampled[1], sampled


@pytest.mark.parametrize('source', SOURCES)
def test_past_anchors_use_supplied_product_mappings(source, tmp_path):
    data = tables()
    # Reclassifying product 1 moves its historical sales too: no effective
    # date or mapping history was supplied to retain the old assignment.
    data['Products'].loc[data['Products'].ProductKey == 1, 'CategoryKey'] = 30
    with described(source, data, tmp_path) as schema:
        for anchor in (ANCHOR - pd.Timedelta(days=30), ANCHOR):
            labels = PredictiveQuery(QUERY, schema).labels(
                4, anchor_time=anchor
            )
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                10: 26.0,
                20: 39.0,
                30: 65.0,
                40: 0.0,
            }


def test_paged_parent_lookup_keeps_one_type_across_pages():
    from test_groups_across_tables import FullSource

    reads = []

    class Source(FullSource):
        def capabilities(self):
            # Read dates from a scan, then look up the same keys in small pages.
            caps = super().capabilities()
            return replace(
                caps, optional=caps.optional - {OptionalRequest.TIME_BOUNDS}
            )

        def lookup(self, request):
            rows = super().lookup(request)
            if request.table.table != 'Products':
                return rows
            reads.append(rows.num_rows)
            name = 'ProductKey'
            rows = rows.set_column(
                rows.column_names.index(name), name, rows[name].cast('int8')
            )
            return rows.to_reader(max_chunksize=1)

    data = tables(bridge=True)
    data['Products'] = pd.DataFrame(
        {
            'ProductKey': [*range(1, 601), 1],
            'Introduced': ANCHOR - pd.Timedelta(days=3),
        }
    )
    schema = Schema.from_source(
        Source(data),
        primary_keys=KEYS,
        time_columns={'Sales': 'PurchasedAt', 'Products': 'Introduced'},
        relationships=BRIDGE_LINKS,
    )
    context = materialized(schema, [2], BRIDGE_QUERY).payloads[0]['context']
    assert max(reads) > 1
    assert sorted(frame(context['instance_table']).TARGET) == [0, 39, 52, 65]


@pytest.mark.parametrize('budget', ['rows', 'bytes'])
def test_a_bounded_chain_read_refuses_partial_totals(budget):
    class Limited(PartialPartnerSource):
        def capabilities(self):
            capabilities = super().capabilities()
            return replace(
                capabilities,
                optional=capabilities.optional
                | {OptionalRequest.SAMPLE_ENTITIES},
                fallback=Fallback(
                    max_rows=50 if budget == 'rows' else 10_000,
                    max_bytes=2**20 if budget == 'rows' else 512,
                ),
            )

        def answer(self, request, expected):
            if isinstance(request, SampleEntities):
                # Reach the bounded chain read independently of the fallback
                # sampler's working memory: this request asks every category.
                assert request.table.table == 'Categories'
                categories = self.tables['Categories']
                assert request.n >= categories.num_rows
                assert all(
                    isinstance(f, NotNull) and f.column == 'CategoryKey'
                    for f in request.filters
                )
                self.asked.append(request.name)
                return categories.select(request.columns)
            return super().answer(request, expected)

    source = Limited({name: arrow(table) for name, table in tables().items()})
    schema = Schema.from_source(
        source,
        primary_keys=KEYS,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=LINKS,
        check_keys=False,
    )
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(QUERY, schema).labels(4, anchor_time=ANCHOR)
    # The run stops at its first bounded read, before any total: the
    # parents' key counts, or where they fit, the chain's neighbors. A count
    # of a link's unlinked rows past the limit is said uncounted, not a stop.
    assert error.value.code == 'UNSUPPORTED_REQUEST'
    assert error.value.details['rule'] == 'fallback_limit'
    assert error.value.details['request'] == (
        'neighbors' if budget == 'rows' else 'key_counts'
    )
    assert error.value.details['limit'] == f'max_{budget}'
