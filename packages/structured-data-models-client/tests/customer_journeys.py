# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic customer purchases shared by local and opt-in live journeys."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from generated_sources import PartnerLikeSource, arrow, opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.provider import OptionalRequest, Preview, TimeBounds

ANCHOR = pd.Timestamp('2024-03-01')
PREDICT_AT = ANCHOR + pd.Timedelta(days=60)
SOURCES = [
    'frames',
    'duckdb',
    'sqlite',
    'postgres',
    'custom',
    'partner',
    'partial',
]
SUM = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH '
LAST = (
    'PREDICT LAST(Sales.ProductKey, 0, 30, days) FOR EACH Customers.CustomerKey'
)


class PartialPartnerSource(PartnerLikeSource):
    """A non-SQL source answers previews and MIN/MAX of time itself.

    Counts, lookups and graph sampling still require scan fallback, whose
    shuffled batches deliberately over-return the requested filters.
    """

    def __init__(self, tables):
        super().__init__(tables)
        self.asked = []

    def capabilities(self):
        return replace(
            super().capabilities(),
            optional=frozenset(
                {OptionalRequest.PREVIEW, OptionalRequest.TIME_BOUNDS}
            ),
        )

    def answer(self, request, expected):
        self.asked.append(request.name)
        if isinstance(request, Preview):
            return (
                self.tables[request.table.table]
                .select(request.columns)
                .slice(0, request.limit)
            )
        if isinstance(request, TimeBounds):
            columns = [
                self.tables[c.table.table][c.column] for c in request.columns
            ]
            bounds = [pc.min_max(column).as_py() for column in columns]
            return pa.table(
                {
                    'table_index': pa.array(
                        range(len(bounds)), type=pa.int32()
                    ),
                    'min_date': pa.array(
                        [b['min'] for b in bounds], type=columns[0].type
                    ),
                    'max_date': pa.array(
                        [b['max'] for b in bounds], type=columns[0].type
                    ),
                }
            )
        return super().answer(request, expected)


def purchases():
    """Repeated purchases and three stable preferences, with a future holdout.

    Each 30-day period has two separate purchases on day 10; collapsing
    either the customer values or identical purchases loses their amount.
    """
    rows = [
        (customer, [101, 202, 303][customer % 3], (customer + 1) * amount, day)
        for customer in range(24)
        for period in (-90, -60, -30, 0, 30, 60)
        for offset, amount in ((1, 2.0), (10, 3.0), (10, 3.0), (30, 5.0))
        for day in [period + offset]
    ]
    # Missing customer values are never entities, even with large amounts.
    rows += [(None, 101, 9999.0, -80), (None, 101, 9999.0, 10)]
    sales = pd.DataFrame(
        rows, columns=['CustomerKey', 'ProductKey', 'Amount', 'day']
    )
    sales['CustomerKey'] = sales['CustomerKey'].astype('Int64')
    sales['PurchasedAt'] = ANCHOR + pd.to_timedelta(sales.pop('day'), unit='D')
    sales.insert(0, 'SaleKey', range(len(sales)))
    return {
        'Customers': pd.DataFrame(
            {
                'CustomerKey': range(24),
                'Preference': ['a', 'b', 'c'] * 8,
            }
        ),
        'CustomerDetails': pd.DataFrame(
            {
                'CustomerKey': range(23),
                'Tier': ['gold', 'silver'] * 11 + ['gold'],
            }
        ),
        'Products': pd.DataFrame(
            {'ProductKey': [101, 202, 303], 'Kind': ['a', 'b', 'c']}
        ),
        'Sales': sales,
    }


@contextmanager
def described(
    source, tables, scratch, *, timestamp_formats=None, expect_time_bounds=True
):
    keys = {
        name: 'SaleKey'
        if name == 'Sales'
        else ('ProductKey' if name == 'Products' else 'CustomerKey')
        for name in tables
    }
    links = []
    if 'Customers' in tables:
        links.append(
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        )
    if 'CustomerDetails' in tables:
        links.append(
            Relationship(
                'CustomerDetails', 'CustomerKey', 'Customers', 'CustomerKey'
            )
        )
    if 'Products' in tables:
        links.append(
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey')
        )
    options = dict(
        primary_keys=keys,
        time_columns={'Sales': 'PurchasedAt'},
        relationships=links,
        timestamp_formats=timestamp_formats,
    )
    if source == 'partial':
        db = PartialPartnerSource(
            {name: arrow(table) for name, table in tables.items()}
        )
        yield Schema.from_source(db, **options)
        required = {'preview', 'scan'}
        if not timestamp_formats and expect_time_bounds:
            required.add('time_bounds')
        assert required <= set(db.asked), db.asked
        assert set(db.asked) <= {
            'describe',
            'scan',
            'preview',
            'time_bounds',
        }, db.asked
        return
    with opened(source, tables, scratch) as db:
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


def materialized(query, schema, indices):
    return PredictiveQuery(query, schema).materialize(
        model=KumoRelational(),
        indices=indices,
        anchor_time=PREDICT_AT,
        context_anchor_time=ANCHOR,
        num_context_samples=48,
    )


def frame(table):
    return pd.DataFrame(table['rows'], columns=table['columns'])


def assert_past_only(request):
    """Every sampled sale belongs to its instance's history, never its label."""
    seen = 0
    for payload in request.payloads:
        for part in ('context', 'predict'):
            instance = frame(payload[part]['instance_table']).set_index(
                'instance_id'
            )
            sales = frame(payload[part]['related_tables']['Sales'])
            keys = payload['schema']['related_tables']['Sales']['primary_key']
            assert not sales.duplicated(keys).any()
            for instance_id, at in zip(
                sales.instance_id, sales.PurchasedAt, strict=True
            ):
                anchor = instance.loc[instance_id, '__kumo_anchor_time']
                assert pd.Timestamp(at) <= pd.Timestamp(anchor), (
                    part,
                    at,
                    anchor,
                )
                seen += 1
            if part == 'predict':
                assert 'TARGET' not in instance or instance.TARGET.isna().all()
    assert seen
