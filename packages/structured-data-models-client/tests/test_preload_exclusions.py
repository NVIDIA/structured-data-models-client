# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A column omitted from source configuration never enters a row request."""

from contextlib import contextmanager

import pytest
from customer_journeys import ANCHOR, SUM, described, purchases
from generated_sources import arrow, opened
from test_source_streaming import BatchedSource

from sdm_client import (
    PredictiveQuery,
    Schema,
    Source,
    SourceTable,
    StructuredDataError,
)


@contextmanager
def configured(route, tmp_path):
    data = purchases()
    data.pop('CustomerDetails')
    data.pop('Products')
    with described('frames', data, tmp_path) as clean:
        tables = {
            name: SourceTable(
                name,
                name,
                dict(table.columns),
                primary_key=table.primary_key,
                time_column=table.time_column,
            )
            for name, table in clean.tables.items()
        }
        relationships = list(clean.relationships)
    for table in data.values():
        table['Attachment'] = [b'not a model feature'] * len(table)
    with opened(
        'sqlite' if route == 'native' else 'custom', data, tmp_path
    ) as base:
        if route != 'native':
            base = BatchedSource(
                {name: arrow(table) for name, table in data.items()},
                partial=route == 'partial',
                shuffled=True,
                extra=True,
                max_bytes=2**25,
            )

        class Recording(Source):
            def __init__(self):
                self.asked = []

            def capabilities(self):
                return base.capabilities()

            def answer(self, request, expected):
                self.asked.append(request)
                return base.answer(request, expected)

        source = Recording()
        yield Schema(tables, relationships, source=source), source


@pytest.mark.parametrize('route', ['native', 'scan', 'partial'])
def test_preload_exclusion_is_absent_from_every_source_projection(
    route, tmp_path
):
    with configured(route, tmp_path) as (schema, source):
        request = PredictiveQuery(
            SUM + 'Customers.CustomerKey', schema
        ).materialize(
            indices=[0, 1],
            anchor_time=ANCHOR,
            num_context_samples=12,
        )
        projected = [r for r in source.asked if hasattr(r, 'columns')]
        assert projected
        for read in projected:
            assert 'Attachment' not in [
                getattr(c, 'column', c) for c in read.columns
            ]
        kinds = {r.name for r in projected}
        required = {'lookup', 'neighbors'} if route == 'native' else {'scan'}
        assert required <= kinds
        if route == 'partial':
            assert 'preview' in kinds
        for payload in request.payloads:
            for half in ['context', 'predict']:
                for table in payload[half]['related_tables'].values():
                    assert 'Attachment' not in table['columns']


@pytest.mark.parametrize(
    'table,column',
    [
        ('Customers', 'CustomerKey'),
        ('Sales', 'PurchasedAt'),
        ('Sales', 'CustomerKey'),
    ],
)
@pytest.mark.parametrize('route', ['native', 'partial'])
def test_required_structure_columns_cannot_be_excluded(
    route, table, column, tmp_path
):
    with configured(route, tmp_path) as (schema, _):
        with pytest.raises(StructuredDataError, match=column):
            del schema[table][column]
            PredictiveQuery(SUM + 'Customers.CustomerKey', schema).labels(
                100, anchor_time=ANCHOR
            )


@pytest.mark.parametrize('suffix', ['', " WHERE Customers.Preference = 'a'"])
@pytest.mark.parametrize('route', ['native', 'partial'])
def test_excluded_target_or_filter_is_refused_by_name(route, suffix, tmp_path):
    with configured(route, tmp_path) as (schema, _):
        table, column = (
            ('Customers', 'Preference') if suffix else ('Sales', 'Amount')
        )
        del schema[table][column]
        with pytest.raises(StructuredDataError, match=column):
            PredictiveQuery(
                SUM + 'Customers.CustomerKey' + suffix, schema
            ).labels(100, anchor_time=ANCHOR)
