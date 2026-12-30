# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only scalar values from the requested column may reach a preview."""

from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import PartialPartnerSource

from sdm_client import DatabricksSource, Schema, StructuredDataError
from sdm_client._explore import explore
from sdm_client.provider import SemanticModel


@pytest.mark.parametrize('equals', [None, '2'])
def test_metric_view_lookup_never_reads_the_unfiltered_base_table(equals):
    from test_a_metric_view_filter_holds import _VIEW, _Warehouse

    warehouse = _Warehouse(_VIEW.partition('measures:')[0])
    source = DatabricksSource(warehouse, catalog='cat', schema='sch')
    schema = Schema.from_source(source.semantic_model('sales_mv'))
    warehouse.statements.clear()
    warehouse.definition = warehouse.definition.replace('VALID', 'VOID')
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'order_lines', 'quantity', equals=equals)
    assert not warehouse.statements


def test_lookup_checks_the_current_source_model_before_scanning():
    class ChangingSource(PartialPartnerSource):
        model = None

        def capabilities(self):
            return replace(super().capabilities(), semantic_model=self.model)

    source = ChangingSource(
        {'orders': pa.table({'id': [1, 2], 'item': ['x', 'y']})}
    )
    schema = Schema.from_source(source, primary_keys={'orders': 'id'})
    assert explore(schema, 'orders', 'item')['values'] == ['x', 'y']
    source.asked.clear()
    source.model = SemanticModel('restricted')
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'orders', 'item', equals='x')
    assert not source.asked


@pytest.mark.parametrize('equals', [None, 'private'])
def test_reader_cannot_switch_columns_mid_sample(monkeypatch, equals):
    data = pa.table({'id': [1, 2], 'item': ['x', 'y']})
    source = PartialPartnerSource({'orders': data})
    schema = Schema.from_source(source, primary_keys={'orders': 'id'})
    first = pa.RecordBatch.from_pydict({'item': ['x']})
    wrong = pa.RecordBatch.from_pydict({'note': ['private']})
    reader = pa.RecordBatchReader.from_batches(first.schema, [first, wrong])
    monkeypatch.setattr(source, 'answer', lambda request, expected: reader)
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'orders', 'item', equals=equals)


@pytest.mark.parametrize('backend', ['frames', 'partial'])
def test_changed_column_cannot_expose_nested_fields(backend):
    data = pd.DataFrame({'id': [1, 2], 'item': ['x', 'y']})
    nested = [{'note': 'private'}, None]
    if backend == 'frames':
        schema = Schema.from_data({'orders': data})
        schema['orders'].data['item'] = nested
    else:
        source = PartialPartnerSource({'orders': pa.table(data)})
        schema = Schema.from_source(source, primary_keys={'orders': 'id'})
        source.tables['orders'] = pa.table({'id': [1, 2], 'item': nested})
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'orders', 'item')


@pytest.mark.parametrize('backend', ['frames', 'partial'])
def test_decoded_text_must_fit_the_sample_budget(backend):
    # Each batch and the combined dictionary buffers fit. The decoded text
    # exceeds the budget only after the second batch.
    batch = pa.array(['x' * 1025] * 128).dictionary_encode()
    data = pa.chunked_array([batch, batch])
    if backend == 'frames':
        frame = pd.DataFrame({'id': range(256), 'item': 'x'})
        schema = Schema.from_data(
            {'orders': frame}, primary_keys={'orders': 'id'}
        )
        schema['orders'].data['item'] = pd.Series(
            data, dtype=pd.ArrowDtype(data.type)
        )
    else:
        source = PartialPartnerSource(
            {'orders': pa.table({'id': [1, 2], 'item': ['x', 'y']})}
        )
        schema = Schema.from_source(source, primary_keys={'orders': 'id'})
        source.tables['orders'] = pa.table({'item': data})
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'orders', 'item')


@pytest.mark.parametrize('late', [False, True])
def test_source_cannot_expose_rows_tagged_after_description(monkeypatch, late):
    source = PartialPartnerSource(
        {'orders': pa.table({'id': [1, 2], 'item': ['x', 'y']})}
    )
    schema = Schema.from_source(source, primary_keys={'orders': 'id'})
    first = pa.RecordBatch.from_pydict({'item': ['x']})
    marked = pa.schema(
        [pa.field('item', pa.string(), metadata={'sdm_sensitivity': 'secret'})]
    )
    last = pa.RecordBatch.from_pydict({'item': ['private']}, schema=marked)
    batches = [first, last] if late else [last]
    reader = pa.RecordBatchReader.from_batches(batches[0].schema, batches)
    monkeypatch.setattr(source, 'answer', lambda request, expected: reader)
    with pytest.raises(StructuredDataError, match='Column preview unavailable'):
        explore(schema, 'orders', 'item')
