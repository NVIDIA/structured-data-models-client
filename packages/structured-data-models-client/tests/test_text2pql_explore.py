# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only scalar values from the requested column may reach a preview."""

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import PartialPartnerSource

from sdm_client import Schema, StructuredDataError
from sdm_client._explore import explore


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
