# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, read-only observations from an existing schema."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
import pyarrow as pa

from sdm_client._rust.host_providers import _reader, read_request
from sdm_client.errors import StructuredDataError
from sdm_client.provider import (
    Compare,
    CompareOp,
    FilterKind,
    OptionalRequest,
    Scan,
    Value,
)
from sdm_client.schema import Schema, SourceTable, Table

_PREVIEW = 256
_SEARCH = 4096
_BYTES = 256 * 1024


def _read(
    schema: Schema, table: SourceTable, column: str, equals: str | None
) -> list[Any]:
    source = schema.source
    facts = table.columns[column]._source
    if (
        source is None
        or facts is None
        or bool(getattr(table, '_calculated_columns', ()))
    ):
        raise ValueError('Cannot preview this derived column.')
    caps = source.capabilities()
    limit = _PREVIEW if equals is None else _SEARCH
    budget = _BYTES
    if caps.fallback:
        limit = min(limit, caps.fallback.max_rows)
        budget = min(budget, caps.fallback.max_bytes)
    # Preserve catalog names, projections and row restrictions from discovery.
    relation = facts.relation
    if relation['source'][-1] != table.source_name:
        raise ValueError('Refresh source metadata before exploring.')
    preview = equals is None and OptionalRequest.PREVIEW in caps.optional
    request = read_request(
        {
            'request': 'preview' if preview else 'scan',
            'table': relation,
            'columns': [column],
            'limit': limit,
            'filters': [],
        },
        {},
    )
    if (
        equals is not None
        and facts.dtype == 'string'
        and FilterKind.COMPARE in caps.filters
        and isinstance(request, Scan)
    ):
        condition = Compare(column, CompareOp.EQ, Value(equals, pa.string()))
        request = Scan(request.table, request.columns, (condition,), limit)
    values: list[Any] = []
    with _reader(source.answer(request, None)) as reader:
        if reader.schema.names != [column]:
            raise ValueError('Mismatched column.')
        for batch in reader:
            batch = batch.slice(0, limit - len(values))
            budget -= batch.nbytes
            if budget < 0:
                raise ValueError('Preview too large.')
            values.extend(batch.column(0).to_pylist())
            if len(values) >= limit:
                break
    return values


def explore(
    schema: Schema, table: str, column: str, *, equals: str | None = None
) -> dict[str, Any]:
    """Preview one column. Values come from a sample, never proof of absence."""
    if table not in schema.tables or column not in schema[table]:
        raise StructuredDataError('Unknown column', code='INVALID_REQUEST')
    selected = schema[table]
    try:
        if isinstance(selected, Table):
            limit = _PREVIEW if equals is None else _SEARCH
            sample = selected.data[column].iloc[:limit]
            if sample.memory_usage(index=False, deep=True) > _BYTES:
                raise ValueError('Preview too large.')
            rows = sample.tolist()
        else:
            rows = _read(schema, selected, column, equals)
        # A provider can return a superset even when it accepts the predicate.
        counts = Counter(
            str(v)
            for v in rows
            if not pd.isna(v)
            and (equals is None or str(v) == equals)
            and len(str(v)) <= 100
        )
        top = sorted(counts, key=lambda v: (-counts[v], v))[:20]
        return {
            'column': f'{table}.{column}',
            'rows_read': len(rows),
            'values': top,
            'counts': [counts[v] for v in top],
            'sample': True,
        }
    except Exception:
        raise StructuredDataError(
            'Column preview unavailable', code='PROVIDER_ERROR'
        ) from None
