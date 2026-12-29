# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, read-only observations from an existing schema."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import pandas as pd
import pyarrow as pa

from sdm_client._rust.host_providers import _reader, read_request
from sdm_client._rust.inputs import reviewed_roles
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
from sdm_client.wire.dtypes import _arrow_holds_only_scalars, is_container

_PREVIEW = 256
_SEARCH = 4096
_BYTES = 256 * 1024


def _extend(rows: list[Any], values: Iterable[Any], budget: int) -> int:
    """Check decoded text incrementally. Encoded buffers can be far smaller."""
    for value in values:
        if is_container(value):
            raise ValueError('Expected scalar values.')
        if isinstance(value, str):
            budget -= len(value.encode())
            if budget < 0:
                raise ValueError('Preview too large.')
        rows.append(value)
    return budget


def _read(
    schema: Schema,
    table: SourceTable,
    column: str,
    equals: str | None,
    *,
    approved: bool,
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
    # Semantic models retain logical table names in the schema. Only the
    # engine resolves their current projections and mandatory row filters.
    if caps.semantic_model is not None:
        raise ValueError('Cannot preview a semantic model directly.')
    limit = _PREVIEW if equals is None else _SEARCH
    budget = _BYTES
    if caps.fallback:
        limit = min(limit, caps.fallback.max_rows)
        budget = min(budget, caps.fallback.max_bytes)
    text_budget = budget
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
        field = reader.schema.field(0)
        tag = (field.metadata or {}).get(b'sdm_sensitivity')
        if tag is not None and not (tag == b'personal' and approved):
            raise ValueError('Column preview denied.')
        if not _arrow_holds_only_scalars(field.type):
            raise ValueError('Expected scalar values.')
        for batch in reader:
            # A custom reader can yield batches that differ from its schema.
            if not batch.schema.equals(reader.schema, check_metadata=True):
                raise ValueError('Mismatched column.')
            batch = batch.slice(0, limit - len(values))
            budget -= batch.nbytes
            if budget < 0:
                raise ValueError('Preview too large.')
            text_budget = _extend(
                values,
                (scalar.as_py() for scalar in batch.column(0)),
                text_budget,
            )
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
        role = reviewed_roles(schema).get(table, {}).get(column)
        if role == 'key':
            raise ValueError('Keys are for matching only.')
        if isinstance(selected, Table):
            labels = selected.data.attrs.get('sdm_sensitivity', {})
        elif schema.source is not None:
            labels = schema.source.column_sensitivity().get(
                selected.source_name, {}
            )
        else:
            raise ValueError('Missing source.')
        if 'secret' in labels.values() or (
            column in labels and role != 'feature'
        ):
            raise ValueError('Column preview denied.')
        if isinstance(selected, Table):
            limit = _PREVIEW if equals is None else _SEARCH
            sample = selected.data[column].iloc[:limit]
            if sample.memory_usage(index=False, deep=True) > _BYTES:
                raise ValueError('Preview too large.')
            rows: list[Any] = []
            _extend(rows, sample, _BYTES)
        else:
            rows = _read(
                schema, selected, column, equals, approved=role == 'feature'
            )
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
