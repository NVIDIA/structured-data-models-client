# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""The schema as the core reads it: plain data, written from the schema as
it stands (the structure design's fix A).

:func:`held_schema` writes the contract's ``HeldSchema`` that
``edit_schema`` and ``materialize`` take: each table by the name the schema
holds it under, its source's name of the table, its columns' data types,
meanings and what each meant before the schema joined on it, with what the
source said of each column it was asked of (``Column._source``), its key,
time columns and repeated keys, and the links. Nothing the core answered
earlier is merged in: a schema built by hand, unpickled, copied or
described on the old route is written as it stands, and the core reads
from the source the facts of a column that carries none.

``validate_query`` takes the same ``HeldSchema``: the core builds the
query's graph of tables, keys and links from it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sdm_client._rust import codec

if TYPE_CHECKING:
    from sdm_client.schema import Schema


def held_schema(schema: Schema) -> dict[str, Any]:
    r"""``schema`` as the contract's ``HeldSchema``."""
    from sdm_client.schema import _as_key_tuple

    tables = []
    for name, table in schema.tables.items():
        key = table.primary_key
        columns = []
        for column_name, column in table.columns.items():
            written: dict[str, Any] = {
                'name': column_name,
                'dtype': column.dtype,
                'stype': str(column.stype),
                'stype_before_key': (
                    None
                    if column._stype_before_key is None
                    else str(column._stype_before_key)
                ),
            }
            if column.timestamp_format is not None:
                written['timestamp_format'] = column.timestamp_format
            if column._source is not None:
                written['source'] = column._source.to_contract()
            columns.append(written)
        held: dict[str, Any] = {
            'name': name,
            'source': codec.relation(getattr(table, 'source_name', name)),
            'columns': columns,
            'primary_key': [] if key is None else list(_as_key_tuple(key)),
            'time_column': table.time_column,
            'end_time_column': getattr(table, 'end_time_column', None),
            'calculated_columns': [
                dict(c) for c in getattr(table, '_calculated_columns', ())
            ],
        }
        later = getattr(table, 'later_time_columns', ())
        if later:
            # Sent back every time, or the core drops them.
            held['later_time_columns'] = list(later)
        unique = getattr(table, 'unique_columns', ())
        if unique:
            # Sent back every time, as the later time columns are.
            held['unique_columns'] = list(unique)
        repeated = getattr(table, 'duplicate_keys', None)
        if repeated is not None:
            held['duplicate_keys'] = codec.integer('u64', int(repeated))
        undated = getattr(table, '_null_time_rows', None)
        if undated is not None:
            held['null_time_rows'] = codec.integer('u64', int(undated))
        tables.append(held)
    return {
        'tables': tables,
        'links': _links(schema),
        'inference': getattr(schema, '_inference', None),
    }


def _links(schema: Schema) -> list[list[dict[str, str]]]:
    from sdm_client.schema import links_of

    return links_of(schema)
