# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frame schema composition using shared Rust schema policy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sdm_client._rust import (
    codec,
    direct,
    direct_admission,
    direct_schema,
    spec,
)


def key_count(frame: Any, names: Sequence[str]) -> dict[str, Any]:
    """The count of a frame's key the core decides its uniqueness by: its
    rows, those missing a part, its distinct values, and the first value
    repeated, as the contract's scalars in the key's order, which a refusal
    shows."""
    from sdm_client.schema import _key_quality

    quality = _key_quality(frame, names)
    return {
        'rows': len(frame),
        'missing': quality.nulls,
        'missing_columns': [
            column for column in names if bool(frame[column].isna().any())
        ],
        'distinct': len(frame) - quality.nulls - quality.duplicates,
        'example': _example(frame, names, quality.example),
    }


def _example(frame: Any, names: Sequence[str], example: Any) -> Any:
    """A repeated key value as the contract's scalars, each typed as its
    column is read; none where no value repeats."""
    if example is None:
        return None
    import pyarrow as pa

    from sdm_client import provider
    from sdm_client._rust.host_providers import write_value

    parts = example if len(names) > 1 else (example,)
    written = []
    try:
        for name, part in zip(names, parts, strict=True):
            kind = pa.Array.from_pandas(frame[name].dropna().iloc[:1]).type
            # pandas' strings convert as Arrow's large text; a value of
            # either is the same contract scalar.
            if pa.types.is_large_string(kind):
                kind = pa.string()
            elif pa.types.is_large_binary(kind):
                kind = pa.binary()
            plain = pa.scalar(part, type=kind).as_py()
            written.append(write_value(provider.Value(value=plain, type=kind)))
    except (pa.ArrowException, TypeError, ValueError):
        # A column of mixed objects has no one Arrow type: the refusal
        # then counts the repeats without showing one.
        return None
    return written


def infer_tables(tables: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Observe native columns once and retain full time-choice input facts."""
    built = {}
    times: list[dict[str, Any]] = []
    for name, frame in tables.items():
        direct_admission.table_entry_name(name, direct._native_calls)
        direct_admission.names(frame, name, direct._native_calls)
        single = direct_schema.infer_frame_schema(
            frame,
            name,
            direct._native_calls,
            direct._schema,
            time_observations=times,
            advice=False,
        )
        built[name] = single[name]
    return built, times


def assemble(
    cls: Any,
    built: dict[str, Any],
    times: list[dict[str, Any]],
    *,
    primary_keys: Any = None,
    time_columns: Any = None,
    relationships: Any = None,
) -> Any:
    """Let Rust settle relationships and time roles, then bind native owners.

    Public input validation and key-quality observations precede this step.
    No table data or public column owner is copied during result binding.
    """
    from sdm_client.schema import Relationship, _Links

    held: dict[str, Any] = {'tables': [], 'links': []}
    for table in built.values():
        held['tables'].extend(spec.held_schema(table._schema)['tables'])
    links = (
        None
        if relationships is None
        else [
            [
                {'table': link.source_table, 'column': link.source_column},
                {'table': link.target_table, 'column': link.target_column},
            ]
            for link in relationships
        ]
    )
    # Read iterable key declarations once, before observations and encoding.
    keys = {
        name: codec.given_key(key) for name, key in (primary_keys or {}).items()
    }
    counts = {}
    for name, (_, key) in keys.items():
        names = [key] if isinstance(key, str) else key
        if (
            name not in built
            or not isinstance(names, (list, tuple))
            or not names
        ):
            continue  # Rust diagnoses the invalid override before using counts.
        frame = built[name].data
        if any(
            not isinstance(column, str) or column not in frame
            for column in names
        ):
            continue
        counts[name] = key_count(frame, names)
    description = direct._call(
        'assemble_frame_schema',
        {
            'schema': held,
            'times': times,
            'key_counts': counts,
            'primary_keys': {
                name: encoded for name, (encoded, _) in keys.items()
            },
            'time_columns': {
                name: codec.given_name_or_none(value)
                for name, value in (time_columns or {}).items()
            },
            'relationships': links,
        },
    )
    result = cls.__new__(cls)
    rebound = {}
    for definition in description['tables']:
        name = definition['name']
        table = built[name]
        single = direct._schema(
            {'tables': [definition], 'links': []},
            table.data,
            native_columns=table.columns,
        )
        rebound[name] = single[name]
        # These are frame observations, not warehouse catalog facts.
        # Catalog provenance would incorrectly route edits through source-only checks.
        # A time column, the one inference took and the one the schema holds,
        # is a meaning assigned, as on the source route.
        inferred = (
            (description.get('inference') or {}).get('times', {}).get(name)
            or {}
        ).get('column')
        timed = {inferred, definition['time_column']} - {None}
        for column in rebound[name].columns.values():
            object.__setattr__(column, '_source', None)
            if column.name in timed:
                object.__setattr__(column, 'stype_declared', True)
        object.__setattr__(rebound[name], '_core_origin', 'frames')
        object.__setattr__(rebound[name], '_schema', result)
    for name, value in (
        ('_inference', description.get('inference')),
        ('_tables', rebound),
        ('_source', None),
        ('_core_origin', 'frames'),
        ('_engine_tables', None),
        ('_conversion_notes', ()),
        (
            'relationships',
            _Links(
                [
                    Relationship(
                        source_table=left['table'],
                        source_column=left['column'],
                        target_table=right['table'],
                        target_column=right['column'],
                    )
                    for left, right in description['links']
                ],
                result,
            ),
        ),
    ):
        object.__setattr__(result, name, value)
    return result


def from_data(
    cls: Any,
    tables: Any,
    *,
    primary_keys: Any = None,
    time_columns: Any = None,
    relationships: Any = None,
) -> Any:
    """Public frame admission followed by core inference and assembly."""
    import pandas as pd

    from sdm_client.errors import StructuredDataError
    from sdm_client.schema import Relationship

    if not tables:
        raise StructuredDataError(
            'a schema needs at least one table', code='INVALID_REQUEST'
        )
    for name, frame in tables.items():
        if not isinstance(name, str) or not name:
            raise StructuredDataError(
                f'table names must be non-empty strings; got {name!r}',
                code='INVALID_REQUEST',
            )
        if not isinstance(frame, pd.DataFrame):
            raise StructuredDataError(
                f'table {name!r} must be a pandas DataFrame, got {type(frame).__name__}',
                code='INVALID_REQUEST',
            )
    if relationships is not None:
        relationships = list(relationships)
        for link in relationships:
            if not isinstance(link, Relationship):
                raise StructuredDataError(
                    f'a relationship must be a Relationship, got '
                    f'{type(link).__name__}. Build one with '
                    'Relationship(source_table, source_column, '
                    'target_table, target_column)',
                    code='INVALID_REQUEST',
                )
    built, times = infer_tables(tables)
    result = assemble(
        cls,
        built,
        times,
        primary_keys=primary_keys,
        time_columns=time_columns,
        relationships=relationships,
    )
    # Advice sees the final schema, after explicit key/time/link overrides.
    # Native date parsing and user-facing remedies stay in the host.
    from sdm_client.schema import (
        _warn_dates_stored_as_text,
        _warn_one_key_name_keys_several_tables,
        _warn_repeats_cost_the_table_its_key,
        _warn_table_cannot_be_linked_to,
    )

    dates = {
        name: named
        for name, table in result.tables.items()
        if (named := _warn_dates_stored_as_text(table)) is not None
    }
    if relationships is None:
        spoken_for = _warn_repeats_cost_the_table_its_key(result.tables)
        _warn_table_cannot_be_linked_to(result.tables, dates, spoken_for)
        _warn_one_key_name_keys_several_tables(result.tables)
    direct_schema.categorical_advice(result, direct._native_calls)
    return result
