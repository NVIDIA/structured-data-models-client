# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native schema observations sequenced around Rust-owned schema policy."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from sdm_client._rust import (
    direct_admission,
    direct_cells,
    direct_dtypes,
    errors,
    spec,
)
from sdm_client._rust.direct_io import DirectOperations


def time_column(
    frame: pd.DataFrame,
    columns: list[dict[str, Any]],
    key: str | None,
    call: DirectOperations,
    *,
    observations: list[dict[str, Any]] | None = None,
) -> str | None:
    names = call(
        'observe_direct_schema',
        {
            'kind': 'time_candidates',
            'columns': columns,
            'primary_key': key,
        },
    )['names']
    native_names = {
        str.__str__(column['name']): column['name'] for column in columns
    }
    populations = []
    for selected in names:
        name = native_names[selected]
        present = frame[name].dropna()
        rows, held = len(frame), len(present)
        first = present.iloc[0] if held else None
        same = held > 0 and bool((present == first).all())
        populations.append(
            {
                'name': name,
                'rows': rows,
                'held': held,
                'same': same,
                'first': str(first) if same else None,
            }
        )
    # Keep the population observations across parsing: native conversion
    # may mutate the source, but the reference does not reread populations.
    observed = {
        'kind': 'time_choice',
        'columns': columns,
        'primary_key': key,
        'rows': populations[-1]['rows'] if populations else len(frame),
        'populations': populations,
        'starts': None,
    }
    choice = call('observe_direct_schema', observed)
    if choice['earliest']:
        starts = []
        for selected in choice['earliest']:
            name = native_names[selected]
            values = frame[name]
            if isinstance(values.dtype, pd.ArrowDtype):
                values = pd.Series(values.to_numpy(), index=values.index)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    parsed = pd.to_datetime(values, errors='coerce', utc=True)
            except (TypeError, ValueError, OverflowError):
                start = {'nanos': None}
            else:
                start = call.time_start(parsed, name)
            starts.append((name, start))
        observed = {**observed, 'starts': starts}
        choice = call('observe_direct_schema', observed)
    if observations is not None:
        observations.append(observed)
    return native_names.get(choice['column'], choice['column'])


def categorical_advice(schema: Any, call: Callable[..., Any]) -> None:
    for name, table in schema.tables.items():
        frame = table.data
        if frame is None or len(frame) == 0:
            continue
        for column, meta in table.columns.items():
            if meta.stype_declared or meta.stype != 'categorical':
                continue
            if meta.dtype != 'string' or column not in frame:
                continue
            distinct = frame[column].nunique(dropna=True)
            present = int(frame[column].count())
            call(
                'observe_direct_schema',
                {
                    'kind': 'categorical_advice',
                    'table': name,
                    'column': column,
                    'distinct': int(distinct),
                    'present': present,
                },
            )


def date_advice(
    frame: pd.DataFrame,
    entity: str,
    columns: list[dict[str, Any]],
    key: str | None,
    selected_time: str | None,
    call: DirectOperations,
) -> None:
    from sdm_client.core import dates

    candidates = call(
        'observe_direct_schema',
        {
            'kind': 'date_advice_candidates',
            'columns': columns,
            'primary_key': key,
            'time_column': selected_time,
            'empty': frame.empty,
        },
    )
    native_names = {
        str.__str__(column['name']): column['name'] for column in columns
    }
    for selected in candidates['names']:
        name = native_names[selected]
        present = frame[name].dropna()
        if not dates.looks_unambiguous(present):
            continue
        # The conversion's order read is separate from the shape read.
        order = dates.day_comes_first(present)
        for utc in candidates['utc_readings']:
            candidate = dates.Conversion(utc=utc, dayfirst=order)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    converted = pd.to_datetime(
                        present, errors='coerce', **candidate.arguments
                    )
            except (ValueError, TypeError, OverflowError):
                continue
            if not pd.api.types.is_datetime64_any_dtype(converted):
                continue
            if converted.isna().any():
                continue
            years = converted.dt.year
            minimum_year = int(years.min())
            minimum = call(
                'observe_direct_schema',
                {
                    'kind': 'date_minimum_year',
                    'year': minimum_year,
                },
            )
            if not minimum['accepted']:
                continue

            # Do not reach max() when the lower bound already refused it.
            def date_arguments(
                fields: dict[str, Any],
                conversion: dates.Conversion = candidate,
            ) -> str:
                return str(conversion)

            with errors.holding(direct_date_arguments=date_arguments):
                maximum = call(
                    'observe_direct_schema',
                    {
                        'kind': 'date_maximum_year',
                        'table': entity,
                        'column': name,
                        'minimum': minimum_year,
                        'year': int(years.max()),
                    },
                )
            if maximum['accepted']:
                return


def repeated_key(
    frame: pd.DataFrame,
    entity: str,
    key: str,
    columns: list[dict[str, Any]],
    call: DirectOperations,
) -> int:
    from sdm_client.schema import _key_quality

    if frame.empty:
        return 0
    quality = _key_quality(frame, (key,))
    if quality.duplicates:
        # Complete the composite duplicate reads before any null reads,
        # matching the two native passes of a key the schema adopts.
        distinguishing = [
            column['name']
            for column in columns
            if column['name'] != key
            and _key_quality(frame, (key, column['name'])).duplicates == 0
        ]
        candidates = call(
            'observe_direct_schema',
            {
                'kind': 'key_companions',
                'columns': columns,
                'distinguishing': distinguishing,
            },
        )['names']
        usable = [
            name
            for name in candidates
            if name not in frame.columns or not bool(frame[name].isna().any())
        ]
        companions = ', '.join(repr(name) for name in usable)
        with errors.holding(
            direct_key_example=lambda fields: quality.example,
            direct_key_companions=lambda fields: companions,
        ):
            call(
                'observe_direct_schema',
                {
                    'kind': 'key_repeated',
                    'table': entity,
                    'column': key,
                    'duplicates': quality.duplicates,
                    'distinguishing': distinguishing,
                    'usable': usable,
                },
            )
    return int(quality.duplicates)


def preparation_requires(frame: pd.DataFrame) -> bool:
    if type(frame) is not pd.DataFrame:
        return True
    # Retain the landed integer/Boolean constructor batch. Extended families
    # reach additional native schema/time/advice observations before scoring.
    return any(
        not isinstance(dtype, np.dtype)
        or not dtype.isnative
        or dtype.kind not in 'biu'
        for dtype in frame.dtypes
    )


def passive_numeric_preparation(*frames: pd.DataFrame) -> bool:
    """Whether supplied-schema preparation can use one native Arrow batch.

    No inference/advice is moved here. Keep effectful owners and values that
    need ordered conversion on the per-column path, including wide unsigned
    integers whose value-dependent dtype can fail before another column.
    """
    for frame in frames:
        if (
            type(frame) is not pd.DataFrame
            or frame.attrs
            or frame._constructor_sliced is not pd.Series
        ):
            return False
        for dtype in frame.dtypes:
            if not isinstance(dtype, np.dtype) or not dtype.isnative:
                return False
            if dtype.kind == 'f':
                if dtype.itemsize not in (4, 8):
                    return False
            elif dtype.kind not in 'biu' or (
                dtype.kind == 'u' and dtype.itemsize == 8
            ):
                return False
    return True


def requires(frame: pd.DataFrame) -> bool:
    if type(frame) is not pd.DataFrame or any(
        type(name) is not str for name in frame.columns
    ):
        return True
    import pyarrow as pa

    for at, dtype in enumerate(frame.dtypes):
        if not DirectOperations.passive_owner(frame.iloc[:, at]):
            return True
        if type(dtype) is pd.StringDtype:
            if not DirectOperations.passive(frame.iloc[:, at]):
                return True
            continue
        if isinstance(dtype, np.dtype):
            if dtype.isnative and (
                dtype.kind in 'biuM'
                or dtype.kind == 'f'
                and 4 <= dtype.itemsize <= 8
            ):
                continue
        elif type(dtype) in (
            pd.DatetimeTZDtype,
            pd.Int8Dtype,
            pd.Int16Dtype,
            pd.Int32Dtype,
            pd.Int64Dtype,
            pd.UInt8Dtype,
            pd.UInt16Dtype,
            pd.UInt32Dtype,
            pd.UInt64Dtype,
            pd.Float32Dtype,
            pd.Float64Dtype,
            pd.BooleanDtype,
        ):
            continue
        elif type(dtype) is pd.ArrowDtype and (
            pa.types.is_integer(dtype.pyarrow_dtype)
            or pa.types.is_boolean(dtype.pyarrow_dtype)
            or pa.types.is_decimal(dtype.pyarrow_dtype)
            or pa.types.is_timestamp(dtype.pyarrow_dtype)
            or dtype.pyarrow_dtype in (pa.float32(), pa.float64())
        ):
            continue
        return True
    return False


def infer_frame_schema(
    context: pd.DataFrame,
    entity: str,
    call: DirectOperations,
    build: Callable[..., Any],
    *,
    time_observations: list[dict[str, Any]] | None = None,
    advice: bool = True,
) -> Any:
    """Infer a frame with shared Rust policy and host-owned native values.

    Admission of the table name, column names and frame shape belongs to
    the calling public operation. This helper does not require a prediction
    target or scoring frame, so schema construction can reuse the policy.
    """
    for name in context.columns:
        direct_cells.admit(context[name], 'context', 'string', call)
    from sdm_client.schema import Column

    native_columns = {}
    for name in context.columns:
        series = context[name]
        finding = direct_dtypes.observe(series, call)
        observed = call(
            'observe_direct_schema',
            {
                'kind': 'column',
                'name': name,
                'finding': finding,
                'distinct': int(series.nunique(dropna=True))
                if finding['dtype'] == 'string'
                else None,
            },
        )
        facts = observed['column']
        column = Column.__new__(Column)
        for field, value in (
            ('name', name),
            ('dtype', facts['dtype']),
            ('stype', facts['stype']),
            ('untyped', facts['untyped']),
            ('stype_declared', False),
            ('_stype_before_key', None),
            ('_source', None),
        ):
            object.__setattr__(column, field, value)
        # The reference inserts each inferred column before reading the next.
        native_columns[name] = column
    columns = [
        {
            'name': column.name,
            'dtype': column.dtype,
            'stype': column.stype,
            'untyped': column.untyped,
        }
        for column in native_columns.values()
    ]
    native_names = {
        str.__str__(column.name): column.name
        for column in native_columns.values()
    }
    direct_admission.name(entity, call)
    for name in context.columns:
        direct_admission.name(name, call)
        direct_cells.admit(context[name], 'context', 'string', call)
    candidates = call(
        'observe_direct_schema',
        {
            'kind': 'key_candidates',
            'columns': columns,
            'rows': len(context),
        },
    )
    key = None
    for selected in candidates['names']:
        name = native_names[selected]
        distinct = int(context[name].nunique(dropna=True))
        counted = call(
            'observe_direct_schema',
            {
                'kind': 'key_count',
                'rows': len(context),
                'distinct': distinct,
            },
        )
        if counted['accepted']:
            key = name
            break
    duplicates = 0
    if key is not None:
        if bool(context[key].isna().any()):
            call(
                'check_direct_preparation',
                {
                    'kind': 'missing_key',
                    'table': entity,
                    'column': key,
                    'count': int(context[key].isna().sum()),
                },
            )
        elif not context.empty:
            from sdm_client.schema import _key_quality

            quality = _key_quality(context, (key,))
            empty = (
                [key]
                if quality.nulls
                and key in context.columns
                and bool(context[key].isna().any())
                else []
            )
            with errors.holding(
                direct_key_example=lambda fields: quality.example,
            ):
                call(
                    'observe_direct_schema',
                    {
                        'kind': 'key_validity',
                        'table': entity,
                        'column': key,
                        'nulls': quality.nulls,
                        'duplicates': quality.duplicates,
                        'rows': len(context),
                        'empty': empty,
                    },
                )
        duplicates = repeated_key(context, entity, key, columns, call)
    selected_time = time_column(
        context, columns, key, call, observations=time_observations
    )
    described = call(
        'observe_direct_schema',
        {
            'kind': 'assemble',
            'table': entity,
            'columns': columns,
            'primary_key': key,
            'duplicates': duplicates,
            'time_column': selected_time,
        },
    )
    schema = build(
        described['schema'],
        context,
        described['flags'],
        native_columns=native_columns,
    )
    if advice:
        date_advice(context, entity, columns, key, selected_time, call)
        categorical_advice(schema, call)
    return schema


def integer_id(table: Any, name: str) -> bool:
    from sdm_client.schema import _as_key_tuple

    column = table.columns[name]
    if column.stype != 'ID' and name not in _as_key_tuple(table.primary_key):
        return False
    # Unsigned values outside int64 are represented as text on the wire.
    data = getattr(table, 'data', None)
    return pd.api.types.is_integer_dtype(column.dtype) or (
        data is not None
        and name in data
        and pd.api.types.is_integer_dtype(data[name].dtype)
    )


def check_scored_column(
    schema: Any,
    entity: str,
    name: str,
    series: pd.Series,
    finding: dict[str, Any],
    call: Callable[..., Any],
    flags: Callable[..., Any],
) -> None:
    table = schema[entity]
    column = table.columns[name]
    if (
        finding['untyped']
        or (column.untyped and not column.stype_declared)
        or (
            column.dtype != finding['dtype']
            and not series.empty
            and series.isna().all()
        )
    ):
        return
    if finding['dtype'] in ('float32', 'float64') and integer_id(table, name):
        direct_dtypes.check_integer_ids(name, series)
    call(
        'check_direct_preparation',
        {
            'kind': 'scored_column',
            'table': entity,
            'schema': spec.held_schema(schema),
            'flags': flags(schema, entity),
            'name': name,
            'finding': finding,
        },
    )


def prepare(
    context: pd.DataFrame,
    scoring: pd.DataFrame,
    shape: dict[str, Any],
    schema: Any,
    call: DirectOperations,
    build: Callable[..., Any],
    flags: Callable[..., Any],
    *,
    admission_complete: bool = False,
) -> Any:
    entity = shape['entity_table']
    target = shape['target']
    if not admission_complete:
        direct_admission.population(context, scoring, target, call)
        if schema is None:
            direct_admission.table_entry_name(entity, call)
            direct_admission.names(context, entity, call)
    if schema is None:
        schema = infer_frame_schema(context, entity, call, build)
    table = schema[entity]
    for name in scoring.columns:
        column = table.columns.get(name)
        if column is None or column.untyped and not column.stype_declared:
            continue
        series = scoring[name]
        check_scored_column(
            schema,
            entity,
            name,
            series,
            direct_dtypes.observe(series, call),
            call,
            flags,
        )
    direct_admission.missing_features(
        context, scoring, target, table.primary_key, call
    )
    direct_admission.constancy(context, target, shape['task'], call)
    return schema
