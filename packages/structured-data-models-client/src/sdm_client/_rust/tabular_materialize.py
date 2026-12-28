# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native frame owners around the core's tabular row-selection policies."""

from __future__ import annotations

import numbers
import os
import warnings
from collections.abc import Iterable
from datetime import date, datetime
from decimal import (
    Context,
    Decimal,
    FloatOperation,
    InvalidOperation,
    getcontext,
)
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd

from sdm_client._rust import NativeBoundaryError
from sdm_client._rust.direct import _call
from sdm_client.core.warnings import SDMWarning, caller_stacklevel
from sdm_client.errors import StructuredDataError
from sdm_client.materializers.tabular import _asking, _is_whole, _rows
from sdm_client.request import Request


def _integer(value: int) -> dict[str, Any]:
    return {'kind': 'integer', 'value': str(value)}


def _expand(source: pd.Series, indices: list[Any], entity: str) -> list[int]:
    # Dictionary equality and hashing consume the actual native key owners.
    # Its integer group identities are observations, not sampled positions.
    groups: dict[Any, int] = {}
    source_groups = [groups.setdefault(value, len(groups)) for value in source]
    present = [value in groups for value in indices]
    missing = _call('observe_tabular_membership', {'present': present})[
        'missing'
    ]
    if missing:
        values = [indices[ordinal] for ordinal in missing]
        shown = values[:10]
        count = len(values)
        tail = '' if count == len(shown) else ', ...'
        raise StructuredDataError(
            f'{count} of the {len(indices)} indices are not in '
            f'{entity}: {shown}{tail}. Pass predict=<frame> '
            f'to score rows not present in the table',
            code='INVALID_REQUEST',
        )
    # This second native lookup pass occurs only after missing-key refusal.
    requested = [groups[value] for value in indices]
    result = _call(
        'expand_tabular_keys',
        {
            'source': [_integer(value) for value in source_groups],
            'requested': [_integer(value) for value in requested],
        },
    )
    return result['rows']


def _passive_index(index: pd.Index) -> bool:
    if type(index) is pd.RangeIndex:
        return True
    if type(index) is pd.MultiIndex:
        return all(_passive_index(level) for level in index._levels)
    if type(index) not in (
        pd.Index,
        pd.DatetimeIndex,
        pd.TimedeltaIndex,
        pd.PeriodIndex,
        pd.CategoricalIndex,
    ):
        return False
    # Stored array identity only: do not iterate labels or invoke array hooks.
    return type(index._data) in (
        np.ndarray,
        pd.arrays.IntegerArray,
        pd.arrays.FloatingArray,
        pd.arrays.BooleanArray,
        pd.arrays.StringArray,
        pd.arrays.DatetimeArray,
        pd.arrays.TimedeltaArray,
        pd.arrays.PeriodArray,
        pd.Categorical,
    )


def _passive_frame(frame: pd.DataFrame) -> bool:
    return (
        type(frame) is pd.DataFrame
        and not frame.attrs
        and _passive_index(frame._mgr.axes[1])
    )


def _ordinary_selection(
    frame: pd.DataFrame,
    entity: str,
    target: str,
    requested: list[Any] | None,
    predict: pd.DataFrame | None,
    count: Any,
) -> dict[str, Any] | None:
    # A bulk read is permitted only where no native user operation separates
    # these observations. Everything else retains the staged native path.
    if not _passive_frame(frame) or type(frame.columns) is not pd.Index:
        return None
    if not all(type(name) is str for name in frame.columns):
        return None
    if not all(type(block.values) is np.ndarray for block in frame._mgr.blocks):
        return None
    if count is not None and (
        type(count) is not int or not 0 <= count <= np.iinfo(np.intp).max
    ):
        return None
    if entity not in frame.columns or target not in frame.columns:
        return None
    keys, labels = frame[entity], frame[target]
    if keys.dtype.kind not in 'iu' or labels.dtype.kind not in 'biuf':
        return None
    source = [_integer(value) for value in keys.tolist()]
    if predict is None:
        assert requested is not None
        if not all(
            type(value) in (int, bool) and -(2**127) <= value < 2**127
            for value in requested
        ):
            return None
        mode = {
            'kind': 'indices',
            'source': source,
            'requested': [_integer(int(value)) for value in requested],
        }
    else:
        if not _passive_frame(predict) or type(predict.columns) is not pd.Index:
            return None
        if not all(type(name) is str for name in predict.columns):
            return None
        if entity not in predict.columns or not all(
            type(block.values) is np.ndarray for block in predict._mgr.blocks
        ):
            return None
        scoring = predict[entity]
        if scoring.dtype != keys.dtype:
            return None
        mode = {
            'kind': 'supplied',
            'source': source,
            'scoring': [_integer(value) for value in scoring.tolist()],
        }
    return _call(
        'select_tabular_rows',
        {
            'mode': mode,
            'known': labels.notna().tolist(),
            'requested_context': count,
        },
    )


def _missing(indices: list[Any], ordinals: list[int], entity: str) -> None:
    values = [indices[ordinal] for ordinal in ordinals]
    shown = values[:10]
    tail = '' if len(values) == len(shown) else ', ...'
    raise StructuredDataError(
        f'{len(values)} of the {len(indices)} indices are not in '
        f'{entity}: {shown}{tail}. Pass predict=<frame> '
        f'to score rows not present in the table',
        code='INVALID_REQUEST',
    )


def _as_values(keys: pd.Series) -> pd.Series:
    r"""An Arrow-backed key column as Python values, since ``isin`` on one
    raises for an id pyarrow cannot type or cast to the key's type."""
    if isinstance(keys.array, pd.arrays.ArrowExtensionArray):
        return keys.astype(object)
    return keys


def _filtered(
    frame: pd.DataFrame,
    known: Any,
    excluded: list[int],
    *,
    assign: bool = False,
) -> pd.DataFrame:
    if (
        _passive_frame(frame)
        and type(known) is pd.Series
        and not known.attrs
        and known.dtype == np.dtype('bool')
    ):
        selected = _call(
            'filter_tabular_rows',
            {
                'known': known.tolist(),
                'excluded': excluded,
            },
        )['positions']
        # An ordinary Boolean Series has no user hooks; retain its native owner
        # and the reference's Boolean __getitem__ frame boundary.
        values = np.zeros(len(known), dtype=bool)
        values[selected] = True
        known.iloc[:] = values
    elif assign:
        # These positions already came from Rust's scoring expansion. Native
        # mask assignment must precede any inspection of a subclass mask.
        known.iloc[excluded] = False
    return frame[known]


def _context(
    candidates: pd.DataFrame,
    wanted: int | None,
    table: str,
    remedy: str,
    decision: dict[str, Any] | None = None,
) -> pd.DataFrame:
    from sdm_client._rust.tabular_index import (
        bind_profile,
        has_custom_sorter,
        observe,
    )

    # Sampled to the count asked for, else to the core's default.
    if decision is None:
        count = int(wanted) if isinstance(wanted, np.integer) else wanted
        decision = _call(
            'decide_tabular_context',
            {'population': len(candidates), 'requested': count},
        )
    if not decision['reduced']:
        return candidates
    if decision['advise_default_reduction']:
        count = decision['wanted']
        warnings.warn(
            f'{table} has {len(candidates):,} rows that could be context, '
            f'so {count:,}, the default, were sampled. {remedy}',
            category=SDMWarning,
            stacklevel=caller_stacklevel(),
        )
    sampling_axis = candidates._get_axis_number(0)
    sampled = _call(
        'sample_tabular_rows',
        {
            'population': candidates.shape[sampling_axis],
            'wanted': decision['wanted'],
        },
    )
    if sampled['kind'] == 'refused':
        raise ValueError(
            "Cannot take a larger sample than population when 'replace=False'"
        )
    subset = candidates.take(
        np.asarray(sampled['offsets'], dtype=np.intp), axis=sampling_axis
    )
    sampled_index = subset.index
    if has_custom_sorter(subset, sampled_index):
        raise NativeBoundaryError(
            'custom Python sorting methods are not supported; use ordinary index labels'
        )
    decimal_context = getcontext()
    observation = observe(sampled_index, decimal_context=decimal_context)
    ordering = _call('order_sampled_tabular_rows', observation)
    if ordering['kind'] == 'needs_profile':
        ordering = _call(
            'order_sampled_tabular_rows', bind_profile(observation)
        )
    _numeric_diagnostics(ordering, decimal_context)
    if ordering['kind'] == 'refused':
        owner_index = sampled_index
        for level in ordering.get('levels', []):
            if (
                type(owner_index) is not pd.MultiIndex
                or not 0 <= level < owner_index.nlevels
            ):
                raise AssertionError(
                    'comparison refusal has invalid level address'
                )
            owner_index = owner_index.levels[level]
        if ordering['reason'] == 'decimal_float_operation':
            raise FloatOperation([FloatOperation])
        if ordering['reason'] == 'decimal_invalid_operation':
            raise InvalidOperation([InvalidOperation])
        if ordering['reason'] == 'floating_overflow':
            raise FloatingPointError('overflow encountered in cast')
        if ordering['reason'] == 'integer_intermediate_overflow':
            raise OverflowError('Python int too large to convert to C long')
        if ordering['reason'] == 'integer_out_of_bounds':
            destination = ordering['integer_destination']
            prefix = 'int' if destination['signed'] else 'uint'
            width = destination['width'] * 8
            value = owner_index[ordering['left']]
            raise OverflowError(
                f'Python integer {value} out of bounds for {prefix}{width}'
            )
        if ordering['reason'] == 'integer_to_float_overflow':
            raise OverflowError('int too large to convert to float')
        if ordering['reason'] == 'native_effects_pending':
            raise NativeBoundaryError(
                'this NumPy comparison effect is not yet represented by the core'
            )
        if ordering['reason'] in (
            'timestamp_date_mismatch',
            'timestamp_awareness_mismatch',
            'temporal_year_out_of_range',
        ):
            # Rust selected the reached failure, including operand order.
            # Exact admitted owners supply only the runtime's diagnostic.
            left_owner = owner_index[ordering['left']]
            right_owner = owner_index[ordering['right']]
            if (
                type(left_owner) is not pd.Timestamp
                and type(right_owner) is not pd.Timestamp
            ):
                raise AssertionError('temporal refusal has invalid owners')
            if ordering['reason'] == 'temporal_year_out_of_range':
                timestamp = (
                    left_owner
                    if type(left_owner) is pd.Timestamp
                    else right_owner
                )
                timestamp.to_pydatetime()
            else:
                _ = left_owner < right_owner
            raise AssertionError('temporal comparison refusal did not raise')
        if ordering['reason'] == 'date_time_mismatch':
            # Rust selected the failing pair. Exact native owners present the
            # interpreter's diagnostic, which changed in Python 3.13.
            left_owner = owner_index[ordering['left']]
            right_owner = owner_index[ordering['right']]
            if {type(left_owner), type(right_owner)} != {date, datetime}:
                raise AssertionError(
                    'date comparison refusal has invalid owners'
                )
            _ = left_owner < right_owner
            raise AssertionError('date comparison refusal did not raise')
        if ordering['reason'] == 'naive_aware_datetime':
            raise TypeError(
                "can't compare offset-naive and offset-aware datetimes"
            )

        def native_name(position: int) -> str:
            owner = type(owner_index[position])
            # These exact built-in types use a qualified native type name in
            # Python's comparison diagnostic. Custom owners are not admitted.
            if owner.__module__ in ('decimal', 'datetime'):
                return f'{owner.__module__}.{owner.__name__}'
            return owner.__name__

        left = native_name(ordering['left'])
        right = native_name(ordering['right'])
        raise TypeError(
            f"'<' not supported between instances of '{left}' and '{right}'"
        )
    if ordering.get('already_ordered', False):
        return subset.copy(deep=False)
    # Native frame reconstruction mirrors sort_index after Rust has selected
    # its permutation. No native comparison or sorting policy runs here.
    axis = subset._get_block_manager_axis(0)
    data = subset._mgr.take(
        np.asarray(ordering['positions'], dtype=np.intp),
        axis=axis,
        verify=False,
    )
    data.set_axis(axis, data.axes[axis]._sort_levels_monotonic())
    result = subset._constructor_from_mgr(data, axes=data.axes)
    return result.__finalize__(subset, method='sort_index')


def _task(query: Any, target: pd.Series, stated: str | None) -> str:
    from sdm_client.materializers.tabular import TABULAR_TASK_KINDS

    stype = query.columns.target_stype
    answer = _call(
        'decide_tabular_task', {'stage': 'target', 'target_stype': stype}
    )
    facts: dict[str, Any] = {
        'stage': 'kind',
        'target_stype': stype,
        'stated': None,
        'binary_whole': None,
    }
    if answer['decision'] == 'target_supported':
        if stated is not None:
            facts['stated'] = (
                isinstance(stated, str) and stated in TABULAR_TASK_KINDS
            )
        answer = _call('decide_tabular_task', facts)
    if answer['decision'] == 'explicit':
        assert stated is not None
        return stated
    if answer['decision'] == 'inspect_target':
        values = target.dropna().unique()
        facts['binary_whole'] = len(values) == 2 and all(
            _is_whole(value) for value in values
        )
        answer = _call('decide_tabular_task', facts)
    if answer['decision'] == 'refused':
        if answer['reason'] == 'unsupported_target':
            raise StructuredDataError(
                f'tabular materialization requires a categorical or '
                f'numerical target; {query.columns.target_name!r} has semantic '
                f'type {query.columns.target_stype!r}',
                code='UNSUPPORTED_REQUEST',
            )
        supported = ['classification', 'regression']
        raise StructuredDataError(
            f'the tabular model does not serve the task kind '
            f'{stated!r}; it serves {supported}',
            code='UNSUPPORTED_REQUEST',
            details={'task': stated, 'supported': supported},
        )
    if answer['warn_binary']:
        warnings.warn(
            f'{query.columns.target_name} holds two whole numbers, which is how '
            f'a binary label is usually written, so this is being asked as '
            f'a classification. If they are quantities rather than labels, '
            f'pass task="regression" to ask for one; pass '
            f'task="classification" to say this was meant and silence '
            f'this.',
            category=SDMWarning,
            stacklevel=caller_stacklevel(),
        )
    return answer['kind']


def _numeric_diagnostics(
    ordering: dict[str, Any], decimal_context: Context
) -> None:
    """Present reached diagnostics in order before rebuilding native rows."""
    diagnostics = ordering.get('numeric_diagnostics', [])
    if not diagnostics:
        return
    from pandas.core import sorting
    from pandas.core.indexes import base, multi

    sites = {
        '2.2.2': (2251, 439, 1709, 6053),
        '2.2.3': (2251, 439, 1709, 6053),
        '2.3.3': (2258, 439, 1728, 6066),
        '3.0.6': (2395, 442, 1807, 6088),
        '3.1.0': (2490, 473, 1896, 6366),
    }
    for diagnostic in diagnostics:
        kind = diagnostic['kind']
        if kind == 'decimal_float_operation':
            decimal_context.flags[FloatOperation] = True
        elif kind == 'decimal_invalid_operation':
            decimal_context.flags[InvalidOperation] = True
        elif kind == 'cast_print':
            for _ in range(diagnostic['count']):
                os.write(2, b'Warning: overflow encountered in cast\n')
        elif kind == 'cast_warning':
            lines = sites.get(pd.__version__)
            if lines is None:
                raise NativeBoundaryError(
                    'this numeric warning presentation producer is not represented'
                )
            stages = ('probe', 'sort', 'multi_probe', 'level_sort')
            stage = diagnostic['stage']
            if stage not in stages:
                raise AssertionError('invalid numeric warning stage')
            module = (base, sorting, multi, base)[stages.index(stage)]
            line = lines[stages.index(stage)]
            registry = module.__dict__.setdefault('__warningregistry__', {})
            for _ in range(diagnostic['count']):
                warnings.warn_explicit(
                    'overflow encountered in cast',
                    RuntimeWarning,
                    filename=module.__file__ or module.__name__,
                    lineno=line,
                    module=module.__name__,
                    registry=registry,
                )
        else:
            raise AssertionError('invalid numeric diagnostic kind')


def materialize(
    schema: Any,
    query: Any,
    *,
    indices: Any = None,
    predict: pd.DataFrame | None = None,
    num_context_samples: int | None = None,
    task: str | None = None,
) -> Request:
    if query.columns is None:
        raise StructuredDataError(
            'Rust omitted resolved Tabular columns', code='INTERNAL_ERROR'
        )
    table = query.columns.entity_table
    entity = query.columns.entity_name
    target = query.columns.target_name
    entity_label = f'{table}.{entity}'
    frame = _rows(schema[table])
    requested = list(indices) if predict is None else None
    selected = _ordinary_selection(
        frame, entity, target, requested, predict, num_context_samples
    )
    decision = None
    if selected is not None:
        if selected['kind'] == 'missing':
            assert requested is not None
            _missing(requested, selected['ordinals'], entity_label)
        decision = selected['context']
    if predict is None:
        assert requested is not None
        scored = (
            selected['scored']
            if selected is not None
            else _expand(frame[entity], requested, entity_label)
        )
        predict = frame.iloc[scored].drop(columns=[target])
        if selected is None:
            candidates = _filtered(
                frame, frame[target].notna(), scored, assign=True
            )
        else:
            mask = np.zeros(len(frame), dtype=bool)
            mask[selected['candidates']] = True
            candidates = frame[mask]
        remedy = 'Pass num_context_samples to choose how many, or select the rows yourself.'
    else:
        candidates = frame
        if selected is not None:
            mask = np.zeros(len(frame), dtype=bool)
            mask[selected['candidates']] = True
            candidates = frame[mask]
        elif entity in frame.columns and entity in predict.columns:
            keys = set(predict[entity])
            if keys:
                held = _as_values(frame[entity])
                candidates = _filtered(frame, ~held.isin(keys), [])
        if selected is None and target in candidates:
            candidates = _filtered(candidates, candidates[target].notna(), [])
        remedy = (
            'This route takes no num_context_samples, so choose the '
            'context by building the schema from the rows you want.'
        )
    context = _context(candidates, num_context_samples, table, remedy, decision)
    return _asking(
        Request(
            context=context,
            predict=predict,
            target=target,
            task=_task(query, context[target], task),
            schema=schema.snapshot(),
            entity_table=table,
        ),
        query,
    )


def _read(finished: Any, attachment: int) -> Any:
    import pyarrow as pa

    with pa.RecordBatchReader._import_from_c_capsule(
        finished.take(attachment).__arrow_c_stream__()
    ) as reader:
        return reader.read_all()


def _frames(tables: list[Any]) -> list[pd.DataFrame]:
    r"""Arrow rows as the frames a read of the whole table gives, typed as
    one: an integer column holding a null keeps a null-aware integer type
    instead of widening to a float, and one holding none is numpy's."""
    import pyarrow as pa

    nullable = {
        pa.int8(): pd.Int8Dtype(),
        pa.int16(): pd.Int16Dtype(),
        pa.int32(): pd.Int32Dtype(),
        pa.int64(): pd.Int64Dtype(),
        pa.uint8(): pd.UInt8Dtype(),
        pa.uint16(): pd.UInt16Dtype(),
        pa.uint32(): pd.UInt32Dtype(),
        pa.uint64(): pd.UInt64Dtype(),
    }
    frame = pa.concat_tables(tables).to_pandas(types_mapper=nullable.get)
    for position, dtype in enumerate(frame.dtypes):
        if isinstance(
            dtype, pd.api.extensions.ExtensionDtype
        ) and pd.api.types.is_integer_dtype(dtype):
            column = frame.iloc[:, position]
            if not column.isna().any():
                frame.isetitem(position, column.astype(dtype.numpy_dtype))
    frames, start = [], 0
    for table in tables:
        stop = start + table.num_rows
        frames.append(frame.iloc[start:stop].reset_index(drop=True))
        start = stop
    return frames


#: What a driver gives for a key its source hands over as text.
_AS_TEXT = (UUID, IPv4Address, IPv6Address, IPv4Network, IPv6Network)


def _typed(value: Any) -> tuple[Any, Any] | None:
    r"""A supplied id and the Arrow type that holds it exactly, or None
    for an id that is neither a number nor text, which is no key. A UUID,
    an IP address or an IP network is the text of it, which a source hands
    its key over as. A real number of any other type, a
    ``numpy.longdouble`` or a ``Fraction``, is the double equal to it, or
    None where no double is."""
    import pyarrow as pa

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, _AS_TEXT):
        value = str(value)
    if isinstance(value, str):
        return value, pa.string()
    if isinstance(value, float):
        return value, pa.float64()
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if value == value.to_integral_value():
            value = int(value)
    if isinstance(value, int):
        value = int(value)
        if -(2**63) <= value < 2**63:
            return value, pa.int64()
        if 0 <= value < 2**64:
            return value, pa.uint64()
        if abs(value) < 10**76:
            return Decimal(value), pa.decimal256(76, 0)
    elif isinstance(value, Decimal):
        _, digits, exponent = value.as_tuple()
        assert isinstance(exponent, int)
        if max(len(digits), -exponent) <= 76:
            return value, pa.decimal256(76, -exponent)
    elif not isinstance(value, numbers.Real):
        return None
    try:
        real = float(value)
    except OverflowError:
        return None
    return (real, pa.float64()) if real == value else None


def _supplied(ids: Iterable[Any]) -> Any:
    r"""The ids of supplied rows as one Arrow column for each type they
    are of, an id in the column of its own type and null in the others,
    so the core compares each by its value and none by its text: text as
    text, a float as a double, a whole number as an ``int64``, a
    ``uint64`` or a ``decimal256`` as it fits, a decimal as a
    ``decimal256`` of its own scale, and a number past 76 digits or a
    real of any other type as the double it is exactly, or left out when
    it is none. A boolean is the
    whole number Python compares it as, and a UUID, an IP address or an IP
    network is the text of it."""
    import pyarrow as pa

    values = list(ids)
    columns: dict[Any, list[Any]] = {}
    for at, value in enumerate(values):
        typed = _typed(value)
        if typed is not None:
            if typed[1] not in columns:
                columns[typed[1]] = [None] * len(values)
            columns[typed[1]][at] = typed[0]
    return pa.table(
        {str(kind): pa.array(held, kind) for kind, held in columns.items()}
    )


def from_source(
    schema: Any,
    query: Any,
    *,
    indices: Any = None,
    predict: pd.DataFrame | None = None,
    num_context_samples: int | None = None,
    task: str | None = None,
) -> Request:
    r"""The request over one table left in its source.

    The rows to score are looked up by key, and the context is the
    labelled rows the source keeps after filtering and reducing them
    itself, so no more than the request carries is read.
    """
    from sdm_client._rust import (
        codec,
        direct_admission,
        errors,
        host_providers,
    )
    from sdm_client._rust.materialize import _indices
    from sdm_client._rust.run import run
    from sdm_client._rust.spec import held_schema

    if query.columns is None:
        raise StructuredDataError(
            'Rust omitted resolved Tabular columns', code='INTERNAL_ERROR'
        )
    table = query.columns.entity_table
    entity = query.columns.entity_name
    target = query.columns.target_name
    stated = (
        None if task is None else _task(query, pd.Series(dtype=object), task)
    )
    supplied = predict is not None
    if predict is None:
        keys = list(indices)
    else:
        direct_admission.scoring_columns(
            list(schema[table].columns),
            predict,
            target,
            schema[table].primary_key,
            _call,
        )
        keys = (
            list(predict[entity].dropna()) if entity in predict.columns else []
        )
    choice, provider = host_providers.chosen(schema.source)
    operation = {
        'op': 'tabular_source',
        'provider': choice,
        'schema': 1,
        'input': 2,
    }
    attachments = {
        1: codec.attachment(held_schema(schema)),
        2: codec.attachment(
            {
                'query': query.to_string(),
                'supplied': supplied,
                'num_context_samples': int(num_context_samples)
                if isinstance(num_context_samples, np.integer)
                else num_context_samples,
            }
        ),
    }
    ids = _supplied(keys) if supplied else _indices(keys)
    if keys and ids.num_columns:
        operation['scored'] = 3
        attachments[3] = ids
    with errors.holding(**errors.source_values(schema.source)):
        finished = run(operation, attachments, provider=provider)
    found = finished.result
    entity_label = f'{table}.{entity}'
    if found['kind'] == 'missing':
        _missing(keys, found['positions'], entity_label)
    if found['kind'] == 'repeated':
        values = list(dict.fromkeys(keys[at] for at in found['positions']))
        shown = values[:10]
        tail = '' if len(values) == len(shown) else ', ...'
        raise StructuredDataError(
            f'{len(values)} of the rows to score have a key that more than '
            f'one row of {table} holds: {shown}{tail}. A row is scored and '
            f'left out of the context by its key, so keep one row per '
            f'value, or key the table on a column that identifies a row',
            code='INVALID_REQUEST',
        )
    tables = [_read(finished, found['context'])]
    if found['scored'] is not None:
        tables.append(_read(finished, found['scored']))
    context, *scored = _frames(tables)
    if predict is None:
        rows = scored[0] if scored else context.iloc[:0]
        predict = rows.drop(columns=[target])
    if found['default_reduction']:
        warnings.warn(
            f'{table} has {found["population"]:,} rows that could be '
            f'context, so {found["wanted"]:,}, the default, were sampled. '
            f'Pass num_context_samples to choose how many, or select the '
            f'rows yourself.',
            category=SDMWarning,
            stacklevel=caller_stacklevel(),
        )
    return _asking(
        Request(
            context=context,
            predict=predict,
            target=target,
            task=stated or _task(query, context[target], task),
            schema=_said(schema[table], context),
            entity_table=table,
        ),
        query,
    )


def _said(table: Any, rows: pd.DataFrame) -> Any:
    r"""A schema over ``rows`` typed as ``Schema.from_data`` types them,
    each column meaning what ``table``, left in its source, says it means.
    A column holding no value in ``rows`` has no type of its own, a
    decimal's being objects and SQLite's integers, so it is of the type
    ``table`` says. The key and the time columns are ``table``'s, not the
    ones ``rows`` read as theirs. What reading ``rows`` would warn of a key
    missing or repeated in them is not said: they are the context, and such
    a row is in it. No rows, and the request refuses them itself."""
    from sdm_client._rust.frame_schema import infer_tables

    if rows.empty:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SDMWarning)
        read = infer_tables({table.name: rows})[0][table.name]
    read.primary_key = table.primary_key
    for name, column in table.columns.items():
        if name in read.columns:
            if rows[name].isna().all():
                read[name].dtype = column.dtype
            read[name].stype = column.stype
    read.time_column = table.time_column
    read.end_time_column = table.end_time_column
    return read._schema
