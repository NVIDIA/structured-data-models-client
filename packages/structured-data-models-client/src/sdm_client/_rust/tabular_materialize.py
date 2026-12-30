# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native frame owners around the core's tabular row-selection policies."""

from __future__ import annotations

import os
import warnings
from datetime import date, datetime
from decimal import (
    Context,
    Decimal,
    FloatOperation,
    InvalidOperation,
    getcontext,
)
from typing import Any

import numpy as np
import pandas as pd

from sdm_client._rust import NativeBoundaryError
from sdm_client._rust.direct import _call
from sdm_client._rust.direct_dtypes import check_integer_ids
from sdm_client.core.warnings import SDMWarning, caller_stacklevel
from sdm_client.errors import StructuredDataError
from sdm_client.materializers.tabular import _asking, _is_whole, _rows
from sdm_client.request import Request
from sdm_client.wire.dtypes import infer_tfm_dtype, serialize_column


def _integer(value: int) -> dict[str, Any]:
    return {'kind': 'integer', 'value': str(value)}


def _expand(source: pd.Series, indices: list[Any], entity: str) -> list[int]:
    if pd.api.types.is_integer_dtype(source.dtype):
        check_integer_ids(entity, indices)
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


def _overlap(source: pd.Series, supplied: pd.Series) -> pd.Series:
    # A float can stand for several fractional decimal IDs. Compare just
    # these mixed keys at model precision. Never round a large integer.
    kinds = {
        pd.api.types.infer_dtype(column, skipna=True)
        for column in (source, supplied)
    }
    # Text IDs and integers beyond int64 can both widen a whole
    # column to text. Match the transmitted spelling first.
    if kinds != {'string'} and (
        infer_tfm_dtype(supplied) == 'string'
        or infer_tfm_dtype(source) == 'string'
    ):
        names = pd.Series(
            serialize_column(source, 'string'), index=source.index, dtype=object
        )
        scored = serialize_column(supplied, 'string')
        matches = names.isin(set(scored))
        found = set(names[matches])
        # Only unmatched spellings need the existing native comparison.
        remaining = {
            value
            for value, text in zip(supplied, scored, strict=True)
            if text not in found
        }
        if not remaining:
            return matches
        # Native isin can round adjacent large integers to one float,
        # or try to coerce new text IDs to the storage type in Arrow.
        return matches | source.astype(object).isin(remaining)
    # An object column containing integers and floats also encodes as float64.
    if 'decimal' not in kinds or kinds.isdisjoint(
        {'floating', 'mixed-integer-float'}
    ):
        return source.isin(set(supplied))

    def key(value: Any) -> Any:
        if (
            isinstance(value, Decimal)
            and value.is_finite()
            and value.copy_abs() < 2**53
        ):
            return float(value)
        return value

    ids = {key(value) for value in supplied}
    return pd.Series(
        [key(value) in ids for value in source], index=source.index, dtype=bool
    )


def _filtered(
    frame: pd.DataFrame,
    known: Any,
    excluded: list[int],
    *,
    assign: bool = False,
    allowed: list[int] | None = None,
) -> pd.DataFrame:
    if allowed is not None or (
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
                'allowed': allowed,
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
    context_indices: Any = None,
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
    allowed = (
        None
        if context_indices is None
        else _expand(frame[entity], list(context_indices), entity_label)
    )
    selected = (
        _ordinary_selection(
            frame, entity, target, requested, predict, num_context_samples
        )
        if allowed is None
        else None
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
                frame,
                frame[target].notna(),
                scored,
                assign=True,
                allowed=allowed,
            )
        else:
            mask = np.zeros(len(frame), dtype=bool)
            mask[selected['candidates']] = True
            candidates = frame[mask]
        remedy = 'Pass num_context_samples to choose how many, or select the rows yourself.'
    else:
        candidates = frame
        if allowed is not None:
            known = frame[target].notna()
            if entity in predict.columns:
                known &= ~_overlap(frame[entity], predict[entity])
            candidates = _filtered(frame, known, [], allowed=allowed)
        elif selected is not None:
            mask = np.zeros(len(frame), dtype=bool)
            mask[selected['candidates']] = True
            candidates = frame[mask]
        elif entity in frame.columns and entity in predict.columns:
            if not predict.empty:
                candidates = _filtered(
                    frame, ~_overlap(frame[entity], predict[entity]), []
                )
        if selected is None and allowed is None and target in candidates:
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
