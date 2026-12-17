# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Closed facts from the actual sampled index; no native sorting is performed."""

from __future__ import annotations

import hashlib
import importlib
import struct
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import (
    Context,
    Decimal,
    FloatOperation,
    InvalidOperation,
    getcontext,
)
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sdm_client._rust import NativeBoundaryError

# Official Linux wheel binaries, mapped to their source-backed dispatch family.
# Scalar argsort predates the numeric SIMD dispatch; AVX2 alone does not select
# it in NumPy 1.26. Acquisition and source receipts are in the producer audit.
_PRODUCERS = {
    # Official aarch64 floor/newest wheels use scalar argsort.
    'c56320db46770b90d2a0dfba89fc284bad877324916fcc7328b284c49c4cb3db': (
        'scalar',
        'common_type',
        None,
    ),
    'afe8261d6f26543cda9edac9f10d7795fd3f8f61cda886393b01c70945a8801f': (
        'scalar',
        'weak_scalars',
        None,
    ),
    # Official NumPy 2.5.4 CPython 3.14 wheel, same audited source/toolchain.
    'ffdecbe5382f6499d77fbb3fd034fbf3c0ac5a5516be76044610bb41f9934e04': (
        'x86_v3_v4',
        'weak_scalars',
        None,
    ),
    'ceec5ba13ab88318632307fdd2df74f317fa293ce77be559c4298ddd1f4306b0': (
        'x86_v3_v4',
        'weak_scalars',
        None,
    ),
    'b185dfe64b07180bedc7c15fb2735b0d0f4f4e09eb9c15bd8e67f74568aebcbf': (
        'x86_v3_v4',
        'weak_scalars',
        None,
    ),
    'c535a00761735b19153a71e1702f66482838421c78f96ecc3fe2c8d060662fd9': (
        'scalar',
        'common_type',
        None,
    ),
    '6a650810a8735cbdb988f74729973740a337645dd1585fef696e73e2dbc65beb': (
        'avx512_skx_or_scalar',
        'exact_integer_pairs',
        'legacy',
    ),
    'a94d3fe5be076987c4fa70d063f06364933b7d3c96edb0d92fff3750551d30fe': (
        'avx2_skx_unconditional',
        'weak_scalars',
        'weak',
    ),
    '0fe30aa3f45af934d5cceb7adb574358a90c5359b8c491b4f54f9a1b15c918da': (
        'avx2_skx',
        'weak_scalars',
        None,
    ),
}


@lru_cache(maxsize=4)
def _producer_families(path: str) -> tuple[str, str, str | None] | None:
    return _PRODUCERS.get(hashlib.sha256(Path(path).read_bytes()).hexdigest())


def _producer(path: str) -> str | None:
    families = _producer_families(path)
    return None if families is None else families[0]


def _comparison_semantics() -> str:
    namespace = (
        'numpy.core' if np.__version__.startswith('1.') else 'numpy._core'
    )
    native = importlib.import_module(f'{namespace}._multiarray_umath')
    families = _producer_families(native.__file__)
    if families is None:
        raise NativeBoundaryError(
            'this native scalar comparison producer has not been bound to core semantics'
        )
    semantics = families[1]
    # These families identify audited binaries, not arbitrary version strings.
    required_mode = families[2]
    if required_mode is not None:
        promotion = getattr(np, '_get_promotion_state', None)
        mode = None if promotion is None else promotion()
        # Audited comparisons return Boolean outputs in both weak modes.
        # The generic weak-and-warn path adds no promotion warning here.
        if mode == 'weak_and_warn':
            mode = 'weak'
        if required_mode == 'legacy' and mode == 'weak':
            return 'weak_fixed_integer_pairs'
        if required_mode == 'weak' and mode == 'legacy':
            return 'legacy_exact_unbounded_integers'
        if mode != required_mode:
            raise NativeBoundaryError(
                'this NumPy scalar promotion mode is not yet represented by the core'
            )
    return semantics


def _profile() -> str:
    namespace = (
        'numpy.core' if np.__version__.startswith('1.') else 'numpy._core'
    )
    native = importlib.import_module(f'{namespace}._multiarray_umath')

    path = native.__file__
    if path is None:
        raise NativeBoundaryError(
            'this native index sort producer has no binary path'
        )
    family = _producer(path)
    if family is None:
        raise NativeBoundaryError(
            'this native index sort producer has not been bound to a core profile'
        )
    # These are this producer's actual dispatched groups, not CPU-name guesses.
    # Disabling AVX2 alone does not necessarily disable its X86_V3 dispatcher.
    features = native.__cpu_features__
    if family in ('avx2_skx', 'avx2_skx_unconditional'):
        suffix = '_unconditional' if family == 'avx2_skx_unconditional' else ''
        if features.get('AVX512_SKX', False):
            return 'avx512_gnu14' + suffix
        if features.get('AVX2', False):
            return 'avx2_gnu14' + suffix
        return 'scalar'
    if family == 'scalar':
        return 'scalar'
    if family == 'avx512_skx_or_scalar':
        if features.get('AVX512_SKX', False):
            return 'avx512_gnu14_network64'
        return 'scalar'
    if features.get('X86_V4', False):
        return 'avx512_gnu14'
    if features.get('X86_V3', False):
        return 'avx2_gnu14'
    return 'scalar'


def _bits(value: Any, width: int) -> int:
    if width <= 4:
        return int.from_bytes(struct.pack('>f', float(value)), 'big')
    return int.from_bytes(struct.pack('>d', float(value)), 'big')


def _scalar(value: Any) -> dict[str, Any]:
    # Preserve comparison semantics: numeric native scalars inside object arrays
    # may round mixed comparisons differently from Python integer owners.
    if type(value) in (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.ulonglong,
    ):
        return {
            'kind': 'fixed_integer',
            'signed': value.dtype.kind == 'i',
            'width': value.dtype.itemsize,
            'value': str(int(value)),
        }
    if type(value) in (np.float16, np.float32, np.float64):
        return {
            'kind': 'fixed_floating',
            'width': value.dtype.itemsize,
            'bits': int.from_bytes(value.tobytes(), sys.byteorder),
        }
    if type(value) in (np.bool_, np.str_):
        value = value.item()
    if type(value) is bool:
        return {'kind': 'boolean', 'value': value}
    if type(value) is int:
        return {'kind': 'integer', 'value': str(value)}
    if type(value) is float:
        return {'kind': 'floating', 'bits': _bits(value, 8)}
    if type(value) is str:
        return {'kind': 'text', 'points': [ord(char) for char in value]}
    if type(value) is bytes:
        return {'kind': 'bytes', 'values': list(value)}
    if type(value) is timedelta:
        return {
            'kind': 'duration',
            'days': value.days,
            'seconds': value.seconds,
            'micros': value.microseconds,
        }
    if type(value) is complex:
        return {
            'kind': 'complex',
            'real_bits': _bits(value.real, 8),
            'imag_bits': _bits(value.imag, 8),
        }
    if type(value) is Decimal and value.is_infinite():
        return {'kind': 'decimal_infinity', 'negative': value.is_signed()}
    if type(value) is Decimal and value.is_finite():
        parts = value.as_tuple()
        return {
            'kind': 'decimal',
            'negative': bool(parts.sign),
            'digits': ''.join(str(digit) for digit in parts.digits),
            'exponent': parts.exponent,
        }
    if type(value) is date:
        return {'kind': 'date', 'ordinal': value.toordinal()}
    if type(value) is datetime and (
        value.tzinfo is None or type(value.tzinfo) is timezone
    ):
        offset = value.utcoffset()
        return {
            'kind': 'date_time',
            'ordinal': value.toordinal(),
            'micros': (
                (value.hour * 3600 + value.minute * 60 + value.second)
                * 1_000_000
                + value.microsecond
            ),
            'offset_micros': (
                None
                if offset is None
                else (offset.days * 86400 + offset.seconds) * 1_000_000
                + offset.microseconds
            ),
        }
    raise NativeBoundaryError(
        'this object index comparison family is not yet represented by the core'
    )


def _array(
    values: Any, missing: list[bool], profile: str, decimal_context: Context
) -> dict[str, Any]:
    dtype = values.dtype
    result: dict[str, Any]
    if isinstance(dtype, np.dtype) and dtype.kind in 'biu':
        unsigned = dtype.kind in 'bu'
        result = {
            'kind': 'unsigned' if unsigned else 'signed',
            'values': [
                0 if absent else int(value)
                for value, absent in zip(values, missing, strict=True)
            ],
            'width': dtype.itemsize,
        }
    elif (
        isinstance(dtype, np.dtype)
        and dtype.kind == 'f'
        and dtype.itemsize <= 8
    ):
        result = {
            'kind': 'floating',
            'width': dtype.itemsize,
            'bits': [
                0 if absent else _bits(value, dtype.itemsize)
                for value, absent in zip(values, missing, strict=True)
            ],
        }
    elif (
        isinstance(dtype, np.dtype)
        and dtype.kind == 'c'
        and dtype.itemsize in (8, 16)
    ):
        width = dtype.itemsize // 2
        result = {
            'kind': 'complex',
            'width': width,
            'real_bits': [
                0 if absent else _bits(value.real, width)
                for value, absent in zip(values, missing, strict=True)
            ],
            'imag_bits': [
                0 if absent else _bits(value.imag, width)
                for value, absent in zip(values, missing, strict=True)
            ],
        }
    elif isinstance(dtype, np.dtype) and dtype.kind in 'mM':
        result = {'kind': 'temporal', 'values': values.view('i8').tolist()}
    else:
        if any(
            not absent
            and (
                type(value) is pd.Timestamp
                or type(value) is datetime
                and value.tzinfo is not None
                and type(value.tzinfo) is not timezone
            )
            for value, absent in zip(values, missing, strict=True)
        ):
            from .tabular_temporal import observe as temporal_observe

            return {
                'values': {
                    'kind': 'temporal_object',
                    'values': temporal_observe(values, missing),
                },
                'missing': missing,
                'profile': profile,
            }
        # Read object values only after their native missingness observation.
        atoms: list[dict[str, Any]] = [
            {'kind': 'integer', 'value': '0'} if absent else _scalar(value)
            for value, absent in zip(values, missing, strict=True)
        ]
        kinds = {atom['kind'] for atom in atoms}
        has_numpy_missing = any(
            absent and type(value) in (np.float16, np.float32, np.float64)
            for value, absent in zip(values, missing, strict=True)
        )
        has_float_missing = any(
            absent and type(value) is float
            for value, absent in zip(values, missing, strict=True)
        )
        if kinds & {'decimal', 'decimal_infinity'} and (
            'floating' in kinds or has_float_missing
        ):
            if type(decimal_context) is not Context:
                raise NativeBoundaryError(
                    'custom Decimal contexts are not represented'
                )
            if not kinds <= {
                'decimal',
                'decimal_infinity',
                'integer',
                'boolean',
                'floating',
            }:
                raise NativeBoundaryError(
                    'this mixed Decimal owner is not represented'
                )
            for position, (value, absent) in enumerate(
                zip(values, missing, strict=True)
            ):
                if absent:
                    if type(value) is float:
                        atoms[position] = _scalar(value)
                    elif value is None or value is pd.NA or value is pd.NaT:
                        atoms[position] = {
                            'kind': 'native_missing',
                            'owner': 'none'
                            if value is None
                            else 'ambiguous'
                            if value is pd.NA
                            else 'temporal',
                        }
                    else:
                        raise NativeBoundaryError(
                            'this missing mixed Decimal owner is not represented'
                        )
            probe_policies = {
                '2.2.2': False,
                '2.2.3': False,
                '2.3.3': False,
                '3.0.6': True,
                '3.1.0': True,
                # pandas/_libs/algos.pyx is unchanged from the audited 3.1.0 tag.
                '3.1.1': True,
                # Unchanged again: 3.1.2 changes no sorting or algos code
                # (SIMD moments, timestamps and window aggregations only).
                '3.1.2': True,
            }
            if pd.__version__ not in probe_policies:
                raise NativeBoundaryError(
                    'this Decimal probe producer is not represented'
                )
            result = {
                'kind': 'decimal_object',
                'values': atoms,
                'trap_float_operation': decimal_context.traps[FloatOperation],
                'trap_invalid_operation': decimal_context.traps[
                    InvalidOperation
                ],
                'probe_catches_invalid_operation': probe_policies[
                    pd.__version__
                ],
            }
        elif kinds & {'fixed_integer', 'fixed_floating'} or has_numpy_missing:
            if not kinds <= {
                'integer',
                'floating',
                'boolean',
                'fixed_integer',
                'fixed_floating',
            }:
                raise NativeBoundaryError(
                    'this mixed NumPy object comparison family is not yet represented by the core'
                )
            for position, (value, absent) in enumerate(
                zip(values, missing, strict=True)
            ):
                if absent:
                    if value is None or value is pd.NA or value is pd.NaT:
                        atoms[position] = {
                            'kind': 'native_missing',
                            'owner': 'none'
                            if value is None
                            else 'ambiguous'
                            if value is pd.NA
                            else 'temporal',
                        }
                    elif type(value) in (
                        float,
                        np.float16,
                        np.float32,
                        np.float64,
                    ):
                        atoms[position] = _scalar(value)
                    else:
                        raise NativeBoundaryError(
                            'this missing NumPy companion owner is not yet represented by the core'
                        )
            result = {
                'kind': 'scalar_object',
                'values': atoms,
                'semantics': 'value',
            }
            overflow = np.geterr()['over']
            if overflow in ('ignore', 'raise', 'warn', 'print'):
                result['overflow'] = overflow
        elif all(
            absent or atom['kind'] == 'text'
            for atom, absent in zip(atoms, missing, strict=True)
        ):
            result = {
                'kind': 'unicode',
                'values': [atom.get('points', []) for atom in atoms],
            }
        else:
            result = {'kind': 'object', 'values': atoms}
    return {'values': result, 'missing': missing, 'profile': profile}


def _facts(
    index: pd.Index, profile: str, decimal_context: Context
) -> dict[str, Any]:
    ordinary = (
        pd.Index,
        pd.RangeIndex,
        pd.DatetimeIndex,
        pd.TimedeltaIndex,
        pd.PeriodIndex,
        pd.CategoricalIndex,
        pd.MultiIndex,
    )
    if type(index) not in ordinary:
        raise NativeBoundaryError(
            'custom index producers are not supported for Rust sorting'
        )
    if type(index) is pd.MultiIndex:
        return {
            'values': {
                'kind': 'multi',
                'levels': [
                    _facts(level, profile, decimal_context)
                    for level in index.levels
                ],
                'codes': [code.tolist() for code in index.codes],
            },
            'missing': [False] * len(index),
            'profile': 'stable',
        }
    if type(index) is pd.CategoricalIndex:
        codes = index.codes
        return {
            'values': {
                'kind': 'categorical',
                'codes': codes.tolist(),
                'width': codes.dtype.itemsize,
            },
            'missing': (codes == -1).tolist(),
            'profile': profile,
        }
    values = index._values
    if type(values) is np.ndarray:
        return _array(
            values, pd.isna(values).tolist(), profile, decimal_context
        )
    if type(values) in (
        pd.arrays.DatetimeArray,
        pd.arrays.TimedeltaArray,
        pd.arrays.PeriodArray,
    ):
        return _array(
            values._ndarray, values.isna().tolist(), profile, decimal_context
        )
    if type(values) in (
        pd.arrays.IntegerArray,
        pd.arrays.FloatingArray,
        pd.arrays.BooleanArray,
    ):
        # Preserve nullable validity separately from any present NaN value.
        missing = values.isna().tolist()
        return _array(values._data, missing, profile, decimal_context)
    if type(values) is pd.arrays.StringArray:
        return _array(
            values._ndarray, values.isna().tolist(), profile, decimal_context
        )
    if type(values) in (
        pd.arrays.ArrowExtensionArray,
        pd.arrays.ArrowStringArray,
    ):
        import pyarrow as pa

        array = values._pa_array
        dtype = array.type
        missing = array.is_null().to_pylist()
        if (
            pa.types.is_timestamp(dtype)
            or pa.types.is_duration(dtype)
            or pa.types.is_date(dtype)
        ):
            physical = pa.int32() if pa.types.is_date32(dtype) else pa.int64()
            data = array.cast(physical).fill_null(0).to_numpy()
            return {
                'values': {'kind': 'temporal', 'values': data.tolist()},
                'missing': missing,
                'profile': 'stable',
            }
        if (
            pa.types.is_integer(dtype)
            or pa.types.is_boolean(dtype)
            or pa.types.is_floating(dtype)
        ):
            data = array.fill_null(
                False if pa.types.is_boolean(dtype) else 0
            ).to_numpy()
            return _array(data, missing, 'stable', decimal_context)
        if pa.types.is_decimal(dtype):
            return {
                'values': {
                    'kind': 'object',
                    'values': [
                        {'kind': 'boolean', 'value': False}
                        if absent
                        else _scalar(value)
                        for value, absent in zip(
                            array.to_pylist(), missing, strict=True
                        )
                    ],
                },
                'missing': missing,
                'profile': 'stable',
            }
        if (
            pa.types.is_binary(dtype)
            or pa.types.is_large_binary(dtype)
            or pa.types.is_fixed_size_binary(dtype)
        ):
            return {
                'values': {
                    'kind': 'bytes',
                    'values': [
                        [] if absent else list(value)
                        for value, absent in zip(
                            array.to_pylist(), missing, strict=True
                        )
                    ],
                },
                'missing': missing,
                'profile': 'stable',
            }
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
            return {
                'values': {
                    'kind': 'unicode',
                    'values': [
                        [] if absent else [ord(char) for char in value]
                        for value, absent in zip(
                            array.to_pylist(), missing, strict=True
                        )
                    ],
                },
                'missing': missing,
                'profile': 'stable',
            }
        raise NativeBoundaryError(
            'this Arrow index ordering family is not yet represented by the core'
        )
    raise NativeBoundaryError(
        'this index array comparison family is not yet represented by the core'
    )


def observe(
    index: pd.Index, *, decimal_context: Context | None = None
) -> dict[str, Any]:
    """Observe a sampled subset after reduction, without sorting in Python."""
    context = getcontext() if decimal_context is None else decimal_context
    return {'index': _facts(index, 'stable', context)}


def bind_profile(observation: dict[str, Any]) -> dict[str, Any]:
    """Bind retained facts only after the core requests a native sort profile."""
    profile: str | None = None

    def bind(facts: dict[str, Any]) -> dict[str, Any]:
        nonlocal profile
        values = facts['values']
        selected = facts['profile']
        if selected == 'unbound':
            if values['kind'] in (
                'scalar_object',
                'temporal_object',
                'decimal_object',
            ):
                # Object argsort uses the generic scalar implementation even
                # when this binary dispatches numeric arrays to SIMD kernels.
                selected = 'scalar'
            else:
                if profile is None:
                    profile = _profile()
                selected = profile
        result = {
            **facts,
            'profile': selected,
        }
        if values['kind'] == 'multi':
            result['values'] = {
                **values,
                'levels': [bind(level) for level in values['levels']],
            }
        return result

    return {'index': bind(observation['index'])}


def has_custom_sorter(frame: pd.DataFrame, index: pd.Index) -> bool:
    """Inspect the sampled owners without invoking sorting or reading labels."""
    import inspect

    def custom(owner: Any, names: tuple[str, ...]) -> bool:
        for name in names:
            method = inspect.getattr_static(owner, name, None)
            if method is None:
                continue
            module = (
                getattr(method, '__module__', None)
                or getattr(
                    getattr(method, '__objclass__', None), '__module__', ''
                )
                or ''
            )
            if not (
                module == 'numpy' or module.startswith(('pandas.', 'numpy.'))
            ):
                return True
        return False

    def index_custom(index: pd.Index) -> bool:
        if custom(
            index,
            ('argsort', '_sort_levels_monotonic', '_get_codes_for_sorting'),
        ):
            return True
        if isinstance(index, pd.MultiIndex):
            levels = inspect.getattr_static(index, '_levels')
            return any(index_custom(level) for level in levels)
        data = inspect.getattr_static(index, '_data', None)
        return data is not None and custom(
            data, ('argsort', '_values_for_argsort')
        )

    if custom(frame, ('sort_index',)):
        return True
    return index_custom(index)
