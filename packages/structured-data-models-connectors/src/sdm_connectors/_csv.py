# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse CSV fields without losing spelling before type inference."""

from __future__ import annotations

import io
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from sdm_connectors.sql import ConnectorError

_CODECS = {'.gz': 'gzip', '.bz2': 'bz2', '.zst': 'zstd'}


def _fields(path: str, storage_options: dict[str, Any] | None) -> pa.Table:
    """Decode once as text so even a late padded ID survives type inference."""
    lowered = path.lower()
    if (
        hasattr(csv.ConvertOptions, 'default_column_type')
        and not path.startswith('s3://')
        and lowered.endswith(('.csv', '.txt', *_CODECS))
        and not lowered.endswith(('.tar.gz', '.tar.bz2'))
    ):
        # Arrow detects compression by exact-case suffix, so name the codec.
        codec = _CODECS.get(os.path.splitext(lowered)[1])
        short_row = False

        def invalid_row(row: Any) -> str:
            nonlocal short_row
            short_row = row.actual_columns < row.expected_columns
            return 'error'

        try:
            with pa.input_stream(path, compression=codec) as source:
                return csv.read_csv(
                    source,
                    parse_options=csv.ParseOptions(
                        newlines_in_values=True, invalid_row_handler=invalid_row
                    ),
                    convert_options=csv.ConvertOptions(
                        default_column_type=pa.string(),
                        strings_can_be_null=True,
                        null_values=[''],
                    ),
                )
        except pa.ArrowInvalid:
            # Only pandas pads omitted trailing fields. Never skip a row.
            if not short_row:
                raise
    # Older Arrow versions lack a default column type. Pandas also handles
    # archives and the caller's S3 storage options.
    frame = pd.read_csv(
        path,
        storage_options=storage_options,
        dtype='string[pyarrow]',
        keep_default_na=False,
        na_values=[''],
    )
    return pa.Table.from_pandas(frame, preserve_index=False)


def _infer(values: pa.ChunkedArray) -> pa.ChunkedArray:
    if values.null_count == len(values):
        return values
    # Arrow's numeric casts accept padded and hexadecimal IDs. A single
    # occurrence, even in the last block, makes the original column text.
    tokens = pc.utf8_trim_whitespace(values)
    for block in tokens.chunks:
        if pc.any(
            pc.match_substring_regex(block, r'^[+-]?0([0-9]+$|[xX])')
        ).as_py():
            return values
    if pc.any(pc.starts_with(tokens, '+')).as_py():
        tokens = pc.replace_substring_regex(tokens, r'^\+([0-9])', r'\1')
    with suppress(pa.ArrowInvalid):
        return pc.cast(tokens, pa.int64())
    try:
        numbers = pc.cast(tokens, pa.float64())
    except pa.ArrowInvalid:
        if pc.all(
            pc.match_substring_regex(values, '(?i)^(true|false)$')
        ).as_py():
            return pc.cast(values, pa.bool_())
        return values

    if pc.any(pc.is_nan(numbers)).as_py():
        return values
    if pc.any(pc.greater_equal(pc.abs(numbers), 2**53)).as_py():
        # Keep large integers exact, even alongside decimals or out of range.
        if pc.any(pc.match_substring_regex(tokens, r'^-?[0-9]{16,}$')).as_py():
            with suppress(pa.ArrowInvalid):
                return pc.cast(tokens, pa.uint64())
            return values
        infinite = pc.filter(tokens, pc.is_inf(numbers))
        if (
            len(infinite)
            and not pc.all(
                pc.match_substring_regex(infinite, '(?i)^[+-]?inf(inity)?$')
            ).as_py()
        ):
            return values
    return numbers


def read_csv(
    path: str,
    storage_options: dict[str, Any] | None,
    text_columns: Sequence[str],
    missing_values: Mapping[str, Sequence[str]] | None,
) -> pa.Table:
    def strings(items: Any) -> bool:
        return (
            isinstance(items, Sequence)
            and not isinstance(items, (str, bytes))
            and all(isinstance(item, str) for item in items)
        )

    markers = {} if missing_values is None else missing_values
    if (
        not strings(text_columns)
        or not isinstance(markers, Mapping)
        or not all(
            isinstance(key, str) and strings(items)
            for key, items in markers.items()
        )
    ):
        raise ConnectorError(
            'Expected CSV column names and lists of text markers',
            code='INVALID_CONNECTOR_ARGS',
        )
    fields = _fields(path, storage_options)
    names = fields.column_names
    if '' in names or len(set(names)) != len(names):
        # Preserve pandas naming for blank or repeated headers without
        # reopening the file or sending any data rows back through pandas.
        header = pd.DataFrame(columns=names).to_csv(index=False)
        names = list(pd.read_csv(io.StringIO(header), nrows=0).columns)
        fields = fields.rename_columns(names)
    text = set(text_columns)
    unknown = (text | set(markers)) - set(names)
    if unknown:
        raise ConnectorError(
            f'Unknown CSV columns {sorted(unknown)}',
            code='INVALID_CONNECTOR_ARGS',
        )

    def decode(name: str) -> pa.ChunkedArray:
        column = fields[name]
        if missing := markers.get(name):
            match = (
                pc.equal(column, missing[0])
                if len(missing) == 1
                else pc.is_in(
                    column, value_set=pa.array(missing, type=column.type)
                )
            )
            column = pc.if_else(match, None, column)
        return column if name in text else _infer(column)

    # Cast independent columns in parallel only for large inputs.
    if fields.nbytes >= 8 * 1024 * 1024 and len(names) > 1:
        with ThreadPoolExecutor(max_workers=min(pa.cpu_count(), 8)) as pool:
            columns = list(pool.map(decode, names))
    else:
        columns = [decode(name) for name in names]
    return pa.Table.from_arrays(columns, names=names)
