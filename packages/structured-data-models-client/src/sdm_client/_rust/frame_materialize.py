# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-less materialization: typed frames in, existing request bytes out.

The native graph is retained by one RelationalMaterializer, just as its old
engine graph was. Rust owns graph construction, sampling and model policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sdm_client._rust import codec, errors, results
from sdm_client._rust.materialize import (
    TAKEN,
    VALUED,
    _anchor,
    _candidates,
    _context_anchor,
    _indices,
    unpack,
)
from sdm_client._rust.run import run
from sdm_client._rust.spec import held_schema
from sdm_client.context_report import ContextReport


def _graph(materializer: Any) -> Any:
    schema = materializer.schema
    formats = tuple(
        (table.name, column.name, column.timestamp_format)
        for table in schema.tables.values()
        for column in table.columns.values()
        if column.timestamp_format is not None
    )
    if (
        materializer._core_frame_graph is not None
        and materializer._core_frame_formats == formats
    ):
        return materializer._core_frame_graph
    import pyarrow as pa
    from pandas.api.types import is_unsigned_integer_dtype

    from sdm_client.schema import composite_links_of

    names = list(schema.tables)
    composite_columns = {
        (table.name, column)
        for table in schema.tables.values()
        if isinstance(table.primary_key, (tuple, list))
        and len(table.primary_key) > 1
        for column in table.primary_key
    }
    composite_columns.update(
        (end['table'], end['column'])
        for link in composite_links_of(schema)
        for end in link
    )
    attachments: dict[int, Any] = {
        1: codec.attachment(held_schema(schema)),
        2: codec.attachment(names),
    }
    ids = []
    for number, name in enumerate(names, start=3):
        table = schema[name]
        arrays = []
        for column, description in table.columns.items():
            values = table.data[column]
            # Wide unsigned keys retain their physical type until the native
            # frame graph folds them. Its model-facing feature still uses text.
            wide_unsigned = (
                (name, column) in composite_columns
                and is_unsigned_integer_dtype(values.dtype)
                and values.dtype.itemsize == 8
            )
            if description.dtype == 'string' and not wide_unsigned:
                # The schema already chose text semantics. Native object
                # columns may mix numbers and strings; Arrow inference must
                # not reinterpret them as a numeric column. Nullable string
                # conversion retains missing values rather than spelling them.
                values = values.astype('string')
                array = pa.array(values, type=pa.string())
            else:
                array = pa.array(values)
            if pa.types.is_dictionary(array.type):
                array = array.dictionary_decode()
            if pa.types.is_large_string(array.type):
                # Pandas may export text with 64-bit offsets even when its
                # held meaning is a timestamp. The frame wire uses UTF-8.
                array = array.cast(pa.string())
            arrays.append(array)
        attachments[number] = pa.Table.from_arrays(
            arrays, names=list(table.columns)
        )
        ids.append(number)
    finished = run(
        {'op': 'prepare_frame_graph', 'schema': 1, 'names': 2, 'tables': ids},
        attachments,
    )
    result = results.expect(finished.result, results.PreparedFrameGraph)
    materializer._sanitization_report = result.sanitization
    materializer._core_frame_graph = finished.take(result.graph)
    materializer._core_frame_formats = formats
    return materializer._core_frame_graph


def gather(
    materializer: Any,
    query: Any,
    indices: Sequence[Any] | None,
    num_context_samples: int | None,
    options: dict[str, Any],
    candidates: Sequence[Any] | None = None,
    context_indices: Sequence[Any] | None = None,
) -> tuple[
    tuple[dict[str, Any], ...],
    results.QueryFacts,
    results.CoreRequest,
    ContextReport,
    list[Any] | None,
]:
    # Waiting here releases the GIL and does not occupy the Rust executor.
    # Include initialization: concurrent first callers must publish one graph.
    with materializer._core_frame_lock:
        return _gather_locked(
            materializer,
            query,
            indices,
            num_context_samples,
            options,
            candidates,
            context_indices,
        )


def _gather_locked(
    materializer: Any,
    query: Any,
    indices: Sequence[Any] | None,
    num_context_samples: int | None,
    options: dict[str, Any],
    candidates: Sequence[Any] | None,
    context_indices: Sequence[Any] | None,
) -> tuple[
    tuple[dict[str, Any], ...],
    results.QueryFacts,
    results.CoreRequest,
    ContextReport,
    list[Any] | None,
]:
    return unpack(
        gather_run(
            materializer,
            query,
            indices,
            num_context_samples,
            options,
            candidates,
            context_indices,
        )
    )


def gather_run(
    materializer: Any,
    query: Any,
    indices: Sequence[Any] | None,
    num_context_samples: int | None,
    options: dict[str, Any],
    candidates: Sequence[Any] | None,
    context_indices: Sequence[Any] | None,
    *,
    candidate_prediction: dict[str, Any] | None = None,
    model_endpoints: Any = None,
) -> Any:
    from sdm_client import decompose

    anchor = options.get('anchor_time')
    call = {
        'query': query.question(),
        'candidates': None if candidates is None else _candidates(candidates),
        'anchor_time': _anchor(anchor),
        'anchor_entity': isinstance(anchor, str) and anchor == 'entity',
        'seed': codec.seed(options.get('random_seed')),
        'unseeded': 'random_seed' in options and options['random_seed'] is None,
        'options': sorted(set(options) - TAKEN),
        'most_parts': max(0, min(int(decompose.MOST_PARTS), 2**32 - 1)),
    }
    if candidate_prediction is not None:
        call['candidate_prediction'] = candidate_prediction
    attachments = {
        1: _graph(materializer),
        2: codec.attachment(call),
        4: codec.attachment(
            named=True,
            option_values=True,
            value={
                'num_context_samples': num_context_samples,
                **{
                    name: options[name]
                    for name in sorted(set(options) & VALUED)
                },
                **_context_anchor(options),
            },
        ),
    }
    operation = {
        'op': 'materialize_frames',
        'graph': 1,
        'input': 2,
        'values': 4,
    }
    if indices is not None:
        operation['indices'] = 3
        attachments[3] = _indices(indices)
    if context_indices is not None:
        operation['context_indices'] = 5
        attachments[5] = _indices(context_indices)
    with errors.holding(
        inference_option=lambda fields: options['inference_config'][
            fields['key']
        ]
    ):
        finished = run(
            operation,
            attachments,
            model_endpoints=model_endpoints,
        )
    return finished
