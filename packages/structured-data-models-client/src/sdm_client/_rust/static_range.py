# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt explicit range options to shared Rust label extraction."""

from dataclasses import asdict
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa

from sdm_client._rust import codec, host_providers
from sdm_client._rust.frame_materialize import _graph
from sdm_client._rust.materialize import _anchor
from sdm_client._rust.run import run
from sdm_client._rust.spec import held_schema
from sdm_client.errors import StructuredDataError
from sdm_client.static_range import StaticRangeTarget

if TYPE_CHECKING:
    from sdm_client.schema import Schema


def extract(schema: 'Schema', target: StaticRangeTarget) -> pd.DataFrame:
    from sdm_client.materializers.relational import RelationalMaterializer

    if not isinstance(target, StaticRangeTarget):
        raise StructuredDataError(
            'target must be a StaticRangeTarget', code='INVALID_REQUEST'
        )
    call = asdict(target)
    for name in ('observed_start', 'observed_end'):
        value = getattr(target, name)
        if not isinstance(value, pd.Timestamp) or pd.isna(value):
            raise StructuredDataError(
                f'{name} must be a pandas.Timestamp', code='INVALID_REQUEST'
            )
        call[name] = _anchor(value)
    provider = None
    owner = None
    if schema.source is None:
        owner = RelationalMaterializer(schema)
        attached = _graph(owner)
        source = {'source': 'frames', 'graph': 1}
    else:
        choice, provider = host_providers.chosen(schema.source)
        attached = codec.attachment(held_schema(schema))
        source = {'source': 'sql', 'provider': choice, 'schema': 1}
    finished = run(
        {'op': 'static_range_labels', 'source': source, 'input': 2},
        {1: attached, 2: codec.attachment(call)},
        provider=provider,
    )
    if finished.result.get('op') != 'labels':
        raise StructuredDataError(
            'unexpected labels result', code='INTERNAL_ERROR'
        )
    with pa.RecordBatchReader._import_from_c_capsule(
        finished.take(finished.result['data']).__arrow_c_stream__()
    ) as reader:
        table = reader.read_all()
    frame = table.to_pandas()
    if pa.types.is_struct(table.schema.field('ENTITY').type):
        keys = table.column('ENTITY').combine_chunks()
        frame['ENTITY'] = list(
            zip(
                *(
                    keys.field(i).to_pylist()
                    for i in range(keys.type.num_fields)
                ),
                strict=True,
            )
        )
    return frame
