# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit boolean flags preserve zero/nonzero/null across Source boundaries."""

from contextlib import contextmanager

import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource, PartnerLikeSource, opened

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)


@contextmanager
def flags(source, tmp_path):
    tables = {
        'users': pd.DataFrame({'uid': range(5)}),
        'events': pd.DataFrame(
            {
                'eid': range(15),
                'uid': list(range(5)) * 3,
                'day': pd.to_datetime(
                    ['2024-02-01'] * 5 + ['2024-03-02'] * 5 + ['2024-05-01'] * 5
                ),
                'weekend': pd.array([0, 1, None, 2, -1] * 3, dtype='Int64'),
            }
        ),
    }
    if source in ('custom', 'extra'):
        cls = InMemorySource if source == 'custom' else PartnerLikeSource
        yield cls({n: pa.Table.from_pandas(f) for n, f in tables.items()})
    else:
        with opened(source, tables, tmp_path) as backend:
            yield backend


@pytest.mark.parametrize(
    'source', ['custom', 'extra', 'sqlite', 'duckdb', 'postgres']
)
@pytest.mark.parametrize('boolean', [False, True])
def test_integer_and_explicit_boolean_flags(source, boolean, tmp_path):
    with flags(source, tmp_path) as backend:
        schema = Schema.from_source(
            backend,
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'day'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
        )
        if boolean:
            schema['events']['weekend'].dtype = 'bool'
        else:
            with pytest.raises(
                StructuredDataError, match='type int.*type bool'
            ):
                PredictiveQuery(
                    'PREDICT COUNT(events.* WHERE events.weekend = true, 0, 30, days) FOR EACH users.uid',
                    schema,
                ).labels(10, anchor_time=pd.Timestamp('2024-03-01'))
        for literal, wanted in (
            [('true', {1, 3, 4}), ('false', {0})]
            if boolean
            else [('1', {1}), ('2', {3})]
        ):
            labels = PredictiveQuery(
                f'PREDICT COUNT(events.* WHERE events.weekend = {literal}, 0, 30, days) FOR EACH users.uid',
                schema,
            ).labels(10, anchor_time=pd.Timestamp('2024-03-01'))
            assert labels.set_index('ENTITY').TARGET.to_dict() == {
                i: int(i in wanted) for i in range(5)
            }
            selected = PredictiveQuery(
                f'PREDICT events.uid FOR EACH events.eid WHERE events.weekend = {literal}',
                schema,
            ).labels(100, anchor_time=pd.Timestamp('2024-03-01'))
            assert selected.set_index('ENTITY').TARGET.to_dict() == {
                i: i for i in wanted
            }
