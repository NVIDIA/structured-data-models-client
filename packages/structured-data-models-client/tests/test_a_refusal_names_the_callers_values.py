# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refusal names the caller's own values, alike on every source.

A key that repeats is refused showing a value it repeats, whether the frame
is checked when the schema is built or when a key is set. Indices that name
no row are refused naming them, in the same words on frames as on a
database. The same cases as `ARefusalNamesTheCallersValuesTest.java`.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pyarrow as pa
import pytest

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')


@pytest.mark.parametrize(
    ('keys', 'shown'), [([1, 1, 2], 'e.g. 1.'), (['a', 'a', 'b'], "e.g. 'a'.")]
)
def test_a_repeated_key_is_refused_showing_a_value_it_repeats(keys, shown):
    frame = pd.DataFrame({'k': keys, 'v': [1, 2, 3]})
    with pytest.raises(StructuredDataError) as raised:
        Schema.from_data({'t': frame}, primary_keys={'t': 'k'})
    assert shown in str(raised.value), str(raised.value)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        keyless = Schema.from_data({'t': frame})
    with pytest.raises(StructuredDataError) as raised:
        keyless['t'].primary_key = 'k'
    assert shown in str(raised.value), str(raised.value)


def tables() -> dict[str, pd.DataFrame]:
    return {
        'c': pd.DataFrame({'cid': [10, 11, 12]}),
        'o': pd.DataFrame(
            {
                'oid': range(9),
                'cid': [10, 11, 12] * 3,
                'at': [ANCHOR - pd.Timedelta(days=i * 5) for i in range(9)],
            }
        ),
    }


GIVEN = {
    'relationships': [Relationship('o', 'cid', 'c', 'cid')],
    'primary_keys': {'c': 'cid', 'o': 'oid'},
    'time_columns': {'o': 'at'},
}


def frames() -> Schema:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(tables(), **GIVEN)


def database() -> Schema:
    duckdb = pytest.importorskip('duckdb')
    from sdm_client import DuckDBSource

    connection = duckdb.connect()
    for name, table in tables().items():
        connection.register('frame', pa.Table.from_pandas(table))
        connection.execute(f'CREATE TABLE {name} AS SELECT * FROM frame')
        connection.unregister('frame')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(DuckDBSource(connection), **GIVEN)


def refusal(schema: Schema) -> StructuredDataError:
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(
            'PREDICT COUNT(o.*, 0, 30, days) FOR EACH c.cid', schema
        ).materialize(
            indices=[10, 99, 98], model=KumoRelational(), anchor_time=ANCHOR
        )
    return raised.value


def test_indices_naming_no_row_are_refused_alike_on_frames_and_a_database():
    on_frames, on_database = refusal(frames()), refusal(database())
    assert str(on_frames) == str(on_database)
    assert '99' in str(on_frames) and '98' in str(on_frames), str(on_frames)
    assert 'sanitization' not in str(on_frames)


@pytest.mark.parametrize('how', ['from_data', 'append'])
def test_a_relationship_of_several_columns_a_side_is_refused_saying_how(how):
    """A Relationship given several columns a side, paired only by their
    order, is refused. The refusal shows the form that pairs each column
    with the one it names. Every way a relationship arrives refuses it so,
    never as a message the core cannot read."""
    tables = {
        'p': pd.DataFrame({'a': [1, 2], 'b': [1, 1]}),
        'c': pd.DataFrame({'id': [1], 'a': [1], 'b': [1]}),
    }
    link = Relationship('c', ['a', 'b'], 'p', ['a', 'b'])
    with pytest.raises(StructuredDataError) as raised:
        if how == 'from_data':
            Schema.from_data(tables, relationships=[link])
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                schema = Schema.from_data(tables)
            schema.relationships[:] = [link]
    message = str(raised.value)
    assert raised.value.code == 'INVALID_REQUEST', message
    assert "Relationship('c', {'a': 'a', 'b': 'b'}, 'p')" in message, message
    assert 'by their order' in message, message
