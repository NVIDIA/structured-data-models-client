# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An entity filter over a window with no start.

`WHERE COUNT(events.*, -INF, 0, days) > 0` keeps the entities with an event at
or before each example's anchor, however long before. The same filter over a
finite window, `-1000, 0`, worked; the open one failed with INTERNAL_ERROR, on
every aggregation, on the in-memory and the source path alike.

Each user's first event comes ten days after the previous user's, and the last
ten users have none, so the filter keeps a different set at each anchor. The
examples kept are checked against a direct computation in pandas, and against
the same filter over a finite window longer than all of the data.
"""

from __future__ import annotations

import warnings
from typing import Any

import duckdb
import pandas as pd
import pytest

from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
)

START = pd.Timestamp('2024-01-01')
USERS = 40
WITH_EVENTS = 30  # Users 100 to 129 have events; 130 to 139 never do.
EVENTS_EACH = 10
INDICES = [101, 102]
CONTEXT = 200
# Longer than all of the data, so it keeps what the open window keeps.
COVERING = -1000


def users() -> pd.DataFrame:
    return pd.DataFrame({'uid': range(100, 100 + USERS)})


def events() -> pd.DataFrame:
    rows = [
        (100 + u, START + pd.Timedelta(days=10 * u + 7 * k), float(k + 1))
        for u in range(WITH_EVENTS)
        for k in range(EVENTS_EACH)
    ]
    frame = pd.DataFrame(rows, columns=['uid', 'ts', 'amt'])
    frame.insert(0, 'eid', range(len(frame)))
    return frame


def in_memory() -> Schema:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            {'users': users(), 'events': events()},
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'ts'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
        )


def in_duckdb() -> Schema:
    connection = duckdb.connect()
    connection.register('given_users', users())
    connection.register('given_events', events())
    connection.execute('CREATE TABLE users (uid BIGINT PRIMARY KEY)')
    connection.execute('INSERT INTO users SELECT * FROM given_users')
    connection.execute(
        'CREATE TABLE events (eid BIGINT PRIMARY KEY, '
        'uid BIGINT REFERENCES users(uid), ts TIMESTAMP, amt DOUBLE)'
    )
    connection.execute('INSERT INTO events SELECT * FROM given_events')
    connection.unregister('given_users')
    connection.unregister('given_events')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(DuckDBSource(connection))


PATHS = {'in_memory': in_memory, 'duckdb': in_duckdb}

FILTERS = {
    'count': 'COUNT(events.*, {start}, 0, days) > 0',
    'sum': 'SUM(events.amt, {start}, 0, days) > 0',
}


def context(schema: Schema, start: Any, kind: str) -> pd.DataFrame:
    query = (
        'PREDICT SUM(events.amt, 0, 30, days) FOR EACH users.uid WHERE '
        + FILTERS[kind].format(start=start)
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema).materialize(
            indices=INDICES, model=KumoRelational(), num_context_samples=CONTEXT
        )
    table = request.context.instance_table
    return pd.DataFrame(
        {
            'uid': table['__kumo_entity_ref_0'].astype('int64'),
            'anchor': pd.to_datetime(table['__kumo_anchor_time']),
        }
    )


def kept_by_a_direct_count(examples: pd.DataFrame) -> pd.Series:
    """Whether each example's entity has an event at or before its anchor."""
    first = events().groupby('uid')['ts'].min()
    return examples.apply(
        lambda row: (
            row['uid'] in first.index and first[row['uid']] <= row['anchor']
        ),
        axis=1,
    )


@pytest.mark.parametrize('kind', sorted(FILTERS))
@pytest.mark.parametrize('path', sorted(PATHS))
def test_an_unbounded_past_window_keeps_what_a_direct_count_keeps(
    path: str, kind: str
) -> None:
    schema = PATHS[path]()
    kept = context(schema, '-INF', kind)

    assert len(kept) > 0
    assert kept_by_a_direct_count(kept).all(), kept[
        ~kept_by_a_direct_count(kept)
    ]
    # The filter bites: users without events, and users whose first event is
    # after an anchor, are left out at that anchor.
    assert not kept['uid'].ge(100 + WITH_EVENTS).any()
    assert kept.groupby('anchor')['uid'].nunique().nunique() > 1
    # A finite window longer than all of the data keeps the same examples.
    covering = context(schema, COVERING, kind)
    key = ['anchor', 'uid']
    assert (
        kept.sort_values(key)
        .reset_index(drop=True)
        .equals(covering.sort_values(key).reset_index(drop=True))
    )
