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

The same holds along a chain of links: with each event belonging to a session
and each session to a user, the filter counts the events each user reaches
through its sessions.
"""

from __future__ import annotations

import warnings
from typing import Any

import duckdb
import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource
from generated_sources import arrow, opened

from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
)
from sdm_client.errors import StructuredDataError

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


def sessions() -> pd.DataFrame:
    """One session for each user, `sid` 1000 above its `uid`."""
    return pd.DataFrame(
        {'sid': range(1100, 1100 + USERS), 'uid': users()['uid']}
    )


def chained_events() -> pd.DataFrame:
    """The events, each referring to its user's session."""
    frame = events()
    frame['uid'] += 1000
    return frame.rename(columns={'uid': 'sid'})


def in_memory(chain: bool) -> Schema:
    tables = {'users': users()}
    keys = {'users': 'uid', 'events': 'eid'}
    if chain:
        tables |= {'sessions': sessions(), 'events': chained_events()}
        keys['sessions'] = 'sid'
        links = [
            Relationship('events', 'sid', 'sessions', 'sid'),
            Relationship('sessions', 'uid', 'users', 'uid'),
        ]
    else:
        tables['events'] = events()
        links = [Relationship('events', 'uid', 'users', 'uid')]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            tables,
            primary_keys=keys,
            time_columns={'events': 'ts'},
            relationships=links,
        )


def in_duckdb(chain: bool) -> Schema:
    connection = duckdb.connect()
    connection.register('given_users', users())
    connection.execute('CREATE TABLE users (uid BIGINT PRIMARY KEY)')
    connection.execute('INSERT INTO users SELECT * FROM given_users')
    connection.unregister('given_users')
    if chain:
        connection.register('given_sessions', sessions())
        connection.register('given_events', chained_events())
        connection.execute(
            'CREATE TABLE sessions (sid BIGINT PRIMARY KEY, '
            'uid BIGINT REFERENCES users(uid))'
        )
        connection.execute('INSERT INTO sessions SELECT * FROM given_sessions')
        connection.unregister('given_sessions')
        parent = 'sid BIGINT REFERENCES sessions(sid)'
    else:
        connection.register('given_events', events())
        parent = 'uid BIGINT REFERENCES users(uid)'
    connection.execute(
        f'CREATE TABLE events (eid BIGINT PRIMARY KEY, {parent}, '
        'ts TIMESTAMP, amt DOUBLE)'
    )
    connection.execute('INSERT INTO events SELECT * FROM given_events')
    connection.unregister('given_events')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(DuckDBSource(connection))


PATHS = {'in_memory': in_memory, 'duckdb': in_duckdb}
ROUTES = {'one_link': False, 'chain': True}
#: The path each route's queries write from a user to its events.
WRITTEN = {
    'one_link': '',
    'chain': 'sessions.uid -> sessions.sid -> events.sid -> ',
}

FILTERS = {
    'count': 'COUNT({path}events.*, {start}, 0, days) > 0',
    'sum': 'SUM({path}events.amt, {start}, 0, days) > 0',
}


def context(schema: Schema, start: Any, kind: str, route: str) -> pd.DataFrame:
    path = WRITTEN[route]
    query = (
        f'PREDICT SUM({path}events.amt, 0, 30, days) FOR EACH users.uid WHERE '
        + FILTERS[kind].format(path=path, start=start)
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


@pytest.mark.parametrize('route', sorted(ROUTES))
@pytest.mark.parametrize('kind', sorted(FILTERS))
@pytest.mark.parametrize('path', sorted(PATHS))
def test_an_unbounded_past_window_keeps_what_a_direct_count_keeps(
    path: str, kind: str, route: str
) -> None:
    schema = PATHS[path](ROUTES[route])
    kept = context(schema, '-INF', kind, route)

    assert len(kept) > 0
    assert kept_by_a_direct_count(kept).all(), kept[
        ~kept_by_a_direct_count(kept)
    ]
    # The filter bites: users without events, and users whose first event is
    # after an anchor, are left out at that anchor.
    assert not kept['uid'].ge(100 + WITH_EVENTS).any()
    assert kept.groupby('anchor')['uid'].nunique().nunique() > 1
    # A finite window longer than all of the data keeps the same examples.
    covering = context(schema, COVERING, kind, route)
    key = ['anchor', 'uid']
    assert (
        kept.sort_values(key)
        .reset_index(drop=True)
        .equals(covering.sort_values(key).reset_index(drop=True))
    )


CUTOFF = pd.Timestamp('2024-03-01')
TICK = pd.Timedelta(microseconds=1)
DAY = pd.Timedelta(days=1)
PAID = "COUNT(Orders.* WHERE Orders.Status = 'paid', -INF, 0)"
TARGET = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'


def paid_order_tables():
    """Twelve distinct histories, repeated to exceed a source's scan batch.

    Sales and orders have independent clocks. An ancient paid order must
    count; cancelled, undated, missing and future orders must not. The two
    cutoffs have orders exactly on either side at microsecond precision.
    """
    histories = [
        (0, pd.Timestamp('1900-01-01'), 'paid'),
        (1, CUTOFF, 'paid'),
        (2, CUTOFF + TICK, 'paid'),
        (3, CUTOFF - DAY, 'cancelled'),
        # Customer 4 has no orders.
        (5, CUTOFF - TICK, 'paid'),
        (5, CUTOFF, 'cancelled'),
        (6, CUTOFF + DAY, 'paid'),
        (7, CUTOFF + DAY + TICK, 'paid'),
        (7, CUTOFF + 2 * DAY, 'refunded'),
        (8, CUTOFF - 30 * DAY, 'paid'),
        (9, CUTOFF - 30 * DAY + TICK, 'paid'),
        (10, pd.NaT, 'paid'),
        (11, CUTOFF + DAY - TICK, 'paid'),
    ]
    orders = pd.DataFrame(
        [
            (customer + block, at, status)
            for block in (0, 12)
            for customer, at, status in histories
        ],
        columns=['CustomerKey', 'OrderedAt', 'Status'],
    )
    orders.insert(0, 'OrderKey', range(len(orders)))
    sales = pd.DataFrame(
        [
            (customer, CUTOFF + offset, (customer + 1) * amount)
            for customer in range(24)
            for offset, amount in (
                (-60 * DAY, 1000.0),
                (pd.Timedelta(0), 1000.0),
                (TICK, 2.0),
                (DAY, 3.0),
                (DAY + TICK, 5.0),
                (30 * DAY, 7.0),
                (30 * DAY + TICK, 11.0),
                (31 * DAY, 13.0),
                (60 * DAY, 1000.0),
            )
        ],
        columns=['CustomerKey', 'PurchasedAt', 'Amount'],
    )
    sales.insert(0, 'SaleKey', range(len(sales)))
    return {
        'Customers': pd.DataFrame(
            {'CustomerKey': range(24), 'Enabled': [1, 0] * 12}
        ),
        'Orders': orders,
        'Sales': sales,
    }


@pytest.fixture(params=SOURCES)
def paid_order_schema(request, tmp_path):
    tables = paid_order_tables()
    options = dict(
        primary_keys={
            'Customers': 'CustomerKey',
            'Orders': 'OrderKey',
            'Sales': 'SaleKey',
        },
        time_columns={'Orders': 'OrderedAt', 'Sales': 'PurchasedAt'},
        relationships=[
            Relationship(table, 'CustomerKey', 'Customers', 'CustomerKey')
            for table in ('Orders', 'Sales')
        ],
    )
    if request.param == 'partial':
        source = PartialPartnerSource(
            {name: arrow(table) for name, table in tables.items()}
        )
        yield Schema.from_source(source, **options)
        assert {'preview', 'time_bounds', 'scan'} <= set(source.asked)
        assert set(source.asked) <= {
            'describe',
            'preview',
            'time_bounds',
            'scan',
        }
        return
    with opened(request.param, tables, tmp_path) as source:
        yield (
            Schema.from_data(tables, **options)
            if source is None
            else Schema.from_source(source, **options)
        )


@pytest.mark.parametrize(
    'condition,first,second',
    [
        (f'{PAID} > 0', {0, 1, 5, 8, 9}, {0, 1, 2, 5, 6, 8, 9, 11}),
        (f'{PAID} = 0', {2, 3, 4, 6, 7, 10, 11}, {3, 4, 7, 10}),
        (
            f'{PAID} > 0 AND Customers.Enabled = 1',
            {0, 8},
            {0, 2, 6, 8},
        ),
        (
            f'{PAID} > 0 OR Customers.Enabled = 1',
            {0, 1, 2, 4, 5, 6, 8, 9, 10},
            {0, 1, 2, 4, 5, 6, 8, 9, 10, 11},
        ),
        (f'NOT ({PAID} > 0)', {2, 3, 4, 6, 7, 10, 11}, {3, 4, 7, 10}),
        (
            PAID.replace('-INF, 0', '-30, 0, days') + ' > 0',
            {1, 5, 9},
            {1, 2, 5, 6, 11},
        ),
        (PAID.replace("'paid'", "'refunded'") + ' > 0', set(), set()),
    ],
    ids=['paid', 'zero', 'and', 'or', 'not', 'finite', 'no_matches'],
)
def test_paid_order_filter_respects_each_cutoff_and_combined_conditions(
    paid_order_schema, condition, first, second
):
    query = PredictiveQuery(TARGET + ' WHERE ' + condition, paid_order_schema)
    for cutoff, expected, total in (
        (CUTOFF, first, 17.0),
        (CUTOFF + DAY, second, 36.0),
    ):
        labels = query.labels(100, anchor_time=cutoff)
        # Independent, exact membership catches false negatives as well as
        # future/extra rows. Target bounds remain (anchor, anchor + 30 days].
        wanted = {
            customer + block for customer in expected for block in (0, 12)
        }
        assert len(labels) == len(wanted)
        assert dict(zip(labels.ENTITY, labels.TARGET, strict=True)) == {
            customer: (customer + 1) * total for customer in wanted
        }
        assert set(pd.to_datetime(labels.ANCHOR_TIMESTAMP)) <= {cutoff}


def test_materialized_paid_order_context_uses_its_own_cutoff(paid_order_schema):
    query = PredictiveQuery(TARGET + f' WHERE {PAID} > 0', paid_order_schema)
    for cutoff, periods in (
        (CUTOFF, [({0, 1, 5, 8, 9}, 17.0), ({0, 8}, 1000.0), ({0}, 0.0)]),
        (
            CUTOFF + DAY,
            [
                ({0, 1, 2, 5, 6, 8, 9, 11}, 36.0),
                ({0, 8, 9}, 1005.0),
                ({0}, 0.0),
            ],
        ),
    ):
        request = query.materialize(
            indices=[0, 1],
            model=KumoRelational(),
            anchor_time=CUTOFF + 60 * DAY,
            context_anchor_time=cutoff,
            num_context_samples=24,
        )
        context = request.context.instance_table
        # Materialization rolls back by the 30-day target period. Each
        # example must use that period's cutoff, not the latest one or the
        # prediction time. These requests exhaust the available examples.
        wanted = {
            (cutoff - period * 30 * DAY, customer + block): (
                customer + block + 1
            )
            * total
            for period, (customers, total) in enumerate(periods)
            for customer in customers
            for block in (0, 12)
        }
        assert len(context) == len(wanted)
        assert {
            (pd.Timestamp(anchor), customer): target
            for anchor, customer, target in zip(
                context['__kumo_anchor_time'],
                context['__kumo_entity_ref_0'],
                context['TARGET'],
                strict=True,
            )
        } == wanted
        assert request.predict_rows == 2


@pytest.mark.parametrize('window', ['-INF, 0', '-INF, 30', '-30, 0'])
def test_unbounded_past_filter_does_not_allow_a_past_target(window):
    with pytest.raises(StructuredDataError, match='looks back') as caught:
        PredictiveQuery(
            f'PREDICT SUM(events.amt, {window}, days) FOR EACH users.uid',
            in_memory(False),
        ).labels(10, anchor_time=START)
    assert caught.value.code == 'INVALID_REQUEST'
