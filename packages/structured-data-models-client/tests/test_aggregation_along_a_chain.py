# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An aggregation over a table more than one link away from the entity.

`SUM(details.amount, 0, 30, days) FOR EACH territories.tid`, where each detail
belongs to an order and each order to a territory, has one answer: follow the
links up from details to territories and add up the details each territory
reaches. When exactly one shortest route of child-to-parent links joins the
two tables, the client follows it. The window is the aggregated table's own:
a detail counts when the detail falls in it, whenever its order was placed.

Two shortest routes are two different questions, so that is still refused,
and the refusal names both.

Each label is checked against a direct computation in pandas, at every anchor
the context holds.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Relative to ANCHOR. 5, 15 and 25 fall in its window; none sits on an edge
# of the window at ANCHOR or at the anchors a month and two months earlier.
OFFSETS = [-20, 5, 15, 25, 40, 60]
TERRITORIES = 5  # The last one has no orders.
ORDERS = 12  # The last one has no territory.
DETAILS = 40  # The last one has no order.


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def territories() -> pd.DataFrame:
    return pd.DataFrame(
        {'tid': range(TERRITORIES), 'name': list('abcde')[:TERRITORIES]}
    )


def orders() -> pd.DataFrame:
    """Even orders are placed inside the window at ANCHOR and odd ones well
    before it, so a window read off the orders' own time disagrees with one
    read off the details'."""
    return pd.DataFrame(
        {
            'oid': range(ORDERS),
            'tid': pd.array(
                [i % 4 if i != ORDERS - 1 else None for i in range(ORDERS)],
                dtype='Int64',
            ),
            'sid': [i % 3 for i in range(ORDERS)],
            'placed': [_days(10 if i % 2 == 0 else -61) for i in range(ORDERS)],
        }
    )


def details() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'did': range(DETAILS),
            'oid': pd.array(
                [
                    i % ORDERS if i != DETAILS - 1 else None
                    for i in range(DETAILS)
                ],
                dtype='Int64',
            ),
            'shid': [i % 4 for i in range(DETAILS)],
            'amount': [i + 1.0 for i in range(DETAILS)],
            'at': [_days(OFFSETS[i % len(OFFSETS)]) for i in range(DETAILS)],
        }
    )


def stores() -> pd.DataFrame:
    """Between orders and territories, for a route of three links."""
    return pd.DataFrame(
        {
            'sid': range(3),
            'tid': pd.array([0, 2, None], dtype='Int64'),
        }
    )


def shipments() -> pd.DataFrame:
    """A second way from details up to territories, as short as the first."""
    return pd.DataFrame({'shid': range(4), 'tid': [3, 2, 1, 0]})


KEYS = {
    'territories': 'tid',
    'orders': 'oid',
    'details': 'did',
    'stores': 'sid',
    'shipments': 'shid',
}
TIMES = {'orders': 'placed', 'details': 'at'}

DETAILS_TO_ORDERS = Relationship('details', 'oid', 'orders', 'oid')
ORDERS_TO_TERRITORIES = Relationship('orders', 'tid', 'territories', 'tid')
ORDERS_TO_STORES = Relationship('orders', 'sid', 'stores', 'sid')
STORES_TO_TERRITORIES = Relationship('stores', 'tid', 'territories', 'tid')
DETAILS_TO_SHIPMENTS = Relationship('details', 'shid', 'shipments', 'shid')
SHIPMENTS_TO_TERRITORIES = Relationship(
    'shipments', 'tid', 'territories', 'tid'
)

TWO_HOPS = [DETAILS_TO_ORDERS, ORDERS_TO_TERRITORIES]
THREE_HOPS = [DETAILS_TO_ORDERS, ORDERS_TO_STORES, STORES_TO_TERRITORIES]


def schema(links: list[Relationship]) -> Schema:
    frames = {
        'territories': territories(),
        'orders': orders(),
        'details': details(),
        'stores': stores(),
        'shipments': shipments(),
    }
    named = {link.source_table for link in links} | {
        link.target_table for link in links
    }
    data = {name: frame for name, frame in frames.items() if name in named}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            data,
            relationships=links,
            primary_keys={k: v for k, v in KEYS.items() if k in data},
            time_columns={k: v for k, v in TIMES.items() if k in data},
        )


def context_labels(query: str, links: list[Relationship]) -> pd.DataFrame:
    """The context's labels, one row for each entity at each anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema(links)).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    return pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )


def reached(route: list[Relationship], *, timed_on: str) -> pd.DataFrame:
    """Each row of the route's first table with the entity it reaches and the
    time of the table `timed_on` names. A null key on the way reaches no
    entity."""
    frames = {'orders': orders(), 'details': details(), 'stores': stores()}
    first = frames[route[0].source_table]
    rows = pd.DataFrame(
        {
            'amount': first.get('amount', 0.0),
            '__time': first[TIMES[route[0].source_table]],
            '__up': first[route[0].source_column],
        }
    )
    for link in route[1:]:
        parent = frames[link.source_table].set_index(KEYS[link.source_table])
        if link.source_table == timed_on:
            rows['__time'] = rows['__up'].map(parent[TIMES[timed_on]])
        rows['__up'] = rows['__up'].map(parent[link.source_column])
    return rows.rename(columns={'__up': '__entity'}).dropna(subset=['__entity'])


def expected(
    labels: pd.DataFrame,
    route: list[Relationship],
    aggregate: str,
    *,
    timed_on: str | None = None,
) -> list[float]:
    """The label each context row should carry, computed directly."""
    rows = reached(route, timed_on=timed_on or route[0].source_table)
    answers = []
    for entity, anchor in zip(labels.entity, labels.anchor, strict=True):
        hits = rows[
            (rows['__entity'] == entity)
            & (rows['__time'] > anchor)
            & (rows['__time'] <= anchor + WINDOW)
        ]
        answers.append(
            float(hits['amount'].sum())
            if aggregate == 'SUM'
            else float(len(hits))
        )
    return answers


def assert_every_entity_at_the_anchor(labels: pd.DataFrame) -> None:
    at_anchor = labels[labels.anchor == ANCHOR]
    assert sorted(at_anchor.entity) == list(range(TERRITORIES)), labels


# --- the oracle agrees with the client where the client already answers ----


def test_one_link_matches_the_direct_computation():
    """The same check, one link up, where the client answers today. It is
    what makes a disagreement below the client's and not the oracle's."""
    labels = context_labels(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH territories.tid',
        [ORDERS_TO_TERRITORIES],
    )
    assert_every_entity_at_the_anchor(labels)
    assert labels.label.tolist() == expected(
        labels, [ORDERS_TO_TERRITORIES], 'COUNT'
    )


# --- two links ---------------------------------------------------------------


@pytest.mark.parametrize('aggregate', ['SUM', 'COUNT'])
def test_two_links_aggregate_what_each_entity_reaches(aggregate):
    target = 'details.amount' if aggregate == 'SUM' else 'details.*'
    labels = context_labels(
        f'PREDICT {aggregate}({target}, 0, 30, days) FOR EACH territories.tid',
        TWO_HOPS,
    )
    assert_every_entity_at_the_anchor(labels)
    want = expected(labels, TWO_HOPS, aggregate)
    assert labels.label.tolist() == want
    # The territory with no orders is there, and reaches nothing.
    empty = labels[(labels.entity == TERRITORIES - 1)]
    assert set(empty.label) == {0.0}
    # Something was reached, or the comparison above proves nothing.
    assert any(want)


def test_a_null_key_on_the_way_reaches_no_entity():
    """The last detail has no order and the last order no territory. Their
    amounts are in the window and belong to nobody."""
    frame = details()
    assert pd.isna(frame.oid.iloc[-1])
    labels = context_labels(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        TWO_HOPS,
    )
    at_anchor = labels[labels.anchor == ANCHOR]
    unowned = frame[
        (frame.oid.isna() | (frame.oid == ORDERS - 1))
        & (frame['at'] > ANCHOR)
        & (frame['at'] <= ANCHOR + WINDOW)
    ]
    assert len(unowned), 'the fixture lost its unowned rows in the window'
    owned = frame[
        frame.oid.notna()
        & (frame.oid != ORDERS - 1)
        & (frame['at'] > ANCHOR)
        & (frame['at'] <= ANCHOR + WINDOW)
    ]
    assert at_anchor.label.sum() == owned.amount.sum()


# --- three links -------------------------------------------------------------


def test_three_links_count_what_each_entity_reaches():
    labels = context_labels(
        'PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid',
        THREE_HOPS,
    )
    assert_every_entity_at_the_anchor(labels)
    want = expected(labels, THREE_HOPS, 'COUNT')
    assert labels.label.tolist() == want
    assert any(want)


# --- the window is the aggregated table's ----------------------------------


def test_the_window_is_read_off_the_aggregated_table():
    """Orders placed inside the window carry details outside it, and the
    other way round. Reading the window off orders would be a different,
    wrong, answer."""
    labels = context_labels(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        TWO_HOPS,
    )
    right = expected(labels, TWO_HOPS, 'SUM')
    wrong = expected(labels, TWO_HOPS, 'SUM', timed_on='orders')
    assert right != wrong, 'the fixture no longer tells the two apart'
    assert labels.label.tolist() == right


# --- two shortest routes are two questions ---------------------------------


def test_two_shortest_routes_are_refused_by_naming_both():
    with pytest.raises(StructuredDataError) as raised:
        context_labels(
            'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
            TWO_HOPS + [DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES],
        )
    message = str(raised.value)
    assert raised.value.code == 'INVALID_REQUEST', message
    assert 'details -> orders -> territories' in message, message
    assert 'details -> shipments -> territories' in message, message
    assert 'an aggregation joins on one key' not in message, message
