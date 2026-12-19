# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An aggregation over a table more than one link away from the entity.

`SUM(orders.tid -> orders.oid -> details.oid -> details.amount, 0, 30, days)
FOR EACH territories.tid`, where each detail belongs to an order and each
order to a territory, follows the written links from territories to details
and adds up the details each territory reaches. The window is the
aggregated table's own: a detail counts when the detail falls in it,
whenever its order was placed.

With no path written, the query is refused: no key of details points at
territories. Each label is checked against a direct computation in pandas,
at every anchor the context holds.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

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


KEYS = {
    'territories': 'tid',
    'orders': 'oid',
    'details': 'did',
    'stores': 'sid',
}
TIMES = {'orders': 'placed', 'details': 'at'}

DETAILS_TO_ORDERS = Relationship('details', 'oid', 'orders', 'oid')
ORDERS_TO_TERRITORIES = Relationship('orders', 'tid', 'territories', 'tid')
ORDERS_TO_STORES = Relationship('orders', 'sid', 'stores', 'sid')
STORES_TO_TERRITORIES = Relationship('stores', 'tid', 'territories', 'tid')

TWO_HOPS = [DETAILS_TO_ORDERS, ORDERS_TO_TERRITORIES]
THREE_HOPS = [DETAILS_TO_ORDERS, ORDERS_TO_STORES, STORES_TO_TERRITORIES]
#: The paths each route is written as, before the aggregated column.
TWO_PATH = 'orders.tid -> orders.oid -> details.oid -> '
THREE_PATH = (
    'stores.tid -> stores.sid -> orders.sid -> orders.oid -> details.oid -> '
)


def keep_linked_details(frames, links, written=None):
    """Remove only facts the selected arithmetic route never counted.

    Keep the original fixture and pandas oracle intact. Dedicated
    invalid-link tests bypass this preparation. `written`, such as
    `details.a_oid`, names the one of several links from details the query
    writes.
    """
    first = [each for each in links if each.source_table == 'details']
    if written:
        first = [
            each for each in first if f'details.{each.source_column}' == written
        ]
    if len(first) != 1 or first[0].target_table != 'orders':
        return
    parents = frames['orders'].drop_duplicates('oid').set_index('oid')
    if ORDERS_TO_TERRITORIES in links:
        territory = parents.tid
    elif ORDERS_TO_STORES in links and STORES_TO_TERRITORIES in links:
        territory = parents.sid.map(frames['stores'].set_index('sid').tid)
    else:
        return
    frame = frames['details']
    frames['details'] = frame[
        frame[first[0].source_column].isin(parents.index[territory.notna()])
    ].copy()


def schema(
    links: list[Relationship],
    *,
    keep_unlinked=False,
    written=None,
    **tables: pd.DataFrame,
) -> Schema:
    frames = {
        'territories': territories(),
        'orders': orders(),
        'details': details(),
        'stores': stores(),
    }
    frames.update(tables)
    if not keep_unlinked:
        keep_linked_details(frames, links, written)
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


def context_labels(
    query: str,
    links: list[Relationship],
    *,
    written=None,
    **tables: pd.DataFrame,
) -> pd.DataFrame:
    """The context's labels, one row for each entity at each anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        built = schema(links, written=written, **tables)
        request = PredictiveQuery(query, built).materialize(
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


def refused(query: str, links: list[Relationship], **tables: pd.DataFrame):
    """The refusal of `query`, its labels asked at `ANCHOR`."""
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(query, schema(links, **tables)).labels(
            10, anchor_time=ANCHOR
        )
    return raised.value


def reached(route: list[Relationship], *, timed_on: str) -> pd.DataFrame:
    """Each row of the route's first table with the entity it reaches and the
    time of the table `timed_on` names. A null key on the way reaches no
    entity."""
    frames = {
        'orders': orders(),
        'details': details(),
        'stores': stores(),
    }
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
        f'PREDICT {aggregate}({TWO_PATH}{target}, 0, 30, days) '
        'FOR EACH territories.tid',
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


def test_a_null_key_on_the_required_target_path_counts_for_nobody():
    """The last detail has no order and the last order no territory. Their
    amounts are in the window and count for nobody: each territory gets what
    it reaches, and the run reports the two links once each.

    Assumptions:
    - `expected` drops a row whose key is empty on the way.
    """
    frame = details()
    assert pd.isna(frame.oid.iloc[-1])
    unowned = frame[
        (frame.oid.isna() | (frame.oid == ORDERS - 1))
        & (frame['at'] > ANCHOR)
        & (frame['at'] <= ANCHOR + WINDOW)
    ]
    assert len(unowned), 'the fixture lost its unowned rows in the window'
    query = PredictiveQuery(
        f'PREDICT SUM({TWO_PATH}details.amount, 0, 30, days) '
        'FOR EACH territories.tid',
        schema(TWO_HOPS, keep_unlinked=True),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = query.labels(10, anchor_time=ANCHOR)
    labels = pd.DataFrame(
        {
            'entity': got.ENTITY.astype(int),
            'anchor': pd.to_datetime(got.ANCHOR_TIMESTAMP),
            'label': got.TARGET.astype(float),
        }
    )
    assert_every_entity_at_the_anchor(labels)
    assert labels.label.tolist() == expected(labels, TWO_HOPS, 'SUM')
    reports = [
        str(w.message)
        for w in caught
        if str(w.message).startswith('[UNLINKED_ROWS]')
        and 'not counted' not in str(w.message)
    ]
    assert [
        any(f'{link}: 1 row has no value.' in t for t in reports)
        for link in ('details.oid', 'orders.tid')
    ] == [True, True]
    assert len(reports) == 2


# --- three links -------------------------------------------------------------


def test_three_links_count_what_each_entity_reaches():
    labels = context_labels(
        f'PREDICT COUNT({THREE_PATH}details.*, 0, 30, days) '
        'FOR EACH territories.tid',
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
        f'PREDICT SUM({TWO_PATH}details.amount, 0, 30, days) '
        'FOR EACH territories.tid',
        TWO_HOPS,
    )
    right = expected(labels, TWO_HOPS, 'SUM')
    wrong = expected(labels, TWO_HOPS, 'SUM', timed_on='orders')
    assert right != wrong, 'the fixture no longer tells the two apart'
    assert labels.label.tolist() == right


# --- parallel links into the middle of a route -----------------------------


def with_links_named(*names: str, shifted: str | None = None) -> pd.DataFrame:
    """details with a copy of its foreign key into orders under each of
    `names`, its nulls in the same rows; `shifted` names a copy pointing at
    the next order instead, so labels along it differ."""
    frame = details()
    for name in names:
        frame[name] = frame['oid']
    if shifted:
        frame[shifted] = (frame['oid'] + 1) % ORDERS
    return frame


def test_parallel_links_require_a_path_even_when_their_values_are_identical():
    """Two links from details to orders, with equal values: with no path the
    query is refused, listing both; each written link gives the same sums.

    Assumptions:
    - `details.a_oid` copies `details.oid`.
    """
    query = 'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid'
    links = [Relationship('details', 'a_oid', 'orders', 'oid')] + TWO_HOPS
    error = refused(query, links, details=with_links_named('a_oid'))
    assert error.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    assert 'details.a_oid' in str(error) and 'details.oid' in str(error)
    for column in ('a_oid', 'oid'):
        labels = context_labels(
            query.replace(
                'details.amount',
                f'orders.tid -> orders.oid -> details.{column} -> details.amount',
            ),
            links,
            written=f'details.{column}',
            details=with_links_named('a_oid'),
        )
        assert labels.label.tolist() == expected(labels, TWO_HOPS, 'SUM')


def test_each_parallel_link_selects_its_own_chain():
    """Two links from details to orders, one shifted: with no path the query
    is refused; each written link counts along itself.

    Assumptions:
    - `details.b_oid` names the next order after `details.a_oid`.
    """
    query = 'PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid'
    links = [
        Relationship('details', column, 'orders', 'oid')
        for column in ('a_oid', 'b_oid')
    ] + [ORDERS_TO_TERRITORIES]
    frame = with_links_named('a_oid', shifted='b_oid')
    error = refused(query, links, details=frame)
    assert error.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    answers = []
    for column in ('a_oid', 'b_oid'):
        labels = context_labels(
            query.replace(
                'details.*',
                f'orders.tid -> orders.oid -> details.{column} -> details.*',
            ),
            links,
            written=f'details.{column}',
            details=frame,
        )
        territory = frame[column].map(orders().set_index('oid').tid)
        want = [
            float(
                (
                    (territory == entity)
                    & (frame['at'] > anchor)
                    & (frame['at'] <= anchor + WINDOW)
                ).sum()
            )
            for entity, anchor, _ in labels.itertuples(index=False)
        ]
        assert labels.label.tolist() == want
        answers.append(
            dict(
                zip(
                    zip(labels.entity, labels.anchor, strict=True),
                    want,
                    strict=True,
                )
            )
        )
    assert answers[0] != answers[1]


# --- one key beside a longer route -------------------------------------------


def test_one_link_beside_a_longer_route_is_still_one_link():
    """As 2.0 answers it: orders points at territories directly, so the
    query needs no path though a longer route through stores exists.

    Assumptions:
    - `orders.tid` is the one key of orders to territories.
    """
    labels = context_labels(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH territories.tid',
        [ORDERS_TO_TERRITORIES, ORDERS_TO_STORES, STORES_TO_TERRITORIES],
    )
    assert labels.label.tolist() == expected(
        labels, [ORDERS_TO_TERRITORIES], 'COUNT'
    )


# --- an entity that reaches no rows ----------------------------------------


@pytest.mark.parametrize('aggregate', ['AVG', 'MIN', 'MAX'])
def test_an_entity_that_reaches_no_rows_has_no_label(aggregate):
    labels = context_labels(
        f'PREDICT {aggregate}({TWO_PATH}details.amount, 0, 30, days) '
        'FOR EACH territories.tid',
        TWO_HOPS,
    )
    assert len(labels), 'no example was labelled'
    # The territory with no orders reaches nothing, so it is never labelled.
    assert TERRITORIES - 1 not in set(labels.entity)
    rows = reached(TWO_HOPS, timed_on='details')
    reduce = {'AVG': 'mean', 'MIN': 'min', 'MAX': 'max'}[aggregate]
    for entity, anchor, label in labels.itertuples(index=False):
        hits = rows[
            (rows['__entity'] == entity)
            & (rows['__time'] > anchor)
            & (rows['__time'] <= anchor + WINDOW)
        ]
        assert len(hits), (entity, anchor)
        assert label == pytest.approx(getattr(hits['amount'], reduce)())


# --- labels alone along a chain ---------------------------------------------


def test_labels_alone_are_read_along_a_chain():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        query = PredictiveQuery(
            f'PREDICT SUM({TWO_PATH}details.amount, 0, 30, days) '
            'FOR EACH territories.tid',
            schema(TWO_HOPS),
        )
        frame = query.labels(10, anchor_time=ANCHOR)
    assert len(frame), 'no example was labelled'
    rows = reached(TWO_HOPS, timed_on='details')
    for entity, anchor, label in frame.itertuples(index=False):
        anchor = pd.Timestamp(anchor)
        anchor = anchor.tz_localize(None) if anchor.tzinfo else anchor
        hits = rows[
            (rows['__entity'] == entity)
            & (rows['__time'] > anchor)
            & (rows['__time'] <= anchor + WINDOW)
        ]
        assert label == pytest.approx(float(hits['amount'].sum())), (
            entity,
            anchor,
        )


# --- the same labels read from a database ------------------------------------


def duckdb_schema(links: list[Relationship], **tables: pd.DataFrame) -> Schema:
    import duckdb

    from sdm_client import DuckDBSource

    frames = {
        'territories': territories(),
        'orders': orders(),
        'details': details(),
        'stores': stores(),
    }
    frames.update(tables)
    keep_linked_details(frames, links)
    named = {link.source_table for link in links} | {
        link.target_table for link in links
    }
    connection = duckdb.connect()
    for name in sorted(named):
        frame = frames[name]
        connection.register('frame', frame)
        connection.execute(f'CREATE TABLE {name} AS SELECT * FROM frame')
        connection.unregister('frame')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(
            DuckDBSource(connection),
            primary_keys={k: v for k, v in KEYS.items() if k in named},
            time_columns={k: v for k, v in TIMES.items() if k in named},
            relationships=links,
            check_keys=False,
        )


def source_labels(query: str, described: Schema) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, described).materialize(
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


@pytest.mark.parametrize(
    ('aggregate', 'route', 'path'),
    [('SUM', TWO_HOPS, TWO_PATH), ('COUNT', THREE_HOPS, THREE_PATH)],
    ids=['two links', 'three links'],
)
def test_a_database_source_follows_the_route(aggregate, route, path):
    target = 'details.amount' if aggregate == 'SUM' else 'details.*'
    query = (
        f'PREDICT {aggregate}({path}{target}, 0, 30, days) '
        'FOR EACH territories.tid'
    )
    labels = source_labels(query, duckdb_schema(route))
    assert_every_entity_at_the_anchor(labels)
    want = expected(labels, route, aggregate)
    assert labels.label.tolist() == want
    assert any(want)

    # The same labels as from frames, whichever order each draws them in.
    def rows(frame: pd.DataFrame) -> list[tuple[int, pd.Timestamp, float]]:
        return sorted(frame.itertuples(index=False, name=None))

    assert rows(labels) == rows(context_labels(query, route))


def test_a_key_repeated_in_a_required_parent_table_is_rejected():
    """Duplicate required parents are ambiguous even with identical values.

    Repeated valid bridge paths are covered separately and still count once.
    """
    # Order 1 has details inside the selected window; order 0's are outside it.
    repeated = pd.concat([orders(), orders().iloc[[1]]], ignore_index=True)
    query = (
        f'PREDICT SUM({TWO_PATH}details.amount, 0, 30, days) '
        'FOR EACH territories.tid'
    )
    with pytest.raises(StructuredDataError, match='more than one|unique'):
        source_labels(query, duckdb_schema(TWO_HOPS, orders=repeated))
