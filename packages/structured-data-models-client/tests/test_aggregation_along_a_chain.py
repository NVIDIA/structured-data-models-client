# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An aggregation over a table more than one link away from the entity.

`SUM(details.amount, 0, 30, days) FOR EACH territories.tid`, where each detail
belongs to an order and each order to a territory, has one answer: follow the
links up from details to territories and add up the details each territory
reaches. The window is the aggregated table's own: a detail counts when the
detail falls in it, whenever its order was placed.

Parallel relationships between the same tables require an explicit via.
Where other routes of child-to-parent links join the two tables, the
client follows the one with the fewest links; among those, the one whose
links hold a key on clearly more rows; then the one whose link columns are
named as the keys they point to; then the first by its link columns. A
warning names the route followed, the rule that chose it, and every route
found.

Each label is checked against a direct computation in pandas, at every anchor
the context holds.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from generated_sources import own_clock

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


def keep_linked_details(frames, links, via=None):
    """Remove only facts the selected arithmetic route never counted.

    Keep the original fixture and pandas oracle intact. Competing shipment
    routes retain every detail because they can reach otherwise unowned rows.
    Dedicated invalid-link tests bypass this preparation.
    """
    if DETAILS_TO_SHIPMENTS in links:
        return
    first = [link for link in links if link.source_table == 'details']
    if via:
        first = [
            link for link in first if f'details.{link.source_column}' in via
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
    via=None,
    **tables: pd.DataFrame,
) -> Schema:
    frames = {
        'territories': territories(),
        'orders': orders(),
        'details': details(),
        'stores': stores(),
        'shipments': shipments(),
    }
    frames.update(tables)
    if not keep_unlinked:
        keep_linked_details(frames, links, via)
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
    return labels_and_warnings(query, links)[0]


def route_warnings(caught: list[str]) -> list[str]:
    return [text for text in caught if text.startswith('[ROUTE_CHOSEN]')]


def labels_and_warnings(
    query: str, links: list[Relationship], *, via=None, **tables: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """The context's labels, and the route warnings materializing gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        built = schema(links, via=via, **tables)
        request = PredictiveQuery(
            query, built, via=via, **own_clock(query, built)
        ).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    labels = pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )
    return labels, route_warnings([str(w.message) for w in caught])


def reached(route: list[Relationship], *, timed_on: str) -> pd.DataFrame:
    """Each row of the route's first table with the entity it reaches and the
    time of the table `timed_on` names. A null key on the way reaches no
    entity."""
    frames = {
        'orders': orders(),
        'details': details(),
        'stores': stores(),
        'shipments': shipments(),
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


def test_a_null_key_on_the_required_target_path_is_rejected():
    """The last detail has no order and the last order no territory. Their
    amounts are in the window and belong to nobody."""
    frame = details()
    assert pd.isna(frame.oid.iloc[-1])
    unowned = frame[
        (frame.oid.isna() | (frame.oid == ORDERS - 1))
        & (frame['at'] > ANCHOR)
        & (frame['at'] <= ANCHOR + WINDOW)
    ]
    assert len(unowned), 'the fixture lost its unowned rows in the window'
    query = PredictiveQuery(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        schema(TWO_HOPS, keep_unlinked=True),
        window_on='details',
    )
    with pytest.raises(
        StructuredDataError, match='required links.*details.oid'
    ):
        query.labels(10, anchor_time=ANCHOR)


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


# --- routes as short as each other ------------------------------------------

ORDERS_ROUTE = 'details -> orders -> territories (details.oid, orders.tid)'
SHIPMENTS_ROUTE = (
    'details -> shipments -> territories (details.shid, shipments.tid)'
)
FEWEST_LINKS = 'since it has the fewest links'
REACH = "since more of the counted table's rows reach a row of the other"


def assert_one_route_warning(
    caught: list[str], chosen: str, rule: str, found: list[str]
) -> None:
    assert len(caught) == 1, caught
    text = caught[0]
    assert f'the expression follows {chosen}, {rule}' in text, text
    listed = text.split('Routes found: ')[1]
    # Every other route is offered as the `via` that picks it; routes that
    # differ at their last link may also be chosen by naming it as the
    # entity, and routes sharing it say so.
    assert 'give the query via: via=[' in text, text
    last_links = {route.rsplit(', ', 1)[-1].rstrip(')') for route in found}
    if len(last_links) > 1:
        assert listed.split('. To follow another')[0] == '; '.join(found), text
        assert 'FOR EACH' in text, text
    else:
        assert listed.split('. The routes differ')[0] == '; '.join(found), text
        assert 'differ only before their last link' in text, text
        assert 'FOR EACH' not in text, text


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


@pytest.mark.parametrize('order', ['as written', 'reversed'])
def test_reach_chooses_among_routes_as_short(order):
    """details.oid misses a row and orders.tid one in twelve, so the route
    through orders reaches about 89% of details; the one through shipments
    reaches every detail: more rows, so it is followed."""
    links = TWO_HOPS + [DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES]
    if order == 'reversed':
        links = links[::-1]
    labels, caught = labels_and_warnings(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        links,
    )
    assert_every_entity_at_the_anchor(labels)
    through_shipments = [DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES]
    want = expected(labels, through_shipments, 'SUM')
    assert labels.label.tolist() == want
    assert want != expected(labels, TWO_HOPS, 'SUM')
    assert_one_route_warning(
        caught, SHIPMENTS_ROUTE, REACH, [ORDERS_ROUTE, SHIPMENTS_ROUTE]
    )


def test_parallel_links_require_via_even_when_their_values_are_identical():
    query = 'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid'
    links = [Relationship('details', 'a_oid', 'orders', 'oid')] + TWO_HOPS
    with pytest.raises(StructuredDataError, match='via'):
        labels_and_warnings(query, links, details=with_links_named('a_oid'))
    for column in ('a_oid', 'oid'):
        labels, _ = labels_and_warnings(
            query,
            links,
            via=[f'details.{column}'],
            details=with_links_named('a_oid'),
        )
        assert labels.label.tolist() == expected(labels, TWO_HOPS, 'SUM')


def test_each_parallel_link_selects_its_own_chain():
    query = 'PREDICT COUNT(details.*, 0, 30, days) FOR EACH territories.tid'
    links = [
        Relationship('details', column, 'orders', 'oid')
        for column in ('a_oid', 'b_oid')
    ] + [ORDERS_TO_TERRITORIES]
    frame = with_links_named('a_oid', shifted='b_oid')
    with pytest.raises(StructuredDataError, match='via'):
        labels_and_warnings(query, links, details=frame)
    answers = []
    for column in ('a_oid', 'b_oid'):
        labels, _ = labels_and_warnings(
            query, links, via=[f'details.{column}'], details=frame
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


def test_one_route_gives_no_route_warning():
    _, caught = labels_and_warnings(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        TWO_HOPS,
    )
    assert caught == []


# --- a longer route beside the shortest is not a second question ----------


def test_a_longer_route_beside_the_shortest_leaves_the_shortest_followed():
    """details -> orders -> stores -> territories is there as well, a link
    longer: the shortest route is the one followed."""
    labels, caught = labels_and_warnings(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        THREE_HOPS + [ORDERS_TO_TERRITORIES],
    )
    assert_every_entity_at_the_anchor(labels)
    want = expected(labels, TWO_HOPS, 'SUM')
    assert labels.label.tolist() == want
    assert want != expected(labels, THREE_HOPS, 'SUM')
    longer = (
        'details -> orders -> stores -> territories '
        '(details.oid, orders.sid, stores.tid)'
    )
    assert_one_route_warning(
        caught, ORDERS_ROUTE, FEWEST_LINKS, [ORDERS_ROUTE, longer]
    )


def test_one_link_beside_a_longer_route_is_still_one_link():
    """As 2.0 answers it: orders points at territories directly."""
    labels, caught = labels_and_warnings(
        'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH territories.tid',
        [ORDERS_TO_TERRITORIES, ORDERS_TO_STORES, STORES_TO_TERRITORIES],
    )
    assert labels.label.tolist() == expected(
        labels, [ORDERS_TO_TERRITORIES], 'COUNT'
    )
    assert_one_route_warning(
        caught,
        'orders -> territories (orders.tid)',
        FEWEST_LINKS,
        [
            'orders -> territories (orders.tid)',
            'orders -> stores -> territories (orders.sid, stores.tid)',
        ],
    )


# --- an entity that reaches no rows ----------------------------------------


@pytest.mark.parametrize('aggregate', ['AVG', 'MIN', 'MAX'])
def test_an_entity_that_reaches_no_rows_has_no_label(aggregate):
    labels = context_labels(
        f'PREDICT {aggregate}(details.amount, 0, 30, days) '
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
            'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
            schema(TWO_HOPS),
            window_on='details',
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
        'shipments': shipments(),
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
    return source_labels_and_warnings(query, described)[0]


def source_labels_and_warnings(
    query: str, described: Schema
) -> tuple[pd.DataFrame, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            query, described, **own_clock(query, described)
        ).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    labels = pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )
    return labels, route_warnings([str(w.message) for w in caught])


@pytest.mark.parametrize(
    ('aggregate', 'route'),
    [('SUM', TWO_HOPS), ('COUNT', THREE_HOPS)],
    ids=['two links', 'three links'],
)
def test_a_database_source_follows_the_route(aggregate, route):
    target = 'details.amount' if aggregate == 'SUM' else 'details.*'
    query = (
        f'PREDICT {aggregate}({target}, 0, 30, days) FOR EACH territories.tid'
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
    query = 'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid'
    with pytest.raises(StructuredDataError, match='more than one|unique'):
        source_labels(query, duckdb_schema(TWO_HOPS, orders=repeated))


def test_a_database_source_counts_reach_on_its_rows():
    """The same choice as from frames, its reach counted on the source's
    rows."""
    links = TWO_HOPS + [DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES]
    labels, caught = source_labels_and_warnings(
        'PREDICT SUM(details.amount, 0, 30, days) FOR EACH territories.tid',
        duckdb_schema(links),
    )
    through_shipments = [DETAILS_TO_SHIPMENTS, SHIPMENTS_TO_TERRITORIES]
    assert labels.label.tolist() == expected(labels, through_shipments, 'SUM')
    assert_one_route_warning(
        caught,
        SHIPMENTS_ROUTE,
        REACH,
        [ORDERS_ROUTE, SHIPMENTS_ROUTE],
    )
