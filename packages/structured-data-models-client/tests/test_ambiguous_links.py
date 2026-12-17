# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A table that links to another table more than once.

Each order names the address it is billed to and the one it ships to, both
pointing at `addresses`. `COUNT(orders.ship_to_address_id -> orders.*, ...)
FOR EACH addresses.address_id` writes one of those links: the labels count
only the orders that reach an address through ship-to. Both links stay in the
graph the model sees. A self-link reads the same way: a path through
`employees.manager_id` counts the events of each employee's reports.

With no path written, two links into the entity's key are refused. So is a
static target on a table two links reach, which a path written before its
column reads along one of them.

Each label is checked against a direct computation in pandas, at every anchor
the context holds. The same fixture as `AmbiguousLinksTest.java`.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from generated_sources import own_clock

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Relative to ANCHOR. 5, 15 and 25 fall in its window; none sits on an edge
# of the window at ANCHOR or at the anchors a month and two months earlier.
OFFSETS = [-20, 5, 15, 25, 40, 60]
# Address keys do not overlap order keys, so an order key in the labels would
# show the entity table was taken to be orders.
ADDRESS_IDS = list(range(100, 106))  # 105 is reached by no order.
# Not a multiple of 30, six offsets by five addresses, so the links reach
# differently.
ORDERS = 32
EMPLOYEES = 12
EVENTS = 40

BILL_TO = 'bill_to_address_id'
SHIP_TO = 'ship_to_address_id'
PAYER = 'payer_address_id'
SOLD_TO = 'sold_to_address_id'
FOUR = [BILL_TO, PAYER, SHIP_TO, SOLD_TO]


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def addresses() -> pd.DataFrame:
    return pd.DataFrame(
        {'address_id': ADDRESS_IDS, 'city': list('abcdef')[: len(ADDRESS_IDS)]}
    )


def orders() -> pd.DataFrame:
    """Bill-to and ship-to differ on most orders and agree on every fifth
    (i = 4, 9, ...). The last order has no ship-to. Payer and sold-to are two
    more links, for the table with four."""
    return pd.DataFrame(
        {
            'order_id': range(ORDERS),
            BILL_TO: [100 + i % 5 for i in range(ORDERS)],
            SHIP_TO: pd.array(
                [
                    100 + (2 * i + 1) % 5 if i != ORDERS - 1 else None
                    for i in range(ORDERS)
                ],
                dtype='Int64',
            ),
            PAYER: [100 + (i * i) % 5 for i in range(ORDERS)],
            SOLD_TO: [100 + (i // 7) % 5 for i in range(ORDERS)],
            'placed': [_days(OFFSETS[i % len(OFFSETS)]) for i in range(ORDERS)],
        }
    )


def links(*columns: str) -> list[Relationship]:
    return [
        Relationship('orders', column, 'addresses', 'address_id')
        for column in columns
    ]


TWO_LINKS = links(BILL_TO, SHIP_TO)


def schema(relationships: list[Relationship], **tables: pd.DataFrame) -> Schema:
    frames = {'addresses': addresses(), 'orders': orders()}
    frames.update(tables)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            frames,
            relationships=relationships,
            primary_keys={'addresses': 'address_id', 'orders': 'order_id'},
            time_columns={'orders': 'placed'},
        )


def materialize(query: str, described: Schema, indices: list[int]):
    """The request for `indices`, its context anchored at `ANCHOR`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return PredictiveQuery(
            query, described, **own_clock(query, described)
        ).materialize(
            indices=indices,
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )


def labels_of(request) -> pd.DataFrame:
    """The context's labels, one row for each entity at each anchor."""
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


def labels_for(
    query: str, relationships: list[Relationship], **tables: pd.DataFrame
) -> pd.DataFrame:
    return labels_of(
        materialize(query, schema(relationships, **tables), [ADDRESS_IDS[0]])
    )


def expected(
    labels: pd.DataFrame,
    column: str,
    rows: pd.DataFrame | None = None,
    *,
    time: str = 'placed',
) -> list[float]:
    """The count each context row should carry, following `column` alone. A
    null link reaches no entity."""
    rows = orders() if rows is None else rows
    rows = rows.dropna(subset=[column])
    answers = []
    for entity, anchor in zip(labels.entity, labels.anchor, strict=True):
        hits = rows[
            (rows[column] == entity)
            & (rows[time] > anchor)
            & (rows[time] <= anchor + WINDOW)
        ]
        answers.append(float(len(hits)))
    return answers


def assert_every_address_at_the_anchor(labels: pd.DataFrame) -> None:
    at_anchor = labels[labels.anchor == ANCHOR]
    assert sorted(at_anchor.entity) == ADDRESS_IDS, labels


def count_for_each(entity: str) -> str:
    return f'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH {entity}'


def count_through(column: str) -> str:
    """Each address's orders, along the link `orders.<column>` alone."""
    return (
        f'PREDICT COUNT(orders.{column} -> orders.*, 0, 30, days) '
        'FOR EACH addresses.address_id'
    )


# --- writing the link the query follows --------------------------------------


@pytest.mark.parametrize('column', [SHIP_TO, BILL_TO])
def test_a_written_link_counts_the_rows_that_reach_through_it(column):
    """The written link counts the orders that reach each address through
    it alone.

    Assumptions:
    - Two links join orders to addresses; address 105 is named by none.
    """
    labels = labels_for(count_through(column), TWO_LINKS)
    assert_every_address_at_the_anchor(labels)
    want = expected(labels, column)
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'
    # The address no order names is there, and reaches nothing.
    assert set(labels[labels.entity == ADDRESS_IDS[-1]].label) == {0.0}


def test_the_two_links_give_different_labels_where_the_data_differ():
    ship = labels_for(count_through(SHIP_TO), TWO_LINKS)
    bill = labels_for(count_through(BILL_TO), TWO_LINKS)
    assert expected(ship, SHIP_TO) != expected(ship, BILL_TO), (
        'the fixture no longer tells the two links apart'
    )
    key = ['entity', 'anchor']
    joined = ship.merge(bill, on=key, suffixes=('_ship', '_bill'))
    assert len(joined) == len(ship) == len(bill)
    assert (joined.label_ship != joined.label_bill).any(), joined


@pytest.mark.parametrize('column', [SHIP_TO, BILL_TO])
def test_a_written_link_predicts_for_the_table_it_points_at(column):
    """The entity table is addresses: the task names it, the predicted rows
    are the address keys asked for, and both links stay in the graph.

    Assumptions:
    - The query writes one of the two links from orders to addresses.
    """
    request = materialize(
        count_through(column),
        schema(TWO_LINKS),
        [ADDRESS_IDS[3], ADDRESS_IDS[1]],
    )
    payload = request.payloads[0]
    assert payload['task']['entity_table_names'] == ['addresses']
    predict = payload['predict']['instance_table']
    refs = predict['columns'].index('__kumo_entity_ref_0')
    assert [row[refs] for row in predict['rows']] == [
        ADDRESS_IDS[3],
        ADDRESS_IDS[1],
    ]
    kept = {
        (link.get('source_table'), tuple(link['source_columns']))
        for link in payload['schema']['relationships']
    }
    assert ('orders', (BILL_TO,)) in kept, kept
    assert ('orders', (SHIP_TO,)) in kept, kept


# --- leaving the link open is refused ----------------------------------------


def refused(relationships: list[Relationship]) -> StructuredDataError:
    """The refusal of the count with no path written."""
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(
            count_for_each('addresses.address_id'), schema(relationships)
        ).labels(10, anchor_time=ANCHOR)
    return caught.value


@pytest.mark.parametrize('order', ['as written', 'reversed'])
def test_leaving_the_link_open_requires_a_choice_despite_different_reach(order):
    """With no path written, two links into the address key are refused,
    and the refusal names both, in either order of declaration.

    Assumptions:
    - The links reach different addresses from the same orders.
    """
    relationships = TWO_LINKS if order == 'as written' else TWO_LINKS[::-1]
    error = refused(relationships)
    assert error.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
    assert BILL_TO in str(error) and SHIP_TO in str(error)


# --- four links to one table -------------------------------------------------


@pytest.mark.parametrize('order', ['as written', 'reversed'])
def test_four_links_require_a_choice_and_list_all_four(order):
    """With no path written, four links into the address key are refused,
    and the refusal lists all four.

    Assumptions:
    - All four columns of orders point at `addresses.address_id`.
    """
    relationships = links(*FOUR)
    if order == 'reversed':
        relationships = relationships[::-1]
    error = refused(relationships)
    assert error.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
    assert all(column in str(error) for column in FOUR)


@pytest.mark.parametrize('column', FOUR)
def test_each_of_four_links_can_be_written(column):
    """Each of four links, written in the path, counts along itself.

    Assumptions:
    - All four columns of orders point at `addresses.address_id`.
    """
    labels = labels_for(count_through(column), links(*FOUR))
    assert_every_address_at_the_anchor(labels)
    assert labels.label.tolist() == expected(labels, column)


def test_the_four_links_give_four_different_answers():
    """Or the test above could not tell one link from another."""
    labels = labels_for(count_through(BILL_TO), links(*FOUR))
    answers = [tuple(expected(labels, column)) for column in FOUR]
    assert len(set(answers)) == len(FOUR)


# --- an order whose two links agree ------------------------------------------


def agreeing_orders() -> pd.DataFrame:
    """Order 0 is billed and shipped to 100. Order 1 is billed to 100 and
    shipped to 101. Order 2 falls after the window and order 3 long before
    it, where the data has to start for a context."""
    return pd.DataFrame(
        {
            'order_id': [0, 1, 2, 3],
            BILL_TO: [100, 100, 101, 101],
            SHIP_TO: [100, 101, 100, 101],
            'placed': [_days(5), _days(10), _days(200), _days(-200)],
        }
    )


@pytest.mark.parametrize(
    ('column', 'want'),
    [
        (BILL_TO, {100: 2.0, 101: 0.0}),
        (SHIP_TO, {100: 1.0, 101: 1.0}),
    ],
    ids=['bill-to', 'ship-to'],
)
def test_an_order_whose_links_agree_counts_once(column, want):
    """An order billed and shipped to one address counts once along the
    written link.

    Assumptions:
    - Order 0 names address 100 by both links.
    """
    frame = addresses().iloc[:2]
    labels = labels_for(
        count_through(column),
        TWO_LINKS,
        addresses=frame,
        orders=agreeing_orders(),
    )
    at_anchor = labels[labels.anchor == ANCHOR]
    assert dict(zip(at_anchor.entity, at_anchor.label, strict=True)) == want


# --- a link from a table to itself -------------------------------------------


def employees() -> pd.DataFrame:
    """Employee 0 has no manager; 1-3 report to 0, 4-7 to 1, 8-11 to 2."""
    return pd.DataFrame(
        {
            'employee_id': range(EMPLOYEES),
            'manager_id': pd.array(
                [None, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype='Int64'
            ),
        }
    )


def events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'event_id': range(EVENTS),
            'employee_id': [i % EMPLOYEES for i in range(EVENTS)],
            'at': [_days(OFFSETS[i % len(OFFSETS)]) for i in range(EVENTS)],
        }
    )


SELF_LINKS = [
    Relationship('events', 'employee_id', 'employees', 'employee_id'),
    Relationship('employees', 'manager_id', 'employees', 'employee_id'),
]


def employee_labels(path: str) -> pd.DataFrame:
    """Each employee's count of events, along `path` (written before
    `events.*`; empty for the employee's own events)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        described = Schema.from_data(
            {'employees': employees(), 'events': events()},
            relationships=SELF_LINKS,
            primary_keys={'employees': 'employee_id', 'events': 'event_id'},
            time_columns={'events': 'at'},
        )
    return labels_of(
        materialize(
            f'PREDICT COUNT({path}events.*, 0, 30, days) '
            'FOR EACH employees.employee_id',
            described,
            [0],
        )
    )


def test_a_path_through_a_self_link_counts_per_manager():
    """A path through `employees.manager_id` counts, for each employee, the
    events of the employees who report to them.

    Assumptions:
    - Employee 0 has no manager; 1-3 report to 0, 4-7 to 1, 8-11 to 2.
    """
    labels = employee_labels(
        'employees.manager_id -> employees.employee_id -> '
        'events.employee_id -> '
    )
    at_anchor = labels[labels.anchor == ANCHOR]
    assert sorted(at_anchor.entity) == list(range(EMPLOYEES)), labels
    manager = employees().set_index('employee_id')['manager_id']
    rows = events().assign(manager=lambda f: f.employee_id.map(manager))
    want = expected(labels, 'manager', rows, time='at')
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'
    # Not the employee's own events, which is a different answer.
    own = employee_labels('')
    assert own.label.tolist() == expected(
        own, 'employee_id', events(), time='at'
    )
    assert want != expected(labels, 'employee_id', events(), time='at')


# --- a table further along the written link --------------------------------


def details() -> pd.DataFrame:
    """Each line of an order, two per order, timed as its order."""
    placed = orders().placed
    return pd.DataFrame(
        {
            'detail_id': range(2 * ORDERS),
            'order_id': [i // 2 for i in range(2 * ORDERS)],
            'at': [placed[i // 2] for i in range(2 * ORDERS)],
        }
    )


def test_a_table_further_away_is_counted_through_the_written_link():
    """Details reach orders, then ship-to: each address counts the lines
    of the orders shipped to it.

    Assumptions:
    - Details are timed by their order; lines of the unshipped order are
      left out of the fixture.
    """
    # Keep this route-selection fixture's required target links complete.
    # The original oracle below already excludes the unshipped order's lines.
    shipped = orders().loc[orders()[SHIP_TO].notna(), 'order_id']
    linked_details = details().loc[lambda rows: rows.order_id.isin(shipped)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        described = Schema.from_data(
            {
                'addresses': addresses(),
                'orders': orders(),
                'details': linked_details,
            },
            relationships=[
                *TWO_LINKS,
                Relationship('details', 'order_id', 'orders', 'order_id'),
            ],
            primary_keys={
                'addresses': 'address_id',
                'orders': 'order_id',
                'details': 'detail_id',
            },
            time_columns={'orders': 'placed', 'details': 'at'},
        )
    labels = labels_of(
        materialize(
            f'PREDICT COUNT(orders.{SHIP_TO} -> orders.order_id -> '
            'details.order_id -> details.*, 0, 30, days) '
            'FOR EACH addresses.address_id',
            described,
            [ADDRESS_IDS[0]],
        )
    )
    assert_every_address_at_the_anchor(labels)
    ship_to = orders().set_index('order_id')[SHIP_TO]
    rows = details().assign(address=lambda f: f.order_id.map(ship_to))
    assert labels.label.tolist() == expected(labels, 'address', rows, time='at')


def test_a_static_target_reached_by_two_links_requires_and_uses_the_choice():
    """A column of `users` read for each order, across two links from
    orders to users, is refused with no path written; each written path
    reads the age of the user its link names.

    Assumptions:
    - `orders.buyer` and `orders.seller` both point at `users.user_id`.
    - Order 1 is asked about; orders 2 and 3 are the context.
    """
    users = pd.DataFrame({'user_id': [1, 2, 3], 'age': [5.0, 6.0, 7.0]})
    orders = pd.DataFrame(
        {'oid': [1, 2, 3], 'buyer': [1, 2, 3], 'seller': [2, 3, 1]}
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'users': users, 'orders': orders},
            primary_keys={'users': 'user_id', 'orders': 'oid'},
            relationships=[
                Relationship('orders', 'seller', 'users', 'user_id'),
                Relationship('orders', 'buyer', 'users', 'user_id'),
            ],
        )
    query = 'PREDICT users.age FOR EACH orders.oid'
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(query, schema).labels(10)
    assert caught.value.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
    assert 'buyer' in str(caught.value) and 'seller' in str(caught.value)
    for column, expected_ages in [
        ('buyer', {2: 6.0, 3: 7.0}),
        ('seller', {2: 7.0, 3: 5.0}),
    ]:
        written = query.replace(
            'users.age', f'orders.{column} -> users.user_id -> users.age'
        )
        request = PredictiveQuery(written, schema).materialize(
            indices=[1], model=KumoRelational()
        )
        table = request.payloads[0]['context']['instance_table']
        rows = pd.DataFrame(table['rows'], columns=table['columns'])
        assert (
            rows.set_index('__kumo_entity_ref_0').TARGET.to_dict()
            == expected_ages
        )
