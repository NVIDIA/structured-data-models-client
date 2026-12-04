# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A table that links to another table more than once.

Each order names the address it is billed to and the one it ships to, both
pointing at `addresses`. `FOR EACH orders.ship_to_address_id` names one of
those links as the entity: the entity table is `addresses`, and the labels
count only the orders that reach an address through ship-to. Both links stay
in the graph the model sees. A self-link reads the same way:
`FOR EACH employees.manager_id` is the managers, reached through that link.

`FOR EACH addresses.address_id`, which leaves the link open, follows one link
by the fixed tie rules and warns, naming every link and the
`FOR EACH orders.<link column>` form that chooses another.

Each label is checked against a direct computation in pandas, at every anchor
the context holds. The same fixture as `AmbiguousLinksTest.java`.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from generated_sources import own_clock

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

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


def route_warnings(caught: list[str]) -> list[str]:
    return [text for text in caught if text.startswith('[ROUTE_CHOSEN]')]


def materialize(query: str, described: Schema, indices: list[int]):
    """The request, and the route warnings materializing it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            query, described, **own_clock(query, described)
        ).materialize(
            indices=indices,
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    return request, route_warnings([str(w.message) for w in caught])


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


def labels_and_warnings(
    query: str, relationships: list[Relationship], **tables: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    request, caught = materialize(
        query, schema(relationships, **tables), [ADDRESS_IDS[0]]
    )
    return labels_of(request), caught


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


# --- naming the link as the entity -----------------------------------------


@pytest.mark.parametrize('column', [SHIP_TO, BILL_TO])
def test_naming_a_link_counts_the_rows_that_reach_through_it(column):
    labels, caught = labels_and_warnings(
        count_for_each(f'orders.{column}'), TWO_LINKS
    )
    assert_every_address_at_the_anchor(labels)
    want = expected(labels, column)
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'
    # The address no order names is there, and reaches nothing.
    assert set(labels[labels.entity == ADDRESS_IDS[-1]].label) == {0.0}
    # The link was named, so there was no choice to warn about.
    assert caught == []


def test_the_two_links_give_different_labels_where_the_data_differ():
    query = count_for_each('orders.{}')
    ship, _ = labels_and_warnings(query.format(SHIP_TO), TWO_LINKS)
    bill, _ = labels_and_warnings(query.format(BILL_TO), TWO_LINKS)
    assert expected(ship, SHIP_TO) != expected(ship, BILL_TO), (
        'the fixture no longer tells the two links apart'
    )
    key = ['entity', 'anchor']
    joined = ship.merge(bill, on=key, suffixes=('_ship', '_bill'))
    assert len(joined) == len(ship) == len(bill)
    assert (joined.label_ship != joined.label_bill).any(), joined


@pytest.mark.parametrize('column', [SHIP_TO, BILL_TO])
def test_naming_a_link_predicts_for_the_table_it_points_at(column):
    """The entity table is addresses: the task names it, the predicted rows
    are the address keys asked for, and both links stay in the graph."""
    request, _ = materialize(
        count_for_each(f'orders.{column}'),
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


# --- leaving the link open: a fixed pick and a warning ---------------------

ALPHABETICAL = 'since its link columns come first in alphabetical order'
REACH = "since more of the counted table's rows reach a row of the other"


def route(column: str) -> str:
    return f'orders -> addresses (orders.{column})'


def assert_one_route_warning(
    caught: list[str], chosen: str, rule: str, found: list[str]
) -> None:
    assert len(caught) == 1, caught
    text = caught[0]
    assert f'the labels follow {chosen}, {rule}' in text, text
    listed = text.split('Routes found: ')[1].split('. To follow another')[0]
    assert listed == '; '.join(found), text
    assert 'give the query via: via=[' in text, text
    assert 'such as FOR EACH orders.' in text, text


@pytest.mark.parametrize('order', ['as written', 'reversed'])
def test_leaving_the_link_open_follows_one_by_the_tie_rules_and_warns(order):
    """Ship-to misses one order in 32, so bill-to reaches more orders and is
    followed (`path-choice.md`)."""
    relationships = TWO_LINKS if order == 'as written' else TWO_LINKS[::-1]
    labels, caught = labels_and_warnings(
        count_for_each('addresses.address_id'), relationships
    )
    assert_every_address_at_the_anchor(labels)
    assert labels.label.tolist() == expected(labels, BILL_TO)
    assert_one_route_warning(
        caught, route(BILL_TO), REACH, [route(BILL_TO), route(SHIP_TO)]
    )


# --- four links to one table -------------------------------------------------


@pytest.mark.parametrize('order', ['as written', 'reversed'])
def test_four_links_follow_one_by_the_tie_rules_and_list_all_four(order):
    relationships = links(*FOUR)
    if order == 'reversed':
        relationships = relationships[::-1]
    labels, caught = labels_and_warnings(
        count_for_each('addresses.address_id'), relationships
    )
    assert_every_address_at_the_anchor(labels)
    assert labels.label.tolist() == expected(labels, BILL_TO)
    assert_one_route_warning(
        caught, route(BILL_TO), ALPHABETICAL, [route(c) for c in FOUR]
    )


@pytest.mark.parametrize('column', FOUR)
def test_each_of_four_links_can_be_named(column):
    labels, caught = labels_and_warnings(
        count_for_each(f'orders.{column}'), links(*FOUR)
    )
    assert_every_address_at_the_anchor(labels)
    assert labels.label.tolist() == expected(labels, column)
    assert caught == []


def test_the_four_links_give_four_different_answers():
    """Or the test above could not tell one link from another."""
    labels, _ = labels_and_warnings(
        count_for_each('addresses.address_id'), links(*FOUR)
    )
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
    ('entity', 'want'),
    [
        (f'orders.{BILL_TO}', {100: 2.0, 101: 0.0}),
        (f'orders.{SHIP_TO}', {100: 1.0, 101: 1.0}),
        ('addresses.address_id', {100: 2.0, 101: 0.0}),
    ],
    ids=['bill-to', 'ship-to', 'left open'],
)
def test_an_order_whose_links_agree_counts_once(entity, want):
    frame = addresses().iloc[:2]
    labels, _ = labels_and_warnings(
        count_for_each(entity),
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


def employee_labels(entity: str) -> tuple[pd.DataFrame, list[str]]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        described = Schema.from_data(
            {'employees': employees(), 'events': events()},
            relationships=SELF_LINKS,
            primary_keys={'employees': 'employee_id', 'events': 'event_id'},
            time_columns={'events': 'at'},
        )
    request, caught = materialize(
        f'PREDICT COUNT(events.*, 0, 30, days) FOR EACH {entity}',
        described,
        [0],
    )
    return labels_of(request), caught


def test_a_self_link_named_as_the_entity_counts_per_manager():
    """`FOR EACH employees.manager_id` is the managers: each counts the
    events of the employees who report to them."""
    labels, _ = employee_labels('employees.manager_id')
    at_anchor = labels[labels.anchor == ANCHOR]
    assert sorted(at_anchor.entity) == list(range(EMPLOYEES)), labels
    manager = employees().set_index('employee_id')['manager_id']
    rows = events().assign(manager=lambda f: f.employee_id.map(manager))
    want = expected(labels, 'manager', rows, time='at')
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'
    # Not the employee's own events, which is a different answer.
    own, _ = employee_labels('employees.employee_id')
    assert own.label.tolist() == expected(
        own, 'employee_id', events(), time='at'
    )
    assert want != expected(labels, 'employee_id', events(), time='at')


# --- a condition on the linking table, and a route up to it ---------------


def test_a_condition_on_the_linking_table_chooses_the_rows_that_count():
    """`WHERE orders.region = 1` chooses which orders reach an address
    through ship-to, not which addresses are predicted."""
    statuses = orders().assign(region=[i % 3 // 2 for i in range(ORDERS)])
    labels, caught = labels_and_warnings(
        count_for_each(f'orders.{SHIP_TO} WHERE orders.region = 1'),
        TWO_LINKS,
        orders=statuses,
    )
    assert_every_address_at_the_anchor(labels)
    want = expected(labels, SHIP_TO, statuses[statuses.region == 1])
    assert labels.label.tolist() == want
    assert want != expected(labels, SHIP_TO), 'the condition chose nothing'
    assert caught == []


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


def test_a_table_further_away_follows_a_route_up_to_the_named_link():
    """Details reach orders, then ship-to: each address counts the lines
    of the orders shipped to it."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        described = Schema.from_data(
            {
                'addresses': addresses(),
                'orders': orders(),
                'details': details(),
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
    request, caught = materialize(
        f'PREDICT COUNT(details.*, 0, 30, days) FOR EACH orders.{SHIP_TO}',
        described,
        [ADDRESS_IDS[0]],
    )
    labels = labels_of(request)
    assert_every_address_at_the_anchor(labels)
    ship_to = orders().set_index('order_id')[SHIP_TO]
    rows = details().assign(address=lambda f: f.order_id.map(ship_to))
    assert labels.label.tolist() == expected(labels, 'address', rows, time='at')
    assert caught == []


def regional_orders() -> pd.DataFrame:
    """The orders, a third of them in region 1."""
    return orders().assign(region=[i % 3 // 2 for i in range(ORDERS)])


IN_REGION = count_for_each(f'orders.{SHIP_TO} WHERE orders.region = 1')


def test_a_database_applies_the_condition_on_the_linking_table_itself(
    monkeypatch,
):
    """DuckDB reads the link column through the condition in SQL, as a
    masked column, and gives the labels the frames give."""
    duckdb = pytest.importorskip('duckdb')
    import pyarrow as pa

    from sdm_client import DuckDBSource
    from sdm_client._rust import sql_kit

    asked: list[str] = []
    answer = sql_kit.KitRun._answer_wire

    def recorded(self, wire, keys):
        asked.append(repr(wire))
        return answer(self, wire, keys)

    monkeypatch.setattr(sql_kit.KitRun, '_answer_wire', recorded)
    connection = duckdb.connect()
    for name, frame in (
        ('addresses', addresses()),
        ('orders', regional_orders()),
    ):
        # Registered as Arrow: DuckDB cannot read pandas 3's strings in place.
        connection.register(
            'frame', pa.Table.from_pandas(frame, preserve_index=False)
        )
        connection.execute(f'CREATE TABLE {name} AS SELECT * FROM frame')
        connection.unregister('frame')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        database = Schema.from_source(
            DuckDBSource(connection),
            primary_keys={'addresses': 'address_id', 'orders': 'order_id'},
            time_columns={'orders': 'placed'},
            relationships=TWO_LINKS,
            check_keys=False,
        )
    pushed, _ = materialize(IN_REGION, database, [ADDRESS_IDS[0]])
    assert any("'mask'" in wire for wire in asked), asked
    framed, _ = materialize(
        IN_REGION, schema(TWO_LINKS, orders=regional_orders()), [ADDRESS_IDS[0]]
    )
    key = ['entity', 'anchor']
    pushed_labels = labels_of(pushed).sort_values(key).reset_index(drop=True)
    framed_labels = labels_of(framed).sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(pushed_labels, framed_labels)
    rows = regional_orders()
    want = expected(pushed_labels, SHIP_TO, rows[rows.region == 1])
    assert pushed_labels.label.tolist() == want


def zoned_addresses() -> pd.DataFrame:
    """The addresses, the first in zone 1."""
    return addresses().assign(zone=[1, 0, 0, 0, 0, 0])


def test_a_condition_mixing_the_linking_table_and_the_entity_is_lifted():
    """`orders.region = 1 OR addresses.zone = 1` is read at the address's
    level: an address is predicted where it is in zone 1 or some order in
    region 1 was shipped to it by the anchor, and every order shipped to a
    kept address counts."""
    rows = regional_orders()
    query = count_for_each(
        f'orders.{SHIP_TO} WHERE orders.region = 1 OR addresses.zone = 1'
    )
    described = schema(TWO_LINKS, orders=rows, addresses=zoned_addresses())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            query, described, **own_clock(query, described)
        ).materialize(
            indices=[ADDRESS_IDS[0]],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    said = [str(w.message) for w in caught]
    lifted = [text for text in said if text.startswith('[VALUE_ENTITY]')]
    assert len(lifted) == 1, said
    assert f'orders.{SHIP_TO}' in lifted[0], lifted
    assert 'orders.region' in lifted[0], lifted
    labels = labels_of(request)
    zone = zoned_addresses().set_index('address_id')['zone']

    def kept(entity: int, anchor: pd.Timestamp) -> bool:
        reached = rows[
            (rows.region == 1)
            & (rows[SHIP_TO] == entity)
            & (rows.placed <= anchor)
        ]
        return zone[entity] == 1 or len(reached) > 0

    assert all(
        kept(e, a) for e, a in zip(labels.entity, labels.anchor, strict=True)
    ), labels
    at_anchor = labels[labels.anchor == ANCHOR]
    assert sorted(at_anchor.entity) == [
        e for e in ADDRESS_IDS if kept(e, ANCHOR)
    ]
    assert len(at_anchor) < len(ADDRESS_IDS), 'the condition kept every address'
    assert labels.label.tolist() == expected(labels, SHIP_TO)


def test_a_static_target_reached_by_two_links_reads_one_and_says_which():
    r"""A static target reached through two foreign keys is read along the
    one the rules choose, by the schema alone: both are role links, so the
    first by name, `buyer`. The warning names it, the other and how to
    choose another."""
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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            'PREDICT users.age FOR EACH orders.oid', schema
        ).materialize(indices=[1], model=KumoRelational())
    said = [str(w.message) for w in caught]
    chosen = [t for t in said if 'orders -> users (orders.buyer)' in t]
    assert chosen, said
    assert 'orders -> users (orders.seller)' in chosen[0]
    table = request.payloads[0]['context']['instance_table']
    rows = pd.DataFrame(table['rows'], columns=table['columns'])
    assert len(rows)
    for entity, label in zip(
        rows['__kumo_entity_ref_0'], rows['TARGET'], strict=True
    ):
        assert float(label) == float(users.age[int(entity) - 1]), rows
