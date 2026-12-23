# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A source of the caller's own serves a group across tables over order
lines keyed by two columns, dated through their order.

The source declares `group_member_paths` and `derived_times`: it reads a
membership relation whose key, or a step of whose path, names several
columns, and a time read through links. Its answers match frames and the
same source declaring neither, whose run builds the rows from its own
reads. A provider that does not declare `group_member_paths` sees no
change. The shop is the core's (`sdm-testkit/tests/support/order_lines.rs`);
each label is counted by hand.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import pandas as pd
import pytest
from test_groups_across_tables import FullSource
from test_per_value_entities import labels_of

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client import provider as p
from sdm_client._rust import host_providers

#: The prediction date the shop's days count from.
ANCHOR = pd.Timestamp('2024-03-01')
#: A month after it: asked then, the context's newest labels are at ANCHOR.
A_MONTH_LATER = ANCHOR + pd.Timedelta(days=30)
#: Customers, as `(customer_id, gender)`.
CUSTOMERS = [(1, 'F'), (2, 'M'), (3, 'F')]
#: Orders, as `(order_id, customer_id, day ordered, day shipped)`, days from
#: ANCHOR: 9 to 11 before it, 12 to 14 in the 30 days after it, 15 past
#: them; each shipped two days after it was ordered, but order 11.
ORDERS = [
    (9, 1, -100, -98),
    (10, 1, -20, -18),
    (11, 2, -10, 6),
    (12, 1, 5, 7),
    (13, 3, 10, 12),
    (14, 2, 20, 22),
    (15, 1, 40, 42),
]
#: Order lines, as `(order_id, line_no, amount)`, keyed by both columns.
LINES = [
    (9, 1, 0.5),
    (10, 1, 1.0),
    (10, 2, 2.0),
    (11, 1, 4.0),
    (12, 1, 8.0),
    (12, 2, 16.0),
    (13, 1, 32.0),
    (14, 1, 64.0),
    (15, 1, 128.0),
]
#: The promotions each order had, a table of no key.
ORDER_PROMOTIONS = [
    (9, 1),
    (10, 1),
    (10, 2),
    (11, 2),
    (12, 1),
    (12, 2),
    (13, 1),
    (14, 2),
    (15, 1),
]
#: Returns, as `(return_id, order_id, line_no, refund, day)`, each naming
#: its line by both columns.
RETURNS = [
    (100, 9, 1, 5.0, -100),
    (101, 11, 1, 7.0, -5),
    (102, 10, 2, 9.0, -25),
    (103, 13, 1, 11.0, 15),
    (104, 14, 1, 13.0, 25),
]
#: The date an order line is counted by: its order's, through its link.
ORDERED = 'order_lines.order_id -> orders.order_id -> orders.ordered_at'
#: The customer's gender of an order line, through its order.
GENDER = (
    'order_lines.order_id -> orders.order_id -> orders.customer_id -> '
    'customers.customer_id -> customers.gender'
)
#: A promotion of an order line's order, down into the join table.
PROMOTION = (
    'order_lines.order_id -> orders.order_id -> order_promotions.order_id -> '
    'order_promotions.promotion_id'
)
#: Each gender's line amounts in the 30 days after a date.
BY_GENDER = (
    f'PREDICT SUM(order_lines.amount, 0, 30, days ON {ORDERED}) '
    f'FOR EACH {GENDER}'
)
#: Each gender and promotion's line amounts.
BY_GENDER_AND_PROMOTION = (
    f'PREDICT SUM(order_lines.amount, 0, 30, days ON {ORDERED}) '
    f'FOR EACH ({GENDER}, {PROMOTION})'
)
#: The two parts' question, each line counted by the day its order shipped.
SHIPPED = BY_GENDER_AND_PROMOTION.replace(
    ORDERED, 'order_lines.order_id -> orders.order_id -> orders.shipped_at'
)
#: Each gender's refunds, through the line each return names by both
#: columns.
RETURNED = (
    'PREDICT SUM(returns.refund, 0, 30, days) FOR EACH returns.(order_id, '
    'line_no) -> order_lines.(order_id, line_no) -> order_lines.order_id -> '
    'orders.order_id -> orders.customer_id -> customers.customer_id -> '
    'customers.gender'
)
#: The routes: frames; the source declaring the membership paths; the same
#: source declaring none, whose run reads the rows itself.
ROUTES = pytest.mark.parametrize('route', ['frames', 'custom', 'custom-scan'])
#: The order lines' key.
LINE_KEY = ('order_id', 'line_no')
#: Each one-column name of a key or a link, and the tuple of its columns.
ONE_COLUMN = pytest.mark.parametrize(
    ('name', 'columns'),
    [('key', 'key_columns'), ('from_', 'from_columns'), ('to', 'to_columns')],
)
#: The one part's context labels, by hand: F's lines of order 10 (1 + 2,
#: 2024-02-10) fall after 2024-01-31, of orders 12 (8 + 16) and 13 (32)
#: after 2024-03-01; M, an example from order 11 (2024-02-20), has order
#: 14 (64) after 2024-03-01.
ONE_PART = [
    (('F',), '2023-12-02', 0.0),
    (('F',), '2024-01-01', 0.0),
    (('F',), '2024-01-31', 3.0),
    (('F',), '2024-03-01', 56.0),
    (('M',), '2024-03-01', 64.0),
]
#: The two parts' groups asked for.
GROUPS = [('F', 1), ('F', 2), ('M', 2)]
#: The two parts' context labels, by hand: (F, 1) holds order 10 (3) after
#: 2024-01-31 and orders 12 and 13 (56) after 2024-03-01; (F, 2), from
#: order 10, order 12 (24); (M, 2), from order 11, order 14 (64).
TWO_PARTS = [
    (('F', 1), '2023-12-02', 0.0),
    (('F', 1), '2024-01-01', 0.0),
    (('F', 1), '2024-01-31', 3.0),
    (('F', 1), '2024-03-01', 56.0),
    (('F', 2), '2024-03-01', 24.0),
    (('M', 2), '2024-03-01', 64.0),
]


def day(offset: int) -> pd.Timestamp:
    """`offset` days from ANCHOR."""
    return ANCHOR + pd.Timedelta(days=offset)


class Shop:
    """The shop's tables, its orders and lines as given, with returns where
    `returns`; described on a route, a custom route's source kept."""

    def __init__(
        self,
        orders: list[tuple[int, int, int, int]] = ORDERS,
        lines: list[tuple[int, int, float]] = LINES,
        returns: bool = False,
    ) -> None:
        self.orders = orders
        self.lines = lines
        self.returns = returns
        self.source: FullSource | None = None

    def tables(self) -> dict[str, pd.DataFrame]:
        """The shop's frames."""
        data = {
            'customers': pd.DataFrame(
                CUSTOMERS, columns=['customer_id', 'gender']
            ),
            'orders': pd.DataFrame(
                {
                    'order_id': [o for o, *_ in self.orders],
                    'customer_id': [c for _, c, *_ in self.orders],
                    'ordered_at': [day(d) for *_, d, _ in self.orders],
                    'shipped_at': [day(d) for *_, d in self.orders],
                }
            ),
            'order_lines': pd.DataFrame(
                self.lines, columns=['order_id', 'line_no', 'amount']
            ),
            'promotions': pd.DataFrame(
                [(1, 'spring'), (2, 'summer')],
                columns=['promotion_id', 'name'],
            ),
            'order_promotions': pd.DataFrame(
                ORDER_PROMOTIONS, columns=['order_id', 'promotion_id']
            ),
        }
        if self.returns:
            data['returns'] = pd.DataFrame(
                {
                    'return_id': [r for r, *_ in RETURNS],
                    'order_id': [o for _, o, *_ in RETURNS],
                    'line_no': [n for _, _, n, *_ in RETURNS],
                    'refund': [f for *_, f, _ in RETURNS],
                    'returned_at': [day(d) for *_, d in RETURNS],
                }
            )
        return data

    def options(self) -> dict[str, Any]:
        """The shop's keys, dates and links: lines keyed by two columns and
        dated by their order; returns naming a line by both."""
        keys: dict[str, Any] = {
            'customers': 'customer_id',
            'orders': 'order_id',
            'order_lines': LINE_KEY,
            'promotions': 'promotion_id',
            'order_promotions': None,
        }
        times: dict[str, Any] = {
            'customers': None,
            'orders': ['ordered_at', 'shipped_at'],
            'order_lines': None,
            'promotions': None,
            'order_promotions': None,
        }
        links = [
            Relationship('order_lines', 'order_id', 'orders', 'order_id'),
            Relationship('orders', 'customer_id', 'customers', 'customer_id'),
            Relationship('order_promotions', 'order_id', 'orders', 'order_id'),
            Relationship(
                'order_promotions', 'promotion_id', 'promotions', 'promotion_id'
            ),
        ]
        if self.returns:
            keys['returns'] = 'return_id'
            times['returns'] = 'returned_at'
            links.append(
                Relationship(
                    'returns',
                    {'order_id': 'order_id', 'line_no': 'line_no'},
                    'order_lines',
                )
            )
        return {
            'primary_keys': keys,
            'time_columns': times,
            'relationships': links,
        }

    def schema(self, route: str) -> Schema:
        """The shop described on `route`."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            if route == 'frames':
                return Schema.from_data(self.tables(), **self.options())
            self.source = FullSource(self.tables(), paths=route == 'custom')
            return Schema.from_source(self.source, **self.options())

    def asked(self, route: str, query: str, groups: list[Any]) -> Any:
        """`query` materialized for `groups` at A_MONTH_LATER on `route`."""
        schema = self.schema(route)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return PredictiveQuery(query, schema).materialize(
                indices=groups, anchor_time=A_MONTH_LATER
            )

    def route(self) -> str:
        """The route the last run took: frames; the custom source reading
        a membership relation keyed, or stepped, by several columns; or the
        custom source's own reads."""
        if self.source is None:
            return 'frames'
        served = any(
            several(membership)
            for request in self.source.requests
            for membership in memberships(request)
        )
        return 'custom' if served else 'custom-scan'


def memberships(request: Any) -> list[p.Membership]:
    """The membership relations `request` reads: its table's, or a grouped
    table's sides'."""
    table = getattr(request, 'table', None)
    if not isinstance(table, p.Relation):
        return []
    sides = table.group.sides if table.group is not None else ()
    return [
        relation.membership
        for relation in (table, *(side.table for side in sides))
        if relation.membership is not None
    ]


def several(membership: p.Membership) -> bool:
    """Whether `membership`'s key or a step's link has several columns."""
    return len(membership.key_columns) > 1 or any(
        len(step.from_columns) > 1
        for part in membership.parts
        for step in part.steps
    )


def built(columns: Any) -> dict[str, Any]:
    """A membership keyed by `columns`, its one step along a link of
    `columns`, by the one-column name each is read by."""
    step = p.MembershipStep(columns, p.Relation(('orders',)), columns)
    membership = p.Membership(
        summed=p.Relation(('order_lines',)),
        key_columns=columns,
        parts=(p.MembershipPart((step,), 'gender'),),
        columns=(*step.from_columns, 'gender'),
    )
    return {'key': membership, 'from_': step, 'to': step}


def labels(request: Any) -> list[tuple[Any, str, float]]:
    """The context's labels, as `(group, day, label)`, sorted: each group
    its part values, read from the request's table of groups."""
    tables = request.payloads[0]['context']['related_tables']
    [name] = [n for n in tables if n.startswith('__kumo_groups_')]
    held = tables[name]
    rows = pd.DataFrame(held['rows'], columns=held['columns'])
    schema = request.payloads[0]['schema']['related_tables'][name]
    key = next(c for c in schema['primary_key'] if c != 'instance_id')
    parts = rows.drop(columns=['instance_id', key])
    named = dict(
        zip(rows[key], parts.itertuples(index=False, name=None), strict=True)
    )
    found = labels_of(request)
    return sorted(
        (named[entity], str(anchor.date()), label)
        for entity, anchor, label in zip(
            found.entity, found.anchor, found.label, strict=True
        )
    )


@ROUTES
def test_a_group_over_lines_keyed_by_two_columns_is_served_alike(
    route: str,
) -> None:
    """A group of one part over lines keyed by two columns and dated
    through their order gives the same labels on every route; only the
    source declaring the membership paths is asked for them.

    Assumptions:
    - Asked at 2024-03-31 for F and M.
    - The labels are counted by hand (`ONE_PART`).
    """
    shop = Shop()

    got = labels(shop.asked(route, BY_GENDER, ['F', 'M']))

    assert got == ONE_PART
    assert shop.route() == route


def test_a_linked_date_does_not_restore_an_incomplete_line() -> None:
    """Order 12 contributes only its second line when the first has no ID."""
    shop = Shop()
    data = shop.tables()
    lines = data['order_lines']
    lines['line_no'] = lines.line_no.astype('Int64')
    lines.loc[(lines.order_id == 12) & (lines.line_no == 1), 'line_no'] = pd.NA
    source = FullSource(data, paths=True)
    schema = Schema.from_source(source, **shop.options())
    query = PredictiveQuery(
        f'PREDICT SUM(order_lines.amount, 0, 30, days ON {ORDERED}) '
        'FOR EACH customers.customer_id',
        schema,
    )
    actual = query.labels(3, anchor_time=ANCHOR)
    assert any(
        isinstance(read, p.Neighbors) and read.table.derived_time is not None
        for read in source.requests
    )
    assert dict(zip(actual.ENTITY, actual.TARGET, strict=True)) == {
        1: 16.0,
        2: 64.0,
        3: 32.0,
    }


@ROUTES
def test_two_parts_through_the_join_table_are_served_alike(route: str) -> None:
    """A group of a gender and a promotion through the join table of no key
    gives the same labels on every route.

    Assumptions:
    - Asked at 2024-03-31 for `GROUPS`.
    - The labels are counted by hand (`TWO_PARTS`).
    """
    shop = Shop()

    got = labels(shop.asked(route, BY_GENDER_AND_PROMOTION, GROUPS))

    assert got == TWO_PARTS
    assert shop.route() == route


def test_incomplete_bridge_key_cannot_add_a_promotion() -> None:
    """Order 12 reaches promotion 1 only. Its link to 2 has no row ID."""
    shop = Shop()
    data = shop.tables()
    links = data['order_promotions']
    links['row_id'] = pd.Series(links.index, dtype='Int64')
    links.loc[(links.order_id == 12) & (links.promotion_id == 2), 'row_id'] = (
        pd.NA
    )
    options = shop.options()
    options['primary_keys']['order_promotions'] = ('order_id', 'row_id')
    source = FullSource(data, paths=True)
    schema = Schema.from_source(source, **options)
    query = PredictiveQuery(BY_GENDER_AND_PROMOTION, schema)
    request = query.materialize(indices=GROUPS, anchor_time=A_MONTH_LATER)
    assert labels(request) == [
        (group, date, 0.0 if group == ('F', 2) else amount)
        for group, date, amount in TWO_PARTS
    ]


@ROUTES
def test_each_step_of_a_forecast_over_keyed_lines_is_served_alike(
    route: str,
) -> None:
    """A forecast of three steps of the two parts' question gives the same
    labels at every step on every route.

    Assumptions:
    - Asked at 2024-03-31; each step moves the window by 30 days and drops
      the dates whose window ends after 2024-03-31.
    - By hand, from (F, 1)'s order 10 (3, 2024-02-10) and orders 12 and 13
      (56, after 2024-03-01); (F, 2) and (M, 2) are examples only at
      2024-03-01.
    """
    shop = Shop()
    query = BY_GENDER_AND_PROMOTION.replace(
        ') FOR EACH', ') FORECAST 3 TIMEFRAMES FOR EACH'
    )

    request = shop.asked(route, query, GROUPS)

    assert [labels(step) for step in request.parts] == [
        TWO_PARTS,
        [
            (('F', 1), '2023-12-02', 0.0),
            (('F', 1), '2024-01-01', 3.0),
            (('F', 1), '2024-01-31', 56.0),
        ],
        [(('F', 1), '2023-12-02', 3.0), (('F', 1), '2024-01-01', 56.0)],
    ]
    assert shop.route() == route


@ROUTES
def test_a_later_date_read_through_the_link_is_served_alike(route: str) -> None:
    """Counted `ON` the orders' later date, the day shipped, read through
    the line's link, the two parts' question gives the same labels on
    every route.

    Assumptions:
    - Asked at 2024-03-31; each order shipped two days after it was
      ordered, but order 11, ordered 2024-02-20 and shipped 2024-03-07.
    - By hand: (F, 1) and (F, 2) as by the day ordered; (M, 2), first
      shipped 2024-03-07, is an example at no context date.
    """
    shop = Shop()

    got = labels(shop.asked(route, SHIPPED, GROUPS))

    assert got == [row for row in TWO_PARTS if row[0] != ('M', 2)]
    assert shop.route() == route


@ROUTES
def test_an_entity_filter_over_keyed_lines_is_served_alike(route: str) -> None:
    """An entity filter counting the group's lines in the 60 days before
    each date gives the same labels on every route.

    Assumptions:
    - The two parts' question asked at 2024-03-31, its examples those with
      a line of their group in the 60 days before their date.
    - By hand: (F, 1) has order 9 (2023-11-22) before 2023-12-02 and
      2024-01-01, none in the 60 days before 2024-01-31, and order 10
      before 2024-03-01; (F, 2) and (M, 2) have orders 10 and 11 before
      2024-03-01.
    """
    shop = Shop()
    query = (
        f'{BY_GENDER_AND_PROMOTION} WHERE COUNT(order_lines.*, -60, 0, days '
        f'ON {ORDERED}) > 0'
    )

    got = labels(shop.asked(route, query, GROUPS))

    assert got == [row for row in TWO_PARTS if row[1] != '2024-01-31']
    assert shop.route() == route


@ROUTES
def test_a_part_up_a_link_of_two_columns_is_served_alike(route: str) -> None:
    """A group whose path goes up a link of two columns, from each return
    to the line it names, gives the same labels on every route.

    Assumptions:
    - Each gender's refunds, asked at 2024-03-31; returns have a date and a
      key of their own.
    - By hand: F's return 102 (9, 2024-02-05) falls after 2024-01-31 and
      103 (11, 2024-03-16) after 2024-03-01; M, an example from return 101
      (2024-02-25), has 104 (13) after 2024-03-01.
    """
    shop = Shop(returns=True)

    got = labels(shop.asked(route, RETURNED, ['F', 'M']))

    assert got == [
        (('F',), '2023-12-02', 0.0),
        (('F',), '2024-01-01', 0.0),
        (('F',), '2024-01-31', 9.0),
        (('F',), '2024-03-01', 11.0),
        (('M',), '2024-03-01', 13.0),
    ]
    assert shop.route() == route


@ROUTES
def test_no_example_is_given_an_order_placed_after_its_date(route: str) -> None:
    """No example is given an order placed after its date, and a line
    ordered on an example's date counts in the label of the date before.

    Assumptions:
    - The one part's question, with order 16 of customer 1 (F) placed on
      2024-01-01, a context date, holding line (16, 1) of 256.
    - By hand: F at 2023-12-02 is labelled 256; the rest as `ONE_PART`.
    """
    shop = Shop(
        orders=[*ORDERS, (16, 1, -60, -58)], lines=[*LINES, (16, 1, 256.0)]
    )

    request = shop.asked(route, BY_GENDER, ['F', 'M'])

    for half in ('context', 'predict'):
        table = request.payloads[0][half]['instance_table']
        at = table['columns'].index('__kumo_anchor_time')
        instance = table['columns'].index('instance_id')
        dated = {row[instance]: pd.Timestamp(row[at]) for row in table['rows']}
        orders = request.payloads[0][half]['related_tables']['orders']
        placed = orders['columns'].index('ordered_at')
        owner = orders['columns'].index('instance_id')
        assert all(
            pd.Timestamp(row[placed]) <= dated[row[owner]]
            for row in orders['rows']
        ), half
    assert labels(request) == [(('F',), '2023-12-02', 256.0), *ONE_PART[1:]]
    assert shop.route() == route


@pytest.mark.parametrize(
    ('key', 'step'),
    [(('sale_id',), ('customer_id',)), (LINE_KEY, ('a', 'b'))],
    ids=['one-column', 'two-columns'],
)
def test_a_membership_is_read_and_written_back_as_the_core_writes_it(
    key: tuple[str, ...], step: tuple[str, ...]
) -> None:
    """A membership the core sends is read, and written back, as it came:
    a key and steps of one column as names, the bytes unchanged; several
    as lists. Either is read as a tuple of its columns.

    Assumptions:
    - The relation sums `sales` by `key`, its customer's gender one step
      up `step`.
    """

    def written(columns: tuple[str, ...]) -> Any:
        return columns[0] if len(columns) == 1 else list(columns)

    wire = {
        'summed': {'source': ['sales']},
        'key': written(key),
        'parts': [
            {
                'steps': [
                    {
                        'from': written(step),
                        'table': {'source': ['customers']},
                        'to': written(step),
                    }
                ],
                'column': 'gender',
            }
        ],
        'columns': ['__kumo_member_row', 'gender'],
    }

    read = host_providers._membership(wire, host_providers._KeySetsRead({}))
    back = host_providers._write_relation(
        p.Relation(('memberships',), membership=read),
        host_providers._KeySets(),
    )['membership']

    assert (read.key_columns, read.parts[0].steps[0].from_columns) == (
        key,
        step,
    )
    assert json.dumps(back) == json.dumps(wire)


@ONE_COLUMN
def test_a_name_alone_is_one_column(name: str, columns: str) -> None:
    """A key or a link built from a name alone holds that one column, and
    its one-column name gives it.

    Assumptions:
    - The membership's key and its step's link are each `order_id`.
    """
    held = built('order_id')[name]

    assert getattr(held, columns) == ('order_id',)
    assert getattr(held, name) == 'order_id'


@ONE_COLUMN
def test_a_key_or_link_of_several_columns_is_read_from_its_columns(
    name: str, columns: str
) -> None:
    """Reading a key or a link of several columns by its one-column name is
    refused, naming the tuple that holds them.

    Assumptions:
    - The membership's key and its step's link are each the lines' two
      columns.
    """
    held = built(LINE_KEY)[name]

    with pytest.raises(ValueError, match=f'read {columns}$'):
        getattr(held, name)


@pytest.mark.parametrize('declared', [False, True])
def test_the_membership_paths_are_written_only_where_declared(
    declared: bool,
) -> None:
    """`group_member_paths` is written into the capabilities the core reads
    only where the source declares it, and read back as declared: a source
    that does not declare it sends what it sent before.

    Assumptions:
    - Capabilities declaring the group's other reads.
    """
    given = p.Capabilities(
        group_memberships=True,
        group_member_reads=True,
        group_member_paths=declared,
    )

    wire = host_providers.capabilities(given)

    assert ('group_member_paths' in wire) is declared
    assert host_providers.read_capabilities(wire) == given
