# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An entity filter's comparisons of one table many of whose rows one
entity reaches are met by one such row together.

`FOR EACH customers.customer_id WHERE orders.status = 'paid' AND
orders.amount > 100` keeps a customer some one of whose orders, up to the
anchor, is paid and over 100, as SQL's `EXISTS` reads it: never a customer
with a paid order of 50 and another, open, of 200. Each comparison was read
as a count of its own and the counts joined, so that customer was kept.
A row is shared only within an `AND` group holding a comparison of orders
outside any `NOT`, where a negated one is read on the same order; `OR`
never shares one, so `customers.vip = 1 OR orders.status = 'paid' OR
orders.amount > 100` keeps a VIP with no orders whatever the order and
grouping of its operands. `NOT (a AND b)` keeps a customer none of whose
orders meets both, `NOT a` one none of whose orders meets `a`, and `NOT a
AND NOT b` one with neither kind of order. A comparison of the customer's
own row is one value for each, read outside the count. A store has no time
of its own, so a comparison of an order's store is counted on the orders,
and met by the same order as theirs.

Each context is checked against a direct computation at every anchor, on
frames, a source of the caller's own that only scans, one that also looks
rows up by key with SQL of its own, and DuckDB; and the warning names the
one count the filter means, which keeps the same customers.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource
from sql_source import Engine, SqlSource

from sdm_client import (
    DuckDBSource,
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
)
from sdm_client import provider as p

ANCHOR = pd.Timestamp('2024-03-01')
CONTEXT = pd.Timestamp('2024-02-01')
FIRST = pd.Timestamp('2023-01-02')


def tables() -> dict[str, pd.DataFrame]:
    """Five customers. Customer 0 has a paid order of 50 at the western
    store and an open one of 200 at the eastern; customer 1 a paid one of
    200 at the western; customer 2, a VIP, an open one of 200 at the
    western; customer 3, a VIP, a paid one of 50 at the eastern; customer
    4, a VIP, none at all. Each but 4 then has a void order of nothing at the eastern store every ten days, so
    every anchor has examples."""
    stores = pd.DataFrame({'store_id': [0, 1], 'region': ['W', 'E']})
    customers = pd.DataFrame({'customer_id': range(5), 'vip': [0, 0, 1, 1, 1]})
    rows = [
        (0, 0, 'paid', 50.0, FIRST),
        (0, 1, 'open', 200.0, FIRST),
        (1, 0, 'paid', 200.0, FIRST),
        (2, 0, 'open', 200.0, FIRST),
        (3, 1, 'paid', 50.0, FIRST),
    ]
    for c in range(4):
        for day in range(10 + c, 500, 10):
            rows.append((c, 1, 'void', 0.0, FIRST + pd.Timedelta(days=day)))
    orders = pd.DataFrame(
        rows, columns=['customer_id', 'store_id', 'status', 'amount', 'at']
    )
    orders.insert(0, 'order_id', range(len(orders)))
    return {'stores': stores, 'customers': customers, 'orders': orders}


GIVEN = {
    'primary_keys': {
        'stores': 'store_id',
        'customers': 'customer_id',
        'orders': 'order_id',
    },
    'time_columns': {'orders': 'at'},
    'relationships': [
        Relationship('orders', 'customer_id', 'customers', 'customer_id'),
        Relationship('orders', 'store_id', 'stores', 'store_id'),
    ],
}

Order = Callable[[pd.DataFrame], pd.Series]


def paid(o: pd.DataFrame) -> pd.Series:
    return o['status'] == 'paid'


def big(o: pd.DataFrame) -> pd.Series:
    return o['amount'] > 100


def west(o: pd.DataFrame) -> pd.Series:
    return o['region'] == 'W'


def some(test: Order) -> Callable[[pd.DataFrame, bool], bool]:
    """Whether some order up to the anchor meets `test`."""
    return lambda o, vip: bool(test(o).any())


#: Each filter, and whether it keeps a customer, given the customer's
#: orders up to the anchor (joined to their store) and whether a VIP.
CASES: dict[str, tuple[str, Callable[[pd.DataFrame, bool], bool]]] = {
    'and': (
        "orders.status = 'paid' AND orders.amount > 100",
        some(lambda o: paid(o) & big(o)),
    ),
    'or': (
        "orders.status = 'paid' OR orders.amount > 100",
        some(lambda o: paid(o) | big(o)),
    ),
    'not over and': (
        "NOT (orders.status = 'paid' AND orders.amount > 100)",
        lambda o, vip: not (paid(o) & big(o)).any(),
    ),
    'not': (
        "NOT orders.status = 'paid'",
        lambda o, vip: not paid(o).any(),
    ),
    'nested': (
        "(orders.status = 'paid' OR stores.region = 'W') "
        'AND orders.amount > 100',
        some(lambda o: (paid(o) | west(o)) & big(o)),
    ),
    'own row beside': (
        "orders.status = 'paid' AND customers.vip = 1 AND orders.amount < 100",
        lambda o, vip: vip and bool((paid(o) & (o['amount'] < 100)).any()),
    ),
    'own row within': (
        "orders.amount > 100 AND (orders.status = 'paid' OR customers.vip = 1)",
        lambda o, vip: bool((big(o) & (paid(o) | vip)).any()),
    ),
    'not beside': (
        "orders.amount > 100 AND NOT orders.status = 'paid'",
        some(lambda o: big(o) & ~paid(o)),
    ),
    'not and not': (
        "NOT orders.status = 'paid' AND NOT orders.amount > 100",
        lambda o, vip: not paid(o).any() and not big(o).any(),
    ),
    'own row or': (
        "customers.vip = 1 OR orders.status = 'paid' OR orders.amount > 100",
        lambda o, vip: vip or bool((paid(o) | big(o)).any()),
    ),
    'not over own row and': (
        "NOT (orders.status = 'paid' AND customers.vip = 1) "
        'AND orders.amount > 100',
        lambda o, vip: bool((big(o) & ~(paid(o) & vip)).any()),
    ),
    'store and order': (
        "stores.region = 'W' AND orders.amount > 100",
        some(lambda o: west(o) & big(o)),
    ),
}

#: Filters each written with its operands reordered and regrouped, and
#: what each keeps: the reading never depends on either.
REWRITTEN: dict[str, tuple[list[str], Callable[[pd.DataFrame, bool], bool]]] = {
    'or with the own row': (
        [
            "customers.vip = 1 OR orders.status = 'paid' OR orders.amount > 100",
            "orders.status = 'paid' OR orders.amount > 100 OR customers.vip = 1",
            "orders.status = 'paid' OR (customers.vip = 1 OR orders.amount > 100)",
            "(orders.amount > 100 OR customers.vip = 1) OR orders.status = 'paid'",
        ],
        CASES['own row or'][1],
    ),
    'and with the own row': (
        [
            "orders.status = 'paid' AND customers.vip = 0 AND orders.amount > 100",
            "customers.vip = 0 AND orders.amount > 100 AND orders.status = 'paid'",
            "orders.amount > 100 AND (orders.status = 'paid' AND customers.vip = 0)",
            "(orders.amount > 100 AND customers.vip = 0) AND orders.status = 'paid'",
        ],
        lambda o, vip: not vip and bool((paid(o) & big(o)).any()),
    ),
    'and with a negation': (
        [
            "orders.amount > 100 AND NOT orders.status = 'paid'",
            "NOT orders.status = 'paid' AND orders.amount > 100",
        ],
        CASES['not beside'][1],
    ),
    'negations alone': (
        [
            "NOT orders.status = 'paid' AND NOT orders.amount > 100",
            "NOT orders.amount > 100 AND NOT orders.status = 'paid'",
            "NOT (orders.status = 'paid' OR orders.amount > 100)",
        ],
        CASES['not and not'][1],
    ),
}

SOURCES = ('frames', 'scan only', 'lookup', 'duckdb')


@contextmanager
def opened(kind: str, data: dict[str, pd.DataFrame]) -> Iterator[Any]:
    if kind == 'frames':
        yield None
        return
    if kind == 'scan only':
        yield InMemorySource(
            {
                n: pa.Table.from_pandas(f, preserve_index=False)
                for n, f in data.items()
            }
        )
        return
    connection = duckdb.connect()
    try:
        for name, frame in data.items():
            connection.register('frame', frame)
            connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            connection.unregister('frame')
        if kind == 'duckdb':
            yield DuckDBSource(connection)
        else:
            yield SqlSource(
                Engine(
                    query=lambda sql: connection.sql(sql).to_arrow_table(),
                    table=lambda name: f'"{name}"',
                    hashed=lambda text: f'hash({text})',
                    schema_name='main',
                ),
                optional=(p.OptionalRequest.LOOKUP,),
            )
    finally:
        connection.close()


def asked(
    kind: str, where: str
) -> tuple[set[tuple[int, pd.Timestamp]], list[str]]:
    """The context's (customer, anchor) pairs for the filter `where`, and
    what materializing it said."""
    data = tables()
    query = (
        'PREDICT COUNT(orders.*, 0, 30, days) '
        f'FOR EACH customers.customer_id WHERE {where}'
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with opened(kind, data) as source:
            schema = (
                Schema.from_data(data, **GIVEN)
                if source is None
                else Schema.from_source(source, **GIVEN)
            )
            request = PredictiveQuery(query, schema).materialize(
                indices=[0, 1, 2, 3, 4],
                model=KumoRelational(),
                anchor_time=ANCHOR,
                context_anchor_time=CONTEXT,
            )
    pairs = set()
    for payload in request.payloads:
        table = payload['context']['instance_table']
        frame = pd.DataFrame(table['rows'], columns=table['columns'])
        for entity, at in zip(
            frame['__kumo_entity_ref_0'],
            frame['__kumo_anchor_time'],
            strict=True,
        ):
            at = pd.Timestamp(at)
            pairs.add((int(entity), at.tz_localize(None) if at.tzinfo else at))
    return pairs, [str(w.message) for w in caught]


def kept(
    keeps: Callable[[pd.DataFrame, bool], bool], anchors: set[pd.Timestamp]
) -> set[tuple[int, pd.Timestamp]]:
    """Every (customer, anchor) the filter keeps, computed directly."""
    data = tables()
    orders = data['orders'].merge(data['stores'], on='store_id')
    vip = dict(
        zip(
            data['customers']['customer_id'],
            data['customers']['vip'],
            strict=True,
        )
    )
    return {
        (c, a)
        for a in anchors
        for c in range(5)
        if keeps(
            orders[(orders['customer_id'] == c) & (orders['at'] <= a)],
            bool(vip[c]),
        )
    }


@pytest.mark.parametrize('kind', SOURCES)
@pytest.mark.parametrize('case', list(CASES))
def test_one_order_meets_the_whole_filter(case: str, kind: str) -> None:
    where, keeps = CASES[case]

    got, _ = asked(kind, where)

    anchors = {a for _, a in got}
    assert len(anchors) > 1, got
    assert got == kept(keeps, anchors)


@pytest.mark.parametrize('kind', ['frames', 'duckdb'])
@pytest.mark.parametrize('case', list(REWRITTEN))
def test_reordering_or_regrouping_keeps_the_same_customers(
    case: str, kind: str
) -> None:
    written, keeps = REWRITTEN[case]

    got = [asked(kind, where)[0] for where in written]

    anchors = {a for _, a in got[0]}
    assert all(g == got[0] for g in got), written
    assert got[0] == kept(keeps, anchors)


def test_a_vip_with_no_orders_is_kept_by_an_or_of_her_own_row() -> None:
    got, _ = asked('frames', CASES['own row or'][0])

    assert 4 in {c for c, _ in got}


def test_the_repro_keeps_only_the_customer_with_one_such_order() -> None:
    got, _ = asked('frames', CASES['and'][0])

    assert {c for c, _ in got} == {1}


@pytest.mark.parametrize('kind', SOURCES)
def test_the_warning_names_the_one_count_the_filter_means(kind: str) -> None:
    got, said = asked(kind, CASES['and'][0])

    counted = (
        "COUNT(orders.* WHERE (orders.status = 'paid') AND "
        '(orders.amount > 100), -INF, 0, days) > 0'
    )
    told = [s for s in said if 'can hold many rows' in s]
    assert len(told) == 1, said
    assert counted in told[0]
    assert asked(kind, counted)[0] == got
