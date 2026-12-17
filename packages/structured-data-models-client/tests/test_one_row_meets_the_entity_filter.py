# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An entity filter on a table many of whose rows one entity reaches is
written as a count of those rows; one count's comparisons are met by one
row together.

`FOR EACH customers.customer_id WHERE COUNT(orders.* WHERE orders.status =
'paid' AND orders.amount > 100, -INF, 0, days) > 0` keeps a customer some
one of whose orders, up to the anchor, is paid and over 100, as SQL's
`EXISTS` reads it: never a customer with a paid order of 50 and another,
open, of 200. A count for each comparison keeps that customer. A
comparison of the customer's own row is one value for each, read beside
the count or inside it, so `customers.vip = 1 OR COUNT(...) > 0` keeps a
VIP with no orders whatever the order and grouping of its operands. A
store has no time of its own, so a comparison of an order's store is
counted on the orders, and met by the same order as theirs.

The same comparisons written bare, such as `WHERE orders.status =
'paid'`, are refused: the entity filter compares one value for each
customer, and the refusal shows the count each comparison can be written
as.

Each context is checked against a direct computation at every anchor, on
frames, a source of the caller's own that only scans, one that also looks
rows up by key with SQL of its own, and DuckDB.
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
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
CONTEXT = pd.Timestamp('2024-02-01')
FIRST = pd.Timestamp('2023-01-02')
EVENT_COLUMN = 'PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER'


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


def count(condition: str) -> str:
    """Whether some order up to the anchor meets `condition`, as a query
    writes it."""
    return f'COUNT(orders.* WHERE {condition}, -INF, 0, days) > 0'


PAID = "orders.status = 'paid'"

#: Each filter, and whether it keeps a customer, given the customer's
#: orders up to the anchor (joined to their store) and whether a VIP.
CASES: dict[str, tuple[str, Callable[[pd.DataFrame, bool], bool]]] = {
    'and': (
        count(f'{PAID} AND orders.amount > 100'),
        some(lambda o: paid(o) & big(o)),
    ),
    'or': (
        count(f'{PAID} OR orders.amount > 100'),
        some(lambda o: paid(o) | big(o)),
    ),
    'not': (
        f'NOT {count(PAID)}',
        lambda o, vip: not paid(o).any(),
    ),
    'not beside the own row': (
        f'NOT {count(PAID)} AND customers.vip = 1',
        lambda o, vip: vip and not paid(o).any(),
    ),
    'own row beside': (
        count(f'{PAID} AND customers.vip = 1 AND orders.amount < 100'),
        lambda o, vip: vip and bool((paid(o) & (o['amount'] < 100)).any()),
    ),
    'own row or': (
        f'customers.vip = 1 OR {count(f"{PAID} OR orders.amount > 100")}',
        lambda o, vip: vip or bool((paid(o) | big(o)).any()),
    ),
    'and within or': (
        f'{count(f"{PAID} AND orders.amount > 100")} OR customers.vip = 1',
        lambda o, vip: vip or bool((paid(o) & big(o)).any()),
    ),
    'store and order': (
        count("stores.region = 'W' AND orders.amount > 100"),
        some(lambda o: west(o) & big(o)),
    ),
}

#: Bare comparisons of orders under a NOT, across an OR, or beside one of
#: the customer's own row: refused, as every bare comparison of orders is.
REFUSED = {
    'not over and': "NOT (orders.status = 'paid' AND orders.amount > 100)",
    'not over or': "NOT (orders.status = 'paid' OR orders.amount > 100)",
    'not beside': "orders.amount > 100 AND NOT orders.status = 'paid'",
    'not and not': "NOT orders.status = 'paid' AND NOT orders.amount > 100",
    'or within and': (
        "(orders.status = 'paid' OR stores.region = 'W') "
        'AND orders.amount > 100'
    ),
    'own row within': (
        "orders.amount > 100 AND (orders.status = 'paid' OR customers.vip = 1)"
    ),
}

#: Filters each written with its operands reordered and regrouped, and
#: what each keeps: the reading never depends on either.
REWRITTEN: dict[str, tuple[list[str], Callable[[pd.DataFrame, bool], bool]]] = {
    'or with the own row': (
        [
            f'customers.vip = 1 OR {count(f"{PAID} OR orders.amount > 100")}',
            f'{count(f"{PAID} OR orders.amount > 100")} OR customers.vip = 1',
            f'{count(PAID)} OR '
            f'(customers.vip = 1 OR {count("orders.amount > 100")})',
            f'({count("orders.amount > 100")} OR customers.vip = 1) '
            f'OR {count(PAID)}',
        ],
        CASES['own row or'][1],
    ),
    'and with the own row': (
        [
            count(f'{PAID} AND customers.vip = 0 AND orders.amount > 100'),
            count(f'customers.vip = 0 AND orders.amount > 100 AND {PAID}'),
            count(f'orders.amount > 100 AND ({PAID} AND customers.vip = 0)'),
            count(f'(orders.amount > 100 AND customers.vip = 0) AND {PAID}'),
        ],
        lambda o, vip: not vip and bool((paid(o) & big(o)).any()),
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


def query_of(where: str) -> str:
    return (
        'PREDICT COUNT(orders.*, 0, 30, days) '
        f'FOR EACH customers.customer_id WHERE {where}'
    )


def schema_of(source: Any, data: dict[str, pd.DataFrame]) -> Schema:
    if source is None:
        return Schema.from_data(data, **GIVEN)
    return Schema.from_source(source, **GIVEN)


def asked(
    kind: str, where: str
) -> tuple[set[tuple[int, pd.Timestamp]], list[str]]:
    """The context's (customer, anchor) pairs for the filter `where`, and
    what materializing it said."""
    data = tables()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with opened(kind, data) as source:
            request = PredictiveQuery(
                query_of(where), schema_of(source, data)
            ).materialize(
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


def refusal(kind: str, where: str) -> StructuredDataError:
    """The refusal of the labels of the filter `where`."""
    data = tables()
    with opened(kind, data) as source:
        query = PredictiveQuery(query_of(where), schema_of(source, data))
        with pytest.raises(StructuredDataError) as refused:
            query.labels(5, anchor_time=ANCHOR)
    return refused.value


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
    """Each filter's counts keep exactly the customers a direct reading
    of their orders keeps, at every anchor.

    Assumptions:
    - Each count's comparisons hold for one order together.
    """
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
    """A filter keeps the same customers however its operands are
    ordered and grouped.

    Assumptions:
    - Each variant writes the same comparisons, inside one count or as
      counts joined by OR.
    """
    written, keeps = REWRITTEN[case]

    got = [asked(kind, where)[0] for where in written]

    anchors = {a for _, a in got[0]}
    assert all(g == got[0] for g in got), written
    assert got[0] == kept(keeps, anchors)


def test_a_vip_with_no_orders_is_kept_by_an_or_of_her_own_row() -> None:
    """Customer 4, a VIP with no orders, is kept by the OR of her own
    row beside a count.

    Assumptions:
    - Her count is 0 at every anchor.
    """
    got, _ = asked('frames', CASES['own row or'][0])

    assert 4 in {c for c, _ in got}


def test_the_repro_keeps_only_the_customer_with_one_such_order() -> None:
    """Only customer 1 has one order both paid and over 100.

    Assumptions:
    - Customer 0's paid order is of 50 and her order of 200 is open.
    """
    got, _ = asked('frames', CASES['and'][0])

    assert {c for c, _ in got} == {1}


@pytest.mark.parametrize('kind', SOURCES)
def test_the_bare_repro_is_refused_showing_each_comparison_s_count(
    kind: str,
) -> None:
    """The repro's comparisons written bare are refused, each showing the
    count it can be written as.

    Assumptions:
    - One customer has many orders, so an order's column has no single
      value for her.
    """
    error = refusal(kind, "orders.status = 'paid' AND orders.amount > 100")

    assert error.details['reason'] == EVENT_COLUMN
    text = str(error)
    assert "'COUNT(orders.* WHERE orders.status = 'paid', -INF, 0) > 0'" in text
    assert "'COUNT(orders.* WHERE orders.amount > 100, -INF, 0) > 0'" in text


@pytest.mark.parametrize('kind', SOURCES)
@pytest.mark.parametrize('case', list(REFUSED))
def test_any_bare_comparison_of_orders_is_refused(case: str, kind: str) -> None:
    """Bare comparisons of orders are refused however they are grouped.

    Assumptions:
    - Each filter compares orders' columns outside any count.
    """
    error = refusal(kind, REFUSED[case])

    assert error.code == 'INVALID_REQUEST'
    assert error.details['reason'] == EVENT_COLUMN


@pytest.mark.parametrize('kind', SOURCES)
def test_one_count_keeps_other_customers_than_a_count_for_each(
    kind: str,
) -> None:
    """One count of orders over 100 and not paid keeps the customers one
    such order has; a count for each comparison keeps those with an order
    over 100 and none paid.

    Assumptions:
    - Customer 0 has an open order of 200 and a paid one of 50.
    """
    together = (
        'COUNT(orders.* WHERE (orders.amount > 100) AND '
        "(NOT (orders.status = 'paid')), -INF, 0, days) > 0"
    )
    apart = (
        '(COUNT(orders.* WHERE orders.amount > 100, -INF, 0, days) > 0) AND '
        "(NOT (COUNT(orders.* WHERE orders.status = 'paid', "
        '-INF, 0, days) > 0))'
    )

    one, _ = asked(kind, together)
    each, _ = asked(kind, apart)

    anchors = {a for _, a in one} | {a for _, a in each}
    assert one == kept(some(lambda o: big(o) & ~paid(o)), anchors)
    assert each == kept(
        lambda o, vip: bool(big(o).any()) and not paid(o).any(), anchors
    )
    assert one != each
