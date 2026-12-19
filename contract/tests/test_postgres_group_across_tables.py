# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A prediction for each group across tables, on a real PostgreSQL.

The SQL the engine sends for these groups was read only as text for
Postgres; these tests run it. Each case runs on Postgres and, with the same
assertions, on DuckDB. Postgres needs ``SDM_POSTGRES_TEST_DSN``: it is
skipped where none is named, and required where ``SDM_REQUIRE_POSTGRES``
is set, as in CI. The DuckDB twin runs everywhere.

The shop is the core's (`sdm-testkit/tests/support/sales.rs`), its keys and
links declared in the catalog, with its bridge of the promotions each sale
had where a case asks for it. Each label is counted by hand.
"""

from __future__ import annotations

import os
import uuid
import warnings
from collections.abc import Iterator
from typing import Any

import duckdb
import pandas as pd
import psycopg
import pytest
from psycopg import sql
from sdm_client import DuckDBSource, PostgresSource, PredictiveQuery, Schema
from sdm_client.errors import StructuredDataError

#: Each sale's day sold, by its id. Sale 4 has no promotion.
SOLD = {
    1: "TIMESTAMP '2023-11-22'",
    2: "TIMESTAMP '2024-02-10'",
    3: "TIMESTAMP '2024-02-20'",
    4: "TIMESTAMP '2024-02-25'",
    5: "TIMESTAMP '2024-03-11'",
}
#: The bridge's rows, `(link_id, sale_id, promotion_id)`: sale 1 had
#: promotions 1 and 2, sale 3 promotion 1 twice and promotion 2.
BRIDGE = (
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 2),
    (4, 3, 1),
    (5, 3, 2),
    (6, 3, 1),
    (7, 5, 1),
)
GROUP = '(customers.gender, promotions.promotion_id)'
SPEND = f'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH {GROUP}'
#: A month after the last context date: the context ends at 2024-03-01.
A_MONTH_LATER = pd.Timestamp('2024-03-31')


def statements(sold: dict[int, str], bridge: bool) -> list[str]:
    """The shop's tables, in SQL both databases read: customers, promotions,
    five sales, each sold on `sold`'s day for it, and, where `bridge` asks,
    the bridge, which has no date of its own."""
    sales = ', '.join(
        f'({sale}, {customer}, {promotion}, {amount}, {sold[sale]})'
        for sale, customer, promotion, amount in (
            (1, 1, 1, 10.0),
            (2, 2, 2, 20.0),
            (3, 3, 1, 40.0),
            (4, 1, 'NULL', 80.0),
            (5, 3, 1, 160.0),
        )
    )
    shop = [
        'CREATE TABLE customers (customer_id BIGINT PRIMARY KEY, gender TEXT)',
        'CREATE TABLE promotions (promotion_id BIGINT PRIMARY KEY, name TEXT)',
        'CREATE TABLE sales (sale_id BIGINT PRIMARY KEY, customer_id BIGINT '
        'REFERENCES customers (customer_id), promotion_id BIGINT REFERENCES '
        'promotions (promotion_id), amount DOUBLE PRECISION, '
        'sold_at TIMESTAMP)',
        "INSERT INTO customers VALUES (1, 'F'), (2, 'M'), (3, 'F')",
        "INSERT INTO promotions VALUES (1, 'spring'), (2, 'summer')",
        f'INSERT INTO sales VALUES {sales}',
    ]
    if bridge:
        rows = ', '.join(str(row) for row in BRIDGE)
        shop += [
            'CREATE TABLE sale_promotions (link_id BIGINT PRIMARY KEY, '
            'sale_id BIGINT REFERENCES sales (sale_id), promotion_id BIGINT '
            'REFERENCES promotions (promotion_id))',
            f'INSERT INTO sale_promotions VALUES {rows}',
        ]
    return shop


class Shop:
    """The shop on one database, open until the test ends."""

    def __init__(self, connection: Any, source: Any) -> None:
        self._connection = connection
        self._source = source

    def schema(
        self, sold: dict[int, str] = SOLD, bridge: bool = False
    ) -> Schema:
        """The shop's schema, its sales sold on `sold`'s days, the bridge
        where `bridge` asks: keys and links from the catalog, checked
        against the rows."""
        for statement in statements(sold, bridge):
            self._connection.execute(statement)
        times = {'customers': None, 'promotions': None, 'sales': 'sold_at'}
        if bridge:
            times['sale_promotions'] = None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return Schema.from_source(self._source, time_columns=times)


@pytest.fixture(params=['postgres', 'duckdb'])
def shop(request: pytest.FixtureRequest) -> Iterator[Shop]:
    """The shop in a schema of its own on Postgres, dropped afterwards, or
    in an in-memory DuckDB."""
    if request.param == 'duckdb':
        connection = duckdb.connect()
        try:
            yield Shop(connection, DuckDBSource(connection))
        finally:
            connection.close()
        return
    dsn = os.environ.get('SDM_POSTGRES_TEST_DSN')
    if not dsn:
        if os.environ.get('SDM_REQUIRE_POSTGRES'):
            pytest.fail('SDM_POSTGRES_TEST_DSN is required')
        pytest.skip('local PostgreSQL is not configured')
    namespace = 'group_contract_' + uuid.uuid4().hex[:12]
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(
            sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(namespace))
        )
        try:
            connection.execute(
                sql.SQL('SET search_path TO {}').format(
                    sql.Identifier(namespace)
                )
            )
            yield Shop(connection, PostgresSource(connection, schema=namespace))
        finally:
            connection.execute(
                sql.SQL('DROP SCHEMA {} CASCADE').format(
                    sql.Identifier(namespace)
                )
            )


def materialized(query: str, held: Schema, groups: list[Any], at: Any) -> Any:
    """`query` materialized for `groups` at `at`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return PredictiveQuery(query, held).materialize(
            indices=groups, anchor_time=pd.Timestamp(at)
        )


def context_labels(request: Any) -> list[tuple[Any, str, float]]:
    """The context's labels as `(group, anchor day, label)`, sorted. Each
    group is read from the request's table of groups: a tuple of its parts'
    values, or the one value of a group of one part."""
    payload = request.payloads[0]
    tables = payload['context']['related_tables']
    (name,) = [n for n in tables if n.startswith('__kumo_groups_')]
    key = payload['schema']['related_tables'][name]['primary_key'][1]
    columns = tables[name]['columns']
    parts = [
        at for at, c in enumerate(columns) if c.startswith('__kumo_group_')
    ]
    named = {}
    for row in tables[name]['rows']:
        values = tuple(row[at] for at in parts)
        named[row[columns.index(key)]] = (
            values if len(values) > 1 else values[0]
        )
    examples = payload['context']['instance_table']
    entity, anchor, label = (
        examples['columns'].index(c)
        for c in ('__kumo_entity_ref_0', '__kumo_anchor_time', 'TARGET')
    )
    return sorted(
        (named[row[entity]], row[anchor][:10], float(row[label]))
        for row in examples['rows']
    )


def test_two_parts_label_each_group_by_its_own_sales(shop: Shop) -> None:
    """A group of a customer's gender and a sale's promotion is labelled at
    each context date by its own sales.

    Assumptions:
    - Asked at 2024-03-31 for (F, 1) and (M, 2); the context's dates step
      back by 30 days from 2024-03-01 to the first sale, 2023-11-22.
    - (M, 2) is an example from its one sale, on 2024-02-10, only.
    - Counted by hand: (F, 1) holds sales 1 (10, 2023-11-22), 3 (40,
      2024-02-20) and 5 (160, 2024-03-11). Sale 4 has no promotion.
    """
    request = materialized(
        SPEND, shop.schema(), [('F', 1), ('M', 2)], A_MONTH_LATER
    )

    assert context_labels(request) == [
        (('F', 1), '2023-12-02', 0.0),
        (('F', 1), '2024-01-01', 0.0),
        (('F', 1), '2024-01-31', 40.0),
        (('F', 1), '2024-03-01', 160.0),
        (('M', 2), '2024-03-01', 0.0),
    ]


def test_one_part_through_a_path_counts_each_sale_once(shop: Shop) -> None:
    """A group of one part, the gender a sale's customer has, counts each
    of its sales once at each context date: a sale with no promotion
    counts too.

    Assumptions:
    - Asked at 2024-03-31 for F and M, the context's dates as above.
    - Counted by hand: F (customers 1 and 3) has sales 3 and 4 in the 30
      days after 2024-01-31, and sale 5 after 2024-03-01; M's one sale,
      on 2024-02-10, is before its one date.
    """
    query = (
        'PREDICT COUNT(sales.*, 0, 30, days) FOR EACH sales.customer_id -> '
        'customers.customer_id -> customers.gender'
    )
    request = materialized(query, shop.schema(), ['F', 'M'], A_MONTH_LATER)

    assert context_labels(request) == [
        ('F', '2023-12-02', 0.0),
        ('F', '2024-01-01', 0.0),
        ('F', '2024-01-31', 2.0),
        ('F', '2024-03-01', 1.0),
        ('M', '2024-03-01', 0.0),
    ]


def test_a_group_whose_one_sale_is_undated_is_an_unknown_value(
    shop: Shop,
) -> None:
    """A sale with no date belongs to no group, so a group reached only by
    it is refused as a value not in the data.

    Assumptions:
    - Sale 2, (M, 2)'s one sale, is sold on no day; the others as above.
    - Asked at 2024-03-01 for (F, 1) and (M, 2).
    """
    undated = {**SOLD, 2: 'NULL'}

    with pytest.raises(StructuredDataError) as refused:
        materialized(
            SPEND, shop.schema(undated), [('F', 1), ('M', 2)], '2024-03-01'
        )

    error = refused.value
    assert (error.code, error.reason) == ('INVALID_REQUEST', 'unknown_value')
    assert (error.details['column'], error.details['field']) == (
        GROUP,
        'indices',
    )
    assert '("M", 2)' in str(error)


def test_a_bridge_with_no_date_counts_its_rows_by_their_sale_s_day(
    shop: Shop,
) -> None:
    """A group counting the bridge's rows, which have no date of their own,
    counts each by its sale's day, read through the bridge's link: on
    Postgres the reads of the group's rows are bounded by that date.

    Assumptions:
    - The shop with its bridge, asked at 2024-03-31 for (F, 1), (F, 2) and
      (M, 2); the context's dates step back by 30 days from 2024-03-01 to
      the first sale, 2023-11-22.
    - The customer's path from the bridge is written, as two routes lead
      there.
    - Counted by hand: (F, 1) holds bridge rows 1 (sale 1, 2023-11-22), 4
      and 6 (sale 3, 2024-02-20) and 7 (sale 5, 2024-03-11); (F, 2) rows 2
      (sale 1) and 5 (sale 3); (M, 2) row 3 (sale 2, 2024-02-10), so it is
      an example at 2024-03-01 only. Each label counts the rows whose sale
      is in the 30 days after the date.
    """
    query = (
        'PREDICT COUNT(sale_promotions.*, 0, 30, days ON sales.sold_at) '
        'FOR EACH (sale_promotions.sale_id -> sales.sale_id -> '
        'sales.customer_id -> customers.customer_id -> customers.gender, '
        'sale_promotions.promotion_id)'
    )
    request = materialized(
        query,
        shop.schema(bridge=True),
        [('F', 1), ('F', 2), ('M', 2)],
        A_MONTH_LATER,
    )

    assert context_labels(request) == [
        (('F', 1), '2023-12-02', 0.0),
        (('F', 1), '2024-01-01', 0.0),
        (('F', 1), '2024-01-31', 2.0),
        (('F', 1), '2024-03-01', 1.0),
        (('F', 2), '2023-12-02', 0.0),
        (('F', 2), '2024-01-01', 0.0),
        (('F', 2), '2024-01-31', 1.0),
        (('F', 2), '2024-03-01', 0.0),
        (('M', 2), '2024-03-01', 0.0),
    ]
