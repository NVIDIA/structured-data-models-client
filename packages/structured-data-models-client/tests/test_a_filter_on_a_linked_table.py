# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A filter of an aggregation on a column of the table a link points at.

`PREDICT SUM(sales.amount WHERE products.color = 'Red', 0, 30, days) FOR
EACH customers.customer_id` was refused as an implicit join, a rule of the
old validator: the client computes every label, so it reads each sale's
product color and keeps the red ones (owner, 1 Dec: refuse only where no
answer exists). A sale with no product, or one naming no product, has no
color and is not kept. Labels are checked against a direct pandas
computation, on frames and on DuckDB. The same cases as
`AFilterOnALinkedTableTest.java`.
"""

from __future__ import annotations

import math
import warnings

import pandas as pd
import pyarrow as pa
import pytest

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

ANCHOR = pd.Timestamp('2024-03-01')
OFFSETS = [-40, -20, 1, 10, 29, 30, 31, 45]
SALES = 40
COLORS = ['Red', 'Blue', 'Red', None, 'Green']


def tables() -> dict[str, pd.DataFrame]:
    products = pd.DataFrame(
        {
            'product_id': range(len(COLORS)),
            'color': pd.Series(COLORS, dtype='string'),
        }
    )
    customers = pd.DataFrame({'customer_id': range(4)})
    sales = pd.DataFrame(
        {
            'sale_id': range(SALES),
            'customer_id': [i % 4 for i in range(SALES)],
            # 99 names no product; None has none.
            'product_id': pd.Series(
                [
                    None
                    if i % 9 == 0
                    else (99 if i % 11 == 0 else i % len(COLORS))
                    for i in range(SALES)
                ],
                dtype='Int64',
            ),
            'amount': [float(i % 7 + 1) for i in range(SALES)],
            'at': [
                ANCHOR + pd.Timedelta(days=OFFSETS[i % len(OFFSETS)])
                for i in range(SALES)
            ],
        }
    )
    return {'products': products, 'customers': customers, 'sales': sales}


GIVEN = {
    'primary_keys': {
        'products': 'product_id',
        'customers': 'customer_id',
        'sales': 'sale_id',
    },
    'time_columns': {'sales': 'at'},
    'relationships': [
        Relationship('sales', 'product_id', 'products', 'product_id'),
        Relationship('sales', 'customer_id', 'customers', 'customer_id'),
    ],
}


def schema(source: str) -> Schema:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if source == 'frames':
            return Schema.from_data(tables(), **GIVEN)
        duckdb = pytest.importorskip('duckdb')
        from sdm_client import DuckDBSource

        connection = duckdb.connect()
        for name, frame in tables().items():
            connection.register(
                'frame', pa.Table.from_pandas(frame, preserve_index=False)
            )
            connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            connection.unregister('frame')
        return Schema.from_source(DuckDBSource(connection), **GIVEN)


def red_sales() -> pd.DataFrame:
    """The sales whose product is red, computed directly."""
    t = tables()
    joined = t['sales'].merge(t['products'], on='product_id', how='left')
    return joined[(joined['color'] == 'Red').fillna(False)]


def context(query: str, source: str) -> tuple[pd.DataFrame, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(query, schema(source)).materialize(
            indices=[0, 1, 2, 3],
            model=KumoRelational(),
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    return pd.DataFrame(table['rows'], columns=table['columns']), [
        str(w.message) for w in caught
    ]


def in_window(at: pd.Series, anchor: pd.Timestamp) -> pd.Series:
    return (at > anchor) & (at <= anchor + pd.Timedelta(days=30))


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
@pytest.mark.parametrize('aggregation', ['SUM', 'COUNT'])
def test_an_aggregation_keeps_the_rows_whose_parent_holds_the_value(
    aggregation, source
):
    column = 'amount' if aggregation == 'SUM' else '*'
    rows, said = context(
        f"PREDICT {aggregation}(sales.{column} WHERE products.color = 'Red', 0, 30, days) "
        'FOR EACH customers.customer_id',
        source,
    )
    assert not [text for text in said if '__kumo_' in text], said
    assert len(rows)
    red = red_sales()
    for entity, anchor, label in zip(
        rows['__kumo_entity_ref_0'],
        rows['__kumo_anchor_time'],
        rows['TARGET'],
        strict=True,
    ):
        at = pd.Timestamp(anchor)
        at = at.tz_localize(None) if at.tzinfo else at
        mine = red[
            (red['customer_id'] == int(entity)) & in_window(red['at'], at)
        ]
        want = (
            float(mine['amount'].sum())
            if aggregation == 'SUM'
            else float(len(mine))
        )
        assert math.isclose(float(label), want, abs_tol=1e-4), (
            entity,
            at,
            label,
            want,
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_an_entity_filter_reads_the_parent_too(source):
    """Context examples are the customers with a red sale before the anchor."""
    rows, _ = context(
        'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.customer_id '
        "WHERE COUNT(sales.* WHERE products.color = 'Red', -INF, 0, days) > 0",
        source,
    )
    assert len(rows)
    red = red_sales()
    for entity, anchor in zip(
        rows['__kumo_entity_ref_0'], rows['__kumo_anchor_time'], strict=True
    ):
        at = pd.Timestamp(anchor)
        at = at.tz_localize(None) if at.tzinfo else at
        before = red[(red['customer_id'] == int(entity)) & (red['at'] <= at)]
        assert len(before) > 0, (entity, at)
