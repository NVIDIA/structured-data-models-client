# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A one-to-one extension table: its key is also its link to the table it
extends.

`customer_details.customer_id` is the details table's key and points at
`customers.customer_id`. 2.0.0 refused every query on such a schema, as the
old validator's engine did; the client now follows the link like any other
and writes it in the request as a copy of the key, since one column cannot
be both a table's key and a link there (owner, 1 Dec). Labels are checked
against a direct pandas computation, on frames and on DuckDB. The same
cases as `AOneToOneExtensionTableTest.java`.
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


def tables() -> dict[str, pd.DataFrame]:
    return {
        'customers': pd.DataFrame({'customer_id': range(5)}),
        # Customer 4 has no details; details 9 extends no customer.
        'customer_details': pd.DataFrame(
            {
                'customer_id': [0, 1, 2, 3, 9],
                'tier': pd.Series(
                    ['gold', 'silver', 'gold', 'bronze', 'gold'], dtype='string'
                ),
            }
        ),
        'sales': pd.DataFrame(
            {
                'sale_id': range(SALES),
                'customer_id': [i % 5 for i in range(SALES)],
                'amount': [float(i % 7 + 1) for i in range(SALES)],
                'at': [
                    ANCHOR + pd.Timedelta(days=OFFSETS[i % len(OFFSETS)])
                    for i in range(SALES)
                ],
            }
        ),
    }


GIVEN = {
    'primary_keys': {
        'customers': 'customer_id',
        'customer_details': 'customer_id',
        'sales': 'sale_id',
    },
    'time_columns': {'sales': 'at'},
    'relationships': [
        Relationship(
            'customer_details', 'customer_id', 'customers', 'customer_id'
        ),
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


def materialize(query: str, source: str, indices: list[int]):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(query, schema(source)).materialize(
            indices=indices,
            model=KumoRelational(),
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
        )
    return request, [str(w.message) for w in caught]


def check(request, members) -> None:
    sales = tables()['sales']
    table = request.payloads[0]['context']['instance_table']
    rows = pd.DataFrame(table['rows'], columns=table['columns'])
    assert len(rows)
    for entity, anchor, label in zip(
        rows['__kumo_entity_ref_0'],
        rows['__kumo_anchor_time'],
        rows['TARGET'],
        strict=True,
    ):
        at = pd.Timestamp(anchor)
        at = at.tz_localize(None) if at.tzinfo else at
        mine = sales[
            members(int(entity))
            & (sales['at'] > at)
            & (sales['at'] <= at + pd.Timedelta(days=30))
        ]
        assert math.isclose(
            float(label), float(mine['amount'].sum()), abs_tol=1e-4
        ), (entity, at)


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_a_schema_with_an_extension_table_is_answered(source):
    """Per customer, as without the extension; the request writes the
    extension's link as a copy of its key."""
    request, said = materialize(
        'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH customers.customer_id',
        source,
        [0, 1, 2, 3, 4],
    )
    assert not [text for text in said if '__kumo_' in text], said
    check(
        request, lambda customer: tables()['sales']['customer_id'] == customer
    )
    # A link's column is never its table's key in the request: where the
    # request keys the table by the key itself, the link is a copy of it.
    schema = request.payloads[0]['schema']
    for link in schema['relationships']:
        table = schema['related_tables'].get(link.get('source_table'))
        if table is not None:
            assert not set(link['source_columns']) & set(
                table['primary_key']
            ), link


@pytest.mark.parametrize('source', ['frames', 'duckdb'])
def test_the_extension_table_is_an_entity(source):
    """Per details row: the sales of the customer it extends."""
    request, _ = materialize(
        'PREDICT SUM(customers.customer_id -> sales.customer_id -> '
        'sales.amount, 0, 30, days) FOR EACH customer_details.customer_id',
        source,
        [0, 1, 2, 3],
    )
    check(request, lambda details: tables()['sales']['customer_id'] == details)
