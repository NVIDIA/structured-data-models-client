# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routes that step down a link as well as up.

Three shapes the generated suite found refused, each with an answer:

- a link to a column that is not a key, as one step of a longer route:
  `sales.city -> shops.city` (cities repeat among shops), then
  `shops.region_id -> regions`, `FOR EACH regions.region_id`;
- the values of a column of a table reached through a shared parent:
  `sales.owner_id -> owners <- cards.owner_id`, `FOR EACH cards.city`;
- many-to-many through a bridge table: `promotions <- sale_promotions ->
  sales`, `FOR EACH promotions.promotion_id`.

An entity's label aggregates the set of sales the route joins to it, each
once (owner, 1 Dec): a sale linked to two promotions counts toward each,
and a sale reaching an entity by two paths counts once. Each label is
checked against a direct pandas computation, on frames and on DuckDB. The
same cases as `RoutesInAnyDirectionTest.java`; the design is
`docs/development/designs/routes-in-any-direction.md`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

ANCHOR = pd.Timestamp('2024-03-01')
OFFSETS = [-40, -20, 1, 10, 29, 30, 31, 45]
SALES = 32


def sales(**links: list[Any]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            'sale_id': range(SALES),
            'amount': [float(i % 7 + 1) for i in range(SALES)],
            'at': [
                ANCHOR + pd.Timedelta(days=OFFSETS[i % len(OFFSETS)])
                for i in range(SALES)
            ],
        }
    )
    for column, values in links.items():
        frame[column] = pd.Series(
            [values[i % len(values)] for i in range(SALES)],
            dtype='Int64' if isinstance(values[0], int) else 'string',
        )
    return frame


def non_key_in_a_chain() -> dict[str, Any]:
    regions = pd.DataFrame({'region_id': [1, 2, 3]})
    shops = pd.DataFrame(
        {
            'shop_id': [1, 2, 3, 4],
            'city': pd.Series(
                ['Paris', 'Lyon', 'Paris', 'Nice'], dtype='string'
            ),
            'region_id': pd.Series([1, 1, 2, None], dtype='Int64'),
        }
    )
    return {
        'tables': {
            'regions': regions,
            'shops': shops,
            'sales': sales(city=['Paris', 'Lyon', 'Nice', 'Rome', None]),
        },
        'keys': {
            'regions': 'region_id',
            'shops': 'shop_id',
            'sales': 'sale_id',
        },
        'links': [
            Relationship('sales', 'city', 'shops', 'city'),
            Relationship('shops', 'region_id', 'regions', 'region_id'),
        ],
        'entity': 'regions.region_id',
        'indices': [1, 2, 3],
        # A region's sales: those in a city one of its shops is in.
        'members': lambda t, region: set(
            t['sales'].index[
                t['sales']['city']
                .isin(t['shops'].loc[t['shops']['region_id'] == region, 'city'])
                .fillna(False)
            ]
        ),
    }


def values_through_a_shared_parent() -> dict[str, Any]:
    owners = pd.DataFrame({'owner_id': [1, 2, 3, 4]})
    cards = pd.DataFrame(
        {
            'card_id': [1, 2, 3, 4, 5],
            'owner_id': pd.Series([1, 2, 2, 3, None], dtype='Int64'),
            'city': pd.Series(
                ['Paris', 'Lyon', 'Paris', 'Nice', 'Rome'], dtype='string'
            ),
        }
    )
    return {
        'tables': {
            'owners': owners,
            'cards': cards,
            'sales': sales(owner_id=[1, 2, 3, 4, None]),
        },
        'keys': {'owners': 'owner_id', 'cards': 'card_id', 'sales': 'sale_id'},
        'links': [
            Relationship('cards', 'owner_id', 'owners', 'owner_id'),
            Relationship('sales', 'owner_id', 'owners', 'owner_id'),
        ],
        'entity': 'cards.city',
        'indices': ['Lyon', 'Nice', 'Paris'],
        # A city's sales: those of an owner holding a card in it, once.
        'members': lambda t, city: set(
            t['sales'].index[
                t['sales']['owner_id']
                .isin(
                    t['cards']
                    .loc[t['cards']['city'] == city, 'owner_id']
                    .dropna()
                )
                .fillna(False)
            ]
        ),
    }


def many_to_many() -> dict[str, Any]:
    promotions = pd.DataFrame({'promotion_id': [1, 2, 3]})
    bridge = pd.DataFrame(
        {
            'link_id': range(SALES),
            'sale_id': [i % SALES for i in range(SALES)],
            'promotion_id': pd.Series(
                [1 + i % 2 for i in range(SALES)], dtype='Int64'
            ),
        }
    )
    # A third of the sales are in both promotions 1 and 2.
    extra = pd.DataFrame(
        {
            'link_id': range(SALES, SALES + SALES // 3),
            'sale_id': [3 * i for i in range(SALES // 3)],
            'promotion_id': pd.Series(
                [2 - (3 * i) % 2 for i in range(SALES // 3)], dtype='Int64'
            ),
        }
    )
    links = pd.concat([bridge, extra], ignore_index=True)
    return {
        'tables': {
            'promotions': promotions,
            'sale_promotions': links,
            'sales': sales(),
        },
        'keys': {
            'promotions': 'promotion_id',
            'sale_promotions': 'link_id',
            'sales': 'sale_id',
        },
        'links': [
            Relationship('sale_promotions', 'sale_id', 'sales', 'sale_id'),
            Relationship(
                'sale_promotions', 'promotion_id', 'promotions', 'promotion_id'
            ),
        ],
        'entity': 'promotions.promotion_id',
        'indices': [1, 2, 3],
        # A promotion's sales: those linked to it, each once.
        'members': lambda t, promotion: set(
            t['sales'].index[
                t['sales']['sale_id'].isin(
                    t['sale_promotions'].loc[
                        t['sale_promotions']['promotion_id'] == promotion,
                        'sale_id',
                    ]
                )
            ]
        ),
    }


SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    'a link to a repeated column in a chain': non_key_in_a_chain,
    'values through a shared parent': values_through_a_shared_parent,
    'many to many through a bridge': many_to_many,
}


def schema(shape: dict[str, Any], source: str) -> Schema:
    given = {
        'primary_keys': shape['keys'],
        'time_columns': {'sales': 'at'},
        'relationships': shape['links'],
    }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if source == 'frames':
            return Schema.from_data(shape['tables'], **given)
        duckdb = pytest.importorskip('duckdb')
        from sdm_client import DuckDBSource

        connection = duckdb.connect()
        for name, frame in shape['tables'].items():
            connection.register(
                'frame', pa.Table.from_pandas(frame, preserve_index=False)
            )
            connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
            connection.unregister('frame')
        return Schema.from_source(DuckDBSource(connection), **given)


def expected(shape: dict[str, Any], entity: Any, anchor: pd.Timestamp) -> float:
    rows = shape['tables']['sales'].loc[
        sorted(shape['members'](shape['tables'], entity))
    ]
    inside = (rows['at'] > anchor) & (
        rows['at'] <= anchor + pd.Timedelta(days=30)
    )
    return float(rows.loc[inside, 'amount'].sum())


@pytest.mark.xfail(
    strict=True,
    reason='route search walks links only upward and through one shared parent '
    '(routes-in-any-direction.md)',
)
@pytest.mark.parametrize('source', ['frames', 'duckdb'])
@pytest.mark.parametrize('name', list(SHAPES))
def test_each_entity_gets_the_rows_the_route_joins_to_it_once(name, source):
    shape = SHAPES[name]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(
            f'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH {shape["entity"]}',
            schema(shape, source),
        ).materialize(
            indices=shape['indices'],
            model=KumoRelational(),
            anchor_time=ANCHOR + pd.Timedelta(days=60),
            context_anchor_time=ANCHOR,
        )
    said = [str(w.message) for w in caught]
    assert not [text for text in said if '__kumo_' in text], said
    assert [text for text in said if 'ROUTE_CHOSEN' in text], said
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
        want = expected(shape, entity, at)
        assert math.isclose(float(label), want, abs_tol=1e-4), (
            entity,
            at,
            label,
            want,
        )


def test_a_sale_in_two_promotions_counts_toward_both():
    shape = many_to_many()
    tables = shape['tables']
    both = set(
        tables['sale_promotions']
        .groupby('sale_id')['promotion_id']
        .nunique()
        .loc[lambda s: s > 1]
        .index
    )
    assert both, 'the fixture holds sales in two promotions'
    one = shape['members'](tables, 1)
    two = shape['members'](tables, 2)
    assert both <= one and both <= two
