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

And routes through tables with no key, which a route joins by their links
alone (each (entity, row) pair counts once whatever rows repeat):

- the bridge above with no key of its own;
- two turns through a keyless child: `sales.product_id -> products <-
  stock -> shops`, `FOR EACH shops.shop_id`;
- the same with the aggregated table, sales, keyless too;
- keyless sales through a shared parent, by a card's city and by each
  card, which climbs from the card to its owner.

An entity's label aggregates the set of sales the route joins to it, each
once (owner, 1 Dec): a sale linked to two promotions counts toward each,
and a sale reaching an entity by two paths counts once. Each label is
checked against a direct pandas computation, on frames, DuckDB, SQLite and
a source of the caller's own. The same cases as
`RoutesInAnyDirectionTest.java`; the design is
`docs/development/designs/routes-in-any-direction.md`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema

ANCHOR = pd.Timestamp('2024-03-01')
OFFSETS = [-40, -20, 1, 10, 29, 30, 31, 45]
SALES = 32


def sales(keyed: bool = True, **links: list[Any]) -> pd.DataFrame:
    """The sales, with no `sale_id`, so no key to find, where not keyed."""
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
    return frame if keyed else frame.drop(columns='sale_id')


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
    facts = sales(city=['Paris', 'Lyon', 'Nice', 'Rome', None])
    # Nice has no region, Rome no shop and null no city. These facts never
    # contributed to the oracle; invalid required paths have dedicated tests.
    facts = facts[facts.city.isin(['Paris', 'Lyon'])].copy()
    return {
        'tables': {
            'regions': regions,
            'shops': shops,
            'sales': facts,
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


def values_through_a_shared_parent(keyed: bool = True) -> dict[str, Any]:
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
    facts = sales(keyed, owner_id=[1, 2, 3, 4, None])
    # Owner 4 has no card and null has no owner; neither reached any city/card.
    facts = facts[facts.owner_id.isin([1, 2, 3])].copy()
    return {
        'tables': {
            'owners': owners,
            'cards': cards,
            'sales': facts,
        },
        'keys': {'owners': 'owner_id', 'cards': 'card_id'}
        | ({'sales': 'sale_id'} if keyed else {}),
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


def many_to_many(keyed: bool = True) -> dict[str, Any]:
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
    if not keyed:
        # Repeat a link too: the pair it makes still counts once.
        links = links.drop(columns='link_id')
        links = pd.concat([links, links.iloc[:3]], ignore_index=True)
    return {
        'tables': {
            'promotions': promotions,
            'sale_promotions': links,
            'sales': sales(),
        },
        'keys': {'promotions': 'promotion_id', 'sales': 'sale_id'}
        | ({'sale_promotions': 'link_id'} if keyed else {}),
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


def two_turns_through_a_keyless_child(keyed: bool = True) -> dict[str, Any]:
    shops = pd.DataFrame({'shop_id': [1, 2, 3, 4]})
    products = pd.DataFrame({'product_id': [1, 2, 3, 4, 5]})
    # No key: a (product, shop) pair repeats, and shop 4 stocks nothing.
    stock = pd.DataFrame(
        {
            'product_id': pd.Series([1, 1, 2, 3, 3, 4, None], dtype='Int64'),
            'shop_id': pd.Series([1, 2, 2, 1, 1, 3, 3], dtype='Int64'),
        }
    )
    facts = sales(keyed, product_id=[1, 2, 3, 4, 5, None])
    # Product 5 has no bridge entry and null no product. No shop counted them.
    facts = facts[facts.product_id.isin([1, 2, 3, 4])].copy()
    return {
        'tables': {
            'shops': shops,
            'products': products,
            'stock': stock,
            'sales': facts,
        },
        'keys': {'shops': 'shop_id', 'products': 'product_id'}
        | ({'sales': 'sale_id'} if keyed else {}),
        'links': [
            Relationship('sales', 'product_id', 'products', 'product_id'),
            Relationship('stock', 'product_id', 'products', 'product_id'),
            Relationship('stock', 'shop_id', 'shops', 'shop_id'),
        ],
        'entity': 'shops.shop_id',
        'indices': [1, 2, 3, 4],
        # A shop's sales: those of a product it stocks, each once.
        'members': lambda t, shop: set(
            t['sales'].index[
                t['sales']['product_id']
                .isin(
                    t['stock']
                    .loc[t['stock']['shop_id'] == shop, 'product_id']
                    .dropna()
                )
                .fillna(False)
            ]
        ),
    }


def keyless_sales_by_card() -> dict[str, Any]:
    shape = values_through_a_shared_parent(keyed=False)
    cards = shape['tables']['cards']
    return shape | {
        'entity': 'cards.card_id',
        'indices': [1, 2, 3, 4, 5],
        # A card's sales: those of its owner, each once.
        'members': lambda t, card: set(
            t['sales'].index[
                t['sales']['owner_id']
                .isin(cards.loc[cards['card_id'] == card, 'owner_id'].dropna())
                .fillna(False)
            ]
        ),
    }


SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    'a link to a repeated column in a chain': non_key_in_a_chain,
    'values through a shared parent': values_through_a_shared_parent,
    'many to many through a bridge': many_to_many,
    'many to many through a keyless bridge': lambda: many_to_many(False),
    'two turns through a keyless child': two_turns_through_a_keyless_child,
    'two turns from keyless sales through a keyless child': lambda: (
        two_turns_through_a_keyless_child(False)
    ),
    'keyless sales through a shared parent': lambda: (
        values_through_a_shared_parent(False)
    ),
    'keyless sales through a shared parent by card': keyless_sales_by_card,
}


def schema(shape: dict[str, Any], source: Any) -> Schema:
    given = {
        'primary_keys': shape['keys'],
        'time_columns': {'sales': 'at'},
        'relationships': shape['links'],
    }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if source is None:
            return Schema.from_data(shape['tables'], **given)
        return Schema.from_source(source, **given)


def expected(shape: dict[str, Any], entity: Any, anchor: pd.Timestamp) -> float:
    rows = shape['tables']['sales'].loc[
        sorted(shape['members'](shape['tables'], entity))
    ]
    inside = (rows['at'] > anchor) & (
        rows['at'] <= anchor + pd.Timedelta(days=30)
    )
    return float(rows.loc[inside, 'amount'].sum())


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'sqlite', 'custom'])
@pytest.mark.parametrize('name', list(SHAPES))
def test_each_entity_gets_the_rows_the_route_joins_to_it_once(
    name, source, tmp_path
):
    shape = SHAPES[name]()
    with (
        opened(source, shape['tables'], tmp_path) as held,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter('always')
        request = PredictiveQuery(
            f'PREDICT SUM(sales.amount, 0, 30, days) FOR EACH {shape["entity"]}',
            schema(shape, held),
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


@pytest.mark.parametrize('keyed', [True, False])
def test_a_sale_in_two_promotions_counts_toward_both(keyed):
    shape = many_to_many(keyed)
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
