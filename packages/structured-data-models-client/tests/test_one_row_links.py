# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A filter read through a link down to a table with one row per parent
(`docs/development/designs/one-row-links.md`).

A one-to-one table, whose key is also its link to its parent, gives each
parent at most one row, so a filter on its column reads one value, inside
an aggregation's filter too. A link to a column that is not its table's
key may reach several rows: a filter on it holds where some row reached
meets it. Every label is checked against pandas, on every kind of source.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from customer_journeys import (
    SOURCES as CUSTOMER_SOURCES,
)
from customer_journeys import (
    SUM as CUSTOMER_SUM,
)
from customer_journeys import (
    described,
    frame,
    materialized,
    purchases,
)
from generated_sources import opened
from test_path_choice import ANCHOR, SOURCES, WINDOW, days, labelled

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

QUERY = (
    'PREDICT SUM(sales.amount WHERE {filter}, 0, 30, days) '
    'FOR EACH customers.customer_id'
)


def shop() -> dict[str, pd.DataFrame]:
    """30 customers, 22 with a details row; 20 products, two of them
    sharing the code 'p0'; 600 sales naming a customer and a product code.
    """
    rng = np.random.default_rng(3)
    codes = ['p0', 'p0'] + [f'p{i}' for i in range(1, 19)]
    return {
        'customers': pd.DataFrame({'customer_id': range(30)}),
        'customer_details': pd.DataFrame(
            {
                'customer_id': range(22),
                'tier': ['gold' if i % 3 == 0 else 'silver' for i in range(22)],
            }
        ),
        'products': pd.DataFrame(
            {
                'product_id': range(20),
                'product_code': codes,
                # 'p0' names a red and a blue product.
                'color': ['red', 'blue']
                + ['red' if i % 4 == 0 else 'green' for i in range(18)],
            }
        ),
        'sales': pd.DataFrame(
            {
                'sale_id': range(600),
                'customer_id': rng.integers(0, 30, 600),
                'product_code': rng.choice(codes[1:], 600),
                'order_date': days(rng, 600),
                'amount': rng.integers(1, 100, 600).astype(float),
            }
        ),
    }


LINKS = [
    Relationship('sales', 'customer_id', 'customers', 'customer_id'),
    Relationship('customer_details', 'customer_id', 'customers', 'customer_id'),
    Relationship('sales', 'product_code', 'products', 'product_code'),
]
KEYS = {
    'customers': 'customer_id',
    'customer_details': 'customer_id',
    'products': 'product_id',
    'sales': 'sale_id',
}
TIMES = {'sales': 'order_date'}


@pytest.mark.parametrize('source', CUSTOMER_SOURCES)
def test_the_extension_key_copy_is_only_a_link_without_extra_rows(
    source, tmp_path
):
    with described(source, purchases(), tmp_path) as schema:
        request = materialized(
            CUSTOMER_SUM + 'Customers.CustomerKey', schema, [22, 23]
        )
        assert schema['CustomerDetails'].primary_key == 'CustomerKey'
    for payload in request.payloads:
        wire = payload['schema']['related_tables']['CustomerDetails']
        link = next(
            r
            for r in payload['schema']['relationships']
            if r.get('source_table') == 'CustomerDetails'
        )
        (copied,) = link['source_columns']
        assert copied not in wire['primary_key']
        assert wire['columns'][copied]['stype'] == 'ID'
        assert set(wire['columns']) == {*wire['primary_key'], 'Tier', copied}
        for part in ('context', 'predict'):
            details = frame(payload[part]['related_tables']['CustomerDetails'])
            instances = frame(payload[part]['instance_table'])
            assert not details.duplicated(wire['primary_key']).any()
            if 'CustomerKey' in wire['primary_key']:
                assert details[copied].tolist() == details.CustomerKey.tolist()
            want = {
                (row.instance_id, row['__kumo_entity_ref_0'])
                for _, row in instances.iterrows()
                if row['__kumo_entity_ref_0'] < 23
            }
            assert (
                set(zip(details.instance_id, details[copied], strict=True))
                == want
            )
            assert set(details.Tier) <= {'gold', 'silver'}


def expected(tables: dict[str, pd.DataFrame], kept: pd.Series) -> dict:
    """Each customer's sum of window sales `kept` says to keep."""
    sales = tables['sales']
    window = (sales['order_date'] > ANCHOR) & (
        sales['order_date'] <= ANCHOR + WINDOW
    )
    chosen = sales[window & kept]
    return {
        c: float(chosen.loc[chosen['customer_id'] == c, 'amount'].sum())
        for c in range(30)
    }


@pytest.mark.parametrize('source', SOURCES)
def test_a_one_to_one_column_filters_an_aggregation(
    source: str, tmp_path: Path
) -> None:
    tables = shop()
    gold = set(
        tables['customer_details'].loc[
            tables['customer_details']['tier'] == 'gold', 'customer_id'
        ]
    )
    labels, _ = labelled(
        source,
        tables,
        KEYS,
        LINKS,
        TIMES,
        QUERY.format(filter="customer_details.tier = 'gold'"),
        tmp_path,
    )
    assert labels == expected(tables, tables['sales']['customer_id'].isin(gold))


@pytest.mark.parametrize('source', SOURCES)
def test_a_link_to_a_non_key_column_filters_by_some_row_reached(
    source: str, tmp_path: Path
) -> None:
    tables = shop()
    products = tables['products']
    red = set(products.loc[products['color'] == 'red', 'product_code'])
    labels, _ = labelled(
        source,
        tables,
        KEYS,
        LINKS,
        TIMES,
        QUERY.format(filter="products.color = 'red'"),
        tmp_path,
    )
    assert labels == expected(tables, tables['sales']['product_code'].isin(red))


@pytest.mark.parametrize('source', SOURCES)
def test_a_one_to_one_column_filters_the_entities(
    source: str, tmp_path: Path
) -> None:
    """Customers 22 to 29 have no details row, so no tier: never gold."""
    tables = shop()
    details = tables['customer_details']
    gold = set(details.loc[details['tier'] == 'gold', 'customer_id'])
    labels, _ = labelled(
        source,
        tables,
        KEYS,
        LINKS,
        TIMES,
        'PREDICT COUNT(sales.*, 0, 30, days) FOR EACH customers.customer_id '
        "WHERE customer_details.tier = 'gold'",
        tmp_path,
    )
    counts = expected(tables, pd.Series(True, index=tables['sales'].index))
    sales = tables['sales']
    window = sales[
        (sales['order_date'] > ANCHOR)
        & (sales['order_date'] <= ANCHOR + WINDOW)
    ]
    want = {
        c: float((window['customer_id'] == c).sum())
        for c in counts
        if c in gold
    }
    assert labels == want


@pytest.mark.parametrize('source', SOURCES)
def test_a_one_to_one_column_is_a_static_target(
    source: str, tmp_path: Path
) -> None:
    """Customers 22 to 29 read no tier, so they give no example."""
    tables = shop()
    details = tables['customer_details']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with opened(source, tables, tmp_path) as db:
            settings = {
                'primary_keys': KEYS,
                'time_columns': TIMES,
                'relationships': LINKS,
            }
            schema = (
                Schema.from_data(tables, **settings)
                if db is None
                else Schema.from_source(db, **settings)
            )
            frame = PredictiveQuery(
                'PREDICT customer_details.tier FOR EACH customers.customer_id',
                schema,
            ).labels(1000, anchor_time=ANCHOR)
    got = {int(e): str(t) for e, _, t in frame.itertuples(index=False)}
    assert got == dict(
        zip(details['customer_id'], details['tier'], strict=True)
    )


@pytest.mark.parametrize('source', ['frames', 'partner'])
def test_comparisons_side_by_side_in_an_and_meet_one_row(
    source: str, tmp_path: Path
) -> None:
    """Code 'p0' names a red and a blue product, but no product is both."""
    tables = shop()
    labels, _ = labelled(
        source,
        tables,
        KEYS,
        LINKS,
        TIMES,
        QUERY.format(
            filter="products.color = 'red' AND products.color = 'blue'"
        ),
        tmp_path,
    )
    assert labels == expected(
        tables, pd.Series(False, index=tables['sales'].index)
    )


def test_a_table_compared_twice_under_not_is_refused(tmp_path: Path) -> None:
    tables = shop()
    with pytest.raises(StructuredDataError) as raised:
        labelled(
            'frames',
            tables,
            KEYS,
            LINKS,
            TIMES,
            QUERY.format(
                filter="products.color = 'red' AND NOT products.color = 'blue'"
            ),
            tmp_path,
        )
    assert raised.value.code == 'INVALID_REQUEST'
    assert 'compares rows of table' in str(raised.value)
