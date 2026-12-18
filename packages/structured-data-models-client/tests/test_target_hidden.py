# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Predicting a column that holds a link hides the link from the model.

The model is not shown the predicted column, so it cannot follow the link
that column holds either. The run says so once, as `TARGET_HIDDEN`, in the
core's words, like any other warning.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.core.warnings import SDMWarning

CATEGORY = 'PREDICT Products.CategoryKey FOR EACH Products.ProductKey'
PRICE = 'PREDICT Products.Price FOR EACH Products.ProductKey'
#: The core's words for `CATEGORY`.
SAID = (
    '[TARGET_HIDDEN] You are predicting Products.CategoryKey. The model is '
    'not shown that column, because it holds the answer. For the same '
    'reason it cannot follow the link from Products to Categories, so '
    'these predictions do not use data from Categories through that link.'
)


def catalog() -> dict[str, pd.DataFrame]:
    """30 products, product `i` in category `i % 3 + 1`, and the three
    categories."""
    return {
        'Products': pd.DataFrame(
            {
                'ProductKey': range(30),
                'CategoryKey': [i % 3 + 1 for i in range(30)],
                'Price': [10.0 + i for i in range(30)],
            }
        ),
        'Categories': pd.DataFrame(
            {'CategoryKey': [1, 2, 3], 'Name': ['a', 'b', 'c']}
        ),
    }


@contextmanager
def described(route: str, tmp_path: Any):
    """The catalog's schema on `route`, products linked to categories."""
    tables = catalog()
    options: dict[str, Any] = dict(
        primary_keys={'Products': 'ProductKey', 'Categories': 'CategoryKey'},
        time_columns={'Products': None, 'Categories': None},
        relationships=[
            Relationship('Products', 'CategoryKey', 'Categories', 'CategoryKey')
        ],
    )
    with opened(route, tables, tmp_path) as db:
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


def said(query: str, schema: Schema) -> tuple[list[str], int]:
    """The SDM warnings materializing `query` for three products gives, one
    model call each, and how many calls it made."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(query, schema).materialize(
            indices=[23, 24, 25], model=KumoRelational(), rows_per_call=1
        )
    texts = [
        str(w.message) for w in caught if issubclass(w.category, SDMWarning)
    ]
    return texts, len(request.payloads)


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_predicting_a_column_that_holds_a_link_says_so_once(route, tmp_path):
    """The predicted column holds the link to `Categories`: the run says
    so once, in the core's words, though it makes three model calls.

    Assumptions:
    - `rows_per_call=1` splits the three products into three calls.
    """
    with described(route, tmp_path) as schema:
        texts, calls = said(CATEGORY, schema)
    assert calls == 3
    assert [text for text in texts if 'TARGET_HIDDEN' in text] == [SAID]


@pytest.mark.parametrize('route', ['frames', 'duckdb'])
def test_predicting_a_column_with_no_link_says_nothing_of_it(route, tmp_path):
    """`Products.Price` holds no link, so nothing is said of one.

    Assumptions:
    - The same catalog and products as above.
    """
    with described(route, tmp_path) as schema:
        texts, _ = said(PRICE, schema)
    assert not [text for text in texts if 'TARGET_HIDDEN' in text]
