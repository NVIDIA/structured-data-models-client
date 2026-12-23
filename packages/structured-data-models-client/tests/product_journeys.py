# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic product attributes shared by local and live prediction checks."""

from contextlib import nullcontext

import pandas as pd
from customer_journeys import PartialPartnerSource
from generated_sources import arrow, opened

from sdm_client import KumoRelational, PredictiveQuery, Schema

SIZES = (
    '38',
    '40',
    '42',
    '44',
    '46',
    '48',
    '50',
    '52',
    '54',
    '56',
    '58',
    '60',
    '62',
    '70',
    'L',
    'M',
    'S',
    'XL',
)
CLASSES = {
    'Color': ('Black', 'Blue', 'Red'),
    'Size': SIZES,
    'Style': ('U ', 'W '),
}
PICKED = [1001, 100, 1002]


def product_request(source, target, scratch):
    """Keep numeric-looking and padded labels, including missing scored labels."""
    products = pd.DataFrame(
        {
            'ProductKey': range(100, 208),
            'Family': ['bike', 'shirt', 'shoe'] * 36,
            **{
                name: list(values) * (108 // len(values))
                for name, values in CLASSES.items()
            },
        }
    )
    products = pd.concat(
        [
            products,
            pd.DataFrame(
                {'ProductKey': [1001, 1002], 'Family': ['shirt', 'shoe']}
            ),
        ],
        ignore_index=True,
    )
    tables = {'Products': products}
    connection = (
        nullcontext(PartialPartnerSource({'Products': arrow(products)}))
        if source == 'partial'
        else opened(source, tables, scratch)
    )
    with connection as db:
        options = dict(
            primary_keys={'Products': 'ProductKey'},
            time_columns={'Products': None},
        )
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            f'PREDICT Products.{target} FOR EACH Products.ProductKey', schema
        ).materialize(
            indices=PICKED,
            model=KumoRelational(),
            num_context_samples=200,
        )
        if source == 'partial':
            assert {'preview', 'scan'} <= set(db.asked)
            assert set(db.asked) <= {'describe', 'preview', 'scan'}
        return request
