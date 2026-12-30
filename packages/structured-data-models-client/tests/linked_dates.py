# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sales dated through one or two parent tables, on frames or a Source."""

from contextlib import contextmanager

import pandas as pd
from customer_journeys import ANCHOR, PartialPartnerSource, purchases
from generated_sources import arrow, opened

from sdm_client import Relationship, Schema

QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
#: The date of each sale, on the `Dates` row its `OrderDateKey` names,
#: directly or through a `DateReferences` row.
LINKED = {
    1: 'Sales.OrderDateKey -> Dates.DateKey -> Dates.Date',
    2: 'Sales.OrderDateKey -> DateReferences.ReferenceKey -> '
    'DateReferences.DateKey -> Dates.DateKey -> Dates.Date',
}


def query(hops: int = 1) -> str:
    """`QUERY` counting each sale by its linked date."""
    return QUERY.replace(', 0, 30, days)', f', 0, 30, days ON {LINKED[hops]})')


def linked_data(hops=1):
    data = purchases()
    data.pop('CustomerDetails')
    sales = data['Sales'].dropna(subset=['CustomerKey']).copy()
    dates = pd.date_range(ANCHOR - pd.Timedelta(days=120), periods=240)
    data['Dates'] = pd.DataFrame({'DateKey': range(240), 'Date': dates})
    sales['OrderDateKey'] = (sales.pop('PurchasedAt') - dates[0]).dt.days
    data['Sales'] = sales
    keys = {
        'Customers': 'CustomerKey',
        'Products': 'ProductKey',
        'Sales': 'SaleKey',
        'Dates': 'DateKey',
    }
    links = [
        Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey'),
        Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
    ]
    if hops == 2:
        data['DateReferences'] = pd.DataFrame(
            {'ReferenceKey': range(240), 'DateKey': range(240)}
        )
        keys['DateReferences'] = 'ReferenceKey'
        links += [
            Relationship(
                'Sales', 'OrderDateKey', 'DateReferences', 'ReferenceKey'
            ),
            Relationship('DateReferences', 'DateKey', 'Dates', 'DateKey'),
        ]
    else:
        links += [Relationship('Sales', 'OrderDateKey', 'Dates', 'DateKey')]
    return data, dict(
        primary_keys=keys,
        relationships=links,
        time_columns={'Sales': None, 'Dates': 'Date'},
    )


@contextmanager
def described(source, data, options, scratch):
    options = dict(options)
    if source == 'frames':
        options.pop('check_keys', None)
    if source == 'partial':
        yield Schema.from_source(
            PartialPartnerSource({n: arrow(t) for n, t in data.items()}),
            **options,
        )
        return
    with opened(source, data, scratch) as db:
        yield (
            Schema.from_data(data, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
