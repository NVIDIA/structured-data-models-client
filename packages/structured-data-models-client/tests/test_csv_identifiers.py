# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CSV reader must preserve both sides of an identity through sampling."""

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from sdm_connectors import read
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

GRAPH = dict(
    primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
    relationships=[
        Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
    ],
    time_columns={'Sales': 'Day'},
)
QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
ANCHOR = pd.Timestamp('2024-03-01')


def imported(tmp_path):
    customers = tmp_path / 'customers.csv'
    customers.write_text(
        'CustomerKey,Country,Visits\n7,NA,0\n007,NA,1\n'
        + ''.join(
            f'{key},{"US" if key % 2 else ""},{key}\n' for key in range(10, 32)
        )
    )
    sales = tmp_path / 'sales.csv'
    sales.write_text(
        'SaleKey,CustomerKey,Amount,Day\n'
        '1,007,40,2024-03-05\n2,7,70,2024-03-06\n'
        '3,007,NA,2024-03-07\n4,007,50,2024-02-01\n'
        '5,007,60,2024-04-01\n'
    )
    orders = read(sales, csv_missing_values={'Amount': ['NA']})
    orders['Day'] = pd.to_datetime(orders['Day'])
    return {'Customers': read(customers), 'Sales': orders}


@pytest.mark.parametrize('backend', SOURCES)
def test_csv_identity_survives_joins_and_scoring(backend, tmp_path):
    with described(backend, imported(tmp_path), GRAPH, tmp_path) as schema:
        check_identity(schema)


def check_identity(schema):
    query = PredictiveQuery(QUERY, schema)
    labels = query.labels(100, anchor_time=ANCHOR).set_index('ENTITY').TARGET
    assert labels['007'] == 40 and labels['7'] == 70
    request = query.materialize(
        indices=['007', '7'],
        model=KumoRelational(),
        anchor_time=ANCHOR,
        context_anchor_time=ANCHOR,
        num_context_samples=4,
        random_seed=4,
    )
    table = request.payloads[0]['predict']['related_tables']['Customers']
    assert frame(table)[['CustomerKey', 'Country']].values.tolist() == [
        ['007', 'NA'],
        ['7', 'NA'],
    ]
    return request


def test_mismatched_key_types_explain_how_to_recover_the_original_codes(
    tmp_path,
):
    tables = imported(tmp_path)
    tables['Customers']['CustomerKey'] = range(1, 25)
    with pytest.raises(
        StructuredDataError, match='leading zeros.*reload.*text'
    ):
        Schema.from_data(tables, **GRAPH)
