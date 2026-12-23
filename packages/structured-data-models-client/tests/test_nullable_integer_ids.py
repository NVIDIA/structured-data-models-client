# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nullable keys retain their values through joins and returned predictions."""

from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from customer_journeys import (
    ANCHOR,
    SOURCES,
    PartialPartnerSource,
    described,
    frame,
    materialized,
    purchases,
)
from generated_sources import arrow

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    SDMClient,
)
from sdm_client import provider as p

BIG = 2**53 + 1
QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'


def tables(offset=0):
    data = purchases()
    data = {name: data[name] for name in ('Customers', 'Sales')}
    data['Sales'] = data['Sales'].drop(columns='ProductKey')
    for table in data.values():
        table['CustomerKey'] = pd.array(
            [
                None if pd.isna(key) else int(key) + offset
                for key in table.CustomerKey
            ],
            dtype='Int64',
        )
    return data


@pytest.mark.parametrize('source', SOURCES)
def test_nullable_integer_ids_survive_labels_joins_and_results(
    source, tmp_path, requests_mock
):
    data = tables(BIG)
    originals = {name: table.copy(deep=True) for name, table in data.items()}
    with described(source, data, tmp_path) as schema:
        labels = PredictiveQuery(QUERY, schema).labels(24, anchor_time=ANCHOR)
        assert labels.ENTITY.dtype.kind in 'iu'
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            BIG + i: 13.0 * (i + 1) for i in range(24)
        }
        request = materialized(QUERY, schema, [BIG, BIG + 1])
        assert request.indices == [BIG, BIG + 1]
        assert schema['Sales'].columns['CustomerKey'].dtype == 'int64'
        rows = frame(request.payloads[0]['predict']['related_tables']['Sales'])
        assert set(rows.CustomerKey.map(int)) == {BIG, BIG + 1}
        assert rows.CustomerKey.notna().all() and (rows.Amount < 9999).all()

    def respond(posted, context):
        rows = frame(posted.json()['predict']['instance_table'])
        return {
            'id': 'nullable-keys',
            'model': 'kumo-relational',
            'metadata': {},
            'predictions': [
                {
                    'id': str(rows.iloc[i].instance_id),
                    'row_index': i,
                    'prediction': float(i),
                }
                for i in (1, 0)
            ],
        }

    requests_mock.post('http://localhost/v1/predictions', json=respond)
    with SDMClient('http://localhost', max_retries=0) as client:
        result = client.predict(request, model=KumoRelational())
    assert {item.id: item.prediction for item in result.items} == {
        BIG: 0.0,
        BIG + 1: 1.0,
    }
    returned = result.to_pandas()
    assert returned.id.tolist() == [BIG, BIG + 1]
    assert returned.id.dtype.kind in 'iu'
    for name, original in originals.items():
        pd.testing.assert_frame_equal(data[name], original)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('configured', [False, True])
def test_float_keys_keep_their_declared_type_and_exact_matches(
    source, configured, tmp_path
):
    data = tables()
    if not configured:
        data['Sales']['CustomerKey'] = data['Sales'].CustomerKey.astype(
            'Float64'
        )
        extra = data['Sales'].iloc[[0]].copy()
        extra['SaleKey'] = 10000
        extra['CustomerKey'] = 3.5
        extra['Amount'] = 9999.0
        extra['PurchasedAt'] = ANCHOR + pd.Timedelta(days=10)
        data['Sales'] = pd.concat([data['Sales'], extra], ignore_index=True)
    original = data['Sales'].copy(deep=True)
    with described(source, data, tmp_path) as schema:
        if configured:
            schema['Sales'].columns['CustomerKey'].dtype = 'float64'
        labels = PredictiveQuery(QUERY, schema).labels(24, anchor_time=ANCHOR)
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            i: 13.0 * (i + 1) for i in range(24)
        }
        request = materialized(QUERY, schema, [3, 4])
        assert schema['Sales'].columns['CustomerKey'].dtype == 'float64'
        rows = frame(request.payloads[0]['predict']['related_tables']['Sales'])
        assert set(rows.CustomerKey) == {3, 4}
        assert (rows.Amount < 9999).all()
    pd.testing.assert_frame_equal(data['Sales'], original)


class ObservedSource(PartialPartnerSource):
    """Exact NotNull, overreturned optional filters, and shuffled batches."""

    def __init__(self, data, partial):
        super().__init__({name: arrow(table) for name, table in data.items()})
        self.partial = partial
        self.scans = []

    def capabilities(self):
        capabilities = super().capabilities()
        return (
            capabilities
            if self.partial
            else replace(capabilities, optional=frozenset())
        )

    def answer(self, request, expected):
        if not isinstance(request, p.Scan):
            return super().answer(request, expected)
        table = self.tables[request.table.table]
        for condition in request.filters:
            if isinstance(condition, p.NotNull):
                table = table.filter(pc.is_valid(table[condition.column]))
        table = table.select(request.columns)
        table = table.take(pa.array(range(table.num_rows - 1, -1, -1)))
        if request.limit is not None:
            table = table.slice(0, request.limit)
        self.scans.append((request, table.num_rows, table.nbytes))
        return pa.Table.from_batches(table.to_batches(max_chunksize=7))


@pytest.mark.parametrize('partial', [False, True])
def test_nullable_keys_add_no_source_conversion_reads(partial):
    traces = []
    for missing in (False, True):
        data = tables(BIG)
        if not missing:
            data['Sales']['CustomerKey'] = data['Sales'].CustomerKey.fillna(-1)
        source = ObservedSource(data, partial)
        schema = Schema.from_source(
            source,
            primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
            time_columns={'Sales': 'PurchasedAt'},
            relationships=[
                Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
            ],
        )
        labels = PredictiveQuery(QUERY, schema).labels(24, anchor_time=ANCHOR)
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            BIG + i: 13.0 * (i + 1) for i in range(24)
        }
        request = materialized(QUERY, schema, [BIG, BIG + 1])
        assert request.indices == [BIG, BIG + 1]
        traces.append(
            [
                (
                    scan.table.table,
                    scan.columns,
                    scan.limit,
                    tuple(type(f) for f in scan.filters),
                )
                for scan, _, _ in source.scans
            ]
        )
        assert any(
            isinstance(f, p.NotNull)
            for scan, _, _ in source.scans
            for f in scan.filters
        )
        assert sum(rows for _, rows, _ in source.scans) < 20 * sum(
            map(len, data.values())
        )
    assert traces[0] == traces[1]
