# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened
from test_complete_context_windows import schema_options
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Schema
from sdm_client.provider import Fallback, Source


@pytest.mark.parametrize(
    'source', [*SOURCES, 'partial-lookback', 'duckdb-lookback']
)
def test_sparse_customer_keeps_latest_neighbors(source, tmp_path):
    at = pd.Timestamp('2024-03-01')
    times = [at - pd.Timedelta(days=d) for d in [365, 301, 300, 300]]
    times += [at - pd.Timedelta(hours=h) for h in range(400, -2, -1)]
    data = {
        'Customers': pd.DataFrame(
            {'CustomerKey': range(10), 'Score': range(10)}
        ),
        'Sales': pd.DataFrame(
            {
                'CustomerKey': [0] * 4 + [1] * 402,
                'SaleKey': range(406),
                'Amount': range(406),
                'PurchasedAt': times,
            }
        ),
    }

    def history(schema):
        request = PredictiveQuery(
            'PREDICT Customers.Score FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[0, 1],
            model=KumoRelational(),
            anchor_time=at,
            num_context_samples=4,
            num_neighbors=[3],
            random_seed=7,
        )
        part = request.payloads[0]['predict']
        customers = (
            frame(part['instance_table'])
            .set_index('instance_id')
            .__kumo_entity_ref_0
        )
        sales = frame(part['related_tables']['Sales'])
        return {
            key: group.Amount.tolist()
            for key, group in sales.groupby(sales.instance_id.map(customers))
        }

    if source == 'partial-lookback':

        class WithLookback(PartialPartnerSource):
            def capabilities(self):
                return replace(super().capabilities(), neighbor_lookback=True)

        schema = Schema.from_source(
            WithLookback({k: arrow(t) for k, t in data.items()}),
            **schema_options(),
        )
        actual = history(schema)
        with described('partial', data, schema_options(), tmp_path) as baseline:
            assert actual == history(baseline)
    elif source == 'duckdb-lookback':
        with opened('duckdb', data, tmp_path) as sql:

            class SqlNeighbors(Source):
                enabled = False

                def capabilities(self):
                    return replace(
                        sql.capabilities(),
                        engine=None,
                        neighbor_lookback=self.enabled,
                        fallback=Fallback(max_rows=10_000_000, max_bytes=2**31),
                    )

                def answer(self, request, expected):
                    return sql.answer(request, expected)

            db = SqlNeighbors()
            baseline = history(Schema.from_source(db, **schema_options()))
            db.enabled = True
            actual = history(Schema.from_source(db, **schema_options()))
            assert actual == baseline
    else:
        with described(source, data, schema_options(), tmp_path) as schema:
            actual = history(schema)
    assert {key: sorted(rows) for key, rows in actual.items()} == {
        0: [1, 2, 3],
        1: [402, 403, 404],
    }


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('zone', ['UTC', 'America/New_York'])
def test_zoned_boundary_labels_and_model_inputs(source, zone, tmp_path):
    # The repeated 01:30 local times on November 3 denote different instants.
    start = pd.Timestamp('2024-11-03 05:30:00.123456', tz='UTC')
    if source not in ('duckdb', 'postgres'):
        start += pd.Timedelta(123, 'ns')
    end = start + pd.Timedelta(days=1)
    unit = pd.Timedelta(1, 'us' if source in ('duckdb', 'postgres') else 'ns')
    points = [
        start - unit,
        start,
        start + unit,
        start + pd.Timedelta(hours=1),
        end - unit,
        end,
        end + unit,
    ]
    data = {
        'Customers': pd.DataFrame({'CustomerKey': range(4)}),
        'Sales': pd.DataFrame(
            [
                (7 * customer + i, customer, point.tz_convert(zone), 2**i)
                for customer in range(4)
                for i, point in enumerate(points)
            ],
            columns=['SaleKey', 'CustomerKey', 'PurchasedAt', 'Amount'],
        ),
    }
    with described(source, data, schema_options(), tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT SUM(Sales.Amount, 0, 1, days) FOR EACH Customers.CustomerKey',
            schema,
        )
        labels = query.labels(4, anchor_time=start.tz_convert(zone))
        assert labels.TARGET.tolist() == [60] * 4
        request = query.materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=end + pd.Timedelta(days=1),
            context_anchor_time=start.tz_convert(zone),
            num_context_samples=4,
            num_neighbors=[10],
            data_coverage={'Sales': [['2024-10-01', '2024-12-01']]},
        )
    context = request.payloads[0]['context']
    assert frame(context['instance_table']).TARGET.tolist() == [60] * 4
    history = frame(context['related_tables']['Sales'])
    assert (
        history.groupby('instance_id')
        .Amount.apply(lambda xs: sorted(xs))
        .tolist()
        == [[1, 2]] * 4
    )
