# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure linked-date holdout accuracy separately from exact clock semantics."""

import json
import math
import os

import pytest
from customer_journeys import materialized
from test_linked_dates import QUERY, canonical, described, linked_data, query

from sdm_client import KumoRelational, SDMClient

URL = os.environ.get('SDM_RELATIONAL_URL')
pytestmark = [
    pytest.mark.live_nim,
    pytest.mark.skipif(not URL, reason='set SDM_RELATIONAL_URL'),
]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partner', 'partial'])
def test_linked_dates_measure_independent_holdout(
    source, tmp_path, record_property
):
    data, options = linked_data(2)
    inline = {name: table.copy() for name, table in data.items()}
    inline['Sales']['PurchasedAt'] = inline['Sales'].OrderDateKey.map(
        inline['Dates'].set_index('DateKey').Date
    )
    asked = [23, 20, 22, 19, 21, 18]
    requests = []
    for tables, times, text in [
        (inline, {'Sales': 'PurchasedAt'}, QUERY),
        (data, options['time_columns'], query(2)),
    ]:
        with described(
            source, tables, {**options, 'time_columns': times}, tmp_path
        ) as schema:
            requests.append(materialized(text, schema, asked))
    assert canonical(requests[0]) == canonical(requests[1])
    # Independent purchase schedule: 2+3+3+5 units per 30-day future window.
    expected = [(customer + 1) * 13.0 for customer in asked]
    with SDMClient(url=URL, timeout=600.0, max_retries=0) as client:
        assert client.health_ready()
        for clock, request in zip(('inline', 'linked'), requests, strict=True):
            rows = client.predict(request, model=KumoRelational()).to_pandas()
            assert rows.id.astype(int).tolist() == asked
            predicted = rows.prediction.astype(float).tolist()
            assert all(math.isfinite(value) for value in predicted)
            errors = [
                actual - target
                for actual, target in zip(predicted, expected, strict=True)
            ]
            receipt = {
                'source': source,
                'clock': clock,
                'expected': expected,
                'predicted': predicted,
                'mae': sum(abs(error) for error in errors) / len(errors),
                'rmse': math.sqrt(
                    sum(error**2 for error in errors) / len(errors)
                ),
                'context_mean_baseline_mae': sum(
                    abs(162.5 - target) for target in expected
                )
                / len(expected),
            }
            record_property(
                'linked_date_accuracy', json.dumps(receipt, sort_keys=True)
            )
            print(json.dumps(receipt, sort_keys=True))
