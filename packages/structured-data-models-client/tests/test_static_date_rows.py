# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplied date-ID rows with missing targets are static scoring rows."""

from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)


@contextmanager
def schema_for(source, tables, options, tmp_path):
    connection = (
        nullcontext(
            PartialPartnerSource({n: arrow(t) for n, t in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with connection as db:
        yield (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('kind', ['date', 'micro', 'nanos', 'zoned'])
def test_supplied_date_rows_with_missing_balances_are_scored(
    source, kind, tmp_path
):
    dates = pd.date_range('2026-01-01', periods=62, freq='D')
    if kind == 'micro':
        dates += pd.Timedelta(microseconds=123)
    if kind == 'nanos':
        dates += pd.Timedelta(nanoseconds=123)
    if kind == 'zoned':
        dates = dates.tz_localize('America/New_York')
    dates = list(dates.date if kind == 'date' else dates)
    data = {
        'DailyBalance': pd.DataFrame(
            {
                'SnapshotDate': dates,
                'AccountKey': ['A'] * 62,
                'Balance': [*range(59), None, None, 999999.0],
            }
        ),
        'Accounts': pd.DataFrame({'AccountKey': ['A'], 'Feature': [2.0]}),
    }
    original = data['DailyBalance'].copy(deep=True)
    options = dict(
        primary_keys={'DailyBalance': 'SnapshotDate', 'Accounts': 'AccountKey'},
        time_columns={'DailyBalance': 'SnapshotDate'},
        relationships=[
            Relationship('DailyBalance', 'AccountKey', 'Accounts', 'AccountKey')
        ],
    )
    with schema_for(source, data, options, tmp_path) as schema:
        req = PredictiveQuery(
            'PREDICT DailyBalance.Balance FOR EACH DailyBalance.SnapshotDate',
            schema,
        ).materialize(
            indices=dates[59:61],
            model=KumoRelational(),
            anchor_time=pd.Timestamp(dates[60]),
            num_context_samples=100,
            rows_per_call=1,
            num_neighbors=[100, 100, 100],
        )
        assert req.predict_rows == 2
        assert req.indices == dates[59:61]
        for payload in req.payloads:
            context = frame(payload['context']['instance_table'])
            assert len(context) == 59
            assert set(context.TARGET) == set(range(59))
            for side in ('context', 'predict'):
                related = payload[side]['related_tables']
                assert 'Balance' not in related['DailyBalance']['columns']
                rows = frame(related['DailyBalance'])
                assert len(rows)
                held = pd.to_datetime(rows.SnapshotDate, utc=True)
                assert held.max() <= pd.to_datetime(dates[60], utc=True)
            assert len(payload['predict']['instance_table']['rows']) == 1
    pd.testing.assert_frame_equal(data['DailyBalance'], original)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_date_rows_without_known_balances_cannot_supply_context(
    source, tmp_path
):
    dates = pd.date_range('2026-01-01', periods=12)
    data = {
        'DailyBalance': pd.DataFrame(
            {
                'SnapshotDate': dates,
                'Balance': pd.Series([None] * 12, dtype='Float64'),
                'Feature': range(12),
            }
        )
    }
    opts = dict(
        primary_keys={'DailyBalance': 'SnapshotDate'},
        time_columns={'DailyBalance': 'SnapshotDate'},
    )
    with schema_for(source, data, opts, tmp_path) as schema:
        with pytest.raises(
            StructuredDataError, match='(?i)context|label|target'
        ):
            PredictiveQuery(
                'PREDICT DailyBalance.Balance FOR EACH DailyBalance.SnapshotDate',
                schema,
            ).materialize(
                indices=[dates[-1]],
                model=KumoRelational(),
                anchor_time=dates[-1],
            )
