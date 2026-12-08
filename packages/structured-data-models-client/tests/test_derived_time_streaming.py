# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derived clocks retain pages and queried parents within source limits."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource

from sdm_client import DuckDBSource, PredictiveQuery, Relationship, Schema
from sdm_client import provider as p


class PagedClockSource(InMemorySource):
    def __init__(self, tables: dict[str, pa.Table], *, extra: bool) -> None:
        super().__init__(tables)
        self.max_bytes = 1 << 28
        self.extra = extra
        self.reads: list[Any] = []

    def capabilities(self) -> p.Capabilities:
        return replace(
            super().capabilities(),
            fallback=p.Fallback(max_rows=100_000, max_bytes=self.max_bytes),
            filters=frozenset(
                {p.FilterKind.IN, p.FilterKind.COMPARE}
                if self.extra
                else {p.FilterKind.IN}
            ),
            optional=frozenset({p.OptionalRequest.KEY_COUNTS}),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        self.reads.append(request)
        if isinstance(request, p.KeyCounts):
            rows = []
            for key in request.keys:
                values = (
                    self.tables[key.table.table].select(key.columns).to_pylist()
                )
                present = [
                    tuple(row.values())
                    for row in values
                    if all(v is not None for v in row.values())
                ]
                rows.append(
                    dict(
                        zip(
                            expected.names,
                            (
                                key.label,
                                len(values),
                                len(set(present)),
                                len(values) - len(present),
                            ),
                            strict=True,
                        )
                    )
                )
            return pa.Table.from_pylist(rows, schema=expected)
        if isinstance(request, p.Scan) and self.extra:
            request = replace(request, filters=())
        answer = super().answer(request, expected)
        if isinstance(request, p.Scan):
            answer = answer.take(pa.array(range(answer.num_rows - 1, -1, -1)))
            return pa.RecordBatchReader.from_batches(
                answer.schema, answer.to_batches(max_chunksize=32)
            )
        return answer


def clock_tables() -> dict[str, pa.Table]:
    return {
        'users': pa.table({'uid': range(40), 'target': range(40)}),
        'events': pa.table(
            {
                'eid': range(20_000),
                'uid': [i % 40 for i in range(20_000)],
                'date_id': [
                    20240101 if i % 2 == 0 else 20240201 for i in range(20_000)
                ],
                'value': range(20_000),
            }
        ),
    }


@pytest.mark.parametrize('extra', [False, True])
def test_numeric_clock_reductions_and_neighbors_release_raw_pages(
    extra: bool,
) -> None:
    source = PagedClockSource(clock_tables(), extra=extra)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'date_id'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
            check_keys=False,
        )
        source.max_bytes = 48_000
        source.reads.clear()
        request = PredictiveQuery(
            'PREDICT users.target FOR EACH users.uid', schema
        ).materialize(
            indices=[0, 1],
            anchor_time=pd.Timestamp('2024-01-15'),
            num_context_samples=4,
            num_hops=1,
            num_neighbors=[2],
            random_seed=7,
        )
    predict = request.payloads[0]['predict']['related_tables']['events']
    rows = pd.DataFrame(predict['rows'], columns=predict['columns'])
    assert len(rows) == 2
    assert (rows['value'] % 2 == 0).all()
    assert rows['instance_id'].nunique() == 1


@pytest.mark.parametrize('extra', [False, True])
def test_linked_clock_fetches_only_demanded_parent_values(extra: bool) -> None:
    tables = clock_tables()
    tables['events'] = pa.table(
        {'eid': [0, 1], 'uid': [0, 1], 'date_id': [0, 1], 'value': [12, 34]}
    )
    tables['dates'] = pa.table(
        {
            'date_id': range(20_000),
            'day': pa.array(
                [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-02-01')]
                + [pd.Timestamp('2025-01-01')] * 19_998,
                pa.timestamp('us'),
            ),
        }
    )
    source = PagedClockSource(tables, extra=extra)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys={'users': 'uid', 'events': 'eid', 'dates': 'date_id'},
            time_columns={'events': 'date_id.day', 'dates': None},
            relationships=[
                Relationship('events', 'uid', 'users', 'uid'),
                Relationship('events', 'date_id', 'dates', 'date_id'),
            ],
            check_keys=False,
        )
        source.max_bytes = 48_000
        source.reads.clear()
        request = PredictiveQuery(
            'PREDICT users.target FOR EACH users.uid', schema
        ).materialize(
            indices=[0, 1],
            anchor_time=pd.Timestamp('2024-01-15'),
            num_context_samples=4,
            num_hops=1,
            num_neighbors=[2],
            random_seed=7,
        )
    predict = request.payloads[0]['predict']['related_tables']['events']
    rows = pd.DataFrame(predict['rows'], columns=predict['columns'])
    assert rows['value'].tolist() == [12]
    parent_reads = [
        r
        for r in source.reads
        if isinstance(r, p.Scan)
        and r.table.table == 'dates'
        and 'day' in r.columns
    ]
    assert parent_reads
    assert all(
        any(isinstance(f, p.KeyIn) for f in r.filters) for r in parent_reads
    )


@pytest.mark.parametrize('linked', [False, True])
def test_sql_derived_clocks_keep_the_same_historical_rows(linked: bool) -> None:
    tables = clock_tables()
    relationships = [Relationship('events', 'uid', 'users', 'uid')]
    primary_keys = {'users': 'uid', 'events': 'eid'}
    times: dict[str, str | None] = {'events': 'date_id'}
    if linked:
        tables['dates'] = pa.table(
            {
                'date_id': [20240101, 20240201],
                'day': pa.array(
                    [pd.Timestamp('2024-01-01'), pd.Timestamp('2024-02-01')],
                    pa.timestamp('us'),
                ),
            }
        )
        relationships.append(
            Relationship('events', 'date_id', 'dates', 'date_id')
        )
        primary_keys['dates'] = 'date_id'
        times = {'events': 'date_id.day', 'dates': None}
    with duckdb.connect() as connection:
        for name, table in tables.items():
            connection.register('input_rows', table)
            connection.execute(
                f'CREATE TABLE "{name}" AS SELECT * FROM input_rows'
            )
            connection.unregister('input_rows')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = Schema.from_source(
                DuckDBSource(connection),
                primary_keys=primary_keys,
                time_columns=times,
                relationships=relationships,
            )
            request = PredictiveQuery(
                'PREDICT users.target FOR EACH users.uid', schema
            ).materialize(
                indices=[0, 1],
                anchor_time=pd.Timestamp('2024-01-15'),
                num_context_samples=4,
                num_hops=1,
                num_neighbors=[2],
                random_seed=7,
            )
    predict = request.payloads[0]['predict']['related_tables']['events']
    rows = pd.DataFrame(predict['rows'], columns=predict['columns'])
    assert len(rows) == 2
    assert (rows['value'] % 2 == 0).all()
    assert rows['instance_id'].nunique() == 1
