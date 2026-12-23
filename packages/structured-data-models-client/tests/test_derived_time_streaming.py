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
from customer_journeys import ANCHOR
from generated_sources import InMemorySource, arrow
from linked_dates import linked_data, query

from sdm_client import (
    DuckDBSource,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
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
            fallback_text_order=p.TextOrder.BINARY_UTF8,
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
            answer = answer.take(
                pa.array(range(answer.num_rows - 1, -1, -1), type=pa.int64())
            )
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


def test_sql_derived_clocks_keep_the_same_historical_rows() -> None:
    tables = clock_tables()
    relationships = [Relationship('events', 'uid', 'users', 'uid')]
    primary_keys = {'users': 'uid', 'events': 'eid'}
    times: dict[str, str | None] = {'events': 'date_id'}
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


def linked_labels(schema: Schema, hops: int = 1) -> pd.DataFrame:
    return (
        PredictiveQuery(query(hops), schema)
        .labels(24, anchor_time=ANCHOR, random_seed=2)
        .set_index('ENTITY')
        .sort_index()
    )


@pytest.mark.parametrize('hops,text', [(1, False), (2, True)])
def test_small_pages_share_linked_date_lookups(hops: int, text: bool) -> None:
    data, options = linked_data(hops)
    sales = data['Sales']
    sales['OrderDateKey'] = sales['SaleKey'] % len(data['Dates'])
    sales.loc[sales.index[::37], 'OrderDateKey'] = -1
    if text:
        data['Dates']['Date'] = data['Dates']['Date'].astype(str)

    source = PagedClockSource(
        {name: arrow(table) for name, table in data.items()}, extra=True
    )
    schema = Schema.from_source(source, **options)
    source.reads.clear()
    actual = linked_labels(schema, hops)
    pd.testing.assert_frame_equal(
        actual, linked_labels(Schema.from_data(data, **options), hops)
    )
    scans = [r.table.table for r in source.reads if isinstance(r, p.Scan)]
    for parent in ('Dates', 'DateReferences')[:hops]:
        assert 0 < scans.count(parent) <= 2 * scans.count('Sales')

    # The same lookup must still stream when the full key set cannot fit.
    source.max_bytes = 48_000
    pd.testing.assert_frame_equal(linked_labels(schema, hops), actual)


@pytest.mark.parametrize('wide', ['key', 'date'])
def test_linked_dates_fit_one_source_page_at_a_time(wide: str) -> None:
    data, options = linked_data(2)
    sales = data['Sales']
    sales['OrderDateKey'] = sales['SaleKey'] % len(data['Dates'])
    if wide == 'key':
        for name in ('DateReferences', 'Dates'):
            keys = data[name]['DateKey']
            data[name]['DateKey'] = keys.astype(str).str.zfill(2048)
    else:
        dates = data['Dates']['Date']
        data['Dates']['Date'] = dates.astype(str).str.ljust(2048)

    source = PagedClockSource(
        {name: arrow(table) for name, table in data.items()}, extra=True
    )
    schema = Schema.from_source(source, **options)
    # Each page fits, but the next hop expands integer IDs to 2 KiB values.
    source.max_bytes = 1 << 20
    pd.testing.assert_frame_equal(
        linked_labels(schema, 2),
        linked_labels(Schema.from_data(data, **options), 2),
    )


def test_parent_scan_can_return_extra_rows_in_one_page() -> None:
    class ExtraDates(PagedClockSource):
        def answer(self, request: Any, expected: Any) -> Any:
            reply = super().answer(request, expected)
            if isinstance(request, p.Scan) and request.table.table == 'Dates':
                return reply.read_all().combine_chunks()
            return reply

    data, options = linked_data(2)
    sales = data['Sales']
    sales['OrderDateKey'] = sales['SaleKey'] % len(data['Dates'])
    dates = pd.date_range(ANCHOR - pd.Timedelta(days=120), periods=4096)
    data['Dates'] = pd.DataFrame({'DateKey': range(len(dates)), 'Date': dates})
    source = ExtraDates({n: arrow(t) for n, t in data.items()}, extra=True)
    schema = Schema.from_source(source, **options)
    # Allow the whole parent scan and one child page's lookup keys.
    source.max_bytes = 80 * len(dates)
    pd.testing.assert_frame_equal(
        linked_labels(schema, 2),
        linked_labels(Schema.from_data(data, **options), 2),
    )


def test_large_page_after_small_page_keeps_its_lookup_budget() -> None:
    split = 16

    class UnevenPages(PagedClockSource):
        def answer(self, request: Any, expected: Any) -> Any:
            reply = super().answer(request, expected)
            if (
                not isinstance(request, p.Scan)
                or request.table.table != 'Sales'
            ):
                return reply
            table = reply.read_all()
            return pa.RecordBatchReader.from_batches(
                table.schema,
                [
                    *table.slice(0, split).combine_chunks().to_batches(),
                    *table.slice(split).combine_chunks().to_batches(),
                ],
            )

    data, options = linked_data()
    data['Customers'] = data['Customers'].head(1)
    data['Sales']['CustomerKey'] = int(data['Customers']['CustomerKey'].iloc[0])
    data['Sales']['OrderDateKey'] = 110
    source = UnevenPages({n: arrow(t) for n, t in data.items()}, extra=True)
    schema = Schema.from_source(source, **options)

    # The linked-date scan reserves two copies and 64 bytes per row.
    sales = source.tables['Sales'].select(
        ['CustomerKey', 'Amount', 'OrderDateKey']
    )
    large = sales.slice(split)
    page_bytes = 2 * large.nbytes + 64 * large.num_rows
    # Leave room for one seed, but not for both pages at once.
    source.max_bytes = page_bytes + sales.slice(0, split).nbytes
    pd.testing.assert_frame_equal(
        linked_labels(schema), linked_labels(Schema.from_data(data, **options))
    )
    source.max_bytes = page_bytes - 1
    with pytest.raises(StructuredDataError, match='remaining max_bytes'):
        linked_labels(schema)


def test_many_distinct_dates_share_parent_scans_within_budget():
    data, options = linked_data()
    sales = pd.concat([data['Sales']] * 24, ignore_index=True)
    sales['SaleKey'] = range(len(sales))
    sales['OrderDateKey'] = sales.SaleKey
    data['Sales'] = sales
    data['Dates'] = pd.DataFrame(
        {
            'DateKey': sales.SaleKey,
            'Date': ANCHOR + pd.to_timedelta(sales.SaleKey % 60 - 20, unit='D'),
        }
    )
    source = PagedClockSource(
        {n: arrow(t) for n, t in data.items()}, extra=True
    )
    schema = Schema.from_source(source, **options)
    source.reads.clear()
    pd.testing.assert_frame_equal(
        linked_labels(schema), linked_labels(Schema.from_data(data, **options))
    )
    scans = [r.table.table for r in source.reads if isinstance(r, p.Scan)]
    assert 0 < scans.count('Dates') <= 2 * scans.count('Sales')
