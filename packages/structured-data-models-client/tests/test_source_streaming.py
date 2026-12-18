# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, paged custom Sources preserve whole-table schema checks."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import pyarrow as pa
import pytest
from generated_sources import InMemorySource

from sdm_client import Schema, StructuredDataError
from sdm_client import provider as p


class BatchedSource(InMemorySource):
    """A representative custom Source that transfers one small batch at a time."""

    def __init__(
        self,
        tables: dict[str, pa.Table],
        *,
        partial: bool = False,
        shuffled: bool = False,
        extra: bool = False,
        max_bytes: int = 48_000,
        max_rows: int = 100_000,
    ) -> None:
        super().__init__(tables)
        self.partial, self.shuffled, self.extra = partial, shuffled, extra
        self.max_bytes, self.max_rows = max_bytes, max_rows
        self.asked: list[Any] = []
        self.rows_read = 0

    def capabilities(self) -> p.Capabilities:
        return replace(
            super().capabilities(),
            fallback=p.Fallback(
                max_rows=self.max_rows, max_bytes=self.max_bytes
            ),
            optional=frozenset({p.OptionalRequest.PREVIEW})
            if self.partial
            else frozenset(),
            filters=frozenset({p.FilterKind.COMPARE, p.FilterKind.IN})
            if self.extra
            else frozenset(),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        self.asked.append(request)
        if isinstance(request, p.Preview):
            table = (
                self.tables[request.table.table]
                .select(list(request.columns))
                .slice(0, request.limit)
            )
        else:
            if isinstance(request, p.Scan) and self.extra:
                request = replace(
                    request,
                    filters=tuple(
                        f for f in request.filters if isinstance(f, p.NotNull)
                    ),
                )
            table = super().answer(request, expected)
        self.rows_read += table.num_rows
        if isinstance(request, p.Scan):
            if self.shuffled:
                table = table.take(
                    pa.array(range(table.num_rows - 1, -1, -1), pa.int64())
                )
            return pa.RecordBatchReader.from_batches(
                table.schema, table.to_batches(max_chunksize=64)
            )
        return table


def test_schema_checks_time_presence_across_pages_with_bounded_memory() -> None:
    table = pa.table(
        {
            'id': pa.array(range(20_000), pa.int64()),
            'event_time': pa.array(
                list(range(1_000)) + [None] * 19_000, pa.timestamp('us')
            ),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            BatchedSource({'events': table}),
            primary_keys={'events': 'id'},
            check_keys=False,
        )
    # The preview has a clock in every row, but the whole table is sparse.
    # A streamed range must inspect every batch instead of falling back to
    # the preview when all pages together exceed the declared byte limit.
    assert schema['events'].time_column is None


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('shuffled', [False, True])
def test_schema_reuses_one_full_scan_for_ranges_keys_and_duplicate_examples(
    partial: bool,
    shuffled: bool,
) -> None:
    rows = 2_000
    source = BatchedSource(
        {
            'events': pa.table(
                {
                    'id': pa.array([*range(rows - 1), 0], pa.int64()),
                    'event_time': pa.array(range(rows), pa.timestamp('us')),
                }
            )
        },
        partial=partial,
        shuffled=shuffled,
        max_bytes=1_000_000,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(source, primary_keys={'events': 'id'})
    assert schema['events'].duplicate_keys == 1
    assert schema['events'].time_column == 'event_time'
    scans = [request for request in source.asked if isinstance(request, p.Scan)]
    assert len(scans) == (1 if partial else 2)
    assert sum(request.limit != 1_000 for request in scans) == 1


class GeneratedSource(BatchedSource):
    """Build each batch only when the transport asks for it."""

    def __init__(self, *, fail: bool = False, max_bytes: int = 48_000) -> None:
        super().__init__(
            {
                'events': pa.table(
                    {
                        'id': pa.array([], pa.int64()),
                        'event_time': pa.array([], pa.timestamp('us')),
                    }
                )
            },
            max_bytes=max_bytes,
        )
        self.fail = fail
        self.generated = 0
        self.closed = 0

    def answer(self, request: Any, expected: Any) -> Any:
        if not isinstance(request, p.Scan):
            return super().answer(request, expected)
        self.asked.append(request)
        schema = self.tables['events'].select(list(request.columns)).schema
        count = min(20_000, request.limit or 20_000)

        def batches() -> Any:
            try:
                for start in range(0, count, 64):
                    if self.fail and start:
                        raise RuntimeError('delayed source failure')
                    end = min(count, start + 64)
                    self.generated += end - start
                    yield pa.record_batch(
                        [
                            pa.array(range(start, end), pa.int64())
                            if name == 'id'
                            else pa.array(
                                [
                                    i if i < 1_000 else None
                                    for i in range(start, end)
                                ],
                                pa.timestamp('us'),
                            )
                            for name in request.columns
                        ],
                        schema=schema,
                    )
            finally:
                self.closed += 1

        return pa.RecordBatchReader.from_batches(schema, batches())


def test_generator_source_streams_and_releases_readers() -> None:
    source = GeneratedSource()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source, primary_keys={'events': 'id'}, check_keys=False
        )
    assert schema['events'].time_column is None
    assert source.generated == 21_000
    assert source.closed == 2


def test_reader_failure_and_early_budget_refusal_release_the_stream() -> None:
    for source, code in [
        (GeneratedSource(fail=True), 'PROVIDER_ERROR'),
        (GeneratedSource(max_bytes=100), 'UNSUPPORTED_REQUEST'),
    ]:
        with pytest.raises(StructuredDataError) as raised:
            Schema.from_source(
                source, primary_keys={'events': 'id'}, check_keys=False
            )
        assert raised.value.code == code
        assert source.generated == 64
        assert source.closed == 1
