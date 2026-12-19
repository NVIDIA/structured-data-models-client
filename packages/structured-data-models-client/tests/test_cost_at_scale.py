# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cost-at-scale shapes, small: labels over a fact table of 100,000
rows reached two ways that each multiply what a label read holds (a hub
and the values of a column; `scale_shapes.py`).

Each label is checked against a direct DuckDB computation over the same
tables: exactly for `COUNT`, an integer `SUM`, `MIN` and `MAX`, and for a
float sum within its rounding. The same cases as `CostAtScaleTest.java`;
`scripts/benchmarks/client_cost.py scale` runs them at 10M and 1B rows.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
import scale_shapes
from generated_sources import InMemorySource, opened
from test_per_value_entities import assert_no_groups

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import (
    Capabilities,
    Compare,
    FilterKind,
    In,
    KeyIn,
    NotNull,
    Scan,
    TimeRange,
)

duckdb = pytest.importorskip('duckdb')

ROWS = 100_000
PREDICT_AT = pd.Timestamp('2024-01-01')
CONTEXT_AT = pd.Timestamp('2023-10-01')
#: The column a shape groups by, declared categorical so its values name
#: groups: frames read the 200 countries as text, which `FOR EACH` refuses.
DECLARED = {'per value': {('customers', 'country'): 'categorical'}}


@pytest.fixture(scope='module')
def database() -> Any:
    connection = duckdb.connect()
    for statement in scale_shapes.statements(ROWS):
        connection.execute(statement)
    yield connection
    connection.close()


def frames(database: Any, shape: str) -> dict[str, pd.DataFrame]:
    return {
        name: database.sql(f'SELECT * FROM {name}').df()
        for name in scale_shapes.SHAPES[shape]['tables']
    }


class CountingSource(InMemorySource):
    """The minimal source of the caller's own, declaring `in` and `compare`
    so its scans carry keys and windows, counting the facts each scan for
    keys and a window bounded at both ends (the in-memory answer to the
    labels' read) returns. It leaves out the value filters it is sent,
    which only widens its reads."""

    def __init__(self, tables: dict[str, pa.Table]) -> None:
        super().__init__(tables)
        self.keyed: list[int] = []

    def capabilities(self) -> Capabilities:
        return dataclasses.replace(
            super().capabilities(),
            filters=frozenset({FilterKind.IN, FilterKind.COMPARE}),
        )

    def answer(self, request: Any, expected: Any) -> Any:
        if isinstance(request, Scan):
            request = dataclasses.replace(
                request,
                filters=tuple(
                    f
                    for f in request.filters
                    if not isinstance(f, (Compare, In))
                ),
            )
        answered = super().answer(request, expected)
        if (
            isinstance(request, Scan)
            and request.table.table == 'facts'
            and any(isinstance(f, KeyIn) for f in request.filters)
            and any(
                isinstance(f, TimeRange) and f.lower and f.upper
                for f in request.filters
            )
        ):
            self.keyed.append(answered.num_rows)
        return answered


class NotNullOnlySource(InMemorySource):
    """A scan-only source of the caller's own that declares no value filter
    and applies `NotNull` alone, failing on any other filter it is sent,
    as a source written before keys and windows went with scans does."""

    def answer(self, request: Any, expected: Any) -> Any:
        if isinstance(request, Scan):
            for f in request.filters:
                if not isinstance(f, NotNull):
                    raise NotImplementedError(type(f).__name__)
        return super().answer(request, expected)


def schema_of(
    shape: str,
    tables: dict[str, Any],
    db: Any,
    stypes: dict[tuple[str, str], str] | None = None,
) -> Schema:
    """The shape's schema on `db` (frames where None), with `stypes`, by
    table and column, declared."""
    held = scale_shapes.SHAPES[shape]
    given = {
        'primary_keys': held['keys'],
        'time_columns': {'facts': 'ts'},
        'relationships': [Relationship(*link) for link in held['links']],
    }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = (
            Schema.from_data(tables, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
    for (table, column), stype in (stypes or {}).items():
        schema[table][column].stype = stype
    return schema


def labelled(
    shape: str,
    tables: dict[str, Any],
    db: Any,
    query: str,
    stypes: dict[tuple[str, str], str] | None = None,
) -> Any:
    """The context's examples and labels `query` gathers on `db` (frames
    where None), with `stypes` declared."""
    held = scale_shapes.SHAPES[shape]
    schema = schema_of(shape, tables, db, stypes)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema).materialize(
            indices=[held['predict']],
            model=KumoRelational(),
            anchor_time=PREDICT_AT,
            context_anchor_time=CONTEXT_AT,
        )
    table = request.payloads[0]['context']['instance_table']
    rows = pd.DataFrame(table['rows'], columns=table['columns'])
    anchors = pd.to_datetime(rows['__kumo_anchor_time'])
    if anchors.dt.tz is not None:
        anchors = anchors.dt.tz_localize(None)
    return pd.DataFrame(
        {
            'entity': rows['__kumo_entity_ref_0'],
            'anchor': anchors,
            'label': rows['TARGET'].astype(float),
        }
    )


def check(database: Any, shape: str, target: str, got: Any) -> None:
    assert len(got), 'the context holds examples'
    exact = scale_shapes.TARGETS[target][1]
    want = scale_shapes.oracle(database, shape, target, got)
    for (entity, anchor, label), (value, scale) in zip(
        got.itertuples(index=False), want, strict=True
    ):
        assert scale_shapes.agrees(label, value, scale, exact), (
            entity,
            anchor,
            label,
            value,
        )


@pytest.mark.parametrize('target', list(scale_shapes.TARGETS))
@pytest.mark.parametrize('shape', scale_shapes.ANSWERED)
def test_each_label_is_the_direct_computation_on_duckdb(
    database, shape, target, tmp_path
):
    tables = frames(database, shape)
    with opened('duckdb', tables, tmp_path) as db:
        got = labelled(
            shape, tables, db, scale_shapes.query(shape, target, False)
        )
    check(database, shape, target, got)


# On SQLite, per value, the context's neighbour sampling reads the top
# facts of each of 10,000 customers by a scan of the unindexed fact table,
# about two and a half minutes; the label read is not what it measures.
@pytest.mark.parametrize(
    ('shape', 'source'),
    [
        (shape, source)
        for shape in scale_shapes.ANSWERED
        for source in ['frames', 'duckdb', 'sqlite', 'custom']
        if (shape, source) != ('per value', 'sqlite')
    ],
)
def test_a_window_open_to_the_past_labels_alike_on_every_source(
    database, shape, source, tmp_path
):
    """With an entity filter over all of the past, each label is the direct
    computation, on every source.

    Assumptions:
    - The countries `per value` groups by are declared categorical.
    """
    target = 'SUM(facts.amount, 0, 30, days)'
    tables = frames(database, shape)
    with opened(source, tables, tmp_path) as db:
        got = labelled(
            shape,
            tables,
            db,
            scale_shapes.query(shape, target, True),
            DECLARED.get(shape),
        )
    check(database, shape, target, got)


def test_text_is_refused_until_declared_to_name_groups(database):
    """On frames, `FOR EACH customers.country` is refused while the
    countries are read as text, saying to declare its semantic type.

    Assumptions:
    - Frames infer the 200 countries, held as strings, as text.
    """
    shape = 'per value'
    assert_no_groups(
        scale_shapes.query(shape, 'COUNT(facts.*, 0, 30, days)', False),
        schema_of(shape, frames(database, shape), None),
        'customers.country',
        'text',
    )


@pytest.mark.parametrize('shape', scale_shapes.ANSWERED)
def test_a_source_of_its_own_returns_no_fact_outside_the_windows(
    database, shape
):
    tables = frames(database, shape)
    source = CountingSource(
        {
            name: pa.Table.from_pandas(frame, preserve_index=False)
            for name, frame in tables.items()
        }
    )
    labelled(
        shape,
        tables,
        source,
        scale_shapes.query(shape, 'COUNT(facts.*, 0, 30, days)', False),
    )
    # The labels' facts are read for the keys the route reaches, within the
    # windows of every example drawn pooled, never the whole table: here
    # the facts before the earliest draw's window are left out.
    assert source.keyed, 'the labels read the facts by keys and windows'
    assert max(source.keyed) < ROWS, source.keyed


@pytest.mark.parametrize('shape', scale_shapes.ANSWERED)
def test_a_source_applying_only_not_null_is_sent_no_other_filter(
    database, shape
):
    target = 'COUNT(facts.*, 0, 30, days)'
    tables = frames(database, shape)
    source = NotNullOnlySource(
        {
            name: pa.Table.from_pandas(frame, preserve_index=False)
            for name, frame in tables.items()
        }
    )
    got = labelled(
        shape, tables, source, scale_shapes.query(shape, target, False)
    )
    check(database, shape, target, got)


class LimitedSource(InMemorySource):
    """A source of its own that lets the client read at most `most` rows of
    a table in memory."""

    def __init__(self, tables: dict[str, pa.Table], most: int) -> None:
        super().__init__(tables)
        self.most = most

    def capabilities(self) -> Any:
        from sdm_client.provider import Capabilities, Fallback, TextTimes

        return Capabilities(
            fallback=Fallback(max_rows=self.most, max_bytes=2**31),
            text_times=TextTimes.CLIENT_RULES,
        )


def test_the_fallback_row_limit_holds_each_table_on_its_own():
    # Two tables of 40,000 rows each under a limit of 50,000: the schema's
    # key counts read both, 80,000 rows together, each within the limit.
    tables = {
        name: pa.table({'id': list(range(40_000)), 'v': [1] * 40_000})
        for name in ('left', 'right')
    }
    given = {'primary_keys': {'left': 'id', 'right': 'id'}}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(LimitedSource(tables, 50_000), **given)
        assert set(schema.tables) == {'left', 'right'}
        # One table past it is still refused, naming the limit.
        with pytest.raises(StructuredDataError) as refused:
            Schema.from_source(LimitedSource(tables, 30_000), **given)
    assert refused.value.code == 'UNSUPPORTED_REQUEST'
    assert '30,000' in str(refused.value), str(refused.value)
