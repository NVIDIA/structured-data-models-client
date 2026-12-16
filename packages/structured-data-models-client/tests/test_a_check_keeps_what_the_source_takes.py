# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A context draw's check for rows in each example's window goes to a
source that draws its own sample and declares `has_rows`, holding only the
conditions that source declares it applies: a time range where it declares
`compare`, a value filter where it declares its kind. Each part left out
only widens the check, and the client still checks each example by the
query's own rules, so the labels are the ones a source applying every
condition gives.
"""

from __future__ import annotations

import warnings
from typing import Any

import duckdb
import pandas as pd
import pytest
from generated_sources import arrow
from shop_on_three_sources import ANCHOR, KEYS, LINKS, tables
from sql_source import Engine, SqlSource

from sdm_client import DuckDBSource, KumoRelational, PredictiveQuery, Schema
from sdm_client import provider as p

QUERY = (
    'PREDICT MAX(orders.amount WHERE orders.amount > 3, 0, 30, days) '
    'FOR EACH users.user_id'
)


def shop() -> Any:
    connection = duckdb.connect()
    for name, frame in tables().items():
        connection.register('frame', arrow(frame))
        connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
        connection.unregister('frame')
    return connection


def own(filters: Any) -> SqlSource:
    connection = shop()
    return SqlSource(
        Engine(
            query=lambda sql: connection.sql(sql).to_arrow_table(),
            table=lambda name: f'"{name}"',
            hashed=lambda text: f'hash({text})',
            schema_name='main',
        ),
        filters=filters,
        optional=(p.OptionalRequest.SAMPLE_ENTITIES, p.OptionalRequest.LOOKUP),
    )


def labels(source: Any, query: str = QUERY) -> tuple[set[Any], Any]:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys=KEYS,
            time_columns={'orders': 'at'},
            relationships=LINKS,
        )
        request = PredictiveQuery(query, schema).materialize(
            indices=[1, 2], model=KumoRelational(), anchor_time=ANCHOR
        )
    table = request.payloads[0]['context']['instance_table']
    at = {name: i for i, name in enumerate(table['columns'])}
    got = {
        (
            row[at['__kumo_entity_ref_0']],
            row[at['__kumo_anchor_time']],
            row[at['TARGET']],
        )
        for row in table['rows']
    }
    return got, request


def nested(found: Any) -> list[Any]:
    out = []
    for f in found:
        out.append(f)
        out.extend(nested(getattr(f, 'filters', ()) or ()))
    return out


@pytest.mark.parametrize(
    'declared',
    [
        {p.FilterKind.HAS_ROWS},
        {p.FilterKind.HAS_ROWS, p.FilterKind.COMPARE},
    ],
    ids=['has-rows', 'has-rows-and-compare'],
)
def test_a_window_check_holds_only_what_the_source_takes(
    declared: set[Any],
) -> None:
    source = own(declared)
    got, _ = labels(source)
    want, _ = labels(DuckDBSource(shop()))

    assert got == want
    assert len(want)
    sent = [
        f
        for request in source.asked
        if isinstance(request, p.SampleEntities)
        for f in nested(request.filters)
    ]
    assert any(isinstance(f, p.HasRows) for f in sent)
    for f in sent:
        if isinstance(f, (p.TimeRange, p.Compare)):
            assert p.FilterKind.COMPARE in declared, f
        if isinstance(f, p.KeyIn):
            assert p.FilterKind.IN in declared, f


@pytest.mark.parametrize(
    'extra', [set(), {p.FilterKind.COMPARE}, {p.FilterKind.IN}]
)
def test_nested_checks_preserve_only_supported_conditions(extra):
    declared = {p.FilterKind.HAS_ROWS, *extra}
    source = own(declared)
    query = QUERY.replace(
        'orders.amount > 3', "orders.item IN ('x', 'y') AND orders.amount > 3"
    )
    got, _ = labels(source, query)
    sent = [
        f
        for request in source.asked
        if isinstance(request, p.SampleEntities)
        for f in nested(request.filters)
    ]
    kinds = {
        p.HasRows: p.FilterKind.HAS_ROWS,
        p.TimeRange: p.FilterKind.COMPARE,
        p.Compare: p.FilterKind.COMPARE,
        p.In: p.FilterKind.IN,
        p.AllOf: p.FilterKind.ALL_OF,
    }
    assert any(isinstance(f, p.HasRows) for f in sent)
    assert all(
        isinstance(f, p.NotNull) or kinds[type(f)] in declared for f in sent
    )
    orders = tables()['orders']
    eligible = orders[orders.item.isin(['x', 'y']) & (orders.amount > 3)]
    assert got
    for user, anchor, target in got:
        start = pd.Timestamp(anchor).tz_localize(None)
        rows = eligible[
            (eligible.user_id == user)
            & (eligible['at'] > start)
            & (eligible['at'] <= start + pd.Timedelta(days=30))
        ]
        assert rows.amount.max() == target
