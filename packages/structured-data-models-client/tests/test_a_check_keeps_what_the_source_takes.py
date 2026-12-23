# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Only send supported filters to a Source and recheck the complete query locally."""

from __future__ import annotations

import warnings
from typing import Any

import duckdb
import pandas as pd
import pytest
from customer_journeys import frame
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
    for name, data in tables().items():
        connection.register('frame', arrow(data))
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


def labels(source: Any, query: str = QUERY) -> set[Any]:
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
    context = frame(request.payloads[0]['context']['instance_table'])
    columns = ['__kumo_entity_ref_0', '__kumo_anchor_time', 'TARGET']
    return set(context[columns].itertuples(index=False, name=None))


def nested(found: Any) -> list[Any]:
    out = []
    for f in found:
        out.append(f)
        out.extend(nested(getattr(f, 'filters', ()) or ()))
    return out


def check_filters(source, declared):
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
        p.KeyIn: p.FilterKind.IN,
        p.AllOf: p.FilterKind.ALL_OF,
    }
    assert any(isinstance(f, p.HasRows) for f in sent)
    for condition in sent:
        if not isinstance(condition, p.NotNull):
            assert kinds[type(condition)] in declared, condition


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
    got = labels(source)
    want = labels(DuckDBSource(shop()))

    assert got == want
    assert len(want)
    check_filters(source, declared)


@pytest.mark.parametrize(
    'extra', [set(), {p.FilterKind.COMPARE}, {p.FilterKind.IN}]
)
def test_nested_checks_preserve_only_supported_conditions(extra):
    declared = {p.FilterKind.HAS_ROWS, *extra}
    source = own(declared)
    query = QUERY.replace(
        'orders.amount > 3', "orders.item IN ('x', 'y') AND orders.amount > 3"
    )
    got = labels(source, query)
    check_filters(source, declared)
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
