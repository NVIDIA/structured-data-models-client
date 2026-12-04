# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A key of one date or timestamp column (`docs/development/designs/date-keys.md`).

A snapshot table is keyed by its date, which is also its time. Such a
key identifies a row as well as a number or a text does, so it is
answered, and a table linking to it joins by the exact date.

Every label is checked against pandas, on every source.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from generated_sources import opened
from test_window_on import SOURCES, _partner, check

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

DAY = pd.Timedelta(days=1)
START = pd.Timestamp('2024-01-01')
ZONE = 'America/New_York'
# 'date', a timestamp in whole seconds, one with microseconds, and one held
# in a zone with a daylight-saving change.
KINDS = ['date', 'second', 'micro', 'zoned']


def world(kind: str) -> dict[str, pd.DataFrame]:
    """One balance snapshot per day, each for one account; events point at
    a snapshot by its key and happen some hours after it."""
    rng = random.Random(3)
    days = [START + d * DAY for d in range(200)]
    if kind == 'second':
        days = [d + pd.Timedelta(seconds=7 + i) for i, d in enumerate(days)]
    if kind == 'micro':
        days = [
            d + pd.Timedelta(microseconds=7 + i) for i, d in enumerate(days)
        ]
    snapshot: Any = pd.Series(pd.to_datetime(days))
    if kind == 'date':
        snapshot = snapshot.dt.date
    if kind == 'zoned':
        snapshot = (snapshot + pd.Timedelta(hours=9)).dt.tz_localize(ZONE)
    balances = pd.DataFrame(
        {
            'snapshot': snapshot,
            'account_id': [rng.randrange(1, 9) for _ in days],
            'balance': [rng.randrange(0, 1000) for _ in days],
        }
    )
    picked = [rng.randrange(0, 200) for _ in range(300)]
    events = pd.DataFrame(
        {
            'event_id': range(1, 301),
            'snapshot': [balances.snapshot[p] for p in picked],
            'at': [
                pd.Timestamp(days[p])
                + rng.randrange(1, 60) * pd.Timedelta(hours=1)
                for p in picked
            ],
        }
    )
    if kind == 'zoned':
        events['snapshot'] = events['snapshot'].astype(balances.snapshot.dtype)
    accounts = pd.DataFrame({'account_id': range(1, 9)})
    return {'accounts': accounts, 'balances': balances, 'events': events}


def labels(
    query: str,
    source: str,
    scratch: Path,
    data: dict[str, Any],
    *,
    events_timed: bool = False,
) -> pd.DataFrame:
    given: dict[str, Any] = {
        'primary_keys': {
            'accounts': 'account_id',
            'balances': 'snapshot',
            'events': 'event_id',
        },
        'time_columns': {'balances': 'snapshot'},
        'relationships': [
            Relationship('balances', 'account_id', 'accounts', 'account_id'),
            Relationship('events', 'snapshot', 'balances', 'snapshot'),
        ],
    }
    ctx: Any = (
        _partner(data) if source == 'partner' else opened(source, data, scratch)
    )
    with ctx as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        # The events' snapshot is their link, not their time; their own
        # time counts only where a query counts events by it.
        schema['events'].time_column = 'at' if events_timed else None
        return PredictiveQuery(query, schema).labels(60)


def known(request: pytest.FixtureRequest, source: str, kind: str) -> None:
    if source == 'sqlite' and kind == 'zoned':
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason='B43: SQLite windows a time held as text with a zone offset '
                'as if the offset were not there, for any time column',
            )
        )
    if source == 'sqlite' and kind == 'micro':
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason='B43: SQLite windows a timestamp held as text as if its '
                'fraction of a second were not there, for any time column',
            )
        )


def utc(times: pd.Series) -> pd.Series:
    """`times` as zone-less UTC instants, a date at its midnight."""
    times = pd.to_datetime(pd.Series(times))
    if times.dt.tz is not None:
        times = times.dt.tz_convert('UTC').dt.tz_localize(None)
    return times


def in_window(times: pd.Series, anchor: pd.Timestamp) -> pd.Series:
    return (times > anchor) & (times <= anchor + 30 * DAY)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_a_key_that_is_also_the_time_is_answered(
    source: str, kind: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    known(request, source, kind)
    data = world(kind)
    b = data['balances']
    t = utc(b.snapshot)

    def expected(account: int, anchor: pd.Timestamp) -> float:
        return float(
            b.balance[(b.account_id == account) & in_window(t, anchor)].sum()
        )

    got = labels(
        'PREDICT SUM(balances.balance, 0, 30, days) FOR EACH accounts.account_id',
        source,
        tmp_path,
        data,
    )
    check(got, expected)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_a_link_to_a_date_key_joins_by_the_exact_value(
    source: str, kind: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    known(request, source, kind)
    data = world(kind)
    b = data['balances'].assign(t=utc(data['balances'].snapshot))
    rows = data['events'].merge(b, on='snapshot')

    def expected(account: int, anchor: pd.Timestamp) -> int:
        return int(
            ((rows.account_id == account) & in_window(rows.t, anchor)).sum()
        )

    got = labels(
        'PREDICT COUNT(events.*, 0, 30, days) FOR EACH accounts.account_id',
        source,
        tmp_path,
        data,
    )
    check(got, expected)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_predicting_for_each_date_key_is_answered(
    source: str, kind: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """One prediction per snapshot (B44): the entity is the date key, its
    own time is its key, and each label counts its events in the window,
    the entity given back as the date it holds."""
    known(request, source, kind)
    data = world(kind)
    held = data['balances'].snapshot
    instant = dict(zip(utc(held), held, strict=True))
    e = data['events'].assign(t=data['events']['at'])

    def expected(entity: Any, anchor: pd.Timestamp) -> int:
        mine = e.snapshot == instant[utc(pd.Series([entity]))[0]]
        return int((mine & in_window(e.t, anchor)).sum())

    got = labels(
        'PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot',
        source,
        tmp_path,
        data,
        events_timed=True,
    )
    assert len(got) > 0
    for entity, anchor, target in zip(
        got['ENTITY'], got['ANCHOR_TIMESTAMP'], got['TARGET'], strict=True
    ):
        anchor = pd.Timestamp(anchor).tz_localize(None)
        assert target == expected(entity, anchor), (entity, anchor)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_scoring_snapshots_takes_their_dates_as_indices(
    source: str, kind: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """The entities scored are given as the dates the key holds (B44)."""
    known(request, source, kind)
    data = world(kind)
    picked = list(data['balances'].snapshot[150:153])
    if source == 'sqlite':
        # SQLite holds the key as the text it was written as, an ordinary
        # key, so the entities are given as that text.
        picked = [str(p) for p in picked]
    given: dict[str, Any] = {
        'primary_keys': {
            'accounts': 'account_id',
            'balances': 'snapshot',
            'events': 'event_id',
        },
        'time_columns': {'balances': 'snapshot'},
        'relationships': [
            Relationship('balances', 'account_id', 'accounts', 'account_id'),
            Relationship('events', 'snapshot', 'balances', 'snapshot'),
        ],
    }
    ctx: Any = (
        _partner(data)
        if source == 'partner'
        else opened(source, data, tmp_path)
    )
    with ctx as db:
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        schema['events'].time_column = 'at'
        request_ = PredictiveQuery(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot',
            schema,
        ).materialize(indices=picked, model=KumoRelational())
    table = request_.payloads[0]['predict']['instance_table']
    assert len(table['rows']) == len(picked)


@pytest.mark.parametrize('source', SOURCES)
def test_a_link_from_text_to_a_date_key_is_refused(
    source: str, tmp_path: Path
) -> None:
    if source == 'sqlite':
        pytest.skip(
            'SQLite holds a date as text, so both ends are text and join exactly'
        )
    data = world('date')
    data['events']['snapshot'] = data['events']['snapshot'].astype(str)
    with pytest.raises(StructuredDataError):
        labels(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH accounts.account_id',
            source,
            tmp_path,
            data,
        )
