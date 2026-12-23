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

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    RelationalTask,
    Relationship,
    Schema,
)
from sdm_client.errors import StructuredDataError

DAY = pd.Timedelta(days=1)
START = pd.Timestamp('2024-01-01')
ZONE = 'America/New_York'
# 'date', a timestamp in whole seconds, one with microseconds, and one held
# in a zone with a daylight-saving change.
KINDS = ['date', 'second', 'micro', 'zoned']
#: Each account's events, along the written route through its snapshots,
#: counted by their snapshot's date.
EVENTS = (
    'PREDICT COUNT(balances.account_id -> balances.snapshot -> '
    'events.snapshot -> events.*, 0, 30, days ON balances.snapshot) '
    'FOR EACH accounts.account_id'
)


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


def utc(times: pd.Series) -> pd.Series:
    """`times` as zone-less UTC instants, a date at its midnight."""
    return pd.to_datetime(
        pd.Series(times), utc=True, format='mixed'
    ).dt.tz_localize(None)


def in_window(times: pd.Series, anchor: pd.Timestamp) -> pd.Series:
    return (times > anchor) & (times <= anchor + 30 * DAY)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_a_key_that_is_also_the_time_is_answered(
    source: str, kind: str, tmp_path: Path
) -> None:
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
    source: str, kind: str, tmp_path: Path
) -> None:
    data = world(kind)
    b = data['balances'].assign(t=utc(data['balances'].snapshot))
    rows = data['events'].merge(b, on='snapshot')

    def expected(account: int, anchor: pd.Timestamp) -> int:
        return int(
            ((rows.account_id == account) & in_window(rows.t, anchor)).sum()
        )

    got = labels(EVENTS, source, tmp_path, data)
    check(got, expected)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('source', SOURCES)
def test_predicting_for_each_date_key_is_answered(
    source: str, kind: str, tmp_path: Path
) -> None:
    """One prediction per snapshot (B44): the entity is the date key, its
    own time is its key, and each label counts its events in the window,
    the entity given back as the date it holds."""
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
    source: str, kind: str, tmp_path: Path
) -> None:
    """The entities scored are given as the dates the key holds (B44)."""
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
    given['column_permissions'] = {
        'balances': {'snapshot': {'key': 'Match a balance to its date'}}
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
        ).materialize(
            indices=picked,
            model=KumoRelational(),
            num_context_samples=8,
            anchor_time=pd.Timestamp('2024-06-04'),
        )
    payload = request_.payloads[0]
    table = payload['predict']['instance_table']
    assert len(table['rows']) == len(picked)
    definition = payload['schema']['related_tables']['balances']
    identity = definition['primary_key'][-1]
    assert definition['columns'][identity].get('stype') != 'timestamp'
    original = set(utc(data['balances'].snapshot))
    for section in ('context', 'predict'):
        instances = payload[section]['instance_table']
        instances = pd.DataFrame(
            instances['rows'], columns=instances['columns']
        )
        anchors = dict(
            zip(
                instances.instance_id,
                utc(instances['__kumo_anchor_time']),
                strict=True,
            )
        )
        snapshots = payload[section]['related_tables']['balances']
        rows = pd.DataFrame(snapshots['rows'], columns=snapshots['columns'])
        times = utc(rows.snapshot)
        assert set(times) <= original
        assert not rows.duplicated(['instance_id', identity]).any()
        assert rows[identity].notna().all()
        assert (times <= rows.instance_id.map(anchors)).all()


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
        labels(EVENTS, source, tmp_path, data)


@pytest.mark.parametrize('source', SOURCES)
def test_date_key_windows_keep_exact_boundaries(
    source: str, tmp_path: Path
) -> None:
    snapshots = pd.to_datetime(
        [
            '2024-03-10 06:59:59.123455+00:00',
            '2024-03-10 06:59:59.123456+00:00',
            '2024-03-10 06:59:59.123457+00:00',
            '2024-03-11 06:59:59.123456+00:00',
            '2024-03-11 06:59:59.123457+00:00',
        ],
        utc=True,
    ).tz_convert(ZONE)
    data = {
        'accounts': pd.DataFrame({'account_id': [1]}),
        'balances': pd.DataFrame(
            {
                'snapshot': snapshots,
                'account_id': [1] * 5,
                'balance': [2, 4, 8, 16, 32],
            }
        ),
    }
    with opened(source, data, tmp_path) as db:
        given = {
            'primary_keys': {'accounts': 'account_id', 'balances': 'snapshot'},
            'time_columns': {'balances': 'snapshot'},
            'relationships': [
                Relationship('balances', 'account_id', 'accounts', 'account_id')
            ],
        }
        schema = (
            Schema.from_data(data, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        got = PredictiveQuery(
            'PREDICT SUM(balances.balance, 0, 1, days) FOR EACH accounts.account_id',
            schema,
        ).labels(1, anchor_time=pd.Timestamp('2024-03-10 06:59:59.123456'))
    assert got['ENTITY'].tolist() == [1]
    assert got['TARGET'].tolist() == [24.0]


@pytest.mark.parametrize('invalid', ['duplicate', 'missing'])
@pytest.mark.parametrize('source', SOURCES)
def test_date_keys_must_be_unique_and_present(
    source: str, invalid: str, tmp_path: Path
) -> None:
    data = world('micro')
    data['balances'].loc[1, 'snapshot'] = (
        data['balances'].loc[0, 'snapshot']
        if invalid == 'duplicate'
        else pd.NaT
    )
    with pytest.raises(StructuredDataError, match='snapshot'):
        labels(
            'PREDICT SUM(balances.balance, 0, 30, days) FOR EACH accounts.account_id',
            source,
            tmp_path,
            data,
        )


@pytest.mark.parametrize('invalid', ['duplicate', 'missing'])
@pytest.mark.parametrize('source', [s for s in SOURCES if s != 'frames'])
def test_date_key_validation_cannot_be_skipped_at_request_time(
    source: str, invalid: str, tmp_path: Path
) -> None:
    data = world('micro')
    data['balances'].loc[1, 'snapshot'] = (
        data['balances'].loc[0, 'snapshot']
        if invalid == 'duplicate'
        else pd.NaT
    )
    with opened(source, {'balances': data['balances']}, tmp_path) as db:
        schema = Schema.from_source(
            db,
            primary_keys={'balances': 'snapshot'},
            time_columns={'balances': 'snapshot'},
            check_keys=False,
        )
        query = PredictiveQuery(
            'PREDICT balances.balance FOR EACH balances.snapshot', schema
        )
        for ask in (
            lambda: query.labels(2),
            lambda: query.materialize(
                indices=[data['balances'].snapshot[2]],
                model=KumoRelational(),
                num_context_samples=2,
            ),
            lambda: schema.materialize_examples(
                RelationalTask('regression', 'balances'),
                pd.DataFrame(
                    {'ENTITY': [data['balances'].snapshot[2]], 'TARGET': [1.0]}
                ),
                pd.DataFrame({'ENTITY': [data['balances'].snapshot[3]]}),
            ),
        ):
            with pytest.raises(StructuredDataError, match='snapshot'):
                ask()


@pytest.mark.parametrize('invalid', ['duplicate', 'missing'])
@pytest.mark.parametrize('source', ['frames', 'custom', 'partner'])
@pytest.mark.parametrize('kind', ['date', 'micro'])
def test_date_key_validation_reads_current_rows(
    source: str, invalid: str, kind: str, tmp_path: Path
) -> None:
    from generated_sources import arrow

    data = world(kind)['balances']
    with opened(source, {'balances': data}, tmp_path) as db:
        given = {
            'primary_keys': {'balances': 'snapshot'},
            'time_columns': {'balances': 'snapshot'},
        }
        schema = (
            Schema.from_data({'balances': data}, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        if db is None:
            data = schema['balances'].data
        query = PredictiveQuery(
            'PREDICT balances.balance FOR EACH balances.snapshot', schema
        )
        data.loc[1, 'snapshot'] = (
            data.loc[0, 'snapshot'] if invalid == 'duplicate' else pd.NaT
        )
        if db is not None:
            db.tables['balances'] = arrow(data)
        for ask in (
            lambda: query.labels(2),
            lambda: query.materialize(
                indices=[data.snapshot[2]],
                model=KumoRelational(),
                num_context_samples=2,
            ),
            lambda: schema.materialize_examples(
                RelationalTask('regression', 'balances'),
                pd.DataFrame({'ENTITY': [data.snapshot[2]], 'TARGET': [1.0]}),
                pd.DataFrame({'ENTITY': [data.snapshot[3]]}),
            ),
        ):
            with pytest.raises(StructuredDataError, match='snapshot'):
                ask()


@pytest.mark.parametrize(
    ('source', 'zone'),
    [(s, None) for s in ['frames', 'duckdb', 'custom', 'partner']]
    + [(s, ZONE) for s in ['frames', 'custom', 'partner']],
)
@pytest.mark.parametrize('nanoseconds', [0, 123])
def test_snapshot_indices_preserve_exact_nanoseconds(
    source: str, zone: str | None, nanoseconds: int, tmp_path: Path
) -> None:
    data = world('micro')['balances']
    data['snapshot'] = data.snapshot.astype('datetime64[ns]') + pd.Timedelta(
        nanoseconds=nanoseconds
    )
    if nanoseconds == 0:
        data['snapshot'] = data.snapshot.astype('datetime64[us]')
    if zone is not None:
        data['snapshot'] = data.snapshot.dt.tz_localize(zone)
    picked = list(data.snapshot[150:153])
    with opened(source, {'balances': data}, tmp_path) as db:
        given = {
            'primary_keys': {'balances': 'snapshot'},
            'time_columns': {'balances': 'snapshot'},
        }
        schema = (
            Schema.from_data({'balances': data}, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        query = PredictiveQuery(
            'PREDICT balances.balance FOR EACH balances.snapshot', schema
        )
        options = {
            'model': KumoRelational(),
            'num_context_samples': 8,
            'anchor_time': pd.Timestamp('2024-06-04'),
        }
        request = query.materialize(indices=picked, **options)
        payload = request.payloads[0]
        key = payload['schema']['related_tables']['balances']['primary_key'][-1]
        table = payload['predict']['related_tables']['balances']
        identities = pd.DataFrame(table['rows'], columns=table['columns'])[key]
        assert set(identities) == {f't{value.value}' for value in picked}
        missing = picked[0] + pd.Timedelta(nanoseconds=1)
        for value in (missing, str(missing)):
            with pytest.raises(StructuredDataError):
                query.materialize(indices=[value], **options)
