# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review candidate tables before using them for calendar-day targets."""

from collections.abc import Mapping, Sequence

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

Interval = tuple[pd.Timestamp, pd.Timestamp]


def review_event_tables(
    catalog: Mapping[str, Mapping],
    *,
    date: str,
    required: Sequence[str],
    since: pd.Timestamp,
    frames: Mapping[str, pd.DataFrame] | None = None,
    max_rows: int = 0,
) -> pd.DataFrame:
    """Reuse snapshot statistics. Only inspect dates that fit the shared budget."""
    if type(max_rows) is not int or max_rows < 0:
        raise ValueError('Supply a nonnegative row budget.')
    if not isinstance(since, pd.Timestamp):
        raise ValueError('Supply the start of the requested period.')
    frames = frames or {}
    report = {}
    for name in dict.fromkeys([*catalog, *frames]):
        info = catalog.get(name, {})
        frame = frames.get(name)
        columns = tuple(
            frame.columns if frame is not None else info.get('columns', ())
        )
        rows = info.get('rows')
        first, last = info.get('first', pd.NaT), info.get('last', pd.NaT)
        missing = {date, *required}.difference(columns)
        notes = []
        if missing:
            notes.append(f'check columns {sorted(missing)}')
        if frame is not None:
            if pd.notna(rows) and rows != len(frame):
                first = last = pd.NaT
                notes.append('check snapshot and filters')
            rows = len(frame)
        if pd.isna(rows):
            estimate = info.get('estimated_rows')
            count = 'unknown' if pd.isna(estimate) else f'estimated {estimate}'
        else:
            count = str(rows)
            if rows == 0:
                first = last = pd.NaT
                notes.append('empty')
            elif (
                frame is not None
                and date in columns
                and len(frame) <= max_rows
                and (pd.isna(first) or pd.isna(last))
            ):
                values = frame[date]
                if not is_datetime64_any_dtype(values):
                    raise ValueError(
                        f'{name}: parse {date} before checking dates.'
                    )
                max_rows -= len(frame)
                first, last = values.min(), values.max()
        if pd.notna(last) and last < since:
            notes.append('latest record before requested period')
        if pd.isna(first) or pd.isna(last):
            notes.append('date range unknown')
        report[name] = {
            'kind': info.get('kind', 'unknown'),
            'origin': info.get('origin', 'unknown'),
            'columns': columns,
            'rows': count,
            'first': first,
            'last': last,
            'review': ', '.join(notes) or 'confirm scope and coverage',
        }
    return pd.DataFrame.from_dict(report, orient='index')


def require_history(
    selected: Sequence[str],
    *,
    required: Mapping[str, Interval],
    confirmed: Mapping[str, Sequence[Interval]],
) -> None:
    """Require independent, gap-free coverage for each selected snapshot or view."""
    if isinstance(selected, str) or len(set(selected)) != len(selected):
        raise ValueError('List each selected source once.')
    mismatch = set(selected).symmetric_difference(required)
    if mismatch or not required:
        raise ValueError(
            f'Confirm the required sources and dates for {sorted(mismatch)}.'
        )
    for name, (start, end) in required.items():
        ranges = confirmed.get(name, ())
        for left, right in [(start, end), *ranges]:
            if not (
                isinstance(left, pd.Timestamp)
                and isinstance(right, pd.Timestamp)
                and left < right
            ):
                raise ValueError(
                    f'{name}: supply valid half-open time intervals.'
                )
        cursor = start
        for left, right in sorted(ranges):
            if left > cursor:
                break
            cursor = max(cursor, right)
        if cursor < end:
            raise ValueError(f'{name}: unconfirmed history from {cursor}.')


def calendar_day_end(values: pd.Series, *, zone: str | None) -> pd.Series:
    """Label each sale with the next calendar date on a timezone-free day axis."""
    if not is_datetime64_any_dtype(values) or values.hasnans:
        raise ValueError('Supply complete parsed dates or timestamps.')
    if zone is None:
        if values.dt.tz is not None or not values.equals(values.dt.normalize()):
            raise ValueError('Use zone=None only for calendar dates.')
        days = values
    else:
        if values.dt.tz is None:
            raise ValueError(
                'Localize timestamps to their source time zone first.'
            )
        local = values.dt.tz_convert(zone).dt.tz_localize(None)
        days = local.dt.normalize()
    return days + pd.Timedelta(days=1)
