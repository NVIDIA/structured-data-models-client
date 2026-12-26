# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review candidate tables before using them for calendar-day targets."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from sdm_client import StructuredDataError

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
    if mismatch:
        raise ValueError(
            f'Confirm the required sources and dates for {sorted(mismatch)}.'
        )
    _check_coverage(required, confirmed)


def _check_coverage(required, confirmed):
    if not required:
        raise ValueError('Specify the required history for each event table.')
    for name, (start, end) in required.items():
        ranges = confirmed.get(name, ())
        for left, right in [(start, end), *ranges]:
            for boundary in (left, right):
                if not isinstance(boundary, pd.Timestamp):
                    raise ValueError(f'{name}: supply timestamp boundaries.')
                if (boundary.tz is None) != (start.tz is None):
                    raise ValueError(
                        f'{name}: align recording period time zones.'
                    )
            if left >= right:
                raise ValueError(
                    f'{name}: supply valid half-open time intervals.'
                )
        cursor = start
        for left, right in sorted(ranges):
            if left > cursor:
                break
            cursor = max(cursor, right)
        if cursor < end:
            raise ValueError(f'{name} has unconfirmed history from {cursor}.')


@contextmanager
def checked_history(
    task: str,
    *,
    catalog: Mapping[str, Mapping],
    required: Mapping[str, Interval],
    confirmed: Mapping[str, Sequence[Interval]],
    entities: Sequence[str] = (),
    excluded: Sequence[str] = (),
) -> Iterator[None]:
    """Check cached facts before building a schema or reading historical labels."""
    if isinstance(entities, str) or isinstance(excluded, str):
        raise ValueError('List entity and excluded tables separately.')
    names = [*entities, *required]
    if set(names).intersection(excluded):
        raise ValueError('A required table cannot be excluded.')

    def explain(problem: str) -> str:
        omitted = (
            f' Excluded linked tables include {", ".join(excluded)}.'
            if excluded
            else ''
        )
        return (
            f'Cannot calculate {task}. {problem}{omitted} '
            'Should I look in another schema or source?'
        )

    for name in names:
        if name not in catalog:
            raise ValueError(explain(f'{name} is missing.'))
        count = catalog[name].get('rows')
        if pd.notna(count) and count == 0:
            raise ValueError(
                explain(f'{name} is empty. Check the feed and filters.')
            )
    try:
        _check_coverage(required, confirmed)
    except ValueError as error:
        raise ValueError(explain(str(error))) from error

    try:
        yield
    except StructuredDataError as error:
        details = error.details
        if error.code == 'PROVIDER_ERROR':
            problem = (
                f'Could not read the required data for {", ".join(names)}.'
            )
        elif error.code == 'INVALID_REQUEST' and (
            details.get('rule') == 'empty_table'
            or details.get('input_rows') == 0
            or details.get('reason') == 'PQL_SCHEMA_UNKNOWN_TABLE'
        ):
            problem = error.message
        else:
            raise
        raise StructuredDataError(
            explain(problem),
            code=error.code,
            details=details,
            reason=error.reason,
        ) from error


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
