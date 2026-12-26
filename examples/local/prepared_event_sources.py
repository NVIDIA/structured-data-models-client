# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review overlapping event tables once, before building a prediction schema."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


def _check_columns(sources, required, dates, *, normalize_dates=False):
    """Check every schema before reading any event values."""
    types = None
    for name, data in sources.items():
        if not data.columns.is_unique:
            raise ValueError(f'{name}: duplicate column names.')
        missing = set(required).difference(data.columns)
        if missing:
            raise ValueError(f'{name}: missing columns {sorted(missing)}.')
        schema = data.dtypes.loc[required]
        for field in dates:
            if not is_datetime64_any_dtype(schema[field]):
                raise ValueError(f'{name}: parse {field} as a timestamp.')
        if normalize_dates:
            schema = schema.drop(dates)
        if types is not None and not schema.equals(types):
            raise ValueError(
                f'{name}: align column types before comparing sources.'
            )
        types = schema


def _event_fields(sources, key, customer, date, amount, known_at):
    if not sources or not isinstance(key, (list, tuple)) or not key:
        raise ValueError(
            'Supply candidate sources and a list of event key columns.'
        )
    owners = [customer] if isinstance(customer, str) else list(customer)
    if not owners or len(set(owners)) != len(owners):
        raise ValueError('Supply distinct customer ID columns.')
    owner_fields = [column for column in owners if column not in key]
    fields = [*key, *owner_fields, date, amount]
    required = fields if known_at is None else [*fields, known_at]
    if len(set(required)) != len(required):
        raise ValueError('Use distinct columns for identity, values and dates.')

    return owners, fields, required


class EventSources:
    """One row per stable event key in each candidate snapshot."""

    def __init__(
        self,
        sources: Mapping[str, pd.DataFrame],
        *,
        key: Sequence[str],
        customer: str | Sequence[str],
        date: str,
        amount: str,
        origins: Mapping[str, tuple[str, str]] | None = None,
        known_at: str | None = None,
        as_of: pd.Timestamp | None = None,
    ):
        if (known_at is None) != (as_of is None) or (
            as_of is not None
            and (not isinstance(as_of, pd.Timestamp) or pd.isna(as_of))
        ):
            raise ValueError('Supply known_at and a valid as_of time together.')
        _, fields, required = _event_fields(
            sources, key, customer, date, amount, known_at
        )
        dates = [date] if known_at is None else [date, known_at]
        _check_columns(sources, required, dates)
        self._tables = {}
        summary = {}
        for name, data in sources.items():
            if known_at is not None:
                if data[known_at].hasnans:
                    raise ValueError(f'{name}: missing {known_at}.')
                rows = data.loc[data[known_at] <= as_of, fields]
            else:
                rows = data[fields]
            if rows.isna().any().any():
                raise ValueError(f'{name}: missing event keys or values.')
            events = rows.set_index(list(key))
            if not events.index.is_unique:
                raise ValueError(f'{name}: resolve duplicate event keys first.')
            self._tables[name] = events
            kind, origin = (origins or {}).get(name, ('unknown', 'unknown'))
            summary[name] = {
                'kind': kind,
                'origin': origin,
                'columns': tuple(data.columns),
                'rows': len(events),
                'first': events[date].min(),
                'last': events[date].max(),
            }
        self.summary = pd.DataFrame.from_dict(summary, orient='index')

    def compare(self, left: str, right: str) -> tuple[pd.Index, pd.DataFrame]:
        """Return shared IDs and the values that differ between sources."""
        a, b = self._tables[left], self._tables[right]
        positions = b.index.get_indexer(a.index)
        matched = positions >= 0
        shared = a[matched]
        changes = shared.compare(
            b.take(positions[matched]),
            keep_equal=True,
            result_names=(left, right),
        )
        return shared.index, changes

    def select(self, *, priority: Sequence[str]) -> pd.DataFrame:
        """Keep the first confirmed source for each key and check coverage."""
        if not isinstance(priority, (list, tuple)) or not priority:
            raise ValueError('Confirm source priority with an ordered list.')
        selected = set(priority)
        if len(selected) != len(priority) or not selected.issubset(
            self._tables
        ):
            raise ValueError('List known sources once each, in priority order.')
        chosen, *others = (self._tables[name] for name in priority)
        if others:
            extra = pd.concat(others) if len(others) > 1 else others[0]
            keep = chosen.index.get_indexer(extra.index) < 0
            if len(others) > 1:
                keep &= ~extra.index.duplicated()
            chosen = pd.concat([chosen, extra[keep]])
        for name, table in self._tables.items():
            if name in selected:
                continue
            missing = (chosen.index.get_indexer(table.index) < 0).sum()
            if missing:
                raise ValueError(
                    f'{name}: {missing} event IDs missing from selection.'
                )
        return chosen.reset_index()


def _utc(values):
    return (
        pd.to_datetime(values, utc=True)
        .dt.tz_localize(None)
        .astype('datetime64[ns]')
    )


def _matches(versions, owners, cutoffs, start, end):
    """Match each version to the requested customer cutoffs in [start, end)."""
    buyers = pd.MultiIndex.from_frame(cutoffs[owners])
    customers = buyers.unique()
    codes = customers.get_indexer(pd.MultiIndex.from_frame(versions[owners]))

    def index(ids, times):
        return np.rec.fromarrays([ids, times.to_numpy()], names='customer,time')

    points = index(customers.get_indexer(buyers), cutoffs.AsOf)
    order = points.argsort()
    points = points[order]
    first = points.searchsorted(index(codes, start))
    # NaT sorts after all timestamps for that customer, leaving the last version open.
    stop = points.searchsorted(index(codes, end))
    counts = np.maximum(stop - first, 0)
    # Expand only the matching ranges, never every version at every cutoff.
    rows = np.repeat(np.arange(len(versions)), counts)
    offsets = np.arange(len(rows)) - (counts.cumsum() - counts)[rows]
    return rows, order[first[rows] + offsets]


def events_by_cutoff(
    sources: Mapping[str, pd.DataFrame],
    cutoffs: pd.DataFrame,
    *,
    key: Sequence[str],
    customer: str | Sequence[str],
    date: str,
    known_at: str,
    amount: str,
) -> pd.DataFrame:
    """Prepare one history per ExampleID from confirmed versions of the same events."""
    owners, fields, columns = _event_fields(
        sources, key, customer, date, amount, known_at
    )
    _check_columns(sources, columns, [date, known_at], normalize_dates=True)
    if set(columns).intersection({'AsOf', 'ExampleID', 'Complete'}):
        raise ValueError('Reserve ExampleID, AsOf and Complete for cutoffs.')
    required = ['ExampleID', *owners, 'AsOf', 'Complete']
    _check_columns({'cutoffs': cutoffs}, required, ['AsOf'])
    requests = cutoffs[required].copy()
    if (
        requests.empty
        or requests.isna().any().any()
        or requests.ExampleID.duplicated().any()
    ):
        raise ValueError(
            'Supply a distinct ExampleID and complete cutoff fields.'
        )
    if (
        not pd.api.types.is_bool_dtype(requests.Complete)
        or not requests.Complete.all()
    ):
        raise ValueError('Confirm complete history for every requested cutoff.')
    requests['AsOf'] = _utc(requests.AsOf)
    requests = requests.sort_values(['AsOf', 'ExampleID'])
    parts = []
    for data in sources.values():
        part = data[columns].copy()
        part[known_at] = _utc(part[known_at])
        part[date] = _utc(part[date])
        parts.append(part)
    versions = pd.concat(parts, ignore_index=True)
    if not versions[owners].dtypes.equals(requests[owners].dtypes):
        raise ValueError('Align customer ID types across versions and cutoffs.')
    if versions[known_at].hasnans or versions[fields].isna().any().any():
        raise ValueError(
            f'Supply complete event fields and {known_at} for each version.'
        )
    versions = versions.drop_duplicates().sort_values([*key, known_at])
    if versions.duplicated([*key, known_at]).any():
        raise ValueError(
            'Resolve conflicting versions at the same publication time.'
        )

    # A correction ends the old version even when it changes the customer.
    end = versions.groupby(list(key), sort=False, observed=True)[
        known_at
    ].shift(-1)
    start = versions[known_at].where(
        versions[known_at] >= versions[date], versions[date]
    )
    rows, selected = _matches(versions, owners, requests, start, end)
    # Later corrections must not renumber rows in earlier examples.
    order = selected.argsort(kind='stable')
    result = versions.take(rows[order]).reset_index(drop=True)
    result.insert(
        0, 'ExampleID', requests.ExampleID.array.take(selected[order])
    )
    return result
