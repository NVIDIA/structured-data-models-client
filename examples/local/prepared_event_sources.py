# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review overlapping event tables once, before building a prediction schema."""

from collections.abc import Mapping, Sequence

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype


def _check_columns(sources, required, dates):
    """Check every schema before reading any event values."""
    types = None
    for name, data in sources.items():
        if not data.columns.is_unique:
            raise ValueError(f'{name}: duplicate column names.')
        missing = set(required).difference(data.columns)
        if missing:
            raise ValueError(f'{name}: missing columns {sorted(missing)}.')
        schema = data.dtypes.loc[required]
        if types is not None and not schema.equals(types):
            raise ValueError(
                f'{name}: align column types before comparing sources.'
            )
        types = schema
        for field in dates:
            if not is_datetime64_any_dtype(schema[field]):
                raise ValueError(f'{name}: parse {field} as a timestamp.')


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
        if not sources or not isinstance(key, (list, tuple)) or not key:
            raise ValueError(
                'Supply candidate sources and a list of event key columns.'
            )
        if (known_at is None) != (as_of is None) or (
            as_of is not None
            and (not isinstance(as_of, pd.Timestamp) or pd.isna(as_of))
        ):
            raise ValueError('Supply known_at and a valid as_of time together.')
        owners = [customer] if isinstance(customer, str) else list(customer)
        if not owners:
            raise ValueError('Supply customer ID columns.')
        owner_fields = [column for column in owners if column not in key]
        fields = [*key, *owner_fields, date, amount]
        dates = [date] if known_at is None else [date, known_at]
        required = fields if known_at is None else [*fields, known_at]
        if len(set(required)) != len(required):
            raise ValueError(
                'Use distinct columns for identity, values and dates.'
            )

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
