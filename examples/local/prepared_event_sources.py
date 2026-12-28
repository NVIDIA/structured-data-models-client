# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Review overlapping event tables once, before building a prediction schema."""

from collections.abc import Mapping, Sequence
from decimal import (
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    Context,
    Decimal,
    DecimalException,
    Inexact,
    localcontext,
)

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
    details: Sequence[str] = (),
) -> pd.DataFrame:
    """Keep the requested details with each version visible at a cutoff."""
    owners, fields, columns = _event_fields(
        sources, key, customer, date, amount, known_at
    )
    columns = [*columns, *details]
    if len(set(columns)) != len(columns):
        raise ValueError('Use distinct columns for event details.')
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


def _convert(rows, rates, currency, unit, rounding):
    """Match the latest published quote for the agreed rate date and units."""
    if rounding not in (ROUND_HALF_EVEN, ROUND_HALF_UP):
        raise ValueError('Choose half-even or half-up rounding per event.')
    if not all(isinstance(s, str) and s.strip() for s in (currency, unit)):
        raise ValueError('Specify the target currency and unit.')
    by = ['Currency', 'Unit', 'RateDate']
    fields = [*by, 'Published', 'Rate', 'TargetCurrency', 'TargetUnit']
    _check_columns({'rates': rates}, fields, ['RateDate', 'Published'])
    quotes = rates.loc[
        (rates.TargetCurrency == currency) & (rates.TargetUnit == unit),
        [*by, 'Published', 'Rate'],
    ].copy()
    if rows.empty:
        return np.empty(0, dtype=np.int64)
    if quotes.Published.hasnans:
        raise ValueError('Supply publication times for conversion rates.')
    quotes['Published'] = _utc(quotes.Published)
    quotes = quotes.loc[quotes.Published <= rows.AsOf.max()].copy()
    if quotes.empty or quotes.isna().any().any():
        raise ValueError('Supply complete conversion rates.')
    lookup = rows[[*by, 'AsOf']].copy()
    for table in (lookup, quotes):
        table['RateDate'] = _utc(table.RateDate)
        for col in ('Currency', 'Unit'):
            values = table[col].astype(object)
            if pd.api.types.infer_dtype(values) != 'string':
                raise ValueError(f'Supply text {col} for rate matching.')
            table[col] = values
    if any(
        quotes[col].str.strip().eq('').any() for col in ('Currency', 'Unit')
    ):
        raise ValueError('Specify currency and unit on every rate.')
    if quotes.duplicated([*by, 'Published']).any():
        raise ValueError(
            'Resolve ambiguous rates at the same publication time.'
        )
    if not all(
        isinstance(r, Decimal) and r.is_finite() and r > 0 for r in quotes.Rate
    ):
        raise ValueError('Supply positive, finite Decimal rates.')
    if lookup.RateDate.isna().any() or (lookup.RateDate > lookup.AsOf).any():
        raise ValueError('Supply a rate date on or before each cutoff.')
    matched = pd.merge_asof(
        lookup,
        quotes.sort_values('Published'),
        by=by,
        left_on='AsOf',
        right_on='Published',
        direction='backward',
    )
    if matched.Rate.hasnans:
        raise ValueError('Missing a conversion rate known by the cutoff.')
    amounts = rows.Amount
    if not pd.api.types.is_integer_dtype(amounts) and not all(
        isinstance(a, Decimal) and a.is_finite() for a in amounts
    ):
        raise ValueError('Use exact integer or Decimal amounts.')
    # Two 38-digit decimals can multiply exactly. Round only the final amount.
    try:
        with localcontext(Context(prec=76, Emax=18)) as ctx:
            ctx.traps[Inexact] = True
            converted = amounts.to_numpy(dtype=object) * matched.Rate.to_numpy()
            return np.fromiter(
                (
                    int(v.to_integral_value(rounding=rounding))
                    for v in converted
                ),
                dtype=np.int64,
                count=len(rows),
            )
    except (DecimalException, OverflowError) as exc:
        raise ValueError(
            'Conversion exceeds decimal precision or the signed 64-bit range.'
        ) from exc


def spending_by_cutoff(
    sources: Mapping[str, pd.DataFrame],
    cutoffs: pd.DataFrame,
    rates: pd.DataFrame,
    *,
    key: Sequence[str],
    customer: str | Sequence[str],
    include_tests: bool,
    include_deleted: bool,
    target_currency: str,
    target_unit: str,
    rounding: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return model rows and separate counts for each confirmed customer cutoff."""
    if not isinstance(include_tests, bool) or not isinstance(
        include_deleted, bool
    ):
        raise ValueError('Confirm whether test and deleted events count.')
    if 'ConvertedAmount' in key:
        raise ValueError('Reserve ConvertedAmount for the converted value.')
    events = events_by_cutoff(
        sources,
        cutoffs,
        key=key,
        customer=customer,
        date='Sold',
        known_at='Published',
        amount='Amount',
        details=[
            'IsTest',
            'DeletedAt',
            'DeletionKnownAt',
            'Currency',
            'Unit',
            'RateDate',
        ],
    )
    times = ['DeletedAt', 'DeletionKnownAt', 'RateDate']
    _check_columns({'events': events}, times, times)
    if not pd.api.types.is_bool_dtype(events.IsTest) or events.IsTest.hasnans:
        raise ValueError('Supply a boolean IsTest flag for every order.')
    if not events.DeletedAt.isna().equals(events.DeletionKnownAt.isna()):
        raise ValueError('Supply both deletion times or neither.')
    dates = _utc(cutoffs.set_index('ExampleID').AsOf)
    events['AsOf'] = events.ExampleID.map(dates).astype('datetime64[ns]')
    deleted = (_utc(events.DeletedAt) <= events.AsOf) & (
        _utc(events.DeletionKnownAt) <= events.AsOf
    )
    keep = (include_tests | ~events.IsTest) & (include_deleted | ~deleted)
    counts = (
        pd.DataFrame(
            {'tests': events.IsTest, 'deleted': deleted, 'included': keep}
        )
        .groupby(events.ExampleID, observed=True)
        .sum()
        .reindex(dates.index, fill_value=0)
    )
    rows = events.loc[keep].reset_index(drop=True)
    result = rows[['ExampleID', *key, 'Sold']].copy()
    result['ConvertedAmount'] = _convert(
        rows, rates, target_currency, target_unit, rounding
    )
    return result, counts
