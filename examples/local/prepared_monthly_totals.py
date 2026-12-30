# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare one customer total per closed month for a first-of-month UTC calendar."""

import re
import warnings
from collections.abc import Mapping

import pandas as pd
from pandas.api import types


def _check_keys(frame: pd.DataFrame) -> None:
    if not frame.columns.is_unique:
        raise ValueError('Use unique column names for each month.')
    if (
        frame.empty
        or 'CustomerKey' not in frame
        or frame.CustomerKey.hasnans
        or not frame.CustomerKey.is_unique
    ):
        raise ValueError(
            'Supply one row per customer with a unique CustomerKey.'
        )


def _months(totals: pd.DataFrame, prefix: str) -> dict[str, pd.Timestamp]:
    _check_keys(totals)
    months = {}
    for field in totals:
        if not isinstance(field, str) or not field.startswith(prefix + '_'):
            continue
        suffix = field[len(prefix) + 1 :]
        if not re.fullmatch(r'[0-9]{4}_(0[1-9]|1[0-2])', suffix):
            raise ValueError(f'Clarify {field}. Expected {prefix}_YYYY_MM.')
        months[field] = pd.Timestamp(int(suffix[:4]), int(suffix[-2:]), 1)
    if len(months) < 3:
        raise ValueError(f'Supply at least three {prefix}_YYYY_MM columns.')
    return months


def preview_monthly_totals(
    totals: pd.DataFrame, *, prefix: str = 'sales'
) -> pd.DataFrame:
    """Show the first customer's source values and proposed UTC cutoffs."""
    months = _months(totals, prefix)
    return pd.DataFrame(
        {
            'CustomerKey': totals.CustomerKey.iloc[0],
            'Field': list(months),
            'SalesMonth': list(months.values()),
            'Cutoff': [m + pd.offsets.MonthBegin() for m in months.values()],
            'Amount': pd.Series(
                [totals[f].iloc[0] for f in months], dtype=object
            ),
        }
    )


def _amounts(values: pd.Series) -> pd.Series:
    # Use nullable integers so masking a late amount cannot round other values.
    if types.is_integer_dtype(values):
        return values.astype(
            'UInt64' if types.is_unsigned_integer_dtype(values) else 'Int64'
        )
    if types.is_float_dtype(values):
        return values
    if values.notna().any():
        raise ValueError(f'Supply numeric totals for {values.name}.')
    return pd.Series(pd.NA, index=values.index, dtype='Int64')


def prepare_monthly_totals(
    totals: pd.DataFrame,
    published: pd.DataFrame,
    *,
    confirmed_cutoffs: Mapping[str, pd.Timestamp],
    prefix: str = 'sales',
) -> pd.DataFrame:
    """Match publication times by customer and month. Unzoned times mean UTC."""
    months = _months(totals, prefix)
    _check_keys(published)
    if set(confirmed_cutoffs) != set(months):
        raise ValueError('Confirm one reporting cutoff per monthly column.')
    cutoffs = {f: m + pd.offsets.MonthBegin() for f, m in months.items()}
    for field, cutoff in cutoffs.items():
        confirmed = confirmed_cutoffs[field]
        if not isinstance(confirmed, pd.Timestamp):
            raise ValueError(f'Supply a timestamp for the cutoff of {field}.')
        if confirmed.tzinfo is not None:
            confirmed = confirmed.tz_convert(None)
        if confirmed != cutoff:
            raise ValueError(
                f'{field}: only a cutoff of {cutoff} UTC is supported. '
                'Supply later publication times in published.'
            )
        if field not in published or not types.is_datetime64_any_dtype(
            published[field]
        ):
            raise ValueError(f'Supply parsed publication times for {field}.')

    dates = published[['CustomerKey', *months]].set_index('CustomerKey')
    if (
        len(dates) != len(totals)
        or not totals.CustomerKey.isin(dates.index).all()
    ):
        raise ValueError(
            'Match CustomerKey values in totals and publication times.'
        )
    dates = dates.reindex(totals.CustomerKey)
    customers = totals.CustomerKey.astype(str)
    if not customers.is_unique:
        raise ValueError('Use CustomerKey values that remain distinct as text.')
    parts, blanked = [], []
    for field, cutoff in cutoffs.items():
        available = dates[field]
        if available.dt.tz is not None:
            available = available.dt.tz_convert(None)
        eligible = available.le(cutoff).to_numpy(dtype=bool, na_value=False)
        amount = _amounts(totals[field]).where(eligible)
        late = (totals[field].notna() & ~eligible).sum()
        if late:
            blanked.append(f'{field} ({late})')
        parts.append(
            pd.DataFrame(
                {
                    'CustomerKey': totals.CustomerKey.array,
                    'Cutoff': cutoff,
                    'Amount': amount.array,
                    'SaleID': (customers + f'_{cutoff:%Y-%m-%d}').array,
                }
            )
        )
    if blanked:
        warnings.warn(
            f'Blanked totals not known by their cutoff: {", ".join(blanked)}.',
            stacklevel=2,
        )
    sales = pd.concat(parts, ignore_index=True)
    if types.is_float_dtype(sales.Amount):
        for part in parts:
            values = part.Amount
            if (
                types.is_integer_dtype(values)
                and not values.between(-(2**53), 2**53).all()
            ):
                raise ValueError(
                    'Mixed numeric types risk losing precision. Use a common unit and integer type.'
                )
    return sales
