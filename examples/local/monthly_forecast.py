# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine recorded monthly totals and a per-group forecast."""

import pandas as pd


def sales_totals(sales, customers, *, group):
    """Aggregate filtered rows when the source has not supplied totals."""
    members = customers.set_index('id', verify_integrity=True)[group].dropna()
    rows = sales.dropna(subset=['customer_id'])
    rows = rows.assign(group=rows.customer_id.map(members))
    return rows.groupby(
        ['group', 'month'], observed=True, as_index=False
    ).amount.sum(min_count=1)


def monthly_chart(actuals, request, forecast, *, groups, history_months=18):
    """Keep one row per group and month. Leave missing observations blank."""
    groups = pd.Index(groups, name='group')
    if groups.empty or groups.hasnans or not groups.is_unique:
        raise ValueError('Supply distinct, non-missing groups.')
    if type(history_months) is not int or history_months < 1:
        raise ValueError('Choose a positive number of history months.')

    windows = request.prediction_windows
    if not windows or windows[0].inferred_from is not None:
        raise ValueError('Set anchor_time to the last complete month.')
    anchor = windows[0].anchor_time
    edges = pd.date_range(
        anchor, periods=len(windows) + 1, freq='MS', normalize=True
    )
    for step, window in enumerate(windows):
        if (window.start_exclusive, window.end_inclusive) != (
            edges[step],
            edges[step + 1],
        ):
            raise ValueError('Use consecutive one-month forecast windows.')

    dates = pd.to_datetime(actuals.month, utc=True)
    if not (dates.dt.is_month_start & dates.eq(dates.dt.normalize())).all():
        raise ValueError('Label each month with its first day at midnight UTC.')
    totals = actuals.assign(month=dates).set_index(['group', 'month']).amount
    if not totals.index.is_unique:
        raise ValueError('Supply one actual total per group and month.')
    past = pd.date_range(
        end=anchor, periods=history_months, freq='MS', name='month'
    )
    history = totals.reindex(pd.MultiIndex.from_product([groups, past]))

    if not {'id', 'forecast_step', 'prediction'}.issubset(forecast):
        raise ValueError('Include the group ID, forecast step and prediction.')
    ends = dict(enumerate(edges[1:], start=1))
    scores = (
        forecast.assign(
            group=forecast.id, month=forecast.forecast_step.map(ends)
        )
        .set_index(['group', 'month'])
        .prediction
    )
    expected = pd.MultiIndex.from_product([groups, edges[1:]])
    if (
        not scores.index.is_unique
        or scores.isna().any()
        or len(scores) != len(expected)
        or not expected.isin(scores.index).all()
    ):
        raise ValueError('Expected one forecast per group and step.')
    return pd.concat(
        [
            history.reset_index().assign(kind='actual'),
            scores.rename('amount').reset_index().assign(kind='forecast'),
        ]
    ).sort_values(['group', 'month'], ignore_index=True)
