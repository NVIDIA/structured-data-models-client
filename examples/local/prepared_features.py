# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare dated features once. See docs/reference/prepared-features.md."""

import warnings

import pandas as pd


def _dated(table, *dates):
    if table.EntityId.isna().any() or pd.api.types.infer_dtype(
        table.EntityId
    ) not in ('integer', 'string', 'empty'):
        raise ValueError('Use non-missing integer or string EntityId values.')
    result = table.reset_index(drop=True)
    for name in dates:
        if name not in result or result[name].isna().all():
            result[name] = pd.NaT
            continue
        if not pd.api.types.is_datetime64_any_dtype(result[name]):
            raise ValueError(f'{name}: provide parsed dates.')
        if result[name].dt.tz is not None:
            result[name] = result[name].dt.tz_convert(None)
        result[name] = result[name].astype('datetime64[ns]')
    return result


def _latest(keys, rows, at, *values):
    """One backward lookup per requested entity and date, including exact ties."""
    rows = rows[['EntityId', at, *values]]
    if not rows[at].is_monotonic_increasing:
        rows = rows.sort_values(at, kind='stable')
    return pd.merge_asof(
        keys,
        rows,
        by='EntityId',
        left_on='AsOf',
        right_on=at,
    )


def _amounts(table):
    if (
        not pd.api.types.is_integer_dtype(table.Amount)
        or table.Amount.isna().any()
    ):
        raise ValueError(
            'Amount: provide whole units, such as cents, for every row.'
        )
    if not table.empty and int(table.Amount.max()) >= 2**63:
        raise OverflowError('Amount exceeds the signed 64-bit range.')
    return table.Amount.astype('Int64')


def _event_totals(keys, sales):
    if sales.id.isna().any() or sales.id.duplicated().any():
        raise ValueError('Sales.id: supply unique, non-missing event IDs.')
    events = _dated(
        sales[['EntityId', 'SoldAt', 'KnownAt', 'Amount']], 'SoldAt', 'KnownAt'
    )
    if events.SoldAt.isna().any() or events.KnownAt.isna().any():
        raise ValueError('Sales: each event needs SoldAt and KnownAt.')
    events['Available'] = events.SoldAt.where(
        events.SoldAt >= events.KnownAt, events.KnownAt
    )
    events = events[['EntityId', 'Available', 'Amount']].sort_values(
        'Available', kind='stable'
    )
    amount = _amounts(events)
    events['Spend'] = amount.groupby(events.EntityId).cumsum()
    # A wrapped signed sum moves in the opposite direction from its addend.
    previous = events.Spend.groupby(events.EntityId).shift(fill_value=0)
    if (
        (amount.gt(0) & events.Spend.lt(previous))
        | (amount.lt(0) & events.Spend.gt(previous))
    ).any():
        raise OverflowError('A running total exceeds the signed 64-bit range.')
    return _latest(keys, events, 'Available', 'Spend').Spend.fillna(0)


def _documented(values):
    return values.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )


def _reported_totals(keys, reports):
    rows = _dated(reports, 'KnownAt', 'Through')
    undated = rows.KnownAt.isna().sum()
    if undated:
        warnings.warn(
            f'Excluded {undated} report rows with unknown availability.',
            stacklevel=3,
        )
    rows = rows.loc[
        rows.Scope.eq('lifetime')
        & _documented(rows.Source)
        & rows.Through.le(rows.KnownAt)
    ].sort_values(['KnownAt', 'Through'])
    rows['Amount'] = _amounts(rows)
    if rows.duplicated(['EntityId', 'Through', 'KnownAt']).any():
        raise ValueError(
            'Conflicting totals for the same entity, period and publication.'
        )
    # A late revision of an older period cannot replace a more recent period.
    current = rows.Through.eq(rows.groupby('EntityId').Through.cummax())
    return _latest(
        keys, rows[current], 'KnownAt', 'Amount', 'Source', 'Through'
    )


def _prior_scores(keys, scores, model):
    rows = _dated(scores, 'TrainingCutoff', 'InputsKnownAt', 'KnownAt')
    if not pd.api.types.is_bool_dtype(rows.Independent):
        raise ValueError('Independent must be a verified boolean.')
    rows = rows.loc[
        rows.Model.eq(model)
        & rows.Independent
        & _documented(rows.Inputs)
        & rows.TrainingCutoff.le(rows.KnownAt)
        & rows.InputsKnownAt.le(rows.KnownAt)
        & rows.Score.notna()
    ]
    if rows.duplicated(['EntityId', 'KnownAt']).any():
        raise ValueError('Choose one score per entity and publication.')
    return _latest(
        keys,
        rows,
        'KnownAt',
        'Score',
        'Model',
        'TrainingCutoff',
        'Inputs',
        'InputsKnownAt',
    )


def _status(keys, statuses):
    rows = _dated(statuses, 'ValidFrom', 'ValidTo', 'KnownAt', 'ValidToKnownAt')
    rows = rows.dropna(subset=['ValidFrom', 'KnownAt'])
    if undated := len(statuses) - len(rows):
        warnings.warn(
            f'Excluded {undated} status rows with unknown availability.',
            stacklevel=3,
        )
    rows = rows.sort_values('ValidFrom')
    next_start = rows.groupby('EntityId').ValidFrom.shift(-1)
    still_active = rows.ValidTo.isna() | (rows.ValidTo > next_start)
    if (next_start.notna() & still_active).any():
        raise ValueError('Status intervals for one entity overlap.')
    return _current_status(
        keys,
        rows,
        'ValidFrom',
        'ValidTo',
        'KnownAt',
        'ValidToKnownAt',
        'Status',
    )


def _current_status(keys, rows, *values):
    if rows.ValidFrom.ge(rows.ValidTo).any():
        raise ValueError('ValidTo must be later than ValidFrom.')
    if (rows.ValidTo.notna() & rows.ValidToKnownAt.isna()).any():
        raise ValueError('Supply ValidToKnownAt for each recorded status end.')
    rows['Available'] = rows.ValidFrom.where(
        rows.ValidFrom >= rows.KnownAt, rows.KnownAt
    )
    # An end applies once reached and known. Open intervals have none.
    rows['Expires'] = rows.ValidTo.where(
        ~rows.ValidToKnownAt.gt(rows.ValidTo), rows.ValidToKnownAt
    )
    rows = rows.sort_values(['Available', 'ValidFrom', 'KnownAt'])
    # An older status learned late cannot replace a more recent one.
    current = rows.ValidFrom.eq(rows.groupby('EntityId').ValidFrom.cummax())
    return _latest(keys, rows[current], 'Available', 'Expires', *values)


def profiles_by_cutoff(
    cutoffs: pd.DataFrame, profiles: pd.DataFrame, *, customer_ids: pd.Index
) -> pd.DataFrame:
    """Select one tier per example from a confirmed customer change log."""
    fields = ['EntityId', 'Tier', 'ValidFrom', 'KnownAt']
    fields.extend(c for c in ('ValidTo', 'ValidToKnownAt') if c in profiles)
    keys = _dated(cutoffs[['ExampleID', 'EntityId', 'AsOf']], 'AsOf')
    if (
        keys.AsOf.hasnans
        or keys.ExampleID.hasnans
        or not keys.ExampleID.is_unique
    ):
        raise ValueError('Supply a unique ExampleID and AsOf for each cutoff.')
    if customer_ids.hasnans or not customer_ids.is_unique:
        raise ValueError('Supply unique non-missing customer IDs.')
    rows = _dated(
        profiles[fields], 'ValidFrom', 'KnownAt', 'ValidTo', 'ValidToKnownAt'
    )
    if rows.empty:
        rows['EntityId'] = keys.EntityId.iloc[:0]
    for ids in (keys.EntityId, rows.EntityId):
        if (
            ids.dtype != customer_ids.dtype
            or (customer_ids.get_indexer(ids) < 0).any()
        ):
            raise ValueError(
                'Check customer ID types and unmatched references.'
            )
    if rows.ValidFrom.hasnans or rows.KnownAt.hasnans:
        raise ValueError('Supply ValidFrom and KnownAt for each tier change.')
    if (rows.ValidTo.isna() & rows.ValidToKnownAt.notna()).any():
        raise ValueError('Supply both ValidTo and ValidToKnownAt or neither.')
    version = ['EntityId', 'ValidFrom', 'KnownAt']
    if rows.duplicated(version).any():
        rows = rows.drop_duplicates()
        if rows.duplicated(version).any():
            raise ValueError(
                'Resolve conflicting tiers for the same change and publication.'
            )

    # A missing match would otherwise promote integer codes to floats.
    if pd.api.types.is_integer_dtype(rows.Tier):
        rows['Tier'] = rows.Tier.convert_dtypes()
    ordered = keys.sort_values('AsOf')
    state = _current_status(ordered, rows, 'Tier')
    tier = state.Tier.where(~state.AsOf.ge(state.Expires))
    if tier.dtype == object and tier.isna().all():
        tier = tier.astype('string')
    return keys[['ExampleID']].assign(Tier=tier.set_axis(ordered.index))


def prepare_features(
    cutoffs: pd.DataFrame,
    sales: pd.DataFrame,
    *,
    reports=None,
    statuses=None,
    scores=None,
    score_model=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return History for the schema and a separate record of its sources."""
    requests = _dated(
        cutoffs[['EntityId', 'AsOf', 'Complete']], 'AsOf'
    ).sort_values(['AsOf', 'EntityId'], ignore_index=True)
    keys = requests[['EntityId', 'AsOf']]
    if keys.AsOf.isna().any() or keys.duplicated().any():
        raise ValueError('Provide one row per EntityId and AsOf date.')
    if not pd.api.types.is_bool_dtype(requests.Complete):
        raise ValueError('Complete must be a verified boolean.')
    complete = requests.Complete.fillna(False)
    history = keys.assign(Spend=_event_totals(keys, sales).where(complete))
    history.insert(0, 'id', range(len(history)))
    audit = history[['id', 'EntityId', 'AsOf']].copy()
    audit['SpendSource'] = pd.Series(
        'events', index=keys.index, dtype='string'
    ).where(complete)
    audit['Through'] = keys.AsOf.where(complete)
    audit['SpendKnownAt'] = keys.AsOf.where(complete)
    if reports is not None:
        report = _reported_totals(keys, reports)
        history['Spend'] = history.Spend.fillna(report.Amount)
        audit['SpendSource'] = audit.SpendSource.fillna(report.Source)
        audit['Through'] = audit.Through.fillna(report.Through)
        audit['SpendKnownAt'] = audit.SpendKnownAt.fillna(report.KnownAt)
        history['SpendThrough'] = audit.Through
    if score_model is not None:
        if not score_model.strip() or scores is None:
            raise ValueError('Provide scores and a specific model version.')
        prior = _prior_scores(keys, scores, score_model)
        history['Score'] = prior.Score
        audit['ScoreKnownAt'] = prior.KnownAt
        for name in ('Model', 'TrainingCutoff', 'Inputs', 'InputsKnownAt'):
            audit[name] = prior[name]
    if statuses is not None:
        state = _status(keys, statuses)
        valid = ~keys.AsOf.ge(state.Expires)
        history['Status'] = state.Status.where(valid)
        audit['StatusKnownAt'] = state.KnownAt.where(valid)
        audit['ValidFrom'] = state.ValidFrom.where(valid)
        audit['ValidTo'] = state.ValidTo.where(
            valid & state.ValidToKnownAt.le(keys.AsOf)
        )
    return history, audit
