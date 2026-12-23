# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small data-preparation examples. Run equivalent joins in the source for large tables."""

from collections.abc import Iterator

import numpy as np
import pandas as pd


def duration_seconds(values: pd.Series) -> pd.Series:
    """Convert an already parsed duration into seconds without guessing units."""
    if not pd.api.types.is_timedelta64_dtype(values):
        raise ValueError(
            f'{values.name}: expected timedeltas. Parse values with an explicit '
            'format or unit first. Calendar intervals need a reference date and rule.'
        )
    # Divide signed ticks directly so equal and opposite corrections cancel.
    return values / np.timedelta64(1, 's')


def examples_by_cutoff(
    answers: pd.DataFrame,
    scoring: pd.DataFrame,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield completed training answers and scoring rows for each prediction date.

    Supply the actual end and publication time of each future outcome.
    Each date uses the latest version of an answer published by then.
    The scoring index returned here is its position in the original request.
    """
    keys = ['ENTITY', 'ANCHOR_TIMESTAMP']
    dates = ['WINDOW_END', 'KNOWN_AT']
    labels = [*keys, 'TARGET']
    for table, columns in [(answers, [*labels, *dates]), (scoring, keys)]:
        if not table.columns.is_unique:
            raise ValueError('Example columns must be unique.')
        for name in columns:
            if name not in table:
                raise ValueError(f'Missing required column {name}.')
    train = answers[[*labels, *dates]].reset_index(drop=True)
    predict = scoring[keys].reset_index(drop=True)
    if predict.empty or predict.isna().any().any():
        raise ValueError(
            'Supply an ENTITY and ANCHOR_TIMESTAMP for each prediction.'
        )
    train = train.dropna(subset=[*keys, 'KNOWN_AT'])
    if train.TARGET.isna().all():
        raise ValueError('No complete training answers with known dates.')
    for table, times in [
        (train, ['ANCHOR_TIMESTAMP', *dates]),
        (predict, ['ANCHOR_TIMESTAMP']),
    ]:
        for name in times:
            if not pd.api.types.is_datetime64_any_dtype(table[name]):
                raise ValueError(f'{name}: provide parsed timestamps.')
            table[name] = (
                pd.to_datetime(table[name], utc=True)
                .dt.tz_localize(None)
                .astype('datetime64[ns]')
            )
    kind = pd.api.types.infer_dtype(train.ENTITY)
    if kind not in ('integer', 'string') or kind != pd.api.types.infer_dtype(
        predict.ENTITY
    ):
        raise ValueError('Use matching integer or string ENTITY values.')

    # Hold out every scored pair before splitting by date or batch.
    held_out = pd.MultiIndex.from_frame(predict)
    completed = train.ANCHOR_TIMESTAMP.lt(
        train.WINDOW_END
    ) & train.WINDOW_END.le(train.KNOWN_AT)
    withdrawn = train.TARGET.isna() & train.ANCHOR_TIMESTAMP.lt(train.KNOWN_AT)
    eligible = train.loc[
        ~pd.MultiIndex.from_frame(train[keys]).isin(held_out)
        & (completed | withdrawn)
    ].sort_values('KNOWN_AT')
    if eligible.duplicated([*keys, 'KNOWN_AT']).any():
        raise ValueError(
            'Supply one answer per ENTITY, ANCHOR_TIMESTAMP and KNOWN_AT.'
        )

    # A withdrawal can leave a later cutoff empty. Check all dates before yielding.
    cutoffs = predict.ANCHOR_TIMESTAMP.unique()
    stops = eligible.KNOWN_AT.searchsorted(cutoffs, side='right')
    active = eligible.TARGET.notna().astype('int64')
    previous = active.groupby(
        [eligible[key] for key in keys], sort=False
    ).shift(fill_value=0)
    counts = np.cumsum(np.r_[0, (active - previous).to_numpy()])
    if (empty := counts[stops] == 0).any():
        raise ValueError(
            f'No completed training answers were known by {cutoffs[empty].min()}.'
        )

    for stop, (_, rows) in zip(
        stops, predict.groupby('ANCHOR_TIMESTAMP', sort=False), strict=True
    ):
        known = eligible.iloc[:stop][labels].drop_duplicates(keys, keep='last')
        yield known.dropna().sort_index(), rows
