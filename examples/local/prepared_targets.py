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
    train = train.dropna(subset=[*keys, *dates])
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
    eligible = train.loc[
        ~pd.MultiIndex.from_frame(train[keys]).isin(held_out)
        & train.ANCHOR_TIMESTAMP.lt(train.WINDOW_END)
        & train.WINDOW_END.le(train.KNOWN_AT)
    ].sort_values('KNOWN_AT')
    if eligible.duplicated([*keys, 'KNOWN_AT']).any():
        raise ValueError(
            'Supply one answer per ENTITY, ANCHOR_TIMESTAMP and KNOWN_AT.'
        )

    def known_by(cutoff):
        rows = eligible.loc[eligible.KNOWN_AT.le(cutoff), labels]
        # Drop missing targets last so a withdrawn answer stays withdrawn.
        rows = rows.drop_duplicates(keys, keep='last').dropna().sort_index()
        if rows.empty:
            raise ValueError(
                f'No completed training answers were known by {cutoff}.'
            )
        return rows

    known_by(predict.ANCHOR_TIMESTAMP.min())
    for cutoff, rows in predict.groupby('ANCHOR_TIMESTAMP', sort=False):
        yield known_by(cutoff), rows
