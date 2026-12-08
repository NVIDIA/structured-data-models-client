# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small data-preparation examples. Run equivalent joins in the source for large tables."""

import pandas as pd


def duration_seconds(values: pd.Series) -> pd.Series:
    """Convert an already parsed duration into seconds without guessing units."""
    if not pd.api.types.is_timedelta64_dtype(values):
        raise ValueError(
            f'{values.name}: expected timedeltas. Parse values with an explicit '
            'format or unit first. Calendar intervals need a reference date and rule.'
        )
    return values.dt.total_seconds()
