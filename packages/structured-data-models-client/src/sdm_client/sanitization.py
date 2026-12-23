# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit input cleanup and facts about rows excluded during preparation."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


def replace_infinities(column: 'pd.Series') -> 'tuple[pd.Series, pd.Series]':
    """Return a cleaned floating-point column and every value replaced.

    Call before loading data or computing statistics. The second Series
    retains the original index, order and signs, including duplicate indices.
    Neither input nulls nor NaNs count as conversions.
    """
    if not pd.api.types.is_float_dtype(column.dtype):
        raise TypeError('Expected a floating-point column.')
    mask = np.isinf(column).fillna(False)
    return column.mask(mask), column[mask]


@dataclass(frozen=True)
class TableSanitizationReport:
    """Exclusive row-drop counts for one prepared input table."""

    table: str
    input_rows: int
    output_rows: int
    null_primary_key_rows: int
    duplicate_primary_key_rows: int
    null_time_rows: int

    def __post_init__(self) -> None:
        counts = (
            self.input_rows,
            self.output_rows,
            self.null_primary_key_rows,
            self.duplicate_primary_key_rows,
            self.null_time_rows,
        )
        if not isinstance(self.table, str) or any(
            type(value) is not int or value < 0 for value in counts
        ):
            raise ValueError('invalid sanitization table or count')
        if self.input_rows != sum(counts[1:]):
            raise ValueError('sanitization row counts do not balance')


@dataclass(frozen=True)
class SanitizationReport:
    """Preparation facts; unavailable never means no rows were dropped."""

    status: Literal['available', 'unavailable', 'not_applicable']
    tables: tuple[TableSanitizationReport, ...] = ()

    unavailable_tables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.unavailable_tables, str):
            raise ValueError('unavailable_tables must contain table names')
        names = tuple(self.unavailable_tables)
        if any(not isinstance(name, str) for name in names) or len(
            set(names)
        ) != len(names):
            raise ValueError(
                'unavailable_tables must contain unique table names'
            )
        if names and self.status != 'unavailable':
            raise ValueError(
                'only unavailable reports carry unavailable table names'
            )
        object.__setattr__(self, 'unavailable_tables', names)
        object.__setattr__(self, 'tables', tuple(self.tables))
        if any(
            not isinstance(table, TableSanitizationReport)
            for table in self.tables
        ):
            raise TypeError(
                'tables must contain TableSanitizationReport values'
            )
        if self.status not in ('available', 'unavailable', 'not_applicable'):
            raise ValueError('invalid sanitization report status')
        if self.status != 'available' and self.tables:
            raise ValueError('only available reports carry table counts')
