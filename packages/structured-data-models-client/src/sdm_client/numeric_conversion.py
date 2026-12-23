# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Review a text column before using it as a float64 measure."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from itertools import islice
from types import MappingProxyType

import numpy as np
import pandas as pd

_DECIMAL = re.compile(
    r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
)


class NumericConversion:
    """Parse a text Series once, keeping the original data untouched.

    Row offsets start at zero, even for a Series with duplicate index labels.
    Empty fields and nulls stay missing. A value is rounded if its exact
    decimal value differs from the nearest finite float64, including 0.1.
    """

    def __init__(self, column: pd.Series) -> None:
        self._blank = 0
        values = np.full(len(column), np.nan)
        rejected: dict[int, str] = {}
        rounded: dict[int, str] = {}
        for row, raw in enumerate(column.to_numpy(dtype=object)):
            if not isinstance(raw, str):
                if pd.api.types.is_scalar(raw) and pd.isna(raw):
                    self._blank += 1
                    continue
                raise TypeError('Expected a text column.')
            token = raw.strip()
            if not token:
                self._blank += 1
                continue
            if not _DECIMAL.fullmatch(token):
                rejected[row] = raw
                continue
            try:
                exact = Decimal(token)
                number = float(exact)
            except InvalidOperation:
                rejected[row] = raw
                continue
            # Java BigDecimal uses a signed 32-bit scale, even for underflow.
            if not math.isfinite(number) or (
                number == 0 and abs(int(exact.as_tuple().exponent)) > 2**31 - 1
            ):
                rejected[row] = raw
                continue
            if exact != Decimal.from_float(number):
                rounded[row] = raw
            values[row] = number

        self._rejected = MappingProxyType(rejected)
        self._rounded = MappingProxyType(rounded)
        self._values = pd.Series(
            values, index=column.index.copy(), name=column.name
        )

    @property
    def rejected(self) -> Mapping[int, str]:
        """Original text by row for invalid or overflowing values."""
        return self._rejected

    @property
    def rounded(self) -> Mapping[int, str]:
        """Original text by row for values that lose precision."""
        return self._rounded

    def preview(self) -> str:
        """Show totals and up to five examples of each loss."""

        def summary(label: str, entries: Mapping[int, str]) -> str:
            examples = ', '.join(
                f'{row}={text[:80]!r}'
                for row, text in islice(entries.items(), 5)
            )
            return f'{len(entries)} {label} [{examples}]'

        exact = (
            len(self._values)
            - self._blank
            - len(self.rejected)
            - len(self.rounded)
        )
        return '\n'.join(
            [
                f'{exact} exact, {self._blank} blank',
                summary('rejected', self.rejected),
                summary('rounded', self.rounded),
            ]
        )

    def accept(
        self, *, allow_missing: bool = False, allow_rounding: bool = False
    ) -> pd.Series:
        """Return an independent float64 Series after approving any losses."""
        if not isinstance(allow_missing, bool) or not isinstance(
            allow_rounding, bool
        ):
            raise TypeError(
                'allow_missing and allow_rounding must be booleans.'
            )
        if self.rejected and not allow_missing:
            raise ValueError(
                f'{len(self.rejected)} rejected. Review rejected values before '
                'setting allow_missing=True to treat them as missing.'
            )
        if self.rounded and not allow_rounding:
            raise ValueError(
                f'{len(self.rounded)} would lose precision. Review rounded values '
                'before setting allow_rounding=True.'
            )
        return self._values.copy()
