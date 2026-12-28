# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check one snapshot of a population and its one-to-one profiles."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import pandas as pd

Keys = pd.Series | pd.DataFrame


class Coverage(NamedTuple):
    missing: int
    extra: int


def _index(name, keys, *, unique):
    fields = keys.to_frame() if isinstance(keys, pd.Series) else keys
    if not fields.columns.is_unique or not len(fields.columns):
        raise ValueError(f'{name}: provide distinct key columns.')
    if any(pd.api.types.is_object_dtype(t) for t in fields.dtypes):
        fields = fields.infer_objects()
    if fields.isna().any().any():
        raise ValueError(f'{name}: resolve missing IDs.')
    kinds = []
    for _, values in fields.items():
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.cat.categories
        # Mixing signed and unsigned keys can round large IDs through float64.
        if pd.api.types.is_integer_dtype(values.dtype):
            kinds.append(values.dtype.kind)
            continue
        kind = pd.api.types.infer_dtype(values)
        if len(fields) and kind not in ('string', 'date', 'datetime64'):
            raise ValueError(f'{name}: use text, integer or date ID columns.')
        kinds.append(kind)
    if len(fields.columns) == 1:
        index = pd.Index(fields.iloc[:, 0])
    else:
        index = pd.MultiIndex.from_frame(fields)
    if unique and not index.is_unique:
        raise ValueError(f'{name}: resolve duplicate IDs before linking.')
    return index, kinds


class Population:
    """Compare profile keys once and reuse the parent index across requests."""

    def __init__(self, ids: Keys, *, profiles: Mapping[str, Keys]):
        self._ids, self._kinds = _index('Population', ids.copy(), unique=True)
        if self._ids.empty:
            raise ValueError('Confirm a nonempty population.')
        coverage = {}
        for name, keys in profiles.items():
            positions = self._positions(name, keys, unique=True)
            extra = int((positions < 0).sum())
            matched = len(positions) - extra
            coverage[name] = Coverage(len(self._ids) - matched, extra)
        self.coverage = MappingProxyType(coverage)

    def _positions(self, name, keys, *, unique):
        index, kinds = _index(name, keys, unique=unique)
        if len(kinds) != len(self._kinds) or (
            len(index) and kinds != self._kinds
        ):
            raise ValueError(f'{name}: align the ID columns and types.')
        return self._ids.get_indexer(index)

    def indices(
        self, requested: Keys, *, replace_with: str | None = None
    ) -> list:
        """Preserve every requested occurrence, including repeats."""
        if replace_with is not None and self.coverage.get(
            replace_with
        ) != Coverage(0, 0):
            raise ValueError(
                f'{replace_with} cannot replace the confirmed population.'
            )
        positions = self._positions('requested', requested, unique=False)
        if not len(positions) or (positions < 0).any():
            raise ValueError('Check the requested IDs against the population.')
        return self._ids.take(positions).tolist()
