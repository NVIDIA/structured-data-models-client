# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a confirmed selection of static code and name lookups once."""

from collections.abc import Mapping, Sequence

import pandas as pd
from sdm_client import Relationship, Request, Schema


def _mapping(name, data, *, unique):
    if data.empty:
        raise ValueError(f'{name}: empty mapping.')
    text = []
    for column in data:
        values = data[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            values = values.cat.categories
        kind = pd.api.types.infer_dtype(values)
        if kind == 'string':
            text.append(column)
        elif kind != 'integer':
            raise ValueError(f'{name}: use integer or text codes and names.')
    # Repeated products can share a pair. Conflicting pairs must stay visible.
    pairs = data if unique else data.drop_duplicates()
    if pairs.isna().any().any() or any(
        pairs[col].str.strip().eq('').any() for col in text
    ):
        raise ValueError(f'{name}: missing codes or names.')
    code, label = pairs.columns
    if pairs[code].duplicated().any():
        raise ValueError(f'{name}: duplicate or conflicting codes.')
    return pairs.set_index(code)[label]


def _key_fields(key):
    return {key} if isinstance(key, str) else set(key)


def _review(tables, primary_keys, relationships, required, omit):
    """Check all links and columns before reading any mapping values."""
    keys = {t: _key_fields(key) for t, key in primary_keys.items()}
    retained = []
    incident = {name: [] for name in tables}
    for link in relationships:
        if link.source_table not in tables or link.target_table not in tables:
            raise ValueError(f'Unknown table in {link}.')
        incident[link.source_table].append(link)
        incident[link.target_table].append(link)
        if link.target_table in omit:
            continue
        retained.append(link)
        keys[link.source_table].update(_key_fields(link.source_column))
        if link.target_column is not None:
            keys[link.target_table].add(link.target_column)
        else:
            keys[link.target_table].update(link.source_column.values())
    checks = []
    for name, (local_label, label) in omit.items():
        links = incident.get(name, ())
        if name in required or len(links) != 1:
            raise ValueError(
                f'{name}: keep required, shared or unlinked tables.'
            )
        link = links[0]
        parent, code, key = (
            link.source_table,
            link.source_column,
            link.target_column,
        )
        if (
            link.target_table != name
            or not isinstance(code, str)
            or key != primary_keys[name]
            or key == label
            or local_label == code
        ):
            raise ValueError(f'{name}: require one direct code to key link.')
        cols = tables[name].columns
        fields = tables[parent].columns
        if (
            not cols.is_unique
            or set(cols) != {key, label}
            or not fields.is_unique
            or not {code, local_label}.issubset(fields)
            or keys[parent].intersection((code, local_label))
        ):
            raise ValueError(
                f'{name}: check attributes and other uses of these keys.'
            )
        checks.append((link, local_label, label))

    return retained, checks


class LookupSelection:
    """Omit only named, redundant leaves from one fixed snapshot."""

    def __init__(
        self,
        tables: Mapping[str, pd.DataFrame],
        *,
        primary_keys: Mapping[str, str | tuple[str, ...]],
        relationships: Sequence[Relationship],
        required: Sequence[str],
        omit: Mapping[str, tuple[str, str]] | None = None,
    ):
        if not required or isinstance(required, str):
            raise ValueError('List the required tables.')
        self.required = set(required)
        if set(primary_keys) != set(tables) or not self.required.issubset(
            tables
        ):
            raise ValueError(
                'Supply all required tables and their primary keys.'
            )
        omit = omit or {}
        retained, checks = _review(
            tables, primary_keys, relationships, self.required, omit
        )
        observed_pairs = {}
        self.omitted = {}
        self.categories = set()
        for link, local_label, label in checks:
            name = link.target_table
            parent, code = link.source_table, link.source_column
            lookup = _mapping(
                name, tables[name][[link.target_column, label]], unique=True
            )
            pair = parent, code, local_label
            if pair not in observed_pairs:
                observed_pairs[pair] = _mapping(
                    name, tables[parent][[code, local_label]], unique=False
                )
            observed = observed_pairs[pair]
            # Aligning signed and unsigned indexes can round codes above 2**53.
            if observed.index.dtype != lookup.index.dtype:
                raise ValueError(f'{name}: align code types before comparison.')
            if len(observed) != len(lookup) or not observed.equals(
                lookup.reindex(observed.index)
            ):
                raise ValueError(
                    f'{name}: resolve missing or conflicting mappings.'
                )
            self.categories.update([(parent, code), (parent, local_label)])
            self.omitted[name] = (
                f'Remove {link}. Keep {parent}.{code} and {parent}.{local_label} as categories.'
            )

        self.tables = {k: v for k, v in tables.items() if k not in omit}
        self.graph = dict(
            primary_keys={k: primary_keys[k] for k in self.tables},
            relationships=retained,
        )

    def apply_categories(self, schema: Schema) -> None:
        """Keep the code and its confirmed label as features."""
        for table, field in self.categories:
            schema[table][field].stype = 'categorical'

    def check_request(
        self, request: Request, *, max_tables: int | None = None
    ) -> None:
        """Check every materialized graph before sending any batch."""
        if max_tables is not None and (
            type(max_tables) is not int or max_tables < 1
        ):
            raise ValueError('Confirm a positive deployment table limit.')
        payloads = request.payloads
        if not payloads:
            raise ValueError('Materialize the query first.')
        for i, payload in enumerate(payloads, 1):
            related = payload['schema']['related_tables']
            names = set(related)
            if 'instance_table' in payload['task'].get(
                'entity_table_names', ()
            ):
                names.add('instance_table')
            if max_tables is not None and len(names) > max_tables:
                raise ValueError(
                    f'Batch {i} has {len(names)} tables, limit {max_tables}. Review the selection.'
                )
            missing = self.required.difference(names)
            unexpected = names.intersection(self.omitted)
            if missing or unexpected:
                raise ValueError(
                    f'Batch {i}: check missing or unexpected tables {sorted(missing | unexpected)}.'
                )
            for table, field in self.categories:
                fields = related.get(table, {}).get('columns', {})
                if fields.get(field, {}).get('stype') != 'categorical':
                    raise ValueError(
                        f'Batch {i}: keep {table}.{field} categorical.'
                    )
