# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project native inputs using the core's metadata-only decisions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sdm_client.errors import StructuredDataError


def invalid(reason: str) -> StructuredDataError:
    return StructuredDataError(reason, code='INVALID_REQUEST')


def policy(permissions: Any, sensitivity: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field, tables in [
        ('permissions', permissions),
        ('sensitivity', sensitivity),
    ]:
        if tables is None and field == 'permissions':
            continue
        if not isinstance(tables, Mapping):
            raise invalid(f'Column {field} must map table names to columns.')
        entries = {}
        for table, rules in tables.items():
            if not isinstance(table, str) or not isinstance(rules, Mapping):
                raise invalid(
                    f'Column {field} must map table names to columns.'
                )
            columns: dict[str, Any] = {}
            for name, rule in rules.items():
                if not isinstance(name, str):
                    raise invalid('Column names must be strings.')
                if (
                    field == 'permissions'
                    and isinstance(rule, Mapping)
                    and len(rule) == 1
                ):
                    role, purpose = next(iter(rule.items()))
                    if role in ('key', 'feature') and isinstance(purpose, str):
                        columns[name] = {role: purpose}
                        continue
                choices = (
                    ('secret', 'personal')
                    if field == 'sensitivity'
                    else ('secret', 'exclude')
                )
                if not isinstance(rule, str) or rule not in choices:
                    raise invalid(f'Invalid column {field} for {table}.{name}.')
                columns[name] = rule
            entries[table] = columns
        if entries:
            result[field] = entries
    return result


def frame_projection(
    tables: Any, permissions: Any, reviewed: Any = None
) -> dict[str, Any]:
    from sdm_client._rust import direct

    tags = {
        name: frame.attrs['sdm_sensitivity']
        for name, frame in tables.items()
        if 'sdm_sensitivity' in frame.attrs
    }
    return direct._call(
        'check_direct_preparation',
        {
            'kind': 'input_columns',
            'tables': {
                name: list(frame.columns) for name, frame in tables.items()
            },
            'policy': {**policy(permissions, tags), 'reviewed': reviewed or {}},
        },
    )


def reviewed_roles(schema: Any) -> dict[str, Any]:
    return (getattr(schema, '_inference', None) or {}).get('input_roles', {})


def check_direct(context: Any, predict: Any, schema: Any, entity: str) -> None:
    frames = {'context': context, 'predict': predict}
    roles = reviewed_roles(schema).get(entity, {})
    projection = frame_projection(frames, None, dict.fromkeys(frames, roles))
    for part, blocked in projection['excluded'].items():
        if blocked is None:
            raise invalid(
                f'Cannot send the {part} table with possible secrets or no approved columns.'
            )
        columns = ', '.join(blocked)
        raise invalid(
            f'Remove unapproved columns from {part} before prediction '
            f'({columns}), or approve them with column_permissions on a '
            f'schema passed as schema=.'
        )


def project(frame: Any, removed: list[str]) -> Any:
    if not removed:
        return frame
    safe = frame.drop(columns=removed)
    if 'sdm_sensitivity' in safe.attrs:
        safe.attrs['sdm_sensitivity'] = {
            k: v
            for k, v in safe.attrs['sdm_sensitivity'].items()
            if k in safe.columns
        }
    return safe
