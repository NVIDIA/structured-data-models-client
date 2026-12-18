# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relational endpoint diagnostics and request metadata helpers."""

from __future__ import annotations

import dataclasses
import re
import uuid
from collections.abc import Iterator, Mapping
from typing import Any

from sdm_client.base import ModelSpec
from sdm_client.errors import (
    NimRequestError,
    StructuredDataError,
)
from sdm_client.models import (
    KUMO_RELATIONAL,
)

# What to ask for when the caller named nothing, by task kind. Asking for
# everything would make a regression request carry probabilities it cannot
# have, which the endpoint rejects.
_DEFAULT_OUTPUTS = {
    'classification': ('prediction', 'probabilities'),
    'binary_classification': ('prediction', 'probabilities'),
    'multiclass_classification': ('prediction', 'probabilities'),
    'regression': ('prediction',),
    'forecasting': ('prediction',),
    'temporal_link_prediction': ('rankings',),
}

_SESSION_PINNED = ('model', 'task', 'schema', 'context')
#: Which halves of a request a call puts on the wire. Every judgement made
#: before sending asks only about a half that travels.

_SESSION_SCORING = ('predict', 'output', 'inference', 'metadata')


def _request_id() -> str:
    return f'sdm-{uuid.uuid4().hex[:12]}'


def _keys_the_caller_set(requested: Any) -> set[str]:
    r"""The inference-config keys that were asked for rather than defaulted.

    The engine takes ``InferenceConfig | dict | None`` and this client
    publishes nothing narrower, so a caller may hand over the dataclass. It is
    not iterable, and reading it as a set of keys destroyed a request whose
    payload was already gathered and correct.

    A dataclass carries every field whether or not it was set, so only the
    ones differing from their default are a request for anything. Counting the
    rest would refuse a bare ``RegressionInferenceConfig()``, which asks for
    exactly what passing no config at all asks for.
    """
    if isinstance(requested, Mapping):
        return set(requested)
    if dataclasses.is_dataclass(requested) and not isinstance(requested, type):
        return {
            field.name
            for field in dataclasses.fields(requested)
            if getattr(requested, field.name) != _default_of(field)
        }
    return set()


def _default_of(field: dataclasses.Field) -> Any:
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    return field.default


class RelationalAdapter:
    r"""Shapes and reads ``kumo-relational`` requests."""

    spec: ModelSpec = KUMO_RELATIONAL

    def explain_error(
        self, error: Exception, payload: dict[str, Any]
    ) -> Exception:
        r"""Name the columns behind a semantic-type or cardinality refusal,
        and say what a request refused for its size held.

        A request refused as too large (``413``) gets only the service's
        sentence, after the whole body was sent. :class:`_TooLarge` adds
        how large it was, what it held, and what makes a request smaller.

        ``semantic type 'text' is unsupported`` is true and unactionable:
        ``Schema.from_data`` marks any string column with more than 64 distinct
        values as ``text``, so a real dataset acquires them in bulk and the
        endpoint names none of them. The payload it just refused does.

        The other wording, ``categorical cardinality 13812 exceeds limit
        10000``, gives a number and a limit. :class:`_Cardinality` names the
        keys and features behind it, and what can be done about each.

        A different complaint needs a different remedy. Where the columns are
        already categorical, telling their owner to make them categorical
        would be advice that changes nothing.
        """
        if (
            getattr(error, 'status_code', None) == 413
            or getattr(error, 'code', None) == 'PAYLOAD_TOO_LARGE'
        ):
            sent = getattr(error, '_request_bytes', None)
            return _reworded(
                error,
                _TooLarge(payload, sent).message(
                    getattr(error, 'message', error)
                ),
            )
        said = str(error)
        named = _UNSUPPORTED_STYPE.search(said)
        if named is None:
            counted = _TOO_MANY_LABELS.search(said)
            if counted is None:
                return error
            message = _Cardinality(payload, int(counted.group(2))).message(
                getattr(error, 'message', error)
            )
            return error if message is None else _reworded(error, message)
        columns = _columns_with_stype(payload, named.group(1))
        if not columns:
            return error
        # The payload does not carry the entity table's real name,
        # `instance_table` is what the wire calls it. Thus, an example naming
        # it would render a line the caller cannot run. Prefer a related
        # table, whose name did survive, and fall back to naming no table at
        # all rather than a made-up one.
        named = next(
            (c for c in columns if not c.startswith('instance_table.')), None
        )
        if named is not None:
            table, _, column = named.partition('.')
            suggestion = f"schema[{table!r}][{column!r}].stype = 'categorical'"
        else:
            _, _, column = columns[0].partition('.')
            suggestion = (
                f"schema[<the entity table>][{column!r}].stype = 'categorical'"
            )
        message = (
            f'{getattr(error, "message", error)}. In this request that is '
            f'{", ".join(columns)}. Set a supported type on each, e.g. '
            f'{suggestion}'
        )
        return _reworded(error, message)

    def close(self) -> None:
        r"""Nothing to release: gathering happens in the query, which owns
        whatever it opened, and sending goes through the client's transport."""


_UNSUPPORTED_STYPE = re.compile(r"semantic type '([^']+)' is unsupported")

#: The other wording, from the deployment that counts rather than names.
_TOO_MANY_LABELS = re.compile(
    r'cardinality (\d+) exceeds limit (\d+)', re.IGNORECASE
)


def _reworded(error: Exception, message: str) -> Exception:
    r"""The same refusal, saying more."""
    if isinstance(error, NimRequestError):
        return NimRequestError(
            error.status_code,
            code=error.code,
            message=message,
            details=error.details,
        )
    rebuilt = StructuredDataError(
        message,
        code=getattr(error, 'code', None),
        details=getattr(error, 'details', None),
    )
    status = getattr(error, 'status_code', None)
    if status is not None:
        # `fit()` reads this to decide whether an endpoint simply does not
        # serve sessions; losing it turns a clean fallback into a failure.
        rebuilt.status_code = status
    return rebuilt


def _columns_with_stype(payload: Mapping[str, Any], stype: str) -> list[str]:
    r"""Every ``table.column`` in the payload declared as ``stype``.

    The endpoint refuses an unsupported semantic type without saying which
    column carries it, and a real dataset acquires them in bulk. Northwind
    produces fifteen. The payload that was just refused knows.

    A relational schema is ``instance_table`` plus ``related_tables``, so both
    shapes are walked; the instance table's own name is not in the payload, and
    ``instance_table`` is what the wire calls it.
    """
    found = []
    schema = payload.get('schema') or {}
    tables = {'instance_table': schema.get('instance_table') or {}}
    tables.update(schema.get('related_tables') or {})
    for table_name, table in tables.items():
        if not isinstance(table, Mapping):
            continue
        for column_name, spec in (table.get('columns') or {}).items():
            if isinstance(spec, Mapping) and spec.get('stype') == stype:
                found.append(f'{table_name}.{column_name}')
    return sorted(found)


#: The dtypes a request's schema gives a column of strings. The service
#: counts the distinct values of these columns alone, each item of a list.
_STRINGS = frozenset({'string', 'stringlist'})
#: The prefix of every name this client makes for itself.
_HIDDEN = '__kumo_'
#: The prefix of a key of several columns folded into one.
_FOLDED = '__kumo_key_'
#: What a request does about a key holding too many values.
_FEWER_KEYS = (
    'ask for fewer entities per call (rows_per_call), fewer context '
    'examples (num_context_samples) or fewer hops (num_hops)'
)


@dataclasses.dataclass(frozen=True)
class _Crowded:
    r"""A key or feature of a request holding more distinct strings than
    the service's limit. Its table and column are as the caller wrote
    them; a key's column is none where it cannot be shown."""

    table: str
    column: str | None
    count: int
    key: bool

    def said(self) -> str:
        r"""The column and its count, as a sentence names them."""
        if not self.key:
            return (
                f'the feature {self.table}.{self.column} holds '
                f'{self.count:,} distinct values'
            )
        shown = f', {self.column},' if self.column else ''
        return (
            f'the key of {self.table}{shown} holds {self.count:,} distinct '
            'values'
        )


class _Cardinality:
    r"""The keys and features of a refused request that hold more distinct
    strings than the service's limit, and what to do about each.

    The service counts the distinct values of each column of strings, an
    item of a list each. A timestamp travels as text but is no column of
    strings, so it is not counted, and neither is a number. Only a table's
    key and its features are named. A key cannot be left out of a request;
    a feature can.
    """

    def __init__(self, payload: Mapping[str, Any], limit: int) -> None:
        self._payload = payload
        self._limit = limit

    def message(self, service: object) -> str | None:
        r"""``service``'s sentence, then the columns over the limit and the
        remedy for each kind; none where no key or feature is over it."""
        crowded = self.crowded()
        if not crowded:
            return None
        said = str(service)
        sentences = [
            said + ('' if said.endswith('.') else '.'),
            f'In this request, {_listed([c.said() for c in crowded])}.',
        ]
        keys = sorted({c.table for c in crowded if c.key})
        if keys:
            sentences.append(
                f'The request holds more than {self._limit:,} distinct keys '
                f'of {_listed(keys)}, and a key cannot be left out: '
                f'{_FEWER_KEYS}.'
            )
        features: dict[str, list[str]] = {}
        for column in crowded:
            if not column.key and column.column is not None:
                features.setdefault(column.table, []).append(column.column)
        if features:
            them = 'it' if sum(map(len, features.values())) == 1 else 'them'
            sentences.append(
                f'Leave {them} out with materialize(..., '
                f'exclude_cols_dict={features!r}), or replace {them} with '
                'something coarser.'
            )
        return ' '.join(sentences)

    def crowded(self) -> list[_Crowded]:
        r"""Each key or feature holding more distinct strings than the limit,
        most first. A table sent in both halves counts in the half where it
        holds more."""
        declared = self._declared()
        counts: dict[tuple[str, str], int] = {}
        for half in ('context', 'predict'):
            for wire, table in self._sent(half):
                if wire not in declared:
                    continue
                columns, rows = table.get('columns'), table.get('rows')
                if not isinstance(columns, list) or not isinstance(rows, list):
                    continue
                for at, column in enumerate(columns):
                    if column not in declared[wire][1]:
                        continue
                    distinct: set[str] = set()
                    for row in rows:
                        if isinstance(row, list) and at < len(row):
                            distinct.update(_strings(row[at]))
                    if len(distinct) > self._limit:
                        held = counts.get((wire, column), 0)
                        counts[(wire, column)] = max(held, len(distinct))
        found = []
        for (wire, column), count in counts.items():
            table, kinds = declared[wire]
            shown = _shown(column)
            if shown is None and not kinds[column]:
                continue
            found.append(_Crowded(table, shown, count, kinds[column]))
        return sorted(found, key=lambda c: c.count, reverse=True)

    def _declared(self) -> dict[str, tuple[str, dict[str, bool]]]:
        r"""Each table the request's schema declares, by its name on the
        wire: its name as the caller knows it, and its columns of strings
        that are its key or a feature, each as whether it is the key. The
        examples' table is named as the entity table, its label left out."""
        schema = self._payload.get('schema')
        if not isinstance(schema, Mapping):
            return {}
        tables: dict[str, Any] = {
            'instance_table': schema.get('instance_table')
        }
        related = schema.get('related_tables')
        if isinstance(related, Mapping):
            tables.update(related)
        task = self._payload.get('task')
        task = task if isinstance(task, Mapping) else {}
        entity = task.get('entity_table_names')
        target = task.get('target')
        label = (
            target.get('column_name') if isinstance(target, Mapping) else None
        )
        declared = {}
        for wire, spec in tables.items():
            if wire == 'instance_table':
                name = (
                    str(entity[0])
                    if isinstance(entity, list) and entity
                    else None
                )
            else:
                name = _shown(wire)
            if name is None or not isinstance(spec, Mapping):
                continue
            key = spec.get('primary_key')
            keys = {key} if isinstance(key, str) else set(key or ())
            kinds = {}
            for column, facts in (spec.get('columns') or {}).items():
                if not isinstance(facts, Mapping):
                    continue
                if (
                    facts.get('dtype') not in _STRINGS
                    or column == 'instance_id'
                ):
                    continue
                if column in keys:
                    kinds[column] = True
                elif facts.get('stype') not in (
                    None,
                    'ID',
                    'timestamp',
                ) and not (wire == 'instance_table' and column == label):
                    kinds[column] = False
            declared[wire] = (name, kinds)
        return declared

    def _sent(self, half: str) -> Iterator[tuple[str, Mapping[str, Any]]]:
        r"""Each table of the request's ``half``, by its name on the wire."""
        section = self._payload.get(half)
        if not isinstance(section, Mapping):
            return
        tables: dict[str, Any] = {
            'instance_table': section.get('instance_table')
        }
        related = section.get('related_tables')
        if isinstance(related, Mapping):
            tables.update(related)
        for wire, table in tables.items():
            if isinstance(table, Mapping):
                yield wire, table


class _TooLarge:
    r"""What a request the service refused for its size held, and what makes
    a request smaller.

    Each fact is the request's own: the size of the body sent, where the
    transport that sent it recorded it; its entities and context examples;
    and its largest tables by rows, both halves counted. The service's limit
    is not read: its own sentence says it.
    """

    #: How many of the largest tables a message names.
    SHOWN = 3
    #: The name the tables the client makes for a group go by.
    GROUP_TABLES = "the group's own tables"

    def __init__(self, payload: Mapping[str, Any], sent: int | None) -> None:
        self._payload = payload
        self._sent = sent

    def message(self, service: object) -> str:
        r"""``service``'s sentence, then what the request held and the
        options that make a request smaller."""
        said = str(service)
        sentences = [said + ('' if said.endswith('.') else '.')]
        if self._sent is not None:
            sentences.append(
                f'This request was {self._sent / 1_000_000:.1f} MB.'
            )
        held = [
            _counted(count, one, many)
            for half, one, many in (
                ('predict', 'entity', 'entities'),
                ('context', 'context example', 'context examples'),
            )
            if (count := self._examples(half)) is not None
        ]
        if held:
            sentences.append(f'It held {_listed(held)}.')
        largest = self._largest()
        if largest:
            tables = 'table was' if len(largest) == 1 else 'tables were'
            named = [
                f'{name} ({_counted(rows, "row", "rows")})'
                for name, rows in largest
            ]
            sentences.append(f'Its largest {tables} {_listed(named)}.')
        sentences.append(
            'Ask for fewer entities per call (rows_per_call), fewer context '
            'examples (num_context_samples), fewer hops (num_hops) or fewer '
            'rows per hop (num_neighbors).'
        )
        return ' '.join(sentences)

    def _examples(self, half: str) -> int | None:
        r"""How many examples the request's ``half`` holds; none where it
        sends no such half."""
        section = self._payload.get(half)
        table = (
            section.get('instance_table')
            if isinstance(section, Mapping)
            else None
        )
        rows = table.get('rows') if isinstance(table, Mapping) else None
        return len(rows) if isinstance(rows, list) else None

    def _largest(self) -> list[tuple[str, int]]:
        r"""The request's largest tables by their rows in both halves, as the
        caller names them: the tables the client makes for a group as one,
        by :data:`GROUP_TABLES`."""
        rows: dict[str, int] = {}
        for half in ('context', 'predict'):
            section = self._payload.get(half)
            related = (
                section.get('related_tables')
                if isinstance(section, Mapping)
                else None
            )
            if not isinstance(related, Mapping):
                continue
            for wire, table in related.items():
                held = table.get('rows') if isinstance(table, Mapping) else None
                if not isinstance(held, list):
                    continue
                name = _shown(wire) or self.GROUP_TABLES
                rows[name] = rows.get(name, 0) + len(held)
        ranked = sorted(rows.items(), key=lambda item: item[1], reverse=True)
        return ranked[: self.SHOWN]


def _counted(count: int, one: str, many: str) -> str:
    r"""``count`` of a thing, its name singular for one: ``1 row``,
    ``1,200 rows``."""
    return f'{count:,} {one if count == 1 else many}'


def _shown(name: str) -> str | None:
    r"""``name`` as the caller wrote it: a key of several columns folded
    into one as ``(a, b)``, a key folded alone as its column. None for any
    other name this client makes, which a message never shows."""
    if name.startswith(_FOLDED):
        parts = []
        for part in name[len(_FOLDED) :].split('_'):
            text = _unhexed(part)
            if text is None:
                return None
            parts.append(text)
        return parts[0] if len(parts) == 1 else f'({", ".join(parts)})'
    if name.startswith((_HIDDEN, '\x1f')):
        return None
    return name


def _unhexed(part: str) -> str | None:
    r"""The text whose UTF-8 ``part`` writes in hexadecimal, two digits a
    byte; none for any other."""
    if not part or len(part) % 2:
        return None
    try:
        return bytes.fromhex(part).decode('utf-8')
    except ValueError:
        return None


def _listed(items: list[str]) -> str:
    r"""``items`` as a sentence lists them: ``a``, ``a and b``, ``a, b and
    c``."""
    if len(items) < 2:
        return ''.join(items)
    return f'{", ".join(items[:-1])} and {items[-1]}'


def _strings(cell: Any) -> tuple[str, ...]:
    r"""The strings a cell adds to its column's count: the cell, or each
    string of a list (a text or multicategorical cell)."""
    if isinstance(cell, str):
        return (cell,)
    if isinstance(cell, (list, tuple)):
        return tuple(value for value in cell if isinstance(value, str))
    return ()
