# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""A core-built schema's edits, checked and made on the core.

An edit to a schema ``Schema.from_source`` described on the core, whose
columns hold what the source said of them (``Column._source``), (a key or
time column set or cleared, a column's meaning, a column left out, the
relationships replaced or edited as a list) reaches here from the setter
the caller's assignment ran (``Column.__setattr__``,
``_TableShape.__setattr__`` and ``Schema.__setattr__``, under the owner's
allowance of 2026-10-11,; ``SourceTable.__delitem__`` and
the relationships' list, ``_Links``), which passes it on and returns. The
core's ``edit_schema`` checks and makes it, as the reference's setters do,
over the schema as this client holds it, as plain data, and answers the schema with the edit made,
or refuses it at the assignment; this module stores the answer on the
objects and decides nothing of it.

What it does is the host's own: finding the schema an object belongs to,
writing each value the caller gave as the contract writes it, or as
``unreadable`` where no contract type holds it (a key named by a number,
a set of names, a relationship that is not one), which the core refuses;
storing the answer on the objects the caller holds, keeping the caller's
own value where the answer agrees with it (a key given as a tuple, a
meaning given as a ``Stype``); and the objects' ownership, as the
reference's setters take it. Nothing here imports the core until an edit
is made, and nothing imports the relational engine.

Raises (from each edit):
    StructuredDataError: The core's refusal, as:mod:`.errors` maps it,
        ``INVALID_REQUEST`` where the reference refuses the edit.
"""

from __future__ import annotations

import json
from typing import Any

from sdm_client._rust.codec import given as _given
from sdm_client._rust.codec import given_key as _key
from sdm_client._rust.codec import given_name_or_none as _name_or_none
from sdm_client._rust.codec import given_text as _text
from sdm_client._rust.codec import spelled as _spelled


def _schema_holding(table: Any) -> tuple[Any, str] | None:
    r"""The schema holding ``table``, and the name it holds it under: a
    schema of ``table`` alone where none holds it, and ``None`` for a table
    still being built, which holds no columns yet."""
    from sdm_client.schema import Schema, Table, _edits_on_the_core

    schema = getattr(table, '_schema', None)
    if _edits_on_the_core(schema):
        for name, held in vars(schema).get('_tables', {}).items():
            if held is table:
                return schema, name
    if not hasattr(table, 'columns'):
        return None
    # A table no schema holds is edited on its own. A temporary view owns no
    # object: the table keeps its identity and owner.
    schema = Schema.__new__(Schema)
    object.__setattr__(schema, '_tables', {table.name: table})
    object.__setattr__(schema, 'relationships', [])
    object.__setattr__(schema, '_transient_edit', True)
    if isinstance(table, Table):
        object.__setattr__(schema, '_core_origin', 'frames')
    return schema, table.name


def check_column(column: Any, stype: Any, *, validate_stype: bool) -> None:
    from sdm_client._rust import codec
    from sdm_client._rust.run import run

    run(
        {'op': 'check_column', 'input': 1},
        {
            1: codec.attachment(
                {
                    'name': column.name,
                    'dtype': getattr(column, 'dtype', None),
                    'stype': _text(stype),
                    'validate_stype': validate_stype,
                    **(
                        {'timestamp_format': column.timestamp_format}
                        if column.timestamp_format
                        else {}
                    ),
                }
            )
        },
    )


def check_schema(schema: Any) -> None:
    _made(schema, {'edit': 'check'})


def _link(link: Any) -> Any:
    from sdm_client._rust.codec import given_link
    from sdm_client.schema import Relationship

    if not isinstance(link, Relationship):
        return _spelled(link, include_type=True)
    # A Relationship is written, or refused saying how to write one, in one
    # place for every path (`codec.given_link`).
    return _given(given_link(link))


def _frame_key_counts(schema: Any, edit: dict[str, Any]) -> dict[str, Any]:
    """Observe current native values; Rust validates the edit and chooses policy."""
    from sdm_client._rust.frame_schema import key_count

    if edit['edit'] != 'primary_key':
        return {}
    table = schema.tables.get(edit['table'])
    given = edit['key']
    if table is None or not isinstance(given, dict) or 'value' not in given:
        return {}
    names = given['value']
    if not isinstance(names, list) or not names:
        return {}
    frame = table.data
    if any(not isinstance(name, str) or name not in frame for name in names):
        return {}
    return {edit['table']: key_count(frame, names)}


def _made(schema: Any, edit: dict[str, Any]) -> dict[str, Any]:
    r"""``edit`` made by the core to ``schema``, its answer stored: the
    schema the core answered."""
    from sdm_client._rust import codec, results
    from sdm_client._rust.run import run
    from sdm_client._rust.spec import held_schema

    # The schema as it stands, as plain data, as materialize sends it
    # .
    operation = {'op': 'edit_schema', 'schema': 1, 'edit': 2}
    attachments = {
        1: codec.attachment(held_schema(schema)),
        2: codec.attachment(edit),
    }
    if getattr(schema, '_core_origin', None) == 'frames':
        operation['context'] = 3
        attachments[3] = codec.attachment(
            {'kind': 'frames', 'key_counts': _frame_key_counts(schema, edit)}
        )
    finished = run(operation, attachments)
    edited = results.expect(finished.result, results.Edited)
    answer: dict[str, Any] = json.loads(finished.take(edited.schema))
    _store(schema, answer, edited.declared)
    return answer


def _store(
    schema: Any, answer: dict[str, Any], declared: tuple[str, str] | None
) -> None:
    r"""The core's answer, the schema as the host holds it from now on, on
    the objects of ``schema``: each table's key, time column and repeated
    keys, its columns left out, each column's meaning and what it meant
    before the schema joined on it, what the source said of it, and its
    data type where the source's reading of it changed (a column of exact
    numbers is read by its role); the column whose meaning the
    caller chose. A value the object holds that the answer agrees with is
    kept as the caller gave it."""
    from sdm_client._rust import codec
    from sdm_client._rust.results import SourceFacts
    from sdm_client.schema import _as_key_tuple

    # The tables and columns this schema marks are its own, as the
    # reference's setters take them before marking.
    if getattr(schema, '_transient_edit', False):
        for table in schema.tables.values():
            table._own_columns()
    else:
        schema._own_tables()
    object.__setattr__(schema, '_inference', answer.get('inference'))
    _settle_several(schema, answer)
    answered = {table['name']: table for table in answer['tables']}
    for gone in set(schema.tables) - set(answered):
        del schema._tables[gone]
    for name, table in schema.tables.items():
        given = answered[name]
        keys = tuple(given['primary_key'])
        if _as_key_tuple(table.primary_key) != keys:
            key = None if not keys else keys[0] if len(keys) == 1 else keys
            object.__setattr__(table, 'primary_key', key)
        object.__setattr__(table, 'time_column', given['time_column'])
        object.__setattr__(
            table,
            '_later_time_columns',
            tuple(given.get('later_time_columns', ())),
        )
        object.__setattr__(
            table, '_unique_columns', tuple(given.get('unique_columns', ()))
        )
        object.__setattr__(
            table, 'end_time_column', given.get('end_time_column')
        )
        repeated = given.get('duplicate_keys')
        object.__setattr__(
            table,
            'duplicate_keys',
            None if repeated is None else int(codec.decode_scalar(repeated)),
        )
        columns = {column['name']: column for column in given['columns']}
        for gone in [name for name in table.columns if name not in columns]:
            del table.columns[gone]
        for column_name, column in table.columns.items():
            said = columns[column_name]
            facts = (
                None
                if said.get('source') is None
                else SourceFacts.from_contract(said['source'])
            )
            if (
                facts is not None
                and facts != column._source
                and column.dtype != said['dtype']
            ):
                # The source's reading changed, and the type with it.
                object.__setattr__(column, 'dtype', said['dtype'])
            object.__setattr__(column, '_source', facts)
            # A meaning the column holds already, as its meaning or as what
            # it meant before the schema joined on it, is kept as the
            # object it is, as the reference's marks move it between the
            # two.
            held = (column.stype, column._stype_before_key)
            for field, value in (
                ('stype', said['stype']),
                ('_stype_before_key', said['stype_before_key']),
            ):
                kept = next(
                    (
                        each
                        for each in held
                        if each is not None
                        and value is not None
                        and each == value
                    ),
                    value,
                )
                object.__setattr__(column, field, kept)
    if declared is not None:
        chosen = schema.tables[declared[0]].columns[declared[1]]
        object.__setattr__(chosen, 'stype_declared', True)


def _settle_several(schema: Any, answer: dict[str, Any]) -> None:
    r"""The links of several columns ``schema`` lists, as the answer holds
    them: an edit of a key can find one by its names, or leave one out.
    The links of one column stay as listed."""
    from sdm_client.schema import relationships_of

    held = vars(schema).get('relationships')
    if held is None:
        return
    several = relationships_of({'inference': answer.get('inference')})
    kept = [
        link
        for link in held
        if isinstance(link.source_column, str) or link in several
    ]
    kept += [link for link in several if link not in kept]
    list.clear(held)
    list.extend(held, kept)


def column(column: Any, stype: Any) -> bool:
    r"""``column.stype = stype``, made on the core when ``column`` is a
    core-built schema's; whether it was."""
    table: Any = getattr(column, '_table', None)
    holding = None if table is None else _schema_holding(table)
    if holding is None:
        return False
    schema, name = holding
    column_name = next(
        (key for key, held in table.columns.items() if held is column), None
    )
    if column_name is None:
        return False
    _made(
        schema,
        {
            'edit': 'stype',
            'table': name,
            'column': column_name,
            'stype': _text(stype),
        },
    )
    # The meaning as the caller gave it, where the answer agrees.
    if column.stype == stype:
        object.__setattr__(column, 'stype', stype)
    if column._stype_before_key == stype:
        object.__setattr__(column, '_stype_before_key', stype)
    return True


def table(table: Any, key: str, value: Any) -> bool:
    r"""``table.primary_key = value`` or ``table.time_column = value``, made
    on the core when ``table`` is a core-built schema's; whether it was."""
    holding = _schema_holding(table)
    if holding is None:
        return False
    schema, name = holding
    if key == 'primary_key':
        written, form = _key(value, name)
        _made(schema, {'edit': 'primary_key', 'table': name, 'key': written})
        # The key as the caller gave it, which the answer names.
        object.__setattr__(table, 'primary_key', form)
        return True
    _made(
        schema,
        {'edit': key, 'table': name, 'column': _name_or_none(value)},
    )
    # The time column as the caller gave it, which the answer names: a
    # ``str`` subclass (``np.str_``) kept as given, as the reference keeps
    # it, and as the key above.
    if value is not None:
        object.__setattr__(table, key, value)
    return True


def leave_out(table: Any, column_name: Any) -> bool:
    r"""``del table[column_name]``, made on the core when ``table`` is a
    core-built schema's; whether it was."""
    holding = _schema_holding(table)
    if holding is None:
        return False
    schema, name = holding
    _made(
        schema,
        {'edit': 'leave_out', 'table': name, 'column': _text(column_name)},
    )
    return True


def relationships(schema: Any, links: Any, into: Any = None) -> None:
    r"""``schema.relationships = links``, or its list edited to ``links``
    (``into``, the list), made on the core. Each relationship the answer
    holds is the caller's own object where the caller gave one equal to
    it."""
    from sdm_client._rust.codec import given_link
    from sdm_client.schema import _Links, relationships_of

    given = list(links)
    sent = [_link(link) for link in given]
    # The core keeps a stored link of several columns the list leaves out,
    # so each one left out is removed by itself first.
    stored = {'inference': getattr(schema, '_inference', None) or {}}
    for held in relationships_of(stored):
        if held not in given:
            _made(schema, {'edit': 'remove_link', 'link': given_link(held)})
    answer = _made(schema, {'edit': 'relationships', 'links': sent})
    settled = [
        next((link for link in given if link == made), made)
        for made in relationships_of(answer)
    ]
    if into is None:
        object.__setattr__(schema, 'relationships', _Links(settled, schema))
    else:
        list.clear(into)
        list.extend(into, settled)
