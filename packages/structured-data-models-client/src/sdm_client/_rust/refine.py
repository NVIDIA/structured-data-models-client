# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host orchestration for explicit schema refinement; Rust owns all decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from sdm_client._rust import codec, edits, spec

if TYPE_CHECKING:
    from sdm_client.schema import Relationship, Schema


def changed(schema: Schema, edit: dict) -> Schema:
    from sdm_client.schema import Relationship, _Links

    result = schema.snapshot()
    answer = edits._made(result, edit)
    links = [
        Relationship(
            foreign['table'],
            foreign['column'],
            target['table'],
            target['column'],
        )
        for foreign, target in answer['links']
    ]
    object.__setattr__(result, 'relationships', _Links(links, result))
    return result


def infer(schema: Schema, links: bool) -> Schema:
    from sdm_client.schema import Schema, SourceTable, Table

    if not schema.tables:
        return schema.snapshot()
    if schema.source is None:
        candidate = Schema.from_data(
            {
                name: cast(Table, table).data.loc[:, list(table.columns)]
                for name, table in schema.tables.items()
            }
        )
    else:
        candidate = Schema.from_source(
            schema.source,
            tables={
                name: cast(SourceTable, table).source_name
                for name, table in schema.tables.items()
            },
        )
    return changed(
        schema,
        {
            'edit': 'infer',
            'candidate': spec.held_schema(candidate),
            'links': links,
        },
    )


def link_edit(
    schema: Schema, relationship: Relationship, remove: bool
) -> Schema:
    return changed(
        schema,
        {
            'edit': 'remove_link' if remove else 'add_link',
            'link': codec.given_link(relationship),
        },
    )
