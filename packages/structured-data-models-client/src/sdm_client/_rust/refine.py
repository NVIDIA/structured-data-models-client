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
    from sdm_client.schema import _Links, relationships_of

    result = schema.snapshot()
    answer = edits._made(result, edit)
    object.__setattr__(
        result, 'relationships', _Links(relationships_of(answer), result)
    )
    return result


def infer(schema: Schema, links: bool) -> Schema:
    from sdm_client.schema import Schema, SourceTable, Table

    if not schema.tables:
        return schema.snapshot()
    from sdm_client._rust.inputs import reviewed_roles

    if schema.source is None:
        from sdm_client._rust.frame_schema import from_data

        candidate = from_data(
            Schema,
            {
                name: cast(Table, table).data.loc[:, list(table.columns)]
                for name, table in schema.tables.items()
            },
            reviewed=reviewed_roles(schema),
        )
    else:
        from sdm_client._rust.schema import from_source

        candidate = from_source(
            Schema,
            schema.source,
            primary_keys=None,
            time_columns=None,
            relationships=None,
            check_keys=True,
            reviewed=reviewed_roles(schema),
            columns={
                name: list(table.columns)
                for name, table in schema.tables.items()
            },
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
