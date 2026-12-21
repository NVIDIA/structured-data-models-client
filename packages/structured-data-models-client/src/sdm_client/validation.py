# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schema-only PQL validation and the structure of an accepted query."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueryColumn:
    """A schema column. A wildcard such as orders.* has name '*'."""

    table: str
    name: str


@dataclass(frozen=True)
class QueryWindow:
    """Offsets from the anchor. An unbounded start is None."""

    start: int | None
    end: int
    unit: str


@dataclass(frozen=True)
class QueryExpression:
    """A column, aggregation, predicate or literal.

    Comparisons and logical operations use ordered arguments. An aggregation's
    condition filters its input rows. Literal values are text to retain exact
    numbers, with their type in operation.
    """

    operation: str
    column: QueryColumn | None
    value: str | None
    window: QueryWindow | None
    condition: QueryExpression | None
    arguments: tuple[QueryExpression, ...]


@dataclass(frozen=True)
class QueryEntity:
    """Columns in scoring ID order and the optional FOR EACH filter."""

    columns: tuple[QueryColumn, ...]
    condition: QueryExpression | None


@dataclass(frozen=True)
class QueryValidationResult:
    """A rejected query has errors and no entity or target."""

    valid: bool
    errors: tuple[str, ...]
    entity: QueryEntity | None
    target: QueryExpression | None
