# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The oracle: what a generated question's answer must be, from the tables
and links alone, sharing no code with the client.

Written from `docs/development/designs/generated-coverage.md`, section 2,
and the designs it cites:

- Routes run child to parent only (`aggregation-along-a-chain.md`); where
  none reaches the entity table, through the nearest shared parent. Among
  several, the rules in order: fewest links; coverage (the product of each
  link's share of non-null rows), leaving aside a route 10 points or more
  below the best; fewest role links; first by link names.
- A row of the aggregated table reaches every row a step's columns match,
  so a link to a repeated value reaches each holder once; a null at any
  step reaches nothing.
- A row counts toward an entity once, inside `(anchor + start, anchor +
  end]`; a null time or, for an aggregation of a column, a null value is
  skipped. Empty: 0 for SUM and COUNT, no label otherwise.
- Through a shared parent, an entity whose own link to it is null or
  dangling has no label.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from sdm_client import Relationship

MOST_LINKS = 6
CLEARLY = 0.10


@dataclass(frozen=True)
class Link:
    child: str
    child_columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]

    @staticmethod
    def of(
        relationship: Relationship,
        keys: dict[str, Any],
        tables: dict[str, pd.DataFrame],
    ) -> Link:
        """A declared link; one naming a column of a key of several, from
        a table holding every column of it, is read as the whole key."""
        child, parent = relationship.source_table, relationship.target_table
        key = keys.get(parent)
        if (
            isinstance(key, list)
            and relationship.target_column in key
            and all(column in tables[child].columns for column in key)
        ):
            return Link(child, tuple(key), parent, tuple(key))
        return Link(
            child,
            (relationship.source_column,),
            parent,
            (relationship.target_column,),
        )

    @property
    def role(self) -> bool:
        return self.child_columns != self.parent_columns

    @property
    def named(self) -> str:
        return f'{self.child}.{", ".join(self.child_columns)}'


@dataclass(frozen=True)
class Route:
    """Links walked up from the aggregated table, then, through a shared
    parent, links walked down to the entity table."""

    up: tuple[Link, ...]
    down: tuple[Link, ...] = ()

    @property
    def links(self) -> tuple[Link, ...]:
        return self.up + self.down

    def __len__(self) -> int:
        return len(self.links)


def _upward(
    links: Sequence[Link], start: str, most: int
) -> list[tuple[Link, ...]]:
    """Every path of links child to parent from `start`, no table twice."""
    found: list[tuple[Link, ...]] = []

    def walk(at: str, so_far: tuple[Link, ...], seen: frozenset[str]) -> None:
        found.append(so_far)
        if len(so_far) == most:
            return
        for link in links:
            if link.child == at and link.parent not in seen:
                walk(link.parent, (*so_far, link), seen | {link.parent})

    walk(start, (), frozenset({start}))
    return found


def routes(links: Sequence[Link], fact: str, entity_table: str) -> list[Route]:
    """Every route from `fact` to `entity_table`: upward ones if any, else
    those through a shared parent, within the hop limit."""
    up = [
        Route(p)
        for p in _upward(links, fact, MOST_LINKS)
        if p and p[-1].parent == entity_table
    ]
    if fact == entity_table:
        up.append(Route(()))
    if up:
        return up
    shared = []
    from_entity = _upward(links, entity_table, MOST_LINKS)
    for target_side in _upward(links, fact, MOST_LINKS):
        if not target_side:
            continue
        parent = target_side[-1].parent
        for entity_side in from_entity:
            if entity_side and entity_side[-1].parent == parent:
                if len(target_side) + len(entity_side) <= MOST_LINKS:
                    shared.append(
                        Route(target_side, tuple(reversed(entity_side)))
                    )
    return shared


def share(tables: dict[str, pd.DataFrame], link: Link) -> float:
    frame = tables[link.child]
    if not len(frame):
        return 0.0
    held = frame[list(link.child_columns)].notna().all(axis=1)
    return float(held.sum()) / len(frame)


def choose(tables: dict[str, pd.DataFrame], found: list[Route]) -> Route:
    fewest = min(len(r) for r in found)
    left = [r for r in found if len(r) == fewest]
    if len(left) > 1:
        covered = {
            id(r): math.prod(share(tables, link) for link in r.links)
            for r in left
        }
        best = max(covered.values())
        left = [r for r in left if best - covered[id(r)] < CLEARLY]
    if len(left) > 1:
        roles = min(sum(link.role for link in r.links) for r in left)
        left = [r for r in left if sum(link.role for link in r.links) == roles]
    return min(left, key=lambda r: [link.named for link in r.links])


def _match(
    frame: pd.DataFrame, columns: tuple[str, ...], values: tuple[Any, ...]
) -> list[int]:
    if any(pd.isna(v) for v in values):
        return []
    mask = pd.Series(True, index=frame.index)
    for column, value in zip(columns, values, strict=True):
        mask &= frame[column].astype(object) == value
    return frame.index[mask.fillna(False)].tolist()


def reached(
    tables: dict[str, pd.DataFrame], route: Route, fact: str
) -> dict[int, set[int]]:
    """For each row of `fact`, the rows of the route's last table it
    reaches (indices into that table)."""
    out: dict[int, set[int]] = {}
    for row in tables[fact].index:
        at: set[int] = {row}
        table = fact
        for link in route.up:
            nxt: set[int] = set()
            for r in at:
                values = tuple(
                    tables[table].loc[r, c] for c in link.child_columns
                )
                nxt.update(
                    _match(tables[link.parent], link.parent_columns, values)
                )
            at, table = nxt, link.parent
        for link in route.down:
            nxt = set()
            for r in at:
                values = tuple(
                    tables[table].loc[r, c] for c in link.parent_columns
                )
                nxt.update(
                    _match(tables[link.child], link.child_columns, values)
                )
            at, table = nxt, link.child
        out[row] = at
    return out


@dataclass
class Answer:
    """The labels the oracle expects: for each entity, its fact rows, and
    the entities that have no label at all (a dangling shared link)."""

    members: dict[Any, set[int]]
    unlabelled: set[Any]
    route: Route


def answer(case: Any) -> Answer:
    grown = case.grown
    tables = grown.tables
    links = [Link.of(r, grown.keys, tables) for r in grown.links]
    entity_table, entity_column = grown.entity.split('.')
    named_link = None
    for link in links:
        if link.child == entity_table and link.child_columns == (
            entity_column,
        ):
            named_link = link
    if named_link is not None:
        # `FOR EACH T.c`, `c` a link: the rows it names, along that link.
        to_link = routes(links, 'facts', named_link.child)
        found = [
            Route(r.up + (named_link,), r.down) for r in to_link if not r.down
        ]
        target, column = named_link.parent, named_link.parent_columns[0]
    else:
        found = routes(links, 'facts', entity_table)
        target, column = entity_table, entity_column
    if not found:
        raise NoAnswer(f'no route from facts to {target}')
    route = choose(tables, found)
    rows = reached(tables, route, 'facts')
    entity_frame = tables[target]
    members: dict[Any, set[int]] = {}
    keyed = column == grown.keys.get(target)
    for fact_row, hits in rows.items():
        for hit in hits:
            value = entity_frame.loc[hit, column]
            if pd.isna(value):
                continue
            members.setdefault(_plain(value), set()).add(fact_row)
    unlabelled: set[Any] = set()
    # An entity row whose own way up to a shared parent breaks has no label;
    # the values of a column have none of their own to break, so a value
    # joined to no row gets 0 or no label as for one link.
    if route.down and keyed:
        # An entity row whose own way up to the shared parent is broken.
        ups = reached(tables, Route(tuple(reversed(route.down))), target)
        for row, hits in ups.items():
            if not hits:
                unlabelled.add(_plain(entity_frame.loc[row, column]))
    return Answer(members, unlabelled, route)


class NoAnswer(Exception):
    """The oracle finds no answer: the client must refuse."""


def _plain(value: Any) -> Any:
    if hasattr(value, 'item'):
        return value.item()
    return value


def label(
    case: Any, found: Answer, entity: Any, anchor: pd.Timestamp
) -> float | None:
    """The label of `entity` at `anchor`, or None where it has none."""
    question = case.question
    facts = case.grown.tables['facts']
    if entity in found.unlabelled:
        return None
    rows = facts.loc[sorted(found.members.get(entity, set()))]
    at = rows['at']
    inside = at <= anchor + pd.Timedelta(days=question.end)
    if question.start is not None:
        inside &= at > anchor + pd.Timedelta(days=question.start)
    rows = rows[inside.fillna(False)]
    if question.target_filter:
        rows = rows[kept(case, rows)]
    if question.aggregation == 'COUNT':
        value: float | None = float(len(rows))
    else:
        amounts = rows['amount'].dropna().astype(float)
        if question.aggregation == 'SUM':
            value = float(amounts.sum())
        elif amounts.empty:
            value = None
        elif question.aggregation == 'AVG':
            value = float(amounts.mean())
        elif question.aggregation == 'MIN':
            value = float(amounts.min())
        else:
            value = float(amounts.max())
    if value is not None and question.threshold:
        value = float(value > 0)
    return value


def passes_entity_filter(
    case: Any, found: Answer, entity: Any, anchor: pd.Timestamp
) -> bool:
    """`COUNT(facts.*, -INF, 0, days) > 0` at `anchor`."""
    facts = case.grown.tables['facts']
    rows = facts.loc[sorted(found.members.get(entity, set()))]
    return bool(((rows['at'] <= anchor).fillna(False)).any())


def kept(case: Any, rows: pd.DataFrame) -> pd.Series:
    """Whether each of `rows` passes the question's filter, `table.column =
    'value'`: a column of `facts`, or of a table a link of `facts` points
    at, read through that link (no row, or a null, passes nothing)."""
    left, value = case.question.target_filter.split(' = ')
    table, column = left.split('.')
    value = value.strip("'")
    if table == 'facts':
        return (rows[column] == value).fillna(False).astype(bool)
    parent = case.grown.tables[table].set_index(f'{table}_id')[column]
    held = rows[f'{table}_id'].map(
        lambda key: parent.get(key) if pd.notna(key) else None
    )
    return (held == value).fillna(False).astype(bool)
