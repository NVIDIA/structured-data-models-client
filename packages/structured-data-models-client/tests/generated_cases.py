# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated cases: schemas grown from topology settings, and queries
assembled from parts against them.

A `Topology` is a handful of settings (depth, star fan-out, snowflake,
diamond, shared parent, the kind of the first link, key types, the entity's
kind); `grow` builds tables, keys and links from it and a seed, with values
drawn to hit the edges a label is computed over: rows on a window's bounds,
null and dangling links, null values, rows no link reaches. A chain, a star,
a snowflake and a diamond are settings of it, not shapes written by hand.

`covering` picks topologies so that every pair of settings appears together
at least once; `cases` asks each of them every question. Nothing here knows
the client's answer: `generated_oracle.py` computes it from the tables and
links alone. The design is `docs/development/designs/generated-coverage.md`.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from sdm_client import Relationship

ANCHOR = pd.Timestamp('2024-03-01')
#: Days from ANCHOR the aggregated table's rows fall on: the bounds of a
#: 30-day window at ANCHOR and at a month or two before it, and either side.
OFFSETS = [-95, -90, -65, -60, -35, -30, -29, -5, 0, 1, 15, 29, 30, 31, 45, 60]
ROWS = 7
FACTS = 60
CITIES = ['Paris', 'Lyon', 'Nice', 'paris', 'Rome']


@dataclass(frozen=True)
class Topology:
    """The settings a schema is grown from.

    - `depth`: links from the aggregated table, `facts`, up to the top of
      its path, `p<depth>`.
    - `star`: dimensions hung off `facts` beside the path.
    - `snowflake`: each such dimension has a dimension of its own.
    - `diamond`: a second path of the same depth from `facts` to the top.
    - `shared`: the entity is `cards`, which points at the top, so `facts`
      reaches it only through that shared parent.
    - `first`: the first link of the path: `plain` (one key column),
      `composite` (two columns), `value` (a column that repeats in its
      parent, which is not the parent's key), or `role` (a second link from
      `facts` into the same table, named as a role).
    - `key`: `int` or `text` keys.
    - `entity`: `key` (the top's key), `value` (a plain column of the
      entity table), or `link` (the link column of the table just below
      the top, naming that link).
    - `orphan`: a table nothing links.
    """

    depth: int = 1
    star: int = 0
    snowflake: bool = False
    diamond: bool = False
    shared: bool = False
    first: str = 'plain'
    key: str = 'int'
    entity: str = 'key'
    orphan: bool = False

    def normal(self) -> Topology:
        """The same settings, where some cannot hold together, made to:
        a diamond needs two links, a snowflake a star, and a link entity
        names a link to the top (so neither a shared parent nor a value
        link at depth one, where that link is the value's)."""
        t = self
        if t.diamond and t.depth < 2:
            t = replace(t, diamond=False)
        if t.snowflake and not t.star:
            t = replace(t, snowflake=False)
        if t.entity == 'link' and (
            t.shared or (t.depth == 1 and t.first in ('value', 'composite'))
        ):
            t = replace(t, entity='key')
        if (
            t.first == 'composite'
            and t.depth == 1
            and t.entity == 'key'
            and not t.shared
        ):
            # A key of two columns is not an entity (owner, 1 Dec).
            t = replace(t, entity='value')
        if t.first == 'role' and t.diamond:
            t = replace(t, first='plain')
        return t

    @property
    def name(self) -> str:
        parts = [
            f'd{self.depth}',
            self.first,
            self.key,
            f'entity-{self.entity}',
        ]
        if self.star:
            parts.append(
                f'star{self.star}' + ('-snow' if self.snowflake else '')
            )
        if self.diamond:
            parts.append('diamond')
        if self.shared:
            parts.append('shared')
        if self.orphan:
            parts.append('orphan')
        return '_'.join(parts)


SETTINGS: dict[str, list[Any]] = {
    'depth': [1, 2, 3, 4],
    'star': [0, 1, 2],
    'snowflake': [False, True],
    'diamond': [False, True],
    'shared': [False, True],
    'first': ['plain', 'composite', 'value', 'role'],
    'key': ['int', 'text'],
    'entity': ['key', 'value', 'link'],
    'orphan': [False, True],
}

#: Named topologies always in the set.
NAMED = {
    'chain': Topology(depth=3),
    'star': Topology(depth=1, star=2),
    'snowflake': Topology(depth=2, star=2, snowflake=True),
    'diamond': Topology(depth=2, diamond=True),
}


def covering(settings: dict[str, list[Any]] = SETTINGS) -> list[Topology]:
    """Topologies in which every pair of two settings' values appears
    together at least once, chosen greedily; with the named ones."""
    names = list(settings)
    uncovered = {
        (a, va, b, vb)
        for a, b in itertools.combinations(names, 2)
        for va in settings[a]
        for vb in settings[b]
    }
    chosen: list[Topology] = list(NAMED.values())
    while uncovered:
        best, gain = None, -1
        # Each candidate starts from one uncovered pair and fills the rest
        # value by value, taking whichever covers the most pairs left.
        a, va, b, vb = min(uncovered, key=repr)
        row = {a: va, b: vb}
        for name in names:
            if name in row:
                continue
            row[name] = max(
                settings[name],
                key=lambda v: sum(
                    (n, row[n], name, v) in uncovered
                    or (name, v, n, row[n]) in uncovered
                    for n in row
                ),
            )
        best = row
        gain = sum(
            (x, best[x], y, best[y]) in uncovered
            for x, y in itertools.combinations(names, 2)
        )
        uncovered -= {
            (x, best[x], y, best[y])
            for x, y in itertools.combinations(names, 2)
        }
        if gain:
            chosen.append(Topology(**best))
    seen: dict[str, Topology] = {}
    for topology in chosen:
        normal = topology.normal()
        seen.setdefault(normal.name, normal)
    return list(seen.values())


# --- growing a schema ----------------------------------------------------------


@dataclass
class Grown:
    """A schema grown from a topology, and where its question is asked."""

    topology: Topology
    tables: dict[str, pd.DataFrame]
    keys: dict[str, Any]
    links: list[Relationship]
    entity: str
    indices: list[Any]


def _ids(kind: str, table: str, n: int) -> pd.Series:
    if kind == 'int':
        return pd.Series(range(1, n + 1), dtype='Int64')
    return pd.Series([f'{table}{i}' for i in range(1, n + 1)], dtype='string')


def _refs(
    rng: np.random.Generator, kind: str, parent: pd.Series, n: int
) -> pd.Series:
    """`n` references to `parent`'s values: never its last value, so a row
    no link reaches exists; one in eight null; one dangling."""
    pool = parent.tolist()[:-1]
    drawn: list[Any] = [pool[int(rng.integers(len(pool)))] for _ in range(n)]
    for at in range(0, n, 8):
        drawn[at] = None
    if n > 3:
        drawn[3] = 999 if kind == 'int' else 'missing'
    return pd.Series(drawn, dtype='Int64' if kind == 'int' else 'string')


def _table(
    rng: np.random.Generator, kind: str, name: str, n: int = ROWS
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f'{name}_id': _ids(kind, name, n),
            'city': pd.Series(
                [CITIES[int(rng.integers(len(CITIES)))] for _ in range(n)],
                dtype='string',
            ),
        }
    )


def grow(topology: Topology, seed: int) -> Grown:
    t = topology.normal()
    rng = np.random.default_rng(seed)
    kind = t.key
    tables: dict[str, pd.DataFrame] = {}
    keys: dict[str, Any] = {}
    links: list[Relationship] = []

    def link(child: str, parent: str, column: str | None = None) -> None:
        column = column or f'{parent}_id'
        tables[child][column] = _refs(
            rng, kind, tables[parent][f'{parent}_id'], len(tables[child])
        )
        links.append(Relationship(child, column, parent, f'{parent}_id'))

    # The path, top first, so each table's parent exists when it is linked.
    path = [f'p{level}' for level in range(1, t.depth + 1)]
    for at, name in enumerate(reversed(path)):
        tables[name] = _table(rng, kind, name, ROWS + at)
        keys[name] = f'{name}_id'
        if at:
            link(name, list(reversed(path))[at - 1])
    if t.diamond:
        branch = [f'q{level}' for level in range(1, t.depth)]
        for at, name in enumerate(reversed(branch)):
            tables[name] = _table(rng, kind, name, ROWS + at)
            keys[name] = f'{name}_id'
            link(name, path[-1] if at == 0 else list(reversed(branch))[at - 1])
    facts = pd.DataFrame(
        {
            'fid': range(FACTS),
            'amount': pd.array(
                [
                    None if i % 13 == 6 else float(rng.integers(1, 40))
                    for i in range(FACTS)
                ],
                dtype='Float64',
            ),
            'status': pd.Series(
                rng.choice(['paid', 'open', 'refunded'], FACTS), dtype='string'
            ),
            'at': [
                ANCHOR + pd.Timedelta(days=int(d))
                for d in rng.choice(OFFSETS, FACTS)
            ],
        }
    )
    tables['facts'] = facts
    keys['facts'] = 'fid'
    first = path[0]
    if t.first == 'composite':
        # `first` is keyed by its id and a part; facts link to both.
        base = tables[first]
        doubled = pd.concat(
            [base.assign(part=1), base.assign(part=2)], ignore_index=True
        )
        doubled['part'] = doubled['part'].astype('Int64')
        tables[first] = doubled
        keys[first] = [f'{first}_id', 'part']
        rows = doubled.iloc[:-1]
        picks = [int(rng.integers(len(rows))) for _ in range(FACTS)]
        facts[f'{first}_id'] = pd.Series(
            [
                None if i % 9 == 0 else rows.iloc[p][f'{first}_id']
                for i, p in enumerate(picks)
            ],
            dtype=doubled[f'{first}_id'].dtype,
        )
        facts['part'] = pd.Series(
            [
                None if i % 9 == 0 else rows.iloc[p]['part']
                for i, p in enumerate(picks)
            ],
            dtype='Int64',
        )
        # Declared by one column of the key: read as the whole key, since
        # `facts` holds both (`composite-keys.md`).
        links.append(Relationship('facts', f'{first}_id', first, f'{first}_id'))
    elif t.first == 'value':
        # `facts.city` links to `first.city`, which repeats there.
        facts['city'] = pd.Series(
            [
                None
                if i % 10 == 0
                else (CITIES + ['Oslo'])[int(rng.integers(6))]
                for i in range(FACTS)
            ],
            dtype='string',
        )
        links.append(Relationship('facts', 'city', first, 'city'))
    else:
        link('facts', first)
        if t.first == 'role':
            link('facts', first, f'ship_{first}_id')
    if t.diamond:
        link('facts', 'q1')
    for d in range(t.star):
        name = f'd{d}'
        tables[name] = _table(rng, kind, name)
        keys[name] = f'{name}_id'
        if t.snowflake:
            sub = f'd{d}s'
            tables[sub] = _table(rng, kind, sub)
            keys[sub] = f'{sub}_id'
            link(name, sub)
        link('facts', name)
    top = path[-1]
    if t.shared:
        tables['cards'] = _table(rng, kind, 'cards', ROWS + 2)
        keys['cards'] = 'cards_id'
        link('cards', top)
    if t.orphan:
        tables['notes'] = _table(rng, kind, 'notes', 3)
        keys['notes'] = 'notes_id'
    entity_table = 'cards' if t.shared else top
    if t.entity == 'value':
        entity = f'{entity_table}.city'
        indices = sorted(
            tables[entity_table]['city'].dropna().unique().tolist()
        )
    elif t.entity == 'link':
        below = path[-2] if t.depth > 1 else 'facts'
        column = (
            f'ship_{top}_id'
            if (below == 'facts' and t.first == 'role')
            else f'{top}_id'
        )
        entity = f'{below}.{column}'
        indices = tables[top][f'{top}_id'].tolist()
    else:
        entity = f'{entity_table}.{keys[entity_table]}'
        indices = tables[entity_table][keys[entity_table]].tolist()
    return Grown(t, tables, keys, links, entity, indices)


# --- questions -----------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """A target assembled from parts, and a filter on the entities."""

    aggregation: str = 'SUM'
    start: int | None = 0
    end: int = 30
    target_filter: str | None = None
    threshold: str | None = None
    entity_filter: bool = False

    def query(self, entity: str) -> str:
        column = '*' if self.aggregation == 'COUNT' else 'amount'
        inner = f'facts.{column}'
        if self.target_filter:
            inner += f' WHERE {self.target_filter}'
        start = '-INF' if self.start is None else str(self.start)
        target = f'{self.aggregation}({inner}, {start}, {self.end}, days)'
        if self.threshold:
            target += f' {self.threshold}'
        text = f'PREDICT {target} FOR EACH {entity}'
        if self.entity_filter:
            text += ' WHERE COUNT(facts.*, -INF, 0, days) > 0'
        return text

    @property
    def name(self) -> str:
        parts = [self.aggregation.lower(), f'{self.start}..{self.end}']
        if self.target_filter:
            linked = 'd0.' in self.target_filter
            parts.append('linked-filter' if linked else 'target-filter')
        if self.threshold:
            parts.append('class')
        if self.entity_filter:
            parts.append('entity-filter')
        return '-'.join(parts)


QUESTIONS = [
    Question('SUM'),
    Question('COUNT'),
    Question('AVG'),
    Question('MIN'),
    Question('MAX'),
    Question('SUM', target_filter="facts.status = 'paid'"),
    Question('COUNT', threshold='> 0'),
    Question('SUM', start=-30, end=0),
    # A filter on the table a link of the aggregated rows points at; asked
    # where `facts` has a dimension.
    Question('SUM', target_filter="d0.city = 'Paris'"),
    Question('COUNT', target_filter="d0.city = 'Paris'", threshold='> 0'),
    Question('SUM', entity_filter=True),
]


@dataclass
class Case:
    grown: Grown
    question: Question
    seed: int
    name: str = field(default='')

    @property
    def query(self) -> str:
        return self.question.query(self.grown.entity)


def cases(seeds: range = range(1)) -> Iterator[Case]:
    for topology, question, seed in itertools.product(
        covering(), QUESTIONS, seeds
    ):
        if (
            'd0.' in (question.target_filter or '')
            and not topology.normal().star
        ):
            continue
        grown = grow(topology, seed)
        yield Case(
            grown,
            question,
            seed,
            f'{grown.topology.name}-{question.name}-s{seed}',
        )
