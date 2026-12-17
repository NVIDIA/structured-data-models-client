# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated cases: schemas grown from topology settings, queries
assembled from parts against them, and the source each is read from.

A `Topology` is a handful of settings (depth, star fan-out, snowflake,
diamond, how the entity is reached, a hub, a self-link, the kind of the
first link, key types, the entity's kind, the time column's kind); `grow`
builds tables, keys and links from it, a `Question` and a seed, with
values drawn to hit the edges a label is computed over: rows on a
window's bounds, null and dangling links, null values, rows no link
reaches. A chain, a star, a snowflake, a diamond, a bridge (with a key
of its own or none) and a hub are settings of it, not shapes written by hand.

A `Question` is a target (an aggregation, a class, a static column, a
ranking, a past window), the column it reads (its data type, its semantic
type, whether it holds nulls), a window and a filter. An aggregation
writes the route its topology implies, joined by `->`, unless one foreign
key of the aggregated table into the entity's key needs no path. A column
of another table is written after its path where no one link reaches its
table.

`covering` picks rows of every setting, schema, question and source
alike, so that every pair of two settings' values appears together at
least once: a pairwise covering set, not the cross product. Nothing here
knows the client's answer: `generated_oracle.py` computes it from the
tables and links alone. The design is
`docs/development/designs/generated-coverage.md`.
"""

from __future__ import annotations

import itertools
import os
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from sdm_client import Relationship

ANCHOR = pd.Timestamp('2024-03-01')
#: Days from ANCHOR the aggregated table's rows fall on: the bounds of the
#: windows asked at ANCHOR and at a month or two before it, and either
#: side.
OFFSETS = [-95, -90, -65, -60, -35, -30, -29, -5, 0, 1, 10, 15, 29, 30, 31, 40]
ROWS = 7
FACTS = 60
CITIES = ['Paris', 'Lyon', 'Nice', 'paris', 'Rome']
COLOURS = ['red', 'green', 'blue', 'Red']
#: Settings of the run beyond the covering set: more seeds, each a
#: covering set of its own data (nightly).
SEEDS = range(int(os.environ.get('SDM_GENERATED_SEEDS', '1')))


@dataclass(frozen=True)
class Topology:
    """The settings a schema is grown from.

    - `depth`: links from the aggregated table, `facts`, up to the top of
      its path, `p<depth>`.
    - `star`: dimensions `d<i>` hung off `facts` beside the path.
    - `snowflake`: each such dimension has a dimension of its own.
    - `diamond`: a second path of the same depth from `facts` to the top.
    - `reach`: how `facts` reaches the entity's table:
      `up` (the entity is the top of the path), `shared` (`cards`, which
      points at the top: one turn, up then down), `bridge` (`promos`,
      many-to-many through `facts_promos`: down then up),
      `keyless-bridge` (the same, `facts_promos` with no key: a route
      joins it by its links alone, each pair once; named rows only, on
      every source, so the covering set is unchanged), `down`
      (`returns`, a child of `facts`), `two-turn` (`brands`, through
      `listings`, which points at the top and at `brands`: up, down, up),
      `bridge-child` (`promo_notes`, a child of `promos` beside the
      bridge: down, up, down).
    - `hub`: `countries`, a parent of three rows, of the top of the path
      and of the entity's table: a shared parent nearly everything points
      at, so a route through it is always there to be refused.
    - `self_link`: `p1.prev_p1_id` points at `p1` itself.
    - `first`: the first link of the path: `plain` (one key column),
      `composite` (two columns), `value` (a column that repeats in its
      parent, which is not the parent's key), or `role` (a second link from
      `facts` into the same table, named as a role: two links into one
      parent).
    - `key`: `int`, `text` or `uuid` (uuid-like text) keys.
    - `entity`: `key` (the entity table's key), `value` (a plain column of
      it), `link` (its key, the route written from the link into it from
      the table before it on the route), or `composite` (one column of a
      key of two).
    - `time`: the aggregated table's time column: a `timestamp`, a `date`,
      a `yyyymmdd` integer, `text`, or `linked` (none: `facts` points at a
      table of dates, and a window over `facts` names that date with `ON
      facts.date_id -> dates.date_id -> dates.date`).
    - `orphan`: a table nothing links.
    """

    depth: int = 1
    star: int = 0
    snowflake: bool = False
    diamond: bool = False
    reach: str = 'up'
    hub: bool = False
    self_link: bool = False
    first: str = 'plain'
    key: str = 'int'
    entity: str = 'key'
    time: str = 'timestamp'
    orphan: bool = False

    def normal(self, question: Question | None = None) -> Topology:
        """The same settings, where some cannot hold together, made to.

        A diamond needs two links, a snowflake a star; a link entity names
        a link into the entity's table, which `shared` and `down` have
        none of; a key of two columns is the top of a one-link path; a
        question reading a dimension needs one."""
        t = self
        if t.diamond and t.depth < 2:
            t = replace(t, diamond=False)
        if question is not None and question.needs_dimension and not t.star:
            t = replace(t, star=1)
        if t.snowflake and not t.star:
            t = replace(t, snowflake=False)
        if t.first == 'role' and t.diamond:
            t = replace(t, first='plain')
        if question is not None:
            t = question.shaped(t)
        if question is not None and question.target == 'static':
            # A static column is the entity table's own, asked of its rows
            # by their key.
            t = replace(t, entity='key')
            if t.reach == 'up' and t.depth == 1 and t.first == 'composite':
                t = replace(t, first='plain')
        if t.entity == 'link' and (
            t.reach in ('shared', 'down', 'bridge-child')
            or (
                t.reach == 'up'
                and t.depth == 1
                and t.first in ('value', 'composite')
            )
        ):
            t = replace(t, entity='key')
        if (
            t.entity == 'key'
            and t.reach == 'up'
            and t.depth == 1
            and t.first == 'composite'
        ):
            t = replace(t, entity='composite')
        if t.entity == 'composite':
            # `FOR EACH p1.p1_id`, one column of `p1`'s key of two: the
            # values of that column.
            t = replace(
                t, reach='up', depth=1, first='composite', diamond=False
            )
        return t

    @property
    def name(self) -> str:
        parts = [
            f'd{self.depth}',
            self.reach,
            self.first,
            self.key,
            f'entity-{self.entity}',
            f'time-{self.time}',
        ]
        if self.star:
            parts.append(
                f'star{self.star}' + ('-snow' if self.snowflake else '')
            )
        for flag in ('diamond', 'hub', 'self_link', 'orphan'):
            if getattr(self, flag):
                parts.append(flag.replace('_', '-'))
        return '_'.join(parts)


@dataclass(frozen=True)
class Question:
    """A target assembled from parts, and a filter.

    - `target`: an aggregation (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`,
      `COUNT_DISTINCT`, `FIRST`, `LAST`), `binary` (an aggregation over a
      threshold), `static` (the entity table's own column, no window: a
      regression or a class by its semantic type), `linked-static` (a
      column of a dimension of `facts`, read where the entity reaches it
      by links up alone), `parent-static` (a column of `countries`, the
      entity's parent), `rank` (`LIST_DISTINCT` of a link, `RANK TOP 2`,
      with candidates), `rank-linked` (the same of a column of `d0`, a
      table with no time, ranked over the rows of `facts`: its window
      names the facts' date with `ON`), or `past` (a window ending at the
      prediction time).
    - `dtype`: the data type of the column read, `value`: `int`,
      `float`, `decimal`, `bool`, `text`, `timestamp`.
    - `stype`: its semantic type, as declared on the schema.
    - `nulls`: whether it holds nulls.
    - `window`: the window, in days.
    - `filter`: inside the aggregation, on a column of `facts` of a kind
      (`number`, `text`, `bool`, `time`, `key`), on a dimension's column
      (`linked-text`, `linked-number`), on a column two links up
      (`linked-deep`, `d0s.city`), on the parent `facts` reaches by two
      links (`linked-role`, `p1.city`), on a column of the bridge `facts`
      is linked down to (`linked-down`); or `entity`, a filter on the
      entities over a window, or `entity-linked`, one on a column of
      `facts`, read on the entity's row; or `none`.
    """

    target: str = 'SUM'
    dtype: str = 'float'
    stype: str = 'numerical'
    nulls: bool = True
    window: tuple[int, int] = (0, 30)
    filter: str = 'none'

    def normal(self, topology: Topology) -> Question:
        """The same question, where a part names a column the schema
        does not have, made to: a time read through a link leaves `facts`
        no time column of its own to filter on."""
        if self.filter == 'time' and topology.time == 'linked':
            return replace(self, filter='key')
        return self

    def shaped(self, topology: Topology) -> Topology:
        """`topology` made to hold the tables a part of the question
        names: a dimension of a dimension, two links into one parent, a
        bridge, a hub; an entity of keys where a column is read on the
        entity's own row."""
        t = topology
        if self.filter == 'linked-deep' or self.target == 'rank-linked':
            t = replace(t, star=max(t.star, 1), snowflake=True)
        if self.filter == 'linked-role':
            t = replace(t, first='role', diamond=False)
        if self.filter == 'linked-down':
            t = replace(t, reach='bridge')
        if self.target == 'parent-static':
            t = replace(t, hub=True)
        if self.target == 'parent-static' or self.filter == 'entity-linked':
            t = replace(t, entity='key')
        return t

    @property
    def needs_dimension(self) -> bool:
        return self.target in (
            'rank',
            'rank-linked',
            'linked-static',
        ) or self.filter in (
            'linked-text',
            'linked-number',
            'linked-deep',
        )

    @property
    def static(self) -> bool:
        """A column read on the entity's row, no window."""
        return self.target in ('static', 'linked-static', 'parent-static')

    @property
    def aggregation(self) -> str:
        """The aggregation the target applies, where it applies one."""
        if self.target == 'binary':
            return 'SUM' if self.numeric else 'COUNT'
        if self.target == 'past':
            return 'COUNT'
        if self.target in ('rank', 'rank-linked'):
            return 'LIST_DISTINCT'
        return self.target

    @property
    def numeric(self) -> bool:
        return self.stype == 'numerical' and self.dtype in (
            'int',
            'float',
            'decimal',
        )

    @property
    def windowed(self) -> bool:
        return not self.static

    @property
    def start(self) -> int:
        return -30 if self.target == 'past' else self.window[0]

    @property
    def end(self) -> int:
        return 0 if self.target == 'past' else self.window[1]

    def condition(
        self, promo: str = '1', read: tuple[str, ...] = ()
    ) -> str | None:
        """The aggregation's filter; `promo` a promotion's key as the
        query writes it, `read` the path written before its column."""
        column = {
            'linked-deep': 'd0s.city',
            'linked-role': 'p1.city',
        }.get(self.filter)
        if column is not None:
            return f"{' -> '.join((*read, column))} = 'Paris'"
        return {
            'none': None,
            'entity': None,
            'entity-linked': None,
            'number': 'facts.amount > 15',
            'text': "facts.status = 'paid'",
            'bool': 'facts.flag = true',
            'time': 'facts.at > 2024-02-01',
            'key': 'facts.fid > 20',
            'linked-text': "d0.city = 'Paris'",
            'linked-number': 'd0.rank > 3',
            'linked-down': f'facts_promos.promos_id = {promo}',
        }[self.filter]

    def query(
        self,
        entity: str,
        entity_table: str,
        promo: str = '1',
        path: tuple[str, ...] = (),
        read: tuple[str, ...] = (),
        dated: str | None = None,
    ) -> str:
        """The query; `path` the route written from the entity to `facts`
        in each aggregation of it, `read` the path written before a column
        of another table it reads; each empty where none is written.
        `dated` the date a window over `facts` counts by, as `ON` names it,
        where `facts` has none of its own."""
        if self.target == 'static':
            target = f'{entity_table}.value'
        elif self.target == 'linked-static':
            target = ' -> '.join((*read, 'd0.city'))
        elif self.target == 'parent-static':
            target = 'countries.city'
        else:
            aggregation = self.aggregation
            column = {
                'COUNT': 'facts.*',
                'LIST_DISTINCT': 'd0.d0s_id'
                if self.target == 'rank-linked'
                else 'facts.d0_id',
            }.get(aggregation, 'facts.value')
            items = path
            if self.target == 'rank-linked' and path:
                items = (*path, 'facts.d0_id', 'd0.d0_id')
            condition = self.condition(promo, read)
            inner = ' -> '.join((*items, column))
            inner += f' WHERE {condition}' if condition else ''
            # `d0` has no date: its window counts the facts reaching it.
            on = (
                (dated or 'facts.at') if self.target == 'rank-linked' else dated
            )
            window = f'{self.start}, {self.end}, days'
            window += f' ON {on}' if on else ''
            target = f'{aggregation}({inner}, {window})'
            if self.target == 'binary':
                target += f' > {self.threshold}'
            if self.target in ('rank', 'rank-linked'):
                target += ' RANK TOP 2'
        text = f'PREDICT {target} FOR EACH {entity}'
        if self.filter == 'entity':
            counted = ' -> '.join((*path, 'facts.*'))
            window = '-INF, 0, days' + (f' ON {dated}' if dated else '')
            text += f' WHERE COUNT({counted}, {window}) > 0'
        if self.filter == 'entity-linked':
            text += " WHERE facts.status = 'paid'"
        return text

    @property
    def threshold(self) -> int:
        return 20 if self.aggregation == 'SUM' else 1

    @property
    def name(self) -> str:
        parts = [
            self.target.lower(),
            self.dtype,
            self.stype,
            'nulls' if self.nulls else 'whole',
            f'{self.window[0]}..{self.window[1]}',
        ]
        if self.filter != 'none':
            parts.append(f'where-{self.filter}')
        return '-'.join(parts)


SOURCES = ['frames', 'duckdb', 'sqlite', 'postgres', 'custom']

SCHEMA_SETTINGS: dict[str, list[Any]] = {
    'depth': [1, 2, 3],
    'star': [0, 1, 2],
    'snowflake': [False, True],
    'diamond': [False, True],
    'reach': ['up', 'shared', 'bridge', 'down', 'two-turn'],
    'hub': [False, True],
    'self_link': [False, True],
    'first': ['plain', 'composite', 'value', 'role'],
    'key': ['int', 'text', 'uuid'],
    'entity': ['key', 'value', 'link', 'composite'],
    'time': ['timestamp', 'date', 'yyyymmdd', 'text', 'linked'],
    'orphan': [False, True],
}
QUESTION_SETTINGS: dict[str, list[Any]] = {
    'target': [
        'SUM',
        'AVG',
        'MIN',
        'MAX',
        'COUNT',
        'COUNT_DISTINCT',
        'FIRST',
        'LAST',
        'binary',
        'static',
        'linked-static',
        'rank',
        'past',
    ],
    # The column read, `dtype:stype`: every semantic type each data type
    # may be declared as, and four it may not.
    'column': [
        'float:numerical',
        'int:numerical',
        'decimal:numerical',
        'int:categorical',
        'float:ID',
        'bool:categorical',
        'text:categorical',
        'text:text',
        'text:ID',
        'timestamp:timestamp',
        'bool:numerical',
        'text:numerical',
        'timestamp:categorical',
        'int:text',
    ],
    'nulls': [True, False],
    'window': [(0, 30), (10, 40)],
    'filter': [
        'none',
        'number',
        'text',
        'bool',
        'time',
        'key',
        'linked-text',
        'linked-number',
        'entity',
    ],
}
SETTINGS: dict[str, list[Any]] = {
    **SCHEMA_SETTINGS,
    **QUESTION_SETTINGS,
    'source': SOURCES,
}
#: A second covering set, for routes: every schema setting with every
#: question a route's labels are read through, over a numerical column
#: and a time column every source holds today, so each pair of them is
#: answered and its labels judged, not refused for another reason.
ROUTE_SETTINGS: dict[str, list[Any]] = {
    **SETTINGS,
    'time': ['timestamp', 'date', 'text'],
    'target': ['SUM', 'AVG', 'MIN', 'MAX', 'COUNT', 'binary', 'rank'],
    'column': ['float:numerical', 'int:numerical', 'decimal:numerical'],
}

#: Settings rows always in the first covering set: the named shapes, each
#: a plain SUM on frames, and the shapes each known gap of the suite is
#: held by, so none of them outlives its case.
NAMED: dict[str, dict[str, Any]] = {
    'chain': {'depth': 3},
    'star': {'star': 2},
    'snowflake': {'depth': 2, 'star': 2, 'snowflake': True},
    'diamond': {'depth': 2, 'diamond': True},
    'shared-parent': {'reach': 'shared'},
    'bridge': {'reach': 'bridge'},
    'hub-beside-a-bridge': {'reach': 'bridge', 'hub': True},
    **{
        f'keyless-bridge-in-{source}': {
            'reach': 'keyless-bridge',
            'source': source,
        }
        for source in SOURCES
    },
    'down-only': {'reach': 'down'},
    'two-turns': {'reach': 'two-turn', 'depth': 2},
    'two-turns-beside-a-hub': {'reach': 'two-turn', 'hub': True},
    'self-link': {'self_link': True, 'depth': 2},
    'two-links-into-one-parent': {'first': 'role'},
    'a-static-number': {'target': 'static', 'column': 'int:numerical'},
    'a-static-class-of-booleans': {
        'target': 'static',
        'column': 'bool:categorical',
    },
    'text-times-in-a-source-of-ones-own': {'source': 'custom', 'time': 'text'},
    'text-values-in-a-source-of-ones-own': {
        'source': 'custom',
        'entity': 'value',
    },
}


def covering(
    settings: dict[str, list[Any]] = SETTINGS,
    seed: int = 0,
    named: dict[str, dict[str, Any]] = NAMED,
) -> list[dict[str, Any]]:
    """Rows of settings in which every pair of two settings' values appears
    together at least once, chosen greedily; with the named rows. A seed
    other than 0 shuffles the order values are tried in, so each seed
    covers the pairs with other rows."""
    rng = np.random.default_rng(seed)
    names = list(settings)
    order = {
        name: (
            list(values)
            if not seed
            else [values[i] for i in rng.permutation(len(values))]
        )
        for name, values in settings.items()
    }
    uncovered = {
        (a, repr(va), b, repr(vb))
        for a, b in itertools.combinations(names, 2)
        for va in settings[a]
        for vb in settings[b]
    }
    base = {name: values[0] for name, values in settings.items()}
    chosen: list[dict[str, Any]] = [{**base, **r} for r in named.values()]

    def pairs(row: dict[str, Any]) -> set[tuple[str, str, str, str]]:
        return {
            (x, repr(row[x]), y, repr(row[y]))
            for x, y in itertools.combinations(names, 2)
        }

    for row in chosen:
        uncovered -= pairs(row)
    while uncovered:
        # Each row starts from one uncovered pair and fills the rest value
        # by value, taking whichever covers the most pairs left.
        a, va, b, vb = min(uncovered)
        row = {
            a: next(v for v in settings[a] if repr(v) == va),
            b: next(v for v in settings[b] if repr(v) == vb),
        }
        for name in names:
            if name in row:
                continue
            row[name] = max(
                order[name],
                key=lambda v: sum(
                    (n, repr(row[n]), name, repr(v)) in uncovered
                    or (name, repr(v), n, repr(row[n])) in uncovered
                    for n in row
                ),
            )
        ordered = {name: row[name] for name in names}
        uncovered -= pairs(ordered)
        chosen.append(ordered)
    return chosen


# --- growing a schema ----------------------------------------------------------


@dataclass
class Grown:
    """A schema grown from a topology, and where its question is asked."""

    topology: Topology
    tables: dict[str, pd.DataFrame]
    keys: dict[str, Any]
    links: list[Relationship]
    #: The time column of each table that has one, as `Schema` takes it;
    #: None for `facts` where it has none (the `linked` time).
    times: dict[str, str | None]
    #: Semantic types declared on the schema, by `(table, column)`.
    stypes: dict[tuple[str, str], str]
    entity: str
    entity_table: str
    indices: list[Any]
    candidates: list[Any] | None
    #: The route an aggregation follows, as hops `(start, end)` of
    #: `table.column`, or `table.(a, b)` for a link of several columns,
    #: from the entity's key to `facts`: written in the
    #: query, or where `waits`, the one the query cannot write yet. None
    #: where one foreign key needs no path or no path can be written.
    route: tuple[tuple[str, str], ...] | None = None
    #: `not-a-key` (a link to a column that is not a key, which the schema
    #: refuses), where the route needs what the query cannot write.
    waits: str | None = None
    #: The path written before a column of another table the question
    #: reads (the static target, or the aggregation's filter), as hops
    #: `(start, end)` from the table it is read on: where no one link of
    #: that table reaches the column's table. None where none is written.
    read: tuple[tuple[str, str], ...] | None = None
    #: The date a window over `facts` counts by, as `ON` names it, where
    #: `facts` has no time column of its own. None where it has one.
    dated: str | None = None


def written(route: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """`route` as a query writes it: each hop's end, and its start only
    where it is not the column just reached; never the entity's key."""
    items: list[str] = []
    at = None
    for index, (start, end) in enumerate(route):
        if index and start != at:
            items.append(start)
        items.append(end)
        at = end
    return tuple(items)


def _targets(link: Relationship) -> tuple[str, ...]:
    """The columns `link` points at: its one, or each pair's."""
    if isinstance(link.source_column, Mapping):
        return tuple(link.source_column.values())
    return (str(link.target_column),)


def _hops(t: Topology, path: list[str]) -> list[tuple[str, str]] | None:
    """The route the topology implies from the entity's key to `facts`:
    the p-chain, through `facts.p1_id` where two links lead to `p1`. None
    where it leaves the entity's table by a column other than its key."""
    first, top = path[0], path[-1]
    chain = [
        (f'{upper}.{upper}_id', f'{lower}.{upper}_id')
        for upper, lower in zip(path[:0:-1], path[-2::-1], strict=True)
    ]
    column = {
        'value': 'city',
        # The link of two columns is one hop, written as a tuple.
        'composite': f'({first}_id, part)',
    }.get(t.first, f'{first}_id')
    chain.append((f'{first}.{column}', f'facts.{column}'))
    if t.reach == 'up':
        return chain
    if t.reach in ('bridge', 'keyless-bridge'):
        return [
            ('promos.promos_id', 'facts_promos.promos_id'),
            ('facts_promos.fid', 'facts.fid'),
        ]
    if t.reach == 'two-turn':
        return [
            ('brands.brands_id', 'listings.brands_id'),
            (f'listings.{top}_id', f'{top}.{top}_id'),
            *chain,
        ]
    return None


def _waits(t: Topology) -> str | None:
    """What the route waits for where it crosses `facts`'s first link:
    `facts.city`, and `listings.p1_id` beside a key of two columns (where
    `p1` is the top), point at a column that is not a key, which the schema
    refuses."""
    if t.reach not in ('up', 'two-turn'):
        return None
    if t.first == 'value' or (
        t.first == 'composite' and t.reach == 'two-turn' and t.depth == 1
    ):
        return 'not-a-key'
    return None


def _ids(kind: str, table: str, n: int, rng: np.random.Generator) -> pd.Series:
    if kind == 'int':
        return pd.Series(range(1, n + 1), dtype='Int64')
    if kind == 'uuid':
        return pd.Series(
            [
                str(uuid.UUID(int=int(rng.integers(2**62)) << 64 | i))
                for i in range(n)
            ],
            dtype='string',
        )
    return pd.Series([f'{table}{i}' for i in range(1, n + 1)], dtype='string')


def _refs(rng: np.random.Generator, parent: pd.Series, n: int) -> pd.Series:
    """`n` references to `parent`'s values: never its last value, so a row
    no link reaches exists; one in eight null; one dangling."""
    pool = parent.tolist()[:-1]
    drawn: list[Any] = [pool[int(rng.integers(len(pool)))] for _ in range(n)]
    for at in range(0, n, 8):
        drawn[at] = None
    if n > 3:
        drawn[3] = 999 if parent.dtype == 'Int64' else 'missing'
    return pd.Series(drawn, dtype=parent.dtype)


def _table(
    rng: np.random.Generator, kind: str, name: str, n: int = ROWS
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f'{name}_id': _ids(kind, name, n, rng),
            'city': pd.Series(
                [CITIES[int(rng.integers(len(CITIES)))] for _ in range(n)],
                dtype='string',
            ),
            'rank': pd.Series(
                [int(rng.integers(1, 7)) for _ in range(n)], dtype='Int64'
            ),
        }
    )


def values(
    rng: np.random.Generator, dtype: str, n: int, nulls: bool
) -> pd.Series:
    """`n` values of `dtype`, with an edge or two: `-0.0`, case variants,
    repeats (so a distinct count differs from a count); every seventh
    null where `nulls`."""
    if dtype == 'int':
        drawn: list[Any] = [int(rng.integers(-3, 40)) for _ in range(n)]
        kind = 'Int64'
    elif dtype == 'float':
        drawn = [float(rng.integers(-6, 80)) / 2 for _ in range(n)]
        drawn[1 % n] = -0.0
        kind = 'Float64'
    elif dtype == 'decimal':
        drawn = [Decimal(int(rng.integers(-300, 4000))) / 100 for _ in range(n)]
        kind = 'object'
    elif dtype == 'bool':
        drawn = [bool(rng.integers(2)) for _ in range(n)]
        kind = 'boolean'
    elif dtype == 'text':
        drawn = [COLOURS[int(rng.integers(len(COLOURS)))] for _ in range(n)]
        kind = 'string'
    else:
        drawn = [
            ANCHOR + pd.Timedelta(days=int(rng.integers(-200, 200)))
            for _ in range(n)
        ]
        kind = 'datetime64[ns]'
    if nulls:
        for at in range(5, n, 7):
            drawn[at] = None
    return pd.Series(drawn, dtype=kind)


def _times(kind: str, stamps: list[pd.Timestamp]) -> pd.Series:
    if kind in ('timestamp', 'linked'):
        return pd.Series(stamps, dtype='datetime64[ns]')
    if kind == 'date':
        return pd.Series([s.date() for s in stamps], dtype='object')
    if kind == 'yyyymmdd':
        return pd.Series(
            [int(s.strftime('%Y%m%d')) for s in stamps], dtype='Int64'
        )
    return pd.Series([s.strftime('%Y-%m-%d') for s in stamps], dtype='string')


def grow(topology: Topology, question: Question, seed: int) -> Grown:
    t = topology.normal(question)
    rng = np.random.default_rng(seed)
    kind = t.key
    tables: dict[str, pd.DataFrame] = {}
    keys: dict[str, Any] = {}
    links: list[Relationship] = []

    def table(name: str, n: int = ROWS) -> None:
        tables[name] = _table(rng, kind, name, n)
        keys[name] = f'{name}_id'

    def link(child: str, parent: str, column: str | None = None) -> None:
        column = column or f'{parent}_id'
        tables[child][column] = _refs(
            rng, tables[parent][f'{parent}_id'], len(tables[child])
        )
        links.append(Relationship(child, column, parent, f'{parent}_id'))

    # The path, top first, so each table's parent exists when it is linked.
    path = [f'p{level}' for level in range(1, t.depth + 1)]
    top = path[-1]
    if t.hub:
        table('countries', 3)
    for at, name in enumerate(reversed(path)):
        table(name, ROWS + at)
        if at:
            link(name, path[t.depth - at])
    if t.hub:
        link(top, 'countries')
    if t.self_link:
        link('p1', 'p1', 'prev_p1_id')
    if t.diamond:
        branch = [f'q{level}' for level in range(1, t.depth)]
        for at, name in enumerate(reversed(branch)):
            table(name, ROWS + at)
            link(name, top if at == 0 else branch[t.depth - 1 - at])
    stamps = [
        ANCHOR + pd.Timedelta(days=int(d)) for d in rng.choice(OFFSETS, FACTS)
    ]
    facts = pd.DataFrame(
        {
            'fid': pd.Series(range(FACTS), dtype='Int64'),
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
            'flag': pd.array(
                [
                    None if i % 11 == 4 else bool(rng.integers(2))
                    for i in range(FACTS)
                ],
                dtype='boolean',
            ),
            'value': values(rng, question.dtype, FACTS, question.nulls),
        }
    )
    times: dict[str, str | None] = {'facts': 'at'}
    dated = None
    if t.time == 'linked':
        days = sorted({s.normalize() for s in stamps})
        tables['dates'] = pd.DataFrame(
            {
                'date_id': pd.Series(range(1, len(days) + 1), dtype='Int64'),
                'date': pd.Series(days, dtype='datetime64[ns]'),
            }
        )
        keys['dates'] = 'date_id'
        number = {day: i + 1 for i, day in enumerate(days)}
        facts['date_id'] = pd.Series(
            [number[s.normalize()] for s in stamps], dtype='Int64'
        )
        links.append(Relationship('facts', 'date_id', 'dates', 'date_id'))
        # `facts` has no date of its own: a window over it names the date of
        # its `dates` row, which `ON` requires to be that table's time.
        times = {'facts': None, 'dates': 'date'}
        dated = 'facts.date_id -> dates.date_id -> dates.date'
    else:
        facts['at'] = _times(t.time, stamps)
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
        keys[first] = (f'{first}_id', 'part')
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
        # A link to the key of two columns declares both pairs, the self
        # link as well, in its place.
        whole = {f'{first}_id': f'{first}_id', 'part': 'part'}
        links.append(Relationship('facts', whole, first))
        if t.self_link:
            at = links.index(Relationship('p1', 'prev_p1_id', 'p1', 'p1_id'))
            links[at] = Relationship(
                'p1', {'prev_p1_id': 'p1_id', 'part': 'part'}, 'p1'
            )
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
        table(name)
        if t.snowflake:
            sub = f'd{d}s'
            table(sub)
            link(name, sub)
        link('facts', name)
    entity_table = top
    before: str | None = path[-2] if t.depth > 1 else 'facts'
    if t.reach == 'shared':
        entity_table, before = 'cards', None
        table('cards', ROWS + 2)
        link('cards', top)
    elif t.reach in ('bridge', 'keyless-bridge', 'bridge-child'):
        entity_table, before = 'promos', 'facts_promos'
        table('promos', 6)
        # Each fact in no promotion, one or two; a few links null or
        # dangling.
        rows_of: list[Any] = []
        promos_of: list[Any] = []
        pool = tables['promos']['promos_id'].tolist()[:-1]
        for fid in range(FACTS):
            for _ in range(int(rng.choice([0, 1, 1, 2]))):
                rows_of.append(fid)
                promos_of.append(pool[int(rng.integers(len(pool)))])
        rows_of[2] = None
        promos_of[4] = None
        promos_of[6] = 999 if kind == 'int' else 'missing'
        rows_of[8] = 999
        bridge = pd.DataFrame(
            {
                'link_id': pd.Series(range(len(rows_of)), dtype='Int64'),
                'fid': pd.Series(rows_of, dtype='Int64'),
                'promos_id': pd.Series(
                    promos_of, dtype=tables['promos']['promos_id'].dtype
                ),
            }
        )
        if t.reach != 'keyless-bridge':
            keys['facts_promos'] = 'link_id'
        else:
            # No key, and its first links repeated: each pair still once.
            bridge = bridge.drop(columns='link_id')
            bridge = pd.concat([bridge, bridge.iloc[:4]], ignore_index=True)
        tables['facts_promos'] = bridge
        links.append(Relationship('facts_promos', 'fid', 'facts', 'fid'))
        links.append(
            Relationship('facts_promos', 'promos_id', 'promos', 'promos_id')
        )
        if t.reach == 'bridge-child':
            entity_table, before = 'promo_notes', None
            table('promo_notes', 8)
            link('promo_notes', 'promos')
    elif t.reach == 'down':
        entity_table, before = 'returns', None
        table('returns', 12)
        tables['returns']['fid'] = _refs(rng, facts['fid'], 12)
        links.append(Relationship('returns', 'fid', 'facts', 'fid'))
    elif t.reach == 'two-turn':
        entity_table, before = 'brands', 'listings'
        table('brands', 5)
        table('listings', 10)
        link('listings', top)
        link('listings', 'brands')
    if t.hub and entity_table != top:
        link(entity_table, 'countries')
    if t.orphan:
        table('notes', 3)
    entity_frame = tables[entity_table]
    if question.target == 'static':
        entity_frame['value'] = values(
            rng, question.dtype, len(entity_frame), question.nulls
        )
    stypes = {('facts', 'value'): question.stype}
    if question.target == 'static':
        stypes = {(entity_table, 'value'): question.stype}
    elif question.target == 'parent-static':
        stypes[('countries', 'city')] = 'categorical'
    hops = _hops(t, path)
    if t.entity == 'value':
        entity = f'{entity_table}.city'
        indices = sorted(entity_frame['city'].dropna().unique().tolist())
    elif t.entity == 'link':
        assert before is not None and hops is not None
        column = (
            f'ship_{top}_id'
            if (before == 'facts' and t.first == 'role')
            else f'{entity_table}_id'
        )
        # The entity's key, its route leaving by the link.
        entity = f'{entity_table}.{entity_table}_id'
        hops[0] = (hops[0][0], f'{before}.{column}')
        indices = entity_frame[f'{entity_table}_id'].tolist()
    else:
        entity = f'{entity_table}.{entity_table}_id'
        indices = entity_frame[f'{entity_table}_id'].dropna().unique().tolist()
    if t.entity == 'composite':
        # One column of a key of several names groups as an ID.
        stypes[(entity_table, f'{entity_table}_id')] = 'ID'
    route, waits = None, None
    if hops is not None and (question.windowed or question.filter == 'entity'):
        waits = _waits(t)
        key = keys[entity_table]
        key_columns = set(key if isinstance(key, tuple) else [key])
        into = [
            r
            for r in links
            if r.source_table == 'facts'
            and r.target_table == entity_table
            and set(_targets(r)) <= key_columns
        ]
        if (
            waits
            or len(hops) > 1
            or len(into) != 1
            or t.entity == 'link'
            or question.target == 'rank-linked'
        ):
            route = tuple(hops)
    if question.target in ('static', 'parent-static') or (
        question.target == 'linked-static' and t.reach == 'down'
    ):
        # The rows asked about are not context for a static column, so
        # half the entities are asked about and half are context. A column
        # of `d0` is read on the entity's row only where the entity
        # reaches `d0` by links up alone.
        indices = indices[::2]
    candidates = (
        tables['d0']['d0_id'].tolist()
        if question.target == 'rank'
        else tables['d0s']['d0s_id'].tolist()
        if question.target == 'rank-linked'
        else None
    )
    # `d0s` is two links up from `facts`, `facts` has two links to `p1`, and
    # `d0` is two links up from `returns`: each column needs a written path.
    read = None
    if question.filter == 'linked-deep':
        read = (('facts.d0_id', 'd0.d0_id'), ('d0.d0s_id', 'd0s.d0s_id'))
    elif question.filter == 'linked-role':
        read = ((f'facts.{first}_id', f'{first}.{first}_id'),)
    elif (
        question.target == 'linked-static'
        and t.reach == 'down'
        and t.entity == 'key'
    ):
        read = (('returns.fid', 'facts.fid'), ('facts.d0_id', 'd0.d0_id'))
    return Grown(
        t,
        tables,
        keys,
        links,
        times,
        stypes,
        entity,
        entity_table,
        [_plain(i) for i in indices],
        candidates and [_plain(c) for c in candidates],
        route,
        waits,
        read,
        dated,
    )


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, 'item') else value


@dataclass
class Case:
    grown: Grown
    question: Question
    source: str
    seed: int
    name: str = field(default='')

    @property
    def query(self) -> str:
        grown = self.grown
        path = (
            () if grown.route is None or grown.waits else written(grown.route)
        )
        # A column's path writes the start of its first hop.
        read = (
            ()
            if grown.read is None
            else (grown.read[0][0], *written(grown.read))
        )
        return self.question.query(
            grown.entity,
            grown.entity_table,
            self.promo,
            path,
            read,
            grown.dated,
        )

    @property
    def promo(self) -> str:
        """The first promotion's key, as the query writes it."""
        promos = self.grown.tables.get('promos')
        if promos is None:
            return '1'
        first = _plain(promos['promos_id'].iloc[0])
        return repr(first) if isinstance(first, str) else str(first)

    def settings(self) -> dict[str, Any]:
        return {
            **asdict(self.grown.topology),
            **asdict(self.question),
            'source': self.source,
            'seed': self.seed,
        }


def case_of(row: dict[str, Any], seed: int) -> Case:
    topology = Topology(**{k: row[k] for k in SCHEMA_SETTINGS})
    dtype, stype = row['column'].split(':')
    question = Question(
        target=row['target'],
        dtype=dtype,
        stype=stype,
        nulls=row['nulls'],
        window=row['window'],
        filter=row['filter'],
    ).normal(topology)
    grown = grow(topology, question, seed)
    return Case(
        grown,
        question,
        row['source'],
        seed,
        f'{grown.topology.name}-{question.name}-{row["source"]}-s{seed}',
    )


#: Columns of another table a query reads outside an aggregation's own
#: rows, and the routes they and an aggregation follow beyond two turns
#: (`data-model-design.md`, 2.4 to 2.6): rows of their own, each on every
#: source, after both covering sets, so the cases those sets choose stay
#: as they are.
REFERENCES: dict[str, dict[str, Any]] = {
    'a-filter-two-links-up': {'filter': 'linked-deep'},
    'a-filter-on-a-parent-linked-twice': {'filter': 'linked-role'},
    'a-filter-on-a-parent-linked-twice-beside-a-chain': {
        'filter': 'linked-role',
        'depth': 2,
    },
    'a-filter-down-a-bridge': {'filter': 'linked-down'},
    'an-entity-filter-on-child-rows': {'filter': 'entity-linked'},
    'an-entity-filter-on-a-parent': {
        'filter': 'entity-linked',
        'reach': 'down',
    },
    'an-entity-filter-through-a-shared-parent': {
        'filter': 'entity-linked',
        'reach': 'shared',
    },
    'a-static-column-of-a-parent': {
        'target': 'parent-static',
        'column': 'text:categorical',
    },
    'a-static-column-two-links-up': {
        'target': 'linked-static',
        'reach': 'down',
        'column': 'text:categorical',
    },
    'a-ranking-of-a-column-with-no-time': {'target': 'rank-linked'},
    'a-route-down-up-and-down': {'reach': 'bridge-child'},
}


def reference_rows() -> list[dict[str, Any]]:
    """The rows of `REFERENCES`, each on every source."""
    base = {name: values[0] for name, values in SETTINGS.items()}
    return [
        {**base, **row, 'source': source}
        for row in REFERENCES.values()
        for source in SOURCES
    ]


def complete_companions(seed: int) -> Iterator[Case]:
    """Fifteen positive controls beside the unchanged broken-link draws.

    Required-link completeness makes many original multi-hop draws valid
    refusals. Keep SUM/COUNT/AVG arithmetic coverage on each route shape,
    spread across every source, using explicitly named complete variants.
    Only these variants repair links; the original fixtures stay intact.
    """
    base = {name: values[0] for name, values in SETTINGS.items()}
    shapes = ('up', 'shared', 'bridge', 'two-turn', 'bridge-child')
    for index, (reach, target) in enumerate(
        itertools.product(shapes, ('SUM', 'COUNT', 'AVG'))
    ):
        case = case_of(
            {
                **base,
                'depth': 3 if reach == 'up' else 1,
                'reach': reach,
                'target': target,
                'source': SOURCES[index % len(SOURCES)],
            },
            seed,
        )
        tables = case.grown.tables
        # These companions use scalar integer keys. Retain every valid
        # reference and repair missing ones to an existing parent.
        for link in case.grown.links:
            parent = tables[link.target_table][link.target_column]
            child = tables[link.source_table]
            missing = ~child[link.source_column].isin(parent)
            child.loc[missing, link.source_column] = parent.iloc[0]
        # A reverse intermediate bridge also needs an entry for each
        # fact (or shared parent), even when no random draw chose one.
        if reach in ('bridge', 'bridge-child', 'two-turn'):
            bridge, parent, column = (
                ('listings', 'p1', 'p1_id')
                if reach == 'two-turn'
                else ('facts_promos', 'facts', 'fid')
            )
            held = tables[bridge]
            missing = tables[parent][column][
                ~tables[parent][column].isin(held[column])
            ]
            key = case.grown.keys[bridge]
            additions = []
            for offset, value in enumerate(missing):
                row = held.iloc[[0]].copy()
                row[column] = value
                row[key] = int(held[key].max()) + offset + 1
                additions.append(row)
            tables[bridge] = pd.concat([held, *additions], ignore_index=True)
        yield replace(case, name=f'{case.name}-complete')


def cases(seeds: range = SEEDS) -> Iterator[Case]:
    seen: set[str] = set()
    for seed in seeds:
        rows = (
            covering(SETTINGS, seed)
            + covering(ROUTE_SETTINGS, seed, {})
            + reference_rows()
        )
        for row in rows:
            case = case_of(row, seed)
            if case.name not in seen:
                seen.add(case.name)
                yield case
        yield from complete_companions(seed)


__all__ = [
    'ANCHOR',
    'Case',
    'Grown',
    'Question',
    'Topology',
    'case_of',
    'cases',
    'covering',
]
