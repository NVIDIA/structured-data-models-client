# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keys of several columns, tested from what they mean rather than from
what the code does.

A foreign key of several columns reaches the parent row whose every part
equals its own; a row with a null part, or naming no parent, reaches
nothing, as an inner join does. So each label must equal the one a plain
SQL join on every part gives, computed by DuckDB over the rows each source
holds, never by the client.

Each case runs on the routes of `composite_backends.ROUTES`: each source,
with the keys declared by its catalog (`describe`) and given by the caller
(`user`). The design is `docs/development/designs/composite-keys.md`.
"""

from __future__ import annotations

import copy
import datetime as dt
import math
import pickle
import re
import unicodedata
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from composite_backends import (
    BY_NAME,
    DANGLING,
    REPEAT,
    ROUTES,
    Link,
    World,
    held,
)

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Each child row is repeated at these days from ANCHOR (plus some hours,
# so none sits on a window's edge): one in each context window, (-60, -30],
# (-30, 0] and (0, 30], and two in the last.
OFFSETS = [-55, -25, 5, 15]

DESCRIBED = [r for r in ROUTES if r[1] == 'describe']
GIVEN = [r for r in ROUTES if r[1] == 'user']

#: A parked feature, refused until it lands.
NOT_A_KEY = (
    'Waits for a link to a column that is not a primary key to be allowed '
    'as a step of a written route.'
)


def on(routes: Sequence[tuple[str, str]]) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        'route', routes, ids=[f'{s}-{d}' for s, d in routes]
    )


# --- cases a source cannot hold the same way ---------------------------------
#
# SQLite has no date or time type: it stores each as the text it was given.
# A child's date '2024-01-01' and a parent's timestamp '2024-01-01 00:00:00'
# are two different texts, and SQLite's own join of the two tables matches
# neither, so no link reaches a parent there. The client reads what SQLite
# holds; this case's typed join does not apply to it.

LABEL = r'test_each_label_is_the_plain_join\['
NOT_APPLICABLE = {
    rf'{LABEL}\w+ date to timestamp-sqlite-': (
        'SQLite stores a date and a timestamp as two different texts, '
        'which its own join does not match'
    ),
}


@pytest.fixture(autouse=True)
def _not_applicable(request: pytest.FixtureRequest) -> None:
    for pattern, reason in NOT_APPLICABLE.items():
        if re.search(pattern, request.node.name):
            pytest.skip(reason)


# --- worlds of tables ----------------------------------------------------------


def ts(days: float, hours: int = 7) -> dt.datetime:
    return (ANCHOR + pd.Timedelta(days=days, hours=hours)).to_pydatetime()


def keyed_world(
    parent_keys: Sequence[tuple[Any, ...]],
    child_keys: Sequence[tuple[Any, ...]],
    types: Sequence[pa.DataType],
    *,
    child_types: Sequence[pa.DataType] | None = None,
    parts: str = 'abcd',
    child_parts: str | None = None,
    groups_of: Callable[[int], int] = lambda i: i,
) -> World:
    """`groups` <- `parents` (keyed by `parts`) <- `children` (pointing at
    a parent by `child_parts`).

    Parent `i` is in group `groups_of(i)`, by default its own, so a child
    reaching the wrong parent changes its group's label. Each child tuple
    is repeated at every OFFSETS day, its value `v` the tuple's position
    plus the offset's.
    """
    parts = parts.split() if ' ' in parts else list(parts)[: len(types)]
    child_parts = child_parts.split() if child_parts else parts
    gids = [groups_of(i) for i in range(len(parent_keys))]
    parents = {
        name: pa.array([k[j] for k in parent_keys], types[j])
        for j, name in enumerate(parts)
    }
    parents |= {'gid': gids, 'pv': [1.5 * i + 1 for i in range(len(gids))]}
    rows = [(j, o, k) for j, k in enumerate(child_keys) for o in OFFSETS]
    children: dict[str, Any] = {'cid': range(len(rows))}
    for j, name in enumerate(child_parts):
        kind = (child_types or types)[j]
        children[name] = pa.array([k[j] for _, _, k in rows], kind)
    children['t'] = [ts(o) for _, o, _ in rows]
    children['v'] = [10.0 * j + OFFSETS.index(o) + 1 for j, o, _ in rows]
    groups = sorted(set(gids))
    return World(
        tables={
            'groups': pa.table(
                {'gid': groups, 'kind': ['xy'[g % 2] for g in groups]}
            ),
            'parents': pa.table(parents),
            'children': pa.table(children),
        },
        keys={
            'groups': ('gid',),
            'parents': tuple(parts),
            'children': ('cid',),
        },
        links=[
            Link('parents', ('gid',), 'groups', ('gid',)),
            Link('children', tuple(child_parts), 'parents', tuple(parts)),
        ],
        times={'children': 't'},
    )


def through(world: World) -> str:
    """SQL joining each child to the parent its every part names. A NaN
    part is a missing part (`composite-key-fixes.md`, rule 1), so it joins
    nothing, though DuckDB calls NaN equal to NaN."""
    link = next(k for k in world.links if k.table == 'children')
    floats = {
        name
        for name, kind in zip(
            world.tables['children'].column_names,
            world.tables['children'].schema.types,
            strict=True,
        )
        if pa.types.is_floating(kind)
    }
    on = ' AND '.join(
        f'c."{c}" = p."{q}"'
        + (f' AND NOT isnan(c."{c}")' if c in floats else '')
        for c, q in zip(link.columns, link.parent_columns, strict=True)
    )
    return f'children c JOIN parents p ON {on}'


def with_links(world: World, *extra: Relationship) -> dict[str, Any]:
    """What a caller names who lists every link of one column, and
    `extra`."""
    single = [
        Relationship(k.table, k.columns[0], k.parent, k.parent_columns[0])
        for k in world.links
        if len(k.columns) == 1
    ]
    return world.given() | {'relationships': single + list(extra)}


class Parts(NamedTuple):
    """Parent tuples, each also a child tuple, and extra child tuples that
    dangle or hold a null, and so reach nothing."""

    parents: list[tuple[Any, ...]]
    extra: list[tuple[Any, ...]]
    types: list[pa.DataType]
    child_types: list[pa.DataType] | None = None


D = dt.date
T = dt.datetime
INT, TEXT = pa.int64(), pa.string()
LONG = 'x' * 10_000
NFC, NFD = (unicodedata.normalize(f, 'é') for f in ('NFC', 'NFD'))
PARTS = {
    'int': Parts(
        [(1, 23), (12, 3), (1, 2), (2, 1), (0, 0), (-1, 1), (123, 0)],
        [(1, 3), (23, 1), (None, 1), (1, None), (None, None), (12, 30)],
        [INT, INT],
    ),
    'text': Parts(
        [('1', '23'), ('12', '3'), ('a|b', 'c'), ('a', 'b|c'), ('a,b', 'c')]
        + [('a', 'b,c'), ('a_b', 'c'), ('a', 'b_c'), ('a:b', 'c'), ('a', ':b')]
        + [('', ''), ('', 'x'), ('x', ''), ('01', '1'), ('1', '01')]
        + [(' 1', '1')]
        + [(NFC, 'n'), (NFD, 'n'), ('\U0001f642', 'z'), ('"q"', "'q'")]
        + [(LONG + '1', LONG), (LONG, '1' + LONG)],
        [('1', '2'), ('a', 'b'), ('', None), (None, ''), ('a|b', 'c ')]
        + [('E', 'n'), ('A|B', 'C')],
        [TEXT, TEXT],
    ),
    'text with control characters': Parts(
        [('a\x00', 'b'), ('a', '\x00b'), ('a\x1f', 'b'), ('a', '\x1fb')],
        [('a', 'b')],
        [TEXT, TEXT],
    ),
    'int and text': Parts(
        [(1, '23'), (12, '3'), (1, '2'), (0, ''), (0, '0'), (1, '1')],
        [(1, '3'), (12, ''), (None, '0'), (0, None)],
        [INT, TEXT],
    ),
    'date': Parts(
        [(1, D(2024, 1, 1)), (1, D(2024, 1, 2)), (2, D(2024, 1, 1))]
        + [(1, D(1969, 12, 31)), (1, D(1970, 1, 1)), (19723, D(1970, 1, 1))],
        [(1, D(2024, 1, 3)), (1, None), (None, D(2024, 1, 1))],
        [INT, pa.date32()],
    ),
    'timestamp': Parts(
        [(1, T(2024, 1, 1)), (1, T(2024, 1, 1, 0, 0, 0, 1)), (2, T(2024, 1, 1))]
        + [(1, T(1969, 12, 31, 23, 59, 59)), (1, T(2024, 1, 1, 12))],
        [(1, T(2024, 1, 1, 0, 0, 1)), (1, None)],
        [INT, pa.timestamp('us')],
    ),
    # Written as text, read as decimals.
    'decimal': Parts(
        [(1, '1.500'), (1, '1.050'), (1, '15.000'), (2, '1.500')]
        + [(1, '-0.001'), (1, '0.000'), (11, '5.000')],
        [(1, '1.501'), (1, None), (115, '0.000')],
        [INT, pa.decimal128(12, 3)],
    ),
    'float': Parts(
        [(1, 0.1), (1, 0.2), (1, 0.30000000000000004), (1, 0.3), (2, 1e-300)]
        + [(1, 1.0), (1, -1.5), (11, 0.5)],
        [(1, 0.4), (1, None), (1, 1e-300)],
        [INT, pa.float64()],
    ),
    'bool': Parts(
        [(1, True), (1, False), (2, True), (0, False)],
        [(1, None), (3, True)],
        [INT, pa.bool_()],
    ),
    'three parts': Parts(
        [(1, 'a', 1), (1, 'a', 2), (1, 'b', 1), (2, 'a', 1), (11, '', 1)]
        + [(1, '1', 1), (1, 'a1', 1)],
        [(1, 'a', 3), (1, None, 1), (3, 'a', 1), (11, '1', 1)],
        [INT, TEXT, INT],
    ),
    # The child's part is of another type, holding the parent's value cast.
    'date to timestamp': Parts(
        [(1, D(2024, 1, 1)), (1, D(2024, 1, 2))],
        [(1, T(2024, 1, 1, 12)), (2, T(2024, 1, 1))],
        [INT, pa.date32()],
        [INT, pa.timestamp('us')],
    ),
    'int to float': Parts(
        [(1, 1), (1, 2), (2, 1)],
        [(1, 1.5), (3, 1.0)],
        [INT, INT],
        [INT, pa.float64()],
    ),
}


def part_world(case: str, **options: Any) -> World:
    parents, extra, types, child_types = PARTS[case]
    if pa.types.is_decimal(types[1]):
        parents, extra = (
            [(n, None if d is None else Decimal(d)) for n, d in keys]
            for keys in (parents, extra)
        )
    children = [
        tuple(
            T(*v.timetuple()[:3]) if child_types and type(v) is D else v
            for v in k
        )
        for k in parents
    ]
    return keyed_world(
        parents, children + extra, types, child_types=child_types, **options
    )


def sales_world() -> World:
    """`sales (Store, Period) -> budget (StoreKey, Month)`, named apart;
    `sales.Store -> stores.store_id`."""
    budget = [(s, m) for s in range(3) for m in range(1, 4)]
    world = keyed_world(
        budget,
        [*budget, (0, 9), (9, 1)],
        [INT, INT],
        parts='StoreKey Month',
        child_parts='Store Period',
    )
    return World(
        tables={
            'stores': pa.table({'store_id': range(10)}),
            'budget': world.tables['parents']
            .drop_columns(['gid'])
            .rename_columns(['StoreKey', 'Month', 'BudgetAmount']),
            'sales': world.tables['children'].rename_columns(
                ['sale_id', 'Store', 'Period', 't', 'Amount']
            ),
        },
        keys={
            'stores': ('store_id',),
            'budget': ('StoreKey', 'Month'),
            'sales': ('sale_id',),
        },
        links=[
            Link('sales', ('Store',), 'stores', ('store_id',)),
            Link('sales', ('Store', 'Period'), 'budget', ('StoreKey', 'Month')),
        ],
        times={'sales': 't'},
    )


def table(
    columns: str, rows: Sequence[tuple[Any, ...]], **given: Any
) -> pa.Table:
    """A table of `columns`, those not `given` read from `rows` in order."""
    read = [n for n in columns.split() if n not in given]
    given |= {n: [r[i] for r in rows] for i, n in enumerate(read)}
    return pa.table({n: given[n] for n in columns.split()})


def order_world() -> World:
    """The key is declared `(b, a)`, its columns stored `a, b`; `(1, 2)` and
    `(2, 1)` both exist, so swapping the parts reaches the wrong parent."""
    keys = [(1, 2), (2, 1), (1, 1), (3, 4)]
    world = keyed_world(keys, [*keys, (4, 3)], [INT, INT])
    world.keys['parents'] = ('b', 'a')
    world.links[1] = Link('children', ('b', 'a'), 'parents', ('b', 'a'))
    return world


def pairs_world() -> World:
    """The key is `(a, b, c)`; the child's foreign key lists its pairs as
    `(z, x, y) -> (c, a, b)`, its own columns named apart."""
    world = keyed_world(
        [(1, 2, 3), (3, 2, 1), (2, 3, 1), (1, 3, 2)],
        [(3, 1, 2), (1, 3, 2), (1, 2, 3), (2, 1, 3), (9, 9, 9)],
        [INT] * 3,
        child_parts='z x y',
    )
    world.links[1] = Link('children', tuple('zxy'), 'parents', tuple('cab'))
    return world


def self_world() -> World:
    """`parents (up_a, up_b) -> parents (a, b)`, beside the link counted."""
    world = part_world('int')
    parents = world.tables['parents']
    for up, part in (('up_a', 'a'), ('up_b', 'b')):
        above = [None, *parents[part].to_pylist()[:-1]]
        parents = parents.append_column(up, pa.array(above, INT))
    world.tables['parents'] = parents
    world.links.append(Link('parents', ('up_a', 'up_b'), 'parents', ('a', 'b')))
    return world


def stores_world() -> World:
    """`stores (a)` <- `parents (a, b)` <- `children (a, b)`: a part of the
    key is a link of its own. `(1, 3)`, `(2, 2)` and `(3, 1)` name no
    parent, so count for no store, though `stores` holds their `a`."""
    parents = [(1, 1), (1, 2), (2, 1), (2, 3)]
    world = keyed_world(parents, [*parents, (1, 3), (2, 2), (3, 1)], [INT, INT])
    world.tables['stores'] = pa.table({'a': [1, 2, 3]})
    world.keys['stores'] = ('a',)
    world.links.append(Link('parents', ('a',), 'stores', ('a',)))
    return world


def bridge_world() -> World:
    """`parents (a, b)` <- `children (a, b, x, y)` -> `others (x, y)`."""
    parents = [(1, 1), (1, 2), (2, 1)]
    others = [('u', 1), ('u', 2), ('v', 1)]
    pairs = [(p, o) for p in parents for o in others]
    pairs += [((1, 1), ('w', 1)), ((9, 9), ('u', 1))]
    world = keyed_world(parents, parents, [INT, INT])
    rows = [(*p, *o, ts(at)) for p, o in pairs for at in OFFSETS]
    world.tables['others'] = table('x y ov', others, ov=[1.0, 5.0, 9.0])
    world.tables['children'] = table(
        'cid a b x y t v',
        rows,
        cid=range(len(rows)),
        v=[float(i % 7) for i in range(len(rows))],
    )
    world.keys['others'] = ('x', 'y')
    world.links.append(Link('children', ('x', 'y'), 'others', ('x', 'y')))
    return world


def chain_world() -> World:
    """`groups` <- `parents (a, b)` <- `children (a, b; key c, d)` <-
    `grandchildren (c, d)`."""
    parents = [(1, 1), (1, 2), (2, 1)]
    world = keyed_world(parents, parents, [INT, INT])
    children = [(1, 1, 'p', 1), (1, 1, 'p', 2), (1, 2, 'p', 3), (2, 1, 'q', 1)]
    children += [(2, 2, 'q', 2), (None, 1, 'r', 1)]  # Name no parent.
    grand = [(c, d) for _, _, c, d in children] + [('p', 9), ('q', 3)]
    rows = [(c, d, ts(at)) for c, d in grand for at in OFFSETS]
    world.tables['children'] = table('a b c d', children)
    world.tables['grandchildren'] = table(
        'gcid c d t', rows, gcid=range(len(rows))
    )
    world.keys |= {'children': ('c', 'd'), 'grandchildren': ('gcid',)}
    world.links.append(
        Link('grandchildren', ('c', 'd'), 'children', ('c', 'd'))
    )
    world.times = {'grandchildren': 't'}
    return world


def time_part_world() -> World:
    """`parents (id, at)`, timed by `at`, each long before any anchor; two
    of one id are in different groups."""
    early = [ts(-300), ts(-200), ts(-200, hours=8)]
    snaps = [(1, early[0]), (1, early[1]), (2, early[1]), (2, early[2])]
    world = keyed_world(
        snaps,
        [*snaps, (1, early[2]), (None, early[0])],
        [INT, pa.timestamp('us')],
        parts='id at',
    )
    world.times['parents'] = 'at'
    return world


# --- opening a world on a route, and asking it ---------------------------------


@dataclass
class Opened:
    schema: Schema | None
    oracle: Callable[[str], pd.DataFrame]
    said: list[str]
    error: StructuredDataError | None


@contextmanager
def opened(
    world: World,
    route: tuple[str, str],
    scratch: Path,
    given: dict[str, Any] | None = None,
) -> Iterator[Opened]:
    """The world's schema on `route`, and the expectation's SQL engine over
    the rows the route's backend holds. `given` replaces what a caller
    names; with keys declared by the catalog, only time columns are."""
    backend = BY_NAME[route[0]]
    declared = route[1] == 'describe'
    for column in (c for t in world.tables.values() for c in t.columns):
        for why in filter(None, map(backend.cannot_hold, column.to_pylist())):
            pytest.skip(f'{backend.name}: {why}')
    enforced = backend.enforces if declared else frozenset()
    world = held(world, enforced, backend.nan_is_null)
    if given is None:
        given = {'time_columns': world.times} if declared else world.given()
    expectation = duckdb.connect()
    for name, held_table in world.tables.items():
        expectation.register(name, _signless_zeros(held_table))
    with backend.open(world, declared, scratch) as db:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            schema = error = None
            try:
                if db is None:
                    nullable = {
                        INT: pd.Int64Dtype(),
                        pa.bool_(): pd.BooleanDtype(),
                    }
                    frames = {
                        n: t.to_pandas(types_mapper=nullable.get)
                        for n, t in world.tables.items()
                    }
                    schema = Schema.from_data(frames, **given)
                else:
                    schema = Schema.from_source(db, **given)
            except StructuredDataError as refused:
                error = refused
        said = [str(w.message) for w in caught]
        yield Opened(schema, lambda sql: expectation.sql(sql).df(), said, error)


@dataclass
class Answer:
    request: Any
    error: StructuredDataError | None
    said: list[str]

    def _examples(self, part: str) -> pd.DataFrame:
        assert self.error is None, f'{self.error}\n{self.said}'
        tables = [p[part]['instance_table'] for p in self.request.payloads]
        return pd.concat(
            [pd.DataFrame(t['rows'], columns=t['columns']) for t in tables],
            ignore_index=True,
        )

    def labels(self) -> pd.DataFrame:
        """The context's examples: entity, anchor (or NaT) and label."""
        frame = self._examples('context')
        anchor = pd.Series([pd.NaT] * len(frame))
        if '__kumo_anchor_time' in frame:
            anchor = pd.to_datetime(frame['__kumo_anchor_time'])
            anchor = anchor.dt.tz_localize(None)
        return pd.DataFrame(
            {
                'entity': frame['__kumo_entity_ref_0'],
                'anchor': anchor,
                'label': frame['TARGET'],
            }
        )

    def scored(self) -> list[Any]:
        return sorted(self._examples('predict')['__kumo_entity_ref_0'])


def ask(got: Opened, query: str, **options: Any) -> Answer:
    assert got.schema is not None, f'{got.error}\n{got.said}'
    options = {
        'indices': [0],
        'model': KumoRelational(),
        'anchor_time': ANCHOR + pd.Timedelta(days=90),
        'context_anchor_time': ANCHOR,
        **options,
    }
    answer = Answer(None, None, [])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            predictive = PredictiveQuery(query, got.schema)
            answer.request = predictive.materialize(**options)
        except StructuredDataError as error:
            answer.error = error
    answer.said = [str(w.message) for w in caught]
    assert_nothing_hidden(got, answer)
    return answer


def assert_nothing_hidden(got: Opened, answer: Answer | None = None) -> None:
    """No hidden name reaches a message or a printout. The model payload
    may hold one, as it holds other internal names."""
    seen = [*got.said, str(got.error or '')]
    for text in seen:
        assert '__kumo' not in text, text
    if got.schema is not None:
        seen += [str(got.schema), repr(got.schema)]
        seen += [got.schema.link_report().to_text()]
        seen += [str(r) for r in got.schema.relationships]
    if answer is not None:
        seen += [*answer.said, str(answer.error or '')]
        seen += [str(getattr(answer.request, 'context_report', ''))]
    for text in seen:
        assert '__kumo_key' not in text, text[:2000]


FOLD: dict[str, Callable[[pd.Series], Any]] = {
    'COUNT': len,
    'SUM': pd.Series.sum,
    'COUNT_DISTINCT': pd.Series.nunique,
    'AVG': pd.Series.mean,
    'MAX': pd.Series.max,
    'MIN': pd.Series.min,
    'FIRST': lambda values: values.iloc[0],
    'LAST': lambda values: values.iloc[-1],
}


ZERO_WHEN_EMPTY = ('COUNT', 'SUM', 'COUNT_DISTINCT')


def assert_labels(
    answer: Answer,
    rows: pd.DataFrame,
    aggregation: str = 'COUNT',
    entities: Sequence[Any] | None = None,
) -> None:
    """Each label is its entity's `rows` (entity, t, value) in the window
    after its anchor, aggregated; something was reached; each of
    `entities` was asked. An example whose window holds no row has no
    label (for an aggregation of values): one that has fails here."""
    labels = answer.labels()
    assert len(labels), 'no context examples'
    rows = rows.assign(entity=rows.entity.map(_plain), t=pd.to_datetime(rows.t))
    wrong, want = [], []
    for entity, anchor, got in labels.itertuples(index=False):
        values = rows[
            (rows.entity == _plain(entity))
            & (rows.t > anchor)
            & (rows.t <= anchor + WINDOW)
        ].sort_values('t')['value']
        some = not values.empty or aggregation in ZERO_WHEN_EMPTY
        want.append(float(FOLD[aggregation](values)) if some else None)
        if want[-1] is None or float(got) != pytest.approx(want[-1]):
            wrong.append((_plain(entity), anchor, got, want[-1]))
    assert not wrong, f'(entity, anchor, got, want): {wrong[:10]}'
    assert any(want), 'every label is 0: nothing was reached'
    missing = {_plain(e) for e in entities or ()} - set(
        labels.entity.map(_plain)
    )
    assert not missing, f'never asked: {sorted(missing, key=str)}'


def _signless_zeros(table: pa.Table) -> pa.Table:
    """`table` with each float -0.0 written as 0.0. SQL calls them equal,
    but DuckDB 1.5's hash join does not meet them, so the expectation's
    joins would differ by DuckDB version."""
    for i, field in enumerate(table.schema):
        if pa.types.is_floating(field.type):
            column = pc.add(table.column(i), pa.scalar(0.0, field.type))
            table = table.set_column(i, field, column)
    return table


def _plain(value: Any) -> Any:
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def skip_where_the_catalog_enforces(route: tuple[str, str], rule: str) -> None:
    """A catalog enforcing `rule` cannot declare what the case declares."""
    if route[1] == 'describe' and rule in BY_NAME[route[0]].enforces:
        pytest.skip(f'{route[0]} enforces that no row breaks: {rule}')


# --- each label is the plain join ----------------------------------------------

#: The tables a path passes from `groups` down to `children`.
DOWN = ('groups', 'parents', 'children')
#: An aggregation of `children` for each group along `{path}`, written by
#: `World.path`.
PER_GROUP = (
    'PREDICT {}({{path}} -> children.{}, 0, 30, days) FOR EACH groups.gid'
)
COUNTS_ALONG = PER_GROUP.format('COUNT', '*')
#: The count with no path written.
COUNTS = 'PREDICT COUNT(children.*, 0, 30, days) FOR EACH groups.gid'
ROWS = 'SELECT p.{entity} AS entity, c.t AS t, {value} AS value FROM {{join}}'
COUNTED = ROWS.format(entity='gid', value='1.0')
SUMMED = ROWS.format(entity='gid', value='c.v')
SALES = (
    'PREDICT SUM(sales.Amount WHERE budget.BudgetAmount > 6, 0, 30, days) '
    'FOR EACH stores.store_id',
    'SELECT s.Store AS entity, s.t AS t, s.Amount AS value FROM sales s '
    'JOIN budget b ON s.Store = b.StoreKey AND s.Period = b.Month '
    'WHERE b.BudgetAmount > 6',
    'SUM',
)


@dataclass(frozen=True)
class Case:
    """`query` on `world()`, whose labels aggregate `rows`: SQL over the
    rows held naming each row's entity, time and value, where `{join}`
    joins each child to the parent its every part names. `{path}` in
    `query` is the path down `path`'s tables."""

    world: Callable[[], World]
    query: str = COUNTS_ALONG
    rows: str = COUNTED
    aggregation: str = 'COUNT'
    routes: Sequence[tuple[str, str]] = tuple(ROUTES)
    given: Callable[[World], dict[str, Any]] | None = None
    indices: Sequence[Any] = (0,)
    entities: Sequence[Any] = ()
    path: tuple[str, ...] = DOWN
    #: One of these is in the link report.
    printed: tuple[str, ...] = ()
    #: A foreign key part is of another type than the parent's.
    drifts: bool = False
    #: What the one report of child rows reaching no parent says.
    unlinked: str | None = None


def _cases() -> Iterator[tuple[str, Case]]:
    for name, parts in PARTS.items():
        for aggregation, column, rows in (
            ('COUNT', '*', COUNTED),
            ('SUM', 'v', SUMMED),
        ):
            yield (
                f'{aggregation} {name}',
                Case(
                    lambda name=name: part_world(name),
                    PER_GROUP.format(aggregation, column),
                    rows,
                    aggregation,
                    entities=range(len(parts.parents)),
                    drifts=parts.child_types is not None,
                ),
            )
    for aggregation in ('AVG', 'MAX', 'MIN', 'FIRST', 'LAST', 'COUNT_DISTINCT'):
        yield (
            f'{aggregation} int and text',
            Case(
                lambda: part_world('int and text'),
                PER_GROUP.format(aggregation, 'v'),
                SUMMED,
                aggregation,
            ),
        )
    # SQL (and pandas) call -0.0 and 0.0 equal. A NaN part is a missing
    # part on every source (`composite-key-fixes.md`, rule 1).
    for name, zero in (('negative zero part', -0.0), ('NaN part', math.nan)):
        yield (
            name,
            Case(
                lambda zero=zero: keyed_world(
                    [(1, abs(zero)), (2, 1.0)],
                    [(1, zero), (2, 1.0)],
                    [INT, pa.float64()],
                )
            ),
        )


GRID = [(a, b) for a in range(4) for b in range(4)]
CASES: dict[str, Case] = {
    **dict(_cases()),
    'key order': Case(order_world),
    # A key of one column held as two number types (`fallback-number-keys.md`):
    # `3.0` meets `3`, `2.5` and NaN meet nothing, a null meets nothing.
    # Each key is held by 4 children, one per day of OFFSETS: NaN and the
    # null are 8 missing rows, 2.5 is 4 unmatched ones.
    'float key to int key': Case(
        lambda: keyed_world(
            [(1,), (2,), (3,)],
            [(1.0,), (3.0,), (2.5,), (math.nan,), (None,)],
            [INT],
            child_types=[pa.float64()],
        ),
        indices=(0, 1, 2),
        unlinked='children.a: 8 rows have no value and 4 rows match no row '
        'of parents.a.',
    ),
    # 1.50 meets nothing: 4 unmatched rows.
    'decimal key to int key': Case(
        lambda: keyed_world(
            [(1,), (2,)],
            [(Decimal('2.00'),), (Decimal('1.50'),)],
            [INT],
            child_types=[pa.decimal128(10, 2)],
        ),
        indices=(0, 1),
        unlinked='children.a: 4 rows match no row of parents.a.',
    ),
    'pairs in another order': Case(
        pairs_world,
        routes=DESCRIBED,
        printed=(
            'children (z, x, y) -> parents (c, a, b)',
            'children (x, y, z) -> parents (a, b, c)',
        ),
    ),
    # Every `a` and every `b` repeats, each pair once: a valid key.
    'grid': Case(lambda: keyed_world(GRID, GRID, [INT, INT])),
    # Parents `(1, NULL)` and `(NULL, 1)` have no key: no child reaches
    # them, not even one holding the same nulls.
    'parent missing a part': Case(
        lambda: keyed_world(
            [(1, None), (None, 1), (1, 1), (2, 2)],
            [(1, None), (None, 1), (1, 1), (2, 2), (None, None)],
            [INT, INT],
        )
    ),
    'filter on the parent': Case(
        lambda: part_world('int and text', groups_of=lambda i: i % 3),
        PER_GROUP.format('SUM', 'v WHERE parents.pv > 4'),
        SUMMED + ' WHERE p.pv > 4',
        'SUM',
    ),
    # One entity per distinct `a`; `(1, 3)` names no parent though `a = 1`
    # exists, so it counts toward nothing.
    'for each one part': Case(
        lambda: keyed_world(
            [(1, 1), (1, 2), (2, 1), (3, 5)],
            [(1, 1), (1, 2), (2, 1), (1, 3), (2, 2), (None, 1)],
            [INT, INT],
        ),
        'PREDICT COUNT(children.*, 0, 30, days) FOR EACH parents.a',
        ROWS.format(entity='a', value='1.0'),
        indices=[1],
        entities=[1, 2, 3],
    ),
    'a part is a link of its own': Case(
        stores_world,
        'PREDICT COUNT({path} -> children.*, 0, 30, days) FOR EACH stores.a',
        ROWS.format(entity='a', value='1.0'),
        indices=[1],
        entities=[1, 2, 3],
        path=('stores', 'parents', 'children'),
    ),
    'bridge': Case(
        bridge_world,
        PER_GROUP.format('SUM', 'v WHERE others.ov > 2'),
        SUMMED + ' JOIN others o ON c.x = o.x AND c.y = o.y WHERE o.ov > 2',
        'SUM',
    ),
    'chain': Case(
        chain_world,
        'PREDICT COUNT({path} -> grandchildren.*, 0, 30, days) '
        'FOR EACH groups.gid',
        'SELECT p.gid AS entity, g.t AS t, 1.0 AS value '
        'FROM grandchildren g JOIN children c ON g.c = c.c AND g.d = c.d '
        'JOIN parents p ON c.a = p.a AND c.b = p.b',
        entities=[0, 1, 2],
        path=(*DOWN, 'grandchildren'),
    ),
    'self link': Case(
        self_world,
        routes=DESCRIBED,
        printed=('parents (up_a, up_b) -> parents (a, b)',),
    ),
    'time column part': Case(time_part_world, entities=[0, 1, 2, 3]),
    'COUNT_DISTINCT of a part': Case(
        lambda: part_world('int'),
        PER_GROUP.format('COUNT_DISTINCT', 'b'),
        ROWS.format(entity='gid', value='c.b'),
        'COUNT_DISTINCT',
    ),
    'declared link named apart': Case(sales_world, *SALES, routes=DESCRIBED),
    # The caller lists the links of one column and the link of several
    # columns as its pairs: no names find it. A count writing no path
    # follows the one route.
    'relationships given': Case(
        lambda: part_world('int and text'),
        COUNTS,
        routes=GIVEN,
        given=lambda world: with_links(
            world, Relationship('children', {'a': 'a', 'b': 'b'}, 'parents')
        ),
    ),
}


def _label_cases() -> Iterator[Any]:
    for name, case in CASES.items():
        for source, declared in case.routes:
            yield pytest.param(
                name,
                (source, declared),
                id=f'{name}-{source}-{declared}',
            )


@pytest.mark.parametrize('name, route', list(_label_cases()))
def test_each_label_is_the_plain_join(
    name: str, route: tuple[str, str], tmp_path: Path
) -> None:
    """Each label is its entity's rows of the case's SQL join, aggregated.
    Where the case names unlinked rows, one report says so.

    Assumptions:
    - The query writes its path, from the entity's table down, where the
      case's query holds `{path}`.
    - No semantic type is declared: a key's columns read as IDs.
    """
    case = CASES[name]
    world = case.world()
    if case.drifts:
        # A catalog checking a foreign key's types refuses to declare it.
        skip_where_the_catalog_enforces(route, DANGLING)
    given = case.given(world) if case.given else None
    query = case.query
    if '{path}' in query:
        query = query.format(path=world.path(*case.path))
    with opened(world, route, tmp_path, given) as got:
        answer = ask(got, query, indices=list(case.indices))
        rows = case.rows
        if '{join}' in rows:
            rows = rows.format(join=through(world))
        rows = got.oracle(rows)
        assert_labels(answer, rows, case.aggregation, case.entities)
        assert not [t for t in answer.said if 'repeat' in t.lower()]
        if case.unlinked is not None:
            reported = [t for t in answer.said if '[UNLINKED_ROWS]' in t]
            assert [case.unlinked in t for t in reported] == [True], reported
        if case.printed:
            printed = got.schema.link_report().to_text()
            assert any(p in printed for p in case.printed), printed


# --- what else a key of several columns must do --------------------------------


def assert_counts_per_group(
    got: Opened, world: World, query: str = COUNTS
) -> Answer:
    answer = ask(got, query)
    assert_labels(answer, got.oracle(COUNTED.format(join=through(world))))
    return answer


def counts_along(world: World) -> str:
    """`COUNTS_ALONG` with its path written from `groups` down to
    `children`."""
    return COUNTS_ALONG.format(path=world.path(*DOWN))


@on(ROUTES)
def test_a_repeated_key_of_several_columns_is_never_silent(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """`(1, 1)` names two parents of different groups. Refusing, or keeping
    one with a warning naming `parents` and the key, are both answers;
    counting a child twice, or for either parent without a word, is not."""
    skip_where_the_catalog_enforces(route, REPEAT)
    keys = [(1, 1), (1, 2), (2, 1)]
    world = keyed_world([(1, 1), *keys], keys, [INT, INT])
    with opened(world, route, tmp_path) as got:
        if got.error is not None:
            assert "'parents'" in str(got.error), got.error
            assert '(1, 1)' in str(got.error), got.error
            assert_nothing_hidden(got)
            return
        answer = ask(got, COUNTS)
        said = [*got.said, *answer.said, str(answer.error or '')]
        assert answer.error is not None or any(
            'parents' in t and '(1, 1)' in t for t in said
        ), said


@on(ROUTES)
def test_an_entity_filter_through_the_key(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """Entities are the groups with a child of a parent with `pv > 4`
    before the anchor; each example is one, and its label is right.

    Assumptions:
    - The label and the filter both write their path.
    """
    world = part_world('int and text', groups_of=lambda i: i % 3)
    path = world.path(*DOWN)
    with opened(world, route, tmp_path) as got:
        answer = ask(
            got,
            f'{counts_along(world)} WHERE COUNT({path} -> children.* '
            'WHERE parents.pv > 4, -INF, 0, days) > 0',
            indices=[1],
        )
        assert_labels(answer, got.oracle(COUNTED.format(join=through(world))))
        kept = got.oracle(
            f'SELECT p.gid AS entity, c.t FROM {through(world)} WHERE p.pv > 4'
        )
        for entity, anchor, _ in answer.labels().itertuples(index=False):
            before = kept[kept.entity == _plain(entity)].t <= anchor
            assert before.any(), (entity, anchor)


def test_one_part_names_groups_on_frames_as_on_a_source(
    tmp_path: Path,
) -> None:
    """A number that is one part of a key names groups on frames as on a
    source: `FOR EACH parents.a` answers with the labels DuckDB's catalog
    gives.

    Assumptions:
    - No semantic type is declared on `parents.a`.
    """
    keys = [(1, 1), (1, 2), (2, 1)]
    world = keyed_world(keys, keys, [INT, INT])
    query = 'PREDICT COUNT(children.*, 0, 30, days) FOR EACH parents.a'
    labels = []
    for route in (('frames', 'user'), ('duckdb', 'describe')):
        with opened(world, route, tmp_path) as got:
            found = ask(got, query, indices=[1]).labels()
        labels.append(
            found.sort_values(['entity', 'anchor']).reset_index(drop=True)
        )
    assert len(labels[0]), 'no context examples'
    pd.testing.assert_frame_equal(*labels)


@on(ROUTES)
def test_for_in_names_values_of_one_part(
    route: tuple[str, str], tmp_path: Path
) -> None:
    keys = [('x', 1), ('x', 2), ('y', 1), ('z', 1)]
    with opened(keyed_world(keys, keys, [TEXT, INT]), route, tmp_path) as got:
        answer = ask(
            got,
            "PREDICT COUNT(children.*, 0, 30, days) FOR parents.a IN ('x', 'z')",
            indices=['x', 'y', 'z'],
        )
        assert answer.scored() == ['x', 'z']


@on(ROUTES)
def test_a_parent_s_column_read_for_each_child(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """Each child's label is the `pv` of the parent its parts name; a child
    naming none has no example, never another parent's `pv`."""
    world = part_world('int')
    with opened(world, route, tmp_path) as got:
        labels = ask(got, 'PREDICT parents.pv FOR EACH children.cid').labels()
        pv = got.oracle(f'SELECT c.cid, p.pv FROM {through(world)}')
        want = dict(zip(pv.cid.map(_plain), pv.pv, strict=True))
        assert len(labels)
        wrong = [
            (c, g, want.get(_plain(c)))
            for c, g in zip(labels.entity, labels.label, strict=True)
            if want.get(_plain(c)) != float(g)
        ]
        assert not wrong, f'(cid, got, want): {wrong[:10]}'


@on(GIVEN)
def test_a_link_given_to_one_part_when_the_child_holds_both_is_refused(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """`children.a -> parents.a` names one part of `(a, b)`. `children`
    holds `b` too, yet the link is not read as the whole key: the schema
    is refused, saying to give the link as its pairs.

    Assumptions:
    - The caller names the link to one part, beside the links of one
      column; no column of `parents` is declared unique.
    """
    world = part_world('int')
    given = with_links(world, Relationship('children', 'a', 'parents', 'a'))
    with opened(world, route, tmp_path, given) as got:
        assert got.error is not None, got.schema
        assert got.error.details['reason'] == 'composite_key'
        assert 'give the relationship as pairs' in str(got.error)


@on(DESCRIBED)
def test_a_declared_link_to_one_part_when_the_child_holds_both_is_left_out(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """A catalog's `children.a -> parents.a` names one part of `(a, b)`.
    `children` holds `b` too, yet the link is not read as the whole key:
    it is left out, with a warning naming the link and the key and saying
    to give the link as pairs or declare the column unique. A count of the
    children per group is refused.

    Assumptions:
    - The catalog declares the link to one part and no link of pairs.
    - The count writes no path.
    """
    skip_where_the_catalog_enforces(route, DANGLING)
    world = part_world('int')
    world.links[1] = Link('children', ('a',), 'parents', ('a',))
    with opened(world, route, tmp_path) as got:
        assert got.schema is not None, got.error
        assert got.schema.relationships == [
            Relationship('parents', 'gid', 'groups', 'gid')
        ]
        assert any(
            'The source declares children.a -> parents.a.' in t
            and "'a' and 'b'" in t
            and 'give the relationship as pairs' in t
            and 'declare that column unique' in t
            for t in got.said
        ), got.said
        assert ask(got, COUNTS).error is not None


@pytest.mark.xfail(strict=True, reason=NOT_A_KEY)
@on(ROUTES)
def test_a_link_to_one_part_when_the_child_lacks_the_other(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """`visits.a -> parents.a`: `visits` has no `b`, so it reaches the
    value `a` (design point 7). The values are those of both columns
    (`per-value-entities.md`), so `7`, which no parent holds, is one too; a
    visit with no `a` reaches nothing."""
    skip_where_the_catalog_enforces(route, DANGLING)
    world = keyed_world([(1, 1), (1, 2), (2, 1)], [(1, 1)], [INT, INT])
    visits = [(a, ts(at)) for at in OFFSETS for a in (1, 2, 7, None)]
    world.tables['visits'] = table('vid a t', visits, vid=range(16))
    world.keys['visits'] = ('vid',)
    world.times['visits'] = 't'
    world.links.append(Link('visits', ('a',), 'parents', ('a',)))
    given = with_links(world) if route[1] == 'user' else None
    with opened(world, route, tmp_path, given) as got:
        answer = ask(
            got,
            'PREDICT COUNT(visits.*, 0, 30, days) FOR EACH parents.a',
            indices=[1],
        )
        rows = got.oracle(
            'SELECT a AS entity, t, 1.0 AS value FROM visits WHERE a IS NOT NULL'
        )
        assert_labels(answer, rows, entities=[1, 2, 7])
        said = [*got.said, *answer.said]
        assert any('visits' in t for t in said), said


@on(DESCRIBED)
def test_two_links_of_two_columns_to_one_table(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """`children (from_a, from_b)` and `(to_a, to_b)` both point at
    `parents (a, b)`: the error names usable choices by their real
    columns, and each choice, written, counts as the join on its columns.

    Assumptions:
    - The first query writes no path.
    """
    places = [(1, 1), (1, 2), (2, 1), (2, 2)]
    world = keyed_world(places, places, [INT, INT])
    moves = [(*f, *t) for f in places for t in places if f != t]
    moves += [(1, 1, 9, 9), (None, 1, 2, 2)]
    world.tables['children'] = table(
        'cid from_a from_b to_a to_b t',
        moves,
        cid=range(len(moves)),
        t=[ts(OFFSETS[i % 4]) for i in range(len(moves))],
    )
    world.links[1:] = [
        Link('children', (f'{side}_a', f'{side}_b'), 'parents', ('a', 'b'))
        for side in ('from', 'to')
    ]
    with opened(world, route, tmp_path) as got:
        answer = ask(got, COUNTS)
        assert answer.error is not None
        said = str(answer.error)
        assert '(from_a, from_b)' in said and '(to_a, to_b)' in said, said
        for link in world.links[1:]:
            one = replace(world, links=[world.links[0], link])
            assert_counts_per_group(got, one, counts_along(one))


@on(ROUTES)
def test_the_link_is_printed_and_listed_by_its_real_columns(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """The link of three columns is printed by its real columns and listed
    among the relationships as its column pairs. Building the schema names
    it in a warning where the catalog declares it, not where the caller
    gives it.

    Assumptions:
    - The caller gives the link as column pairs (`World.given`).
    """
    with opened(part_world('three parts'), route, tmp_path) as got:
        assert got.schema is not None, got.error
        printed = got.schema.link_report().to_text()
        assert 'children (a, b, c) -> parents (a, b, c)' in printed, printed
        assert got.schema.relationships == [
            Relationship('parents', 'gid', 'groups', 'gid'),
            Relationship('children', {'a': 'a', 'b': 'b', 'c': 'c'}, 'parents'),
        ], got.schema.relationships
        said = any('children (a, b, c)' in t for t in got.said)
        assert said == (route[1] == 'describe'), got.said
        assert_nothing_hidden(got)


@pytest.mark.parametrize(
    'route, keep',
    [
        *(
            pytest.param(r, 'rebuilt', id=f'rebuilt-{r[0]}-{r[1]}')
            for r in ROUTES
        ),
        *(
            pytest.param(('frames', 'user'), kept, id=f'{kept}-frames-user')
            for kept in ('copied', 'pickled')
        ),
    ],
)
def test_rebuilding_uses_explicit_links_while_copying_preserves_them(
    route: tuple[str, str], keep: str, tmp_path: Path
) -> None:
    """Rebuilt from its tables and relationships, a schema lists the same
    relationships. Rebuilt, copied or pickled, it counts along the written
    path as the plain join does.

    Assumptions:
    - The link of several columns is declared, or given as column pairs.
    """
    world = part_world('text')
    with opened(world, route, tmp_path) as got:
        assert got.schema is not None, got.error
        schema = got.schema
        kept = {
            'rebuilt': lambda: Schema(
                schema.tables, schema.relationships, source=schema.source
            ),
            'copied': lambda: copy.deepcopy(schema),
            'pickled': lambda: pickle.loads(pickle.dumps(schema)),
        }[keep]()
        if keep == 'rebuilt':
            assert list(kept.relationships) == list(schema.relationships)
            assert 'children (a, b, c)' not in kept.link_report().to_text()
        assert_counts_per_group(
            replace(got, schema=kept), world, counts_along(world)
        )


def parts_that_cannot_meet() -> World:
    """`children (a, b) -> parents (a, b)`, where `children.b` is text and
    `parents.b` an integer."""
    return keyed_world(
        [(1, 1), (1, 2)],
        [(1, '1'), (1, '2')],
        [INT, INT],
        child_types=[INT, TEXT],
    )


@on(DESCRIBED)
def test_parts_whose_types_cannot_meet_drop_the_link_with_a_warning(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """The catalog's link whose parts cannot meet is dropped, with a
    warning naming both columns (design, Edge cases); a query needing it
    is then refused, not answered wrongly.

    Assumptions:
    - The query writes its path, so only the dropped link refuses it.
    """
    skip_where_the_catalog_enforces(route, DANGLING)
    world = parts_that_cannot_meet()
    with opened(world, route, tmp_path) as got:
        said = ' '.join(got.said)
        assert 'children' in said and 'parents' in said, got.said
        assert '.b' in said or '(a, b)' in said, got.said
        answer = ask(got, counts_along(world))
        assert answer.error is not None, answer.labels()


@on(GIVEN)
def test_parts_whose_types_cannot_meet_refuse_the_link_given(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """The caller's link whose parts cannot meet is refused as the schema
    is built, naming both columns.

    Assumptions:
    - The caller gives the link as its column pairs (`World.given`).
    """
    with opened(parts_that_cannot_meet(), route, tmp_path) as got:
        assert got.error is not None, got.schema
        said = str(got.error)
        assert 'children.b' in said and 'parents.b' in said, said


@on(ROUTES)
def test_messages_name_no_hidden_column(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """The model payload may hold the folded column, as it holds other
    internal names; what a user reads (warnings, errors) never does.

    Assumptions:
    - The query writes its path, and its labels are the plain join's.
    """
    world = part_world('int')
    with opened(world, route, tmp_path) as got:
        answer = assert_counts_per_group(got, world, counts_along(world))
        assert answer.error is None, answer.error
        assert not [t for t in [*got.said, *answer.said] if '__kumo' in t]


@on(GIVEN)
def test_a_foreign_key_named_apart_given_by_name_alone_is_refused_clearly(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """Keys given, the link of two columns named apart not: no link is
    inferred from other names (design, Not doing), so a filter on `budget`
    has no route. The refusal names the tables by their real names."""
    with opened(sales_world(), route, tmp_path) as got:
        answer = ask(got, SALES[0])
        assert answer.error is not None
        assert 'budget' in str(answer.error), answer.error


@on(GIVEN)
def test_one_relationship_per_part_is_refused_with_the_way_to_link(
    route: tuple[str, str], tmp_path: Path
) -> None:
    """One `Relationship` per part does not link a key of several columns
    (owner, 4 Dec): the schema is refused, saying how to link it."""
    given = with_links(
        sales_world(),
        Relationship('sales', 'Store', 'budget', 'StoreKey'),
        Relationship('sales', 'Period', 'budget', 'Month'),
    )
    with opened(sales_world(), route, tmp_path, given) as got:
        assert got.error is not None
        text = str(got.error)
        assert 'budget' in text and 'declare the foreign key' in text, text


@on(DESCRIBED)
@pytest.mark.parametrize('case', ['a bool part', 'a null part'])
def test_a_declared_key_left_out_is_said_by_its_columns(
    case: str, route: tuple[str, str], tmp_path: Path
) -> None:
    """Where a catalog's key of several columns is not kept (a part of a
    type that cannot identify a row, or a row missing a part), the warning
    names the key's columns and why; it never names an empty key."""
    world = (
        part_world('bool')
        if case == 'a bool part'
        else keyed_world(
            [(1, None), (1, 1), (2, 2)], [(1, 1), (2, 2)], [INT, INT]
        )
    )
    with opened(world, route, tmp_path) as got:
        assert got.schema is not None, got.error
        if got.schema['parents'].primary_key == ('a', 'b'):
            return  # Kept: nothing to say.
        said = [t for t in got.said if 'parents' in t]
        assert said, got.said
        assert not [t for t in said if 'primary key of' in t and ' is .' in t]
        assert any("'b'" in t or '(a, b)' in t for t in said), said
