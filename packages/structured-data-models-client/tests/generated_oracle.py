# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The oracle: what a generated question's answer must be, from the tables
and links alone, sharing no code with the client.

Written from `docs/development/designs/generated-coverage.md`, section 2,
and `routes-in-any-direction.md`, points 2 to 5, not from the client's
search:

- **Links.** A link points at its table's key; a link to a key of several
  columns names a pair for each. A link to any other column is refused as
  the schema is built, whatever the query asks.
- **Routes.** A route is a list of steps from the aggregated table to the
  entity's, each a declared link walked up (child to parent) or down
  (parent to child). A link to a column that repeats in its parent, which
  is not the parent's key, stands for a table of its values: walked
  either way it is one step up.
- **An aggregation's route** is the path the query writes (the case's
  `route`); with none written, the one link from the aggregated table to
  the key of the entity's table. Two such links have no answer. With no
  such link, the language follows the one route that can be followed; the
  shapes drawn here with no such link (a table beside or below `facts`)
  have no such route either, so they have no answer.
  Where the entity is the values of a column, the route reaches its
  table, and each row counts toward its value.
- **A column of another table** is read on the rows of its home: the
  aggregated table inside an aggregation's filter, else the entity's
  table. It follows the path the query writes before it. With none
  written, it follows the one link from its home up to its table's key.
  It reads one value, null where a link is null or dangling. Two such
  links, or none, have no answer. Where none is found but routes reach
  the table, each through many rows of a table, the refusal says so for
  where the column is read: the target, the entity filter or an
  aggregation's filter. Such a route has at most six links, no table
  twice, and goes up only, down only, or turns at most twice. A column
  read on the values of a column has no answer.
- **Meaning.** An entity's label aggregates the set of the aggregated
  table's rows the route joins to it: set semantics over (entity, row)
  pairs, each row once per entity and possibly toward several. A null or
  dangling key at any step joins nothing. An entity row whose leading up
  steps, read from its own side, break has no label (a step into a
  table of values breaks on a null, not on a value nothing else holds);
  any other entity joined to no row gets 0 for `SUM`, `COUNT` and `COUNT_DISTINCT` and no
  label otherwise.
- **Unlinked rows** (owner, 17 Dec). A row whose link is empty (null or
  NaN) or names no row of its parent counts for nobody, on a route of any
  length; the run goes on and reports each such link once, with the rows
  it leaves empty and those it leaves unmatched: every link a route of
  the query walks, and every link of a key of several columns.
- **Window** `(anchor + start, anchor + end]` on the date the window
  counts by: the aggregated table's own time; where it has none, the date
  `ON` names, read along its path (a null or dangling link reads none); a
  ranked column of a table with no time counts the facts that reach it,
  by their date. A null date, or for an aggregation of a column a null
  value, is skipped.
- **Targets.** `SUM`, `AVG`, `MIN` and `MAX` read a numerical column;
  `COUNT` any rows; `COUNT_DISTINCT`, `FIRST` and `LAST` (owner-approved,
  1 Dec) any column a model can predict; a comparison is a binary class;
  a static column of the entity table its value (a regression where it is
  numerical, a class where it is categorical or an ID); a ranking with
  candidates, per candidate, whether the entity reaches it in the window.
  A column of free text or a timestamp cannot be predicted; a column of
  another table cannot be the target; a window ending at the prediction
  time has nothing to predict; a static target, asked of no moment, takes
  no filter over a window.
- **Semantic types** a column may be declared as, by what it holds:
  numbers are numerical, categorical or IDs; booleans categorical; text
  categorical, free text, IDs, or timestamps where it reads as dates;
  timestamps are timestamps.

Labels are typed: a regression's is a float (compared at float32, the
client's label type, with a tolerance), a binary class's a bool, a
multiclass's the column's own value. A static target is labelled as the
old client labels it: a regression over integers with the integers, a
class over booleans with their text, `'True'` and `'False'`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

MOST_LINKS = 6

#: The semantic types a column may be declared as, by its data type.
MEANINGS = {
    'int': {'numerical', 'categorical', 'ID'},
    'float': {'numerical', 'categorical', 'ID'},
    'decimal': {'numerical', 'categorical', 'ID'},
    'bool': {'categorical'},
    'text': {'categorical', 'text', 'ID', 'timestamp'},
    'timestamp': {'timestamp'},
}
#: Semantic types a model can predict a value of.
PREDICTABLE = {'numerical', 'categorical', 'ID'}


class NoAnswer(Exception):
    """The oracle finds no answer: the client must refuse. `reason` names
    the rule (`generated_refusals.py` keys its entries on it)."""

    def __init__(self, reason: str, detail: str = '') -> None:
        super().__init__(f'{reason}: {detail}')
        self.reason = reason


# --- links and routes ----------------------------------------------------------


@dataclass(frozen=True)
class Link:
    child: str
    child_columns: tuple[str, ...]
    parent: str
    parent_columns: tuple[str, ...]
    #: Points at a column that repeats in the parent and is not its key:
    #: stands for a table of the values.
    value: bool

    @property
    def named(self) -> str:
        return f'{self.child}.{", ".join(self.child_columns)}'


def key_of(grown: Any, table: str) -> tuple[str, ...]:
    """The columns of `table`'s key: a name, or a tuple of names."""
    key = grown.keys.get(table)
    return key if isinstance(key, tuple) else (key,)


def links_of(grown: Any) -> list[Link]:
    """The declared links; a link of pairs is read in its parent's key
    order."""
    out = []
    for relationship in grown.links:
        child, parent = relationship.source_table, relationship.target_table
        key_columns = key_of(grown, parent)
        if isinstance(relationship.source_column, Mapping):
            named = {t: s for s, t in relationship.source_column.items()}
            out.append(
                Link(
                    child,
                    tuple(named[column] for column in key_columns),
                    parent,
                    key_columns,
                    False,
                )
            )
            continue
        column = relationship.target_column
        held = grown.tables[parent][column].dropna()
        value = (column,) != key_columns and bool(held.duplicated().any())
        out.append(
            Link(
                child,
                (relationship.source_column,),
                parent,
                (column,),
                value,
            )
        )
    return out


@dataclass(frozen=True)
class Step:
    link: Link
    #: Walked from the child to the parent.
    forward: bool

    @property
    def start(self) -> str:
        return self.link.child if self.forward else self.link.parent

    @property
    def end(self) -> str:
        return self.link.parent if self.forward else self.link.child

    @property
    def start_columns(self) -> tuple[str, ...]:
        link = self.link
        return link.child_columns if self.forward else link.parent_columns

    @property
    def end_columns(self) -> tuple[str, ...]:
        link = self.link
        return link.parent_columns if self.forward else link.child_columns

    @property
    def up(self) -> bool:
        """A step up: child to parent, or either way through a table of
        values."""
        return self.forward or self.link.value


Route = tuple[Step, ...]


#: The kinds of route by the directions its steps take, each run of one
#: direction once: up only, down only, one turn, two turns (up, down,
#: up), and down, up, down.
KINDS = {
    (True,): 1,
    (False,): 2,
    (True, False): 3,
    (False, True): 3,
    (True, False, True): 4,
    (False, True, False): 5,
}


def kind(route: Route) -> int | None:
    """The route's kind; None for a shape no route takes. The empty
    route, a table to itself, is 0."""
    if not route:
        return 0
    runs = tuple(up for up, _ in itertools.groupby(s.up for s in route))
    return KINDS.get(runs)


def every_route(
    links: Sequence[Link], start: str, end: str, most: int = MOST_LINKS
) -> list[Route]:
    """Every route from `start` to `end` of a kind, of at most `most`
    links."""
    if start == end:
        found: list[Route] = [()]
        found.extend(
            (Step(link, True),)
            for link in links
            if link.child == link.parent == start
        )
        return found
    found = []

    def walk(at: str, so_far: Route, seen: frozenset[str]) -> None:
        if at == end:
            if kind(so_far) is not None:
                found.append(so_far)
            return
        if len(so_far) == most:
            return
        for link in links:
            if link.child == link.parent:
                continue
            for forward in (True, False):
                step = Step(link, forward)
                if step.start != at or step.end in seen:
                    continue
                route = (*so_far, step)
                if kind(route) is None:
                    continue
                walk(step.end, route, seen | {step.end})

    walk(start, (), frozenset({start}))
    return found


def item(written: str) -> tuple[str, frozenset[str]]:
    """A route item, `table.column` or `table.(a, b)`, as its table and its
    columns, in any order."""
    table, columns = written.split('.', 1)
    names = columns.strip('()').split(',')
    return table, frozenset(name.strip() for name in names)


def walked(route: Sequence[tuple[str, str]], links: Sequence[Link]) -> Route:
    """`route`, hops `(start, end)` as a query writes them, as steps in
    that order: a hop from a child to its parent walks up. A link of
    several columns is named by all its columns."""
    steps = []
    for start, end in route:
        hop = (item(start), item(end))
        for link in links:
            child = (link.child, frozenset(link.child_columns))
            parent = (link.parent, frozenset(link.parent_columns))
            if hop == (child, parent):
                steps.append(Step(link, True))
                break
            if hop == (parent, child):
                steps.append(Step(link, False))
                break
        else:
            raise AssertionError(f'no link joins {start} and {end}')
    return tuple(steps)


def along(route: Sequence[tuple[str, str]], links: Sequence[Link]) -> Route:
    """`route`, hops from the entity's key to `facts` as a query writes
    them, as steps from `facts`."""
    return tuple(
        Step(s.link, not s.forward) for s in reversed(walked(route, links))
    )


def aggregation_route(grown: Any, links: Sequence[Link], target: str) -> Route:
    """The route an aggregation follows from `facts` to the entity's
    table: the one the query writes, or with none written, the one link
    from the aggregated table to that table's key."""
    if grown.route is not None:
        return along(grown.route, links)
    table = grown.entity.split('.')[0]
    key_columns = key_of(grown, table)
    counted = 'd0' if target == 'rank-linked' else 'facts'
    into = [
        link
        for link in links
        if link.child == counted
        and link.parent == table
        and link.parent_columns == key_columns
    ]
    if not into:
        raise NoAnswer(
            'missing-foreign-key', f'no link of {counted} to the key of {table}'
        )
    if len(into) > 1:
        raise NoAnswer(
            'ambiguous-foreign-key',
            f'{len(into)} links of {counted} to the key of {table}',
        )
    return (Step(into[0], True),)


#: The rule a column of another table is refused by where only routes
#: through many rows reach it, by where it is read.
MANY_ROWS = {
    'target': 'linked-target',
    'entity': 'event-column',
    'filter': 'many-rows',
}


def up_links(grown: Any, home: str, table: str) -> list[Link]:
    """The links of `home` up to `table`'s key."""
    key_columns = key_of(grown, table)
    return [
        link
        for link in links_of(grown)
        if link.child == home
        and link.parent == table
        and link.parent_columns == key_columns
    ]


def read_route(
    case: Any,
    home: str,
    table: str,
    where: str,
    written: Sequence[tuple[str, str]] | None = None,
    values: str | None = None,
) -> Route:
    """The route a column of `table` is read along on the rows of `home`:
    `written`, the path the query writes before it, else the one link up
    to `table`'s key. `where` it is read (`MANY_ROWS`) names the rule
    where only routes through many rows reach `table`. `values` names
    `home`'s column where the column is read on the table of its values,
    which leads only down to `home` and whose routes count one link more."""
    links = links_of(case.grown)
    if written is not None:
        return walked(written, links)
    start, most = home, MOST_LINKS
    if values is None:
        up = up_links(case.grown, home, table)
        if len(up) == 1:
            return (Step(up[0], True),)
        if up:
            raise NoAnswer(
                'ambiguous-foreign-key',
                f'{len(up)} links of {home} to {table}',
            )
    else:
        start, most = f'values of {home}.{values}', MOST_LINKS + 1
        links = [*links, Link(home, (values,), start, (values,), False)]
    found = every_route(links, start, table, most)
    if found and not any(
        all(s.forward and not s.link.value for s in r) for r in found
    ):
        raise NoAnswer(
            MANY_ROWS[where], f'{table} holds many rows for one {start}'
        )
    raise NoAnswer(
        'missing-foreign-key', f'no link of {start} to the key of {table}'
    )


def read_values(
    tables: dict[str, pd.DataFrame], route: Route, table: str, column: str
) -> dict[int, list[Any]]:
    """For each row of the route's first table, the values of `column`
    of the rows of `table` it reaches along `route`."""
    pairs = walk(tables, route, route[0].start)
    out: dict[int, list[Any]] = {}
    for row, at in zip(pairs['row'], pairs['at'], strict=True):
        out.setdefault(int(row), []).append(
            _plain(tables[table][column].loc[at])
        )
    return out


def holds(values: list[Any], wanted: Any) -> bool:
    """Whether some value is `wanted`, of its type."""
    return any(
        not (isinstance(v, float) and math.isnan(v))
        and v is not None
        and v is not pd.NA
        and _kind(v) == _kind(wanted)
        and v == wanted
        for v in values
    )


def walk(
    tables: dict[str, pd.DataFrame], route: Route, start: str
) -> pd.DataFrame:
    """Pairs `(row, at)`: each row of `start` and each row of the route's
    last table it joins, each pair once. A null in a step's columns joins
    nothing; values match by type, so `1` does not join `'1'`."""
    pairs = pd.DataFrame(
        {'row': tables[start].index, 'at': tables[start].index}
    )
    for step in route:
        here = tables[step.start][list(step.start_columns)].astype(object)
        here = here[here.notna().all(axis=1)]
        there = tables[step.end][list(step.end_columns)].astype(object)
        there = there[there.notna().all(axis=1)]
        keys = [f'k{i}' for i in range(len(step.start_columns))]
        here = here.set_axis(keys, axis=1).assign(at=here.index)
        there = there.set_axis(keys, axis=1).assign(to=there.index)
        here_rows = _typed(here, keys)
        there_rows = _typed(there, keys)
        joined = pairs.merge(here_rows, on='at').merge(there_rows, on=keys)
        pairs = (
            joined[['row', 'to']]
            .rename(columns={'to': 'at'})
            .drop_duplicates()
            .reset_index(drop=True)
        )
    return pairs


def _typed(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Keys as text naming the type and the value, so a merge joins only
    equal values of one type."""
    out = frame.copy()
    for key in keys:
        out[key] = [f'{_kind(v)}:{_plain(v)!r}' for v in out[key]]
    return out


def _kind(value: Any) -> str:
    value = _plain(value)
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, int):
        return 'int'
    if isinstance(value, str):
        return 'str'
    return type(value).__name__


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def check_links(grown: Any) -> None:
    """Refuse a schema holding a link of one column to a column that is
    not its table's key: `link-composite-key` where it is one column of a
    key of several, `link-not-the-key` otherwise. A link of pairs names
    the whole key."""
    for relationship in grown.links:
        if isinstance(relationship.source_column, Mapping):
            continue
        child, parent = relationship.source_table, relationship.target_table
        key_columns = key_of(grown, parent)
        column = relationship.target_column
        if (column,) == key_columns:
            continue
        raise NoAnswer(
            'link-composite-key'
            if column in key_columns
            else 'link-not-the-key',
            f'{child}.{relationship.source_column} -> {parent}.{column}',
        )


# --- the answer ----------------------------------------------------------------


@dataclass
class Answer:
    """What the oracle expects of a case."""

    #: `regression`, `binary_classification`, `multiclass_classification`,
    #: or `ranking` (a binary class per candidate).
    task: str
    #: Every entity, by its value as the client names it.
    entities: list[Any]
    #: For each entity, the aggregated table's rows its route joins it to.
    members: dict[Any, set[int]]
    #: Entities with no label at all, whatever the window.
    unlabelled: set[Any]
    route: Route | None
    #: A static target's value per entity.
    static: dict[Any, Any] = field(default_factory=dict)

    def describe(self) -> str:
        if self.route is None:
            return 'no route'
        return ' / '.join(
            f'{s.link.named}->{s.link.parent} {"up" if s.forward else "down"}'
            for s in self.route
        )


def answer(case: Any, *, context_anchor: pd.Timestamp | None = None) -> Answer:
    """The oracle's answer to `case`, or `NoAnswer` naming the rule that
    leaves none. Rules about the column hold before rules about routes:
    a schema refuses a declaration before a query is read."""
    question = case.question
    grown = case.grown
    tables = grown.tables
    # The schema refuses its links as it is built, before any meaning is
    # declared on it.
    check_links(grown)
    for (table, column), stype in grown.stypes.items():
        dtype = dtype_of(tables[table][column])
        if stype not in MEANINGS[dtype]:
            raise NoAnswer('meaning', f'{dtype} as {stype}')
    stype = question.stype
    target = question.target
    home, home_column = grown.entity.split('.')
    # A column read for each value of a column is read on their table.
    values = home_column if grown.topology.entity == 'value' else None
    static_read = {'linked-static': 'd0', 'parent-static': 'countries'}
    # A value, or one column of a key of several, names a group of rows: a
    # column read for it must be aggregated (owner, 17 Dec).
    if target in static_read and grown.topology.entity in (
        'value',
        'composite',
    ):
        raise NoAnswer(
            'group-not-aggregated', f'{target} for each value of {grown.entity}'
        )
    if target in static_read:
        read = static_read[target]
        read_route(case, home, read, 'target', grown.read, values)
    if question.filter == 'entity-linked':
        read_route(case, home, 'facts', 'entity', values=values)
    if question.filter in REFERENCED:
        on = REFERENCED[question.filter][0]
        read_route(case, 'facts', on, 'filter', grown.read)
    if target == 'past':
        raise NoAnswer('past', 'the window ends at the prediction time')
    # Numbers declared categorical are still numbers: their sum and mean
    # are answered as a regression (Q7, owner, 2 Dec).
    numbers = question.dtype in ('int', 'float', 'decimal')
    if target in ('SUM', 'AVG') and not (
        stype == 'numerical' or (stype == 'categorical' and numbers)
    ):
        raise NoAnswer('aggregate', f'{target} of a {stype} column')
    # The least and greatest value of a number, also one declared a
    # category or an ID; never of text or a yes/no (owner, 17 Dec).
    if target in ('MIN', 'MAX') and not (
        stype == 'numerical' or (stype in ('categorical', 'ID') and numbers)
    ):
        raise NoAnswer('aggregate', f'{target} of a {stype} column')
    # A distinct count is a count whatever its column holds.
    if target in ('FIRST', 'LAST', 'static') and (stype not in PREDICTABLE):
        raise NoAnswer('unpredictable', f'{target} of a {stype} column')
    for (table, column), stype in grown.stypes.items():
        if stype == 'timestamp' and dtype_of(tables[table][column]) == 'text':
            held = tables[table][column].dropna()
            read = pd.to_datetime(held, errors='coerce', format='ISO8601')
            if held.size and read.isna().all():
                raise NoAnswer('not-dates', f'{table}.{column} holds no dates')
    table, column = grown.entity.split('.')
    route: Route | None = None
    members: dict[Any, set[int]] = {}
    if question.windowed or question.filter == 'entity':
        route = aggregation_route(grown, links_of(grown), target)
        pairs = walk(tables, route, 'facts')
        values = tables[table][column]
        for row, at in zip(pairs['row'], pairs['at'], strict=True):
            value = values.loc[at]
            if pd.isna(value):
                continue
            members.setdefault(_plain(value), set()).add(int(row))
    keyed = grown.keys.get(table) == column
    exact = {
        'text': ('facts', 'status', 'paid'),
        'linked-text': ('d0', 'city', 'Paris'),
        **REFERENCED,
    }.get(question.filter)
    if exact is not None:
        name, field, literal = exact
        if not tables[name][field].eq(literal).any():
            raise NoAnswer(
                'unknown-value', f'{name}.{field} has no {literal!r}'
            )
    unlabelled: set[Any] = set()
    last = route[-1] if route else None
    if keyed and last is not None and not last.up:
        # The entity's own leading up step, the route's last step read
        # backwards, is broken: a null or dangling link.
        back = Step(last.link, not last.forward)
        joined = set(walk(tables, (back,), table)['row'])
        for row in tables[table].index:
            if row not in joined:
                unlabelled.add(_plain(tables[table].loc[row, column]))
    elif keyed and last is not None and last.link.value:
        # The entity's own step up into the table of values: a null breaks
        # it; a value no row on the other side holds is still a value, and
        # joins no row.
        held = tables[table][list(last.end_columns)].notna().all(axis=1)
        for row in tables[table].index[~held]:
            unlabelled.add(_plain(tables[table].loc[row, column]))
    entities = [_plain(v) for v in pd.unique(tables[table][column].dropna())]
    static: dict[Any, Any] = {}
    if target == 'static':
        frame = tables[table]
        for value, label in zip(frame[column], frame['value'], strict=True):
            if pd.notna(value):
                static[_plain(value)] = _plain(label)
    if target in static_read:
        read = static_read[target]
        found_read = read_values(
            tables,
            read_route(case, table, read, 'target', grown.read),
            read,
            'city',
        )
        frame = tables[table]
        for row, value in zip(frame.index, frame[column], strict=True):
            held = found_read.get(int(row), [])
            if pd.notna(value) and held and held[0] is not None:
                static[_plain(value)] = held[0]
    result = Answer(
        task_of(question), entities, members, unlabelled, route, static
    )
    if context_anchor is not None and no_context(case, result, context_anchor):
        raise NoAnswer('no-context')
    return result


def context_anchors(case: Any, latest: pd.Timestamp) -> Iterator[pd.Timestamp]:
    """The declared context schedule, independent of the SDK's observations."""
    yield latest
    if not case.question.windowed:
        return
    step = pd.Timedelta(days=case.question.end - case.question.start)
    first = times(case).min()
    anchor = latest - step
    while anchor >= first:
        yield anchor
        anchor -= step


def unlinked(
    case: Any, found: Answer
) -> dict[tuple[str, str], tuple[int, int]]:
    """The links the run reports, each as (child, parent) named as the
    report names them, with its rows left empty and those left unmatched:
    the links the routes of the query walk, and every link of a key of
    several columns. A link whose rows all match is not reported."""
    question = case.question
    grown = case.grown
    links = links_of(grown)
    walked: list[Link] = [s.link for s in found.route or ()]
    home, home_column = grown.entity.split('.')
    values = home_column if grown.topology.entity == 'value' else None
    static_read = {'linked-static': 'd0', 'parent-static': 'countries'}
    if question.target in static_read:
        route = read_route(
            case,
            home,
            static_read[question.target],
            'target',
            grown.read,
            values,
        )
        walked += [s.link for s in route]
    if question.filter == 'entity-linked':
        route = read_route(case, home, 'facts', 'entity', values=values)
        walked += [s.link for s in route]
    # A filter on another table's column is the aggregation's own.
    if question.windowed and question.filter in REFERENCED:
        on = REFERENCED[question.filter][0]
        walked += [
            s.link for s in read_route(case, 'facts', on, 'filter', grown.read)
        ]
    if (
        question.windowed
        and question.filter in ('linked-text', 'linked-number')
    ) or question.target == 'rank-linked':
        walked += up_links(grown, 'facts', 'd0')
    # A table of a column's values is the run's own: no link of the data.
    walked = [
        link
        for link in walked
        if not link.child.startswith('values of')
        and not link.parent.startswith('values of')
    ]
    walked += [link for link in links if len(link.parent_columns) > 1]
    out: dict[tuple[str, str], tuple[int, int]] = {}
    for link in walked:
        missing, unmatched = _unlinked_rows(grown.tables, link)
        if missing or unmatched:
            out[
                (
                    _named(link.child, link.child_columns),
                    _named(link.parent, link.parent_columns),
                )
            ] = (missing, unmatched)
    return out


def _named(table: str, columns: tuple[str, ...]) -> str:
    """A link's end as the report names it."""
    if len(columns) == 1:
        return f'{table}.{columns[0]}'
    return f'{table}.({", ".join(columns)})'


def _unlinked_rows(
    tables: dict[str, pd.DataFrame], link: Link
) -> tuple[int, int]:
    """The child's rows whose link is empty in some column, and those whose
    values, of their types, name no row of the parent."""
    child = tables[link.child][list(link.child_columns)].astype(object)
    parent = tables[link.parent][list(link.parent_columns)].astype(object)
    empty = child.isna().any(axis=1)
    held = {
        tuple(f'{_kind(v)}:{_plain(v)!r}' for v in row)
        for row in parent[parent.notna().all(axis=1)].itertuples(index=False)
    }
    named = [
        tuple(f'{_kind(v)}:{_plain(v)!r}' for v in row)
        for row in child[~empty].itertuples(index=False)
    ]
    return int(empty.sum()), sum(1 for row in named if row not in held)


def dtype_of(series: pd.Series) -> str:
    """The kind of values `series` holds, as `MEANINGS` names them."""
    sample = series.dropna()
    if pd.api.types.is_bool_dtype(series):
        return 'bool'
    if pd.api.types.is_integer_dtype(series):
        return 'int'
    if pd.api.types.is_float_dtype(series):
        return 'float'
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'timestamp'
    if len(sample) and isinstance(sample.iloc[0], Decimal):
        return 'decimal'
    return 'text'


def task_of(question: Any) -> str:
    target = question.target
    if target == 'rank':
        return 'ranking'
    if target == 'binary':
        return 'binary_classification'
    if target == 'rank-linked':
        return 'ranking'
    if target in ('linked-static', 'parent-static'):
        return 'multiclass_classification'
    if target in ('static', 'FIRST', 'LAST'):
        return (
            'regression'
            if question.stype == 'numerical'
            else 'multiclass_classification'
        )
    if target in ('MIN', 'MAX'):
        # A number's extreme is a number, also where the number is declared
        # a category or an ID (as on main); a value that is not a number is
        # one of its classes.
        numbers = question.dtype in ('int', 'float', 'decimal')
        return (
            'regression'
            if question.stype == 'numerical'
            or (numbers and question.stype in ('categorical', 'ID'))
            else 'multiclass_classification'
        )
    return 'regression'


# --- labels --------------------------------------------------------------------


def times(case: Any) -> pd.Series:
    """The date each fact is counted by, as a timestamp: where `facts` has
    no time of its own, the date `ON` names, read along its path; else its
    own time, read the way its kind is written."""
    grown = case.grown
    facts = grown.tables['facts']
    if grown.dated is not None:
        *path, date = grown.dated.split(' -> ')
        hops = list(zip(path[::2], path[1::2], strict=True))
        pairs = walk(grown.tables, walked(hops, links_of(grown)), 'facts')
        table, column = date.split('.')
        out = pd.Series(pd.NaT, index=facts.index, dtype='datetime64[ns]')
        out.loc[pairs['row'].to_numpy()] = pd.to_datetime(
            grown.tables[table][column].loc[pairs['at']]
        ).to_numpy()
        return out
    kind_ = grown.topology.time
    column = facts['at']
    if kind_ == 'yyyymmdd':
        return pd.to_datetime(column.astype('string'), format='%Y%m%d')
    if kind_ in ('text', 'date'):
        return pd.to_datetime(column.astype('string'), format='%Y-%m-%d')
    return pd.to_datetime(column)


#: The filters on a column of another table, read along a route: the
#: table, its column, and the value it must hold. `linked-down` is
#: refused before any row is read: one fact has many `facts_promos` rows.
REFERENCED = {
    'linked-deep': ('d0s', 'city', 'Paris'),
    'linked-role': ('p1', 'city', 'Paris'),
    'linked-down': ('facts_promos', 'promos_id', None),
}


def kept(case: Any, rows: pd.DataFrame, at: pd.Series) -> pd.Series:
    """Whether each of `rows` passes the question's filter: a column of
    `facts`, or of `d0`, read through `facts.d0_id` (no row, or a null,
    passes nothing); or a column read along a route."""
    which = case.question.filter
    true = pd.Series(True, index=rows.index)
    if which in ('none', 'entity', 'entity-linked'):
        return true
    if which in REFERENCED:
        table, column, wanted = REFERENCED[which]
        route = read_route(case, 'facts', table, 'filter', case.grown.read)
        found = read_values(case.grown.tables, route, table, column)
        return pd.Series(
            [holds(found.get(int(row), []), wanted) for row in rows.index],
            index=rows.index,
            dtype=bool,
        )
    if which == 'number':
        held = rows['amount'] > 15
    elif which == 'text':
        held = rows['status'] == 'paid'
    elif which == 'bool':
        held = rows['flag'] == True  # noqa: E712 - a nullable column
    elif which == 'time':
        held = at > pd.Timestamp('2024-02-01')
    elif which == 'key':
        held = rows['fid'] > 20
    else:
        d0 = case.grown.tables['d0'].set_index('d0_id')
        column = 'city' if which == 'linked-text' else 'rank'
        looked = rows['d0_id'].map(
            lambda k: d0[column].get(k) if pd.notna(k) else None
        )
        held = (
            looked == 'Paris'
            if which == 'linked-text'
            else looked.map(lambda v: v is not None and pd.notna(v) and v > 3)
        )
    return held.fillna(False).astype(bool)


@dataclass(frozen=True)
class OneOf:
    """A label any of several values may be: `FIRST` and `LAST` where rows
    tie on time."""

    values: frozenset[Any]


def label(case: Any, found: Answer, entity: Any, anchor: pd.Timestamp) -> Any:
    """The label of `entity` at `anchor`, or None where it has none; a
    ranking's is a list, one bool per candidate."""
    question = case.question
    if question.target in ('static', 'linked-static', 'parent-static'):
        held = found.static.get(entity)
        if held is None or (not isinstance(held, str) and pd.isna(held)):
            return None
        if question.target != 'static':
            # The city a link leads to is text, a class whatever the
            # declared meaning of `facts.value`, which it does not read.
            return _plain(held)
        return _static_label(question, held)
    if entity in found.unlabelled:
        return None
    facts = case.grown.tables['facts']
    when = times(case)
    rows = facts.loc[sorted(found.members.get(entity, set()))]
    at = when.loc[rows.index]
    inside = (at > anchor + pd.Timedelta(days=question.start)) & (
        at <= anchor + pd.Timedelta(days=question.end)
    )
    inside = inside.fillna(False).astype(bool)
    rows, at = rows[inside], at[inside]
    held = kept(case, rows, at)
    rows, at = rows[held], at[held]
    if question.target == 'rank':
        ranked = set(rows['d0_id'].dropna().map(_plain))
        return [c in ranked for c in case.grown.candidates]
    if question.target == 'rank-linked':
        # The route goes on from `facts` up its one link to `d0`.
        (link,) = up_links(case.grown, 'facts', 'd0')
        found_read = read_values(
            case.grown.tables, (Step(link, True),), 'd0', 'd0s_id'
        )
        ranked = {
            v
            for row in rows.index
            for v in found_read.get(int(row), [])
            if v is not None and not pd.isna(v)
        }
        return [c in ranked for c in case.grown.candidates]
    aggregation = question.aggregation
    if aggregation == 'COUNT':
        value: Any = float(len(rows))
    else:
        present = rows['value'].notna()
        column, at = rows['value'][present], at[present]
        if aggregation == 'SUM':
            value = float(sum((_exact(v) for v in column), Decimal(0)))
        elif aggregation == 'COUNT_DISTINCT':
            value = float(len({(_kind(v), _plain(v)) for v in column}))
        elif column.empty:
            value = None
        elif aggregation == 'AVG':
            value = float(
                sum((_exact(v) for v in column), Decimal(0)) / len(column)
            )
        elif aggregation in ('MIN', 'MAX') and question.dtype not in (
            'int',
            'float',
            'decimal',
        ):
            # A value of a column that is not a number: the least or
            # greatest in the column's own order (text by its bytes).
            pick = min if aggregation == 'MIN' else max
            return _static_label(
                question, pick((_plain(v) for v in column), key=_order)
            )
        elif aggregation == 'MIN':
            value = float(min(_exact(v) for v in column))
        elif aggregation == 'MAX':
            value = float(max(_exact(v) for v in column))
        else:
            edge = at.min() if aggregation == 'FIRST' else at.max()
            # Typed as a static column's label is: the client reads the
            # edge row's value as it reads a column of the entity's row.
            tied = {_static_label(question, v) for v in column[at == edge]}
            return (
                next(iter(tied)) if len(tied) == 1 else OneOf(frozenset(tied))
            )
    if question.target == 'binary':
        return bool(value is not None and value > question.threshold)
    return value


def _order(value: Any) -> Any:
    """A value's place in its column's order: text by its UTF-8 bytes."""
    return value.encode() if isinstance(value, str) else value


def _exact(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(_plain(value)))


def _typed_label(question: Any, value: Any) -> Any:
    value = _plain(value)
    if question.stype == 'numerical':
        return float(value)
    return value


def _static_label(question: Any, value: Any) -> Any:
    """A static target's label, typed as the client sends it, which is
    as the old client sent it: an integer column's regression keeps its
    integers (an `int64` target), and a class of booleans is its text,
    `'True'` or `'False'`, since a multiclass target's classes are text
    on the wire."""
    value = _plain(value)
    if isinstance(value, bool) and question.stype != 'numerical':
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return _typed_label(question, value)


def passes_entity_filter(
    case: Any, found: Answer, entity: Any, anchor: pd.Timestamp
) -> bool:
    """`COUNT(facts.*, -INF, 0, days) > 0` at `anchor`; or `facts.status =
    'paid'`, read on the entity's row as the row its one link reaches is
    now, whatever the anchor."""
    if case.question.filter == 'entity-linked':
        grown = case.grown
        table, column = grown.entity.split('.')
        frame = grown.tables[table]
        route = read_route(case, table, 'facts', 'entity')
        found_read = read_values(grown.tables, route, 'facts', 'status')
        rows = frame.index[frame[column].map(_plain) == entity]
        return any(holds(found_read.get(int(row), []), 'paid') for row in rows)
    if case.question.filter != 'entity':
        return True
    when = times(case)
    rows = sorted(found.members.get(entity, set()))
    return bool((when.loc[rows] <= anchor).fillna(False).any())


def labelled(case: Any, found: Answer, anchor: pd.Timestamp) -> dict[Any, Any]:
    """Every entity that is a context example at `anchor`, with its label:
    those with a label passing the entity filter, and for a static column
    only those not asked about."""
    out = {}
    asked = set(case.grown.indices)
    for entity in found.entities:
        if (
            case.question.target in ('static', 'linked-static', 'parent-static')
            and entity in asked
        ):
            continue
        if not passes_entity_filter(case, found, entity, anchor):
            continue
        value = label(case, found, entity, anchor)
        if value is not None:
            out[entity] = value
    return out


def no_context(case: Any, found: Answer, latest: pd.Timestamp) -> bool:
    """Whether no entity has a label at any anchor the client draws
    context at: `latest`, the context anchor, and for a window each
    anchor one window's length before the last, `latest - k * (end -
    start)`, while it is not before the aggregated table's first time.
    No example exists to learn from, and the client must say so."""
    if pd.isna(times(case).min()):
        return True
    return not any(
        labelled(case, found, anchor)
        for anchor in context_anchors(case, latest)
    )


# --- typed equality ------------------------------------------------------------


def same(want: Any, got: Any) -> bool:
    """Equal and of one type: no `1 == '1'`, `1 == 1.0` or `True == 1`;
    floats compared at float32 with a tolerance."""
    if isinstance(want, OneOf):
        return any(same(v, got) for v in want.values)
    if isinstance(want, bool) or isinstance(got, bool):
        return type(want) is type(got) and want == got
    if isinstance(want, float):
        if not isinstance(got, float):
            return False
        return math.isclose(
            got, float(np.float32(want)), rel_tol=1e-6, abs_tol=1e-6
        )
    if isinstance(want, int):
        return isinstance(got, int) and want == got
    return type(want) is type(got) and want == got
