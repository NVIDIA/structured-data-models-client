# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The oracle: what a generated question's answer must be, from the tables
and links alone, sharing no code with the client.

Written from `docs/development/designs/generated-coverage.md`, section 2,
and `routes-in-any-direction.md`, points 2 to 5, not from the client's
search:

- **Routes.** A route is a list of steps from the aggregated table to the
  entity's, each a declared link walked up (child to parent) or down
  (parent to child). A link to a column that repeats in its parent, which
  is not the parent's key, stands for a table of its values: walked
  either way it is one step up.
- **An aggregation's route** is the path the query writes (the case's
  `route`); with none written, the one link from the aggregated table to
  the key of the entity's table. No such link, or two, has no answer.
  Where the entity is the values of a column, the route reaches its
  table, and each row counts toward its value.
- **A column of another table** (`data-model-design.md`, 2.5): read on
  the row of the table it is asked of, its home (the aggregated table
  inside an aggregation's filter, else the entity's), along a route
  found by kind, tried in order and stopping at the first that has one:
  up only; one step down; one turn (up then down; down then up); two
  turns (up, down, up); down, up, down. No table twice; at most six
  links. Two routes of the fewest links that pass the same tables the
  same way, apart only in the link between two of them, have no answer.
  Otherwise rules in order leave one (`path-choice.md`): fewest links;
  reach, the most rows of the route's first table that join a row of its
  last along it; first by its steps, `table.column` and then the
  direction. Where the home and the table are an aggregation's pair, its
  route. A route of links up alone reads one value (null where a link is
  null or dangling); any other route tests whether some row it reaches
  holds the condition. A static target is such a read, and has no answer
  where the route is not up alone.
- **Meaning.** An entity's label aggregates the set of the aggregated
  table's rows the route joins to it: set semantics over (entity, row)
  pairs, each row once per entity and possibly toward several. A null or
  dangling key at any step joins nothing. An entity row whose leading up
  steps, read from its own side, break has no label (a step into a
  table of values breaks on a null, not on a value nothing else holds);
  any other entity joined to no row gets 0 for `SUM`, `COUNT` and `COUNT_DISTINCT` and no
  label otherwise. For multi-hop targets (approved 7 Dec), every required
  link of an in-window fact must exist, including intermediate bridge
  entries. Missing links refuse instead of silently dropping facts; an
  optional final child and existing single-hop behavior are preserved.
- **Window** `(anchor + start, anchor + end]` on the aggregated table's
  time; a null time, or for an aggregation of a column a null value, is
  skipped.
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

import math
from collections.abc import Iterator, Sequence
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


def links_of(grown: Any) -> list[Link]:
    """The declared links; one naming a column of a key of several, from a
    table holding every column of it, is read as the whole key."""
    out = []
    for relationship in grown.links:
        child, parent = relationship.source_table, relationship.target_table
        key = grown.keys.get(parent)
        key_columns = tuple(key) if isinstance(key, list) else (key,)
        if (
            len(key_columns) > 1
            and relationship.target_column in key_columns
            and all(c in grown.tables[child].columns for c in key_columns)
        ):
            out.append(Link(child, key_columns, parent, key_columns, False))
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

    @property
    def shown(self) -> tuple[str, int]:
        return (self.link.named, 0 if self.forward else 1)


Route = tuple[Step, ...]


def kind(route: Route) -> int | None:
    """1 up only, 2 one step down, 3 one turn, 4 two turns, 5 down, up,
    down; None for a shape no route takes. The empty route, a table to
    itself, is 0."""
    if not route:
        return 0
    shape = ''.join('U' if step.up else 'D' for step in route)
    if 'DD' in shape:
        return None
    turns = sum(a != b for a, b in itertools_pairwise(shape))
    if 'D' not in shape:
        return 1
    if shape == 'D':
        return 2
    if turns == 1:
        return 3
    if turns == 2 and shape[0] == 'U':
        return 4
    if turns == 2:
        return 5
    return None


def itertools_pairwise(text: str) -> Iterator[tuple[str, str]]:
    return zip(text, text[1:], strict=False)


def every_route(links: Sequence[Link], start: str, end: str) -> list[Route]:
    """Every route from `start` to `end` of a kind, within the hop limit."""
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
        if len(so_far) == MOST_LINKS:
            return
        for link in links:
            if link.child == link.parent:
                continue
            for forward in (True, False):
                step = Step(link, forward)
                if step.start != at or step.end in seen:
                    continue
                route = (*so_far, step)
                shape = ''.join('U' if s.up else 'D' for s in route)
                if 'DD' in shape or shape.count('D') > 2:
                    continue
                walk(step.end, route, seen | {step.end})

    walk(start, (), frozenset({start}))
    return found


def reach(tables: dict[str, pd.DataFrame], route: Route) -> int:
    """How many rows of the route's first table join a row of its last."""
    return len(set(walk(tables, route, route[0].start)['row']))


def shortest(found: list[Route]) -> list[Route]:
    """The routes of the first kind found, and of the fewest links."""
    best_kind = min(kind(r) for r in found)  # type: ignore[type-var]
    left = [r for r in found if kind(r) == best_kind]
    fewest = min(len(r) for r in left)
    return [r for r in left if len(r) == fewest]


def choose(tables: dict[str, pd.DataFrame], found: list[Route]) -> Route:
    left = shortest(found)
    if len(left) > 1:
        reached_rows = [reach(tables, r) for r in left]
        best = max(reached_rows)
        left = [r for r, n in zip(left, reached_rows, strict=True) if n == best]
    return min(left, key=lambda r: [s.shown for s in r])


def parallel(found: list[Route]) -> None:
    """No answer where two of the shortest routes pass the same tables the
    same way and differ only in a link between two of them."""
    left = shortest(found)
    for at, one in enumerate(left):
        for other in left[at + 1 :]:
            way = [(s.start, s.end, s.forward) for s in one]
            if way != [(s.start, s.end, s.forward) for s in other]:
                continue
            a, b = next(
                (a, b) for a, b in zip(one, other, strict=True) if a != b
            )
            raise NoAnswer(
                'ambiguous-foreign-key',
                f'{a.link.named} and {b.link.named} both join '
                f'{a.link.child} to {a.link.parent}',
            )


def along(route: Sequence[tuple[str, str]], links: Sequence[Link]) -> Route:
    """`route`, hops `(start, end)` from the entity's key to `facts` as a
    query writes them, as steps from `facts`. A link of several columns
    is named by its first."""
    steps = []
    for start, end in route:
        hop = (tuple(start.split('.')), tuple(end.split('.')))
        for link in links:
            child = (link.child, link.child_columns[0])
            parent = (link.parent, link.parent_columns[0])
            if hop == (parent, child):
                steps.append(Step(link, True))
                break
            if hop == (child, parent):
                steps.append(Step(link, False))
                break
        else:
            raise AssertionError(f'no link joins {start} and {end}')
    return tuple(reversed(steps))


def aggregation_route(grown: Any, links: Sequence[Link], target: str) -> Route:
    """The route an aggregation follows from `facts` to the entity's
    table: the one the query writes, or with none written, the one link
    from the aggregated table to that table's key."""
    if grown.route is not None:
        return along(grown.route, links)
    table = grown.entity.split('.')[0]
    key = grown.keys.get(table)
    key_columns = tuple(key) if isinstance(key, list) else (key,)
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


def reached(
    case: Any,
    home: str,
    table: str,
    column: str,
    aggregated: Route | None = None,
) -> tuple[Route, dict[int, list[Any]]] | None:
    """The route a column of `table` is read along on the rows of
    `home`, and for each row of `home` the values of `column` of the rows
    of `table` it reaches; None where no route reaches it. Where the
    aggregation's route, `aggregated`, joins the same two tables, it is
    the one."""
    found = every_route(links_of(case.grown), home, table)
    if not found:
        return None
    parallel(found)
    route = choose(case.grown.tables, found)
    if aggregated and home == 'facts' and aggregated[-1].end == table:
        route = aggregated
    tables = case.grown.tables
    pairs = walk(tables, route, home)
    out: dict[int, list[Any]] = {}
    for row, at in zip(pairs['row'], pairs['at'], strict=True):
        out.setdefault(int(row), []).append(
            _plain(tables[table][column].loc[at])
        )
    return route, out


def reads_one(route: Route) -> bool:
    """A route of links up alone, none into a table of values: it reads
    one value."""
    return all(step.forward and not step.link.value for step in route)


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
    #: The route, where it joins `facts` to the entity's table by its key,
    #: not to a column's values.
    pair_route: Route | None = None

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
    for (table, column), stype in grown.stypes.items():
        dtype = dtype_of(tables[table][column])
        if stype not in MEANINGS[dtype]:
            raise NoAnswer('meaning', f'{dtype} as {stype}')
    stype = question.stype
    target = question.target
    if target in ('linked-static', 'parent-static'):
        read = 'd0' if target == 'linked-static' else 'countries'
        home, home_column = grown.entity.split('.')
        found_read = (
            reached(case, home, read, 'city')
            if grown.keys.get(home) == home_column
            else None
        )
        if found_read is None or not reads_one(found_read[0]):
            raise NoAnswer(
                'linked-target', f'{read}.city is not one value per entity'
            )
    if question.filter == 'entity-linked':
        # A column many rows hold for one entity is read as some such row
        # up to the anchor meeting it, a count over a window open to the
        # past (owner decision D5, 3 Dec); with no window to the target, a
        # static query, it has no one value and is refused.
        home, home_column = grown.entity.split('.')
        found_read = (
            reached(case, home, 'facts', 'status')
            if grown.keys.get(home) == home_column
            else None
        )
        if found_read is None or (
            not reads_one(found_read[0]) and not question.windowed
        ):
            raise NoAnswer(
                'event-column', 'facts.status is not one value per entity'
            )
    if target == 'past':
        raise NoAnswer('past', 'the window ends at the prediction time')
    # Numbers declared categorical are still numbers: their sum and mean
    # are answered as a regression (Q7, owner, 2 Dec).
    numbers = question.dtype in ('int', 'float', 'decimal')
    if target in ('SUM', 'AVG') and not (
        stype == 'numerical' or (stype == 'categorical' and numbers)
    ):
        raise NoAnswer('aggregate', f'{target} of a {stype} column')
    # The least and greatest value of any column a model predicts: a number,
    # a category or an ID (`aggregation-types.md`).
    if target in ('MIN', 'MAX') and stype not in PREDICTABLE:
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
    if target in ('linked-static', 'parent-static'):
        read = 'd0' if target == 'linked-static' else 'countries'
        found_read = reached(case, table, read, 'city')
        assert found_read is not None
        frame = tables[table]
        for row, value in zip(frame.index, frame[column], strict=True):
            held = found_read[1].get(int(row), [])
            if pd.notna(value) and held and held[0] is not None:
                static[_plain(value)] = held[0]
    result = Answer(
        task_of(question),
        entities,
        members,
        unlabelled,
        route,
        static,
        route if keyed else None,
    )
    if context_anchor is not None:
        empty = no_context(case, result, context_anchor)
        try:
            require_complete(case, result, context_anchor)
        except NoAnswer as no:
            if empty:
                # Both causes are independently proved. Refusal order is
                # not a semantic promise; neither permits returning totals.
                raise NoAnswer('required-links-or-no-context', str(no)) from no
            raise
        if empty:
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


def require_complete(case: Any, found: Answer, latest: pd.Timestamp) -> None:
    """Approved required-link completeness for multi-hop target windows.

    Check actual row joins, including every outgoing bridge edge, before
    target or entity filters. A missing required parent or intermediate
    bridge entry has no complete answer. A parent need not have a final
    child entity. Single logical links retain their prior semantics.
    Physical existence and temporal eligibility differ: a future parent
    exists, but does not propagate obligations to later steps.
    """
    route = found.route
    if not case.question.windowed or route is None or len(route) < 2:
        return
    tables = case.grown.tables
    when = times(case)
    for anchor in context_anchors(case, latest):
        lower = anchor + pd.Timedelta(days=case.question.start)
        upper = anchor + pd.Timedelta(days=case.question.end)
        rows = set(when.index[(when > lower) & (when <= upper)])
        for index, step in enumerate(route):
            pairs = walk(tables, (step,), step.start)
            pairs = pairs[pairs['row'].isin(rows)]
            final_child = index == len(route) - 1 and not step.forward
            missing = rows - set(pairs['row'])
            if missing and not final_child:
                raise NoAnswer(
                    'required-links',
                    f'{step.link.named}: rows {sorted(missing)} have no '
                    f'required match in {step.end}',
                )
            rows = set(pairs['at'])
            clock = case.grown.times.get(step.end)
            if clock and index < len(route) - 1:
                at = pd.to_datetime(tables[step.end][clock])
                rows.intersection_update(at.index[at <= upper])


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
        # A number's extreme is a number, unless the number is an ID; a
        # value that is not a number is one of its classes.
        numbers = question.dtype in ('int', 'float', 'decimal')
        return (
            'regression'
            if question.stype == 'numerical'
            or (numbers and question.stype == 'categorical')
            else 'multiclass_classification'
        )
    return 'regression'


# --- labels --------------------------------------------------------------------


def times(case: Any) -> pd.Series:
    """The aggregated table's time per row, as a timestamp, read the way
    its kind is written; a time read through a link, through it."""
    grown = case.grown
    facts = grown.tables['facts']
    kind_ = grown.topology.time
    if kind_ == 'linked':
        dates = grown.tables['dates'].set_index('date_id')['date']
        return (
            facts['date_id']
            .map(lambda k: dates.get(k) if pd.notna(k) else pd.NaT)
            .astype('datetime64[ns]')
        )
    column = facts['at']
    if kind_ == 'yyyymmdd':
        return pd.to_datetime(column.astype('string'), format='%Y%m%d')
    if kind_ in ('text', 'date'):
        return pd.to_datetime(column.astype('string'), format='%Y-%m-%d')
    return pd.to_datetime(column)


#: The filters on a column of another table, read along a route: the
#: table, its column, and the value it must hold.
REFERENCED = {
    'linked-deep': ('d0s', 'city', 'Paris'),
    'linked-role': ('p1', 'city', 'Paris'),
}


def kept(
    case: Any, rows: pd.DataFrame, at: pd.Series, route: Route | None = None
) -> pd.Series:
    """Whether each of `rows` passes the question's filter: a column of
    `facts`, or of `d0`, read through `facts.d0_id` (no row, or a null,
    passes nothing); or a column read along a route."""
    which = case.question.filter
    true = pd.Series(True, index=rows.index)
    if which in ('none', 'entity', 'entity-linked'):
        return true
    if which in REFERENCED or which == 'linked-down':
        if which == 'linked-down':
            table, column = 'facts_promos', 'promos_id'
            wanted = _plain(case.grown.tables['promos']['promos_id'].iloc[0])
        else:
            table, column, wanted = REFERENCED[which]
        found = reached(case, 'facts', table, column, route)
        assert found is not None, f'no route from facts to {table}'
        return pd.Series(
            [holds(found[1].get(int(row), []), wanted) for row in rows.index],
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
    held = kept(case, rows, at, found.pair_route)
    rows, at = rows[held], at[held]
    if question.target == 'rank':
        ranked = set(rows['d0_id'].dropna().map(_plain))
        return [c in ranked for c in case.grown.candidates]
    if question.target == 'rank-linked':
        found_read = reached(case, 'facts', 'd0', 'd0s_id', found.pair_route)
        assert found_read is not None
        ranked = {
            v
            for row in rows.index
            for v in found_read[1].get(int(row), [])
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
    'paid'`: read on the entity's row as the row it reaches up links is
    now, whatever the anchor; or, where it reaches many `facts` rows, as
    some of them up to `anchor` holding it (owner decision D5)."""
    if case.question.filter == 'entity-linked':
        grown = case.grown
        table, column = grown.entity.split('.')
        frame = grown.tables[table]
        found_read = reached(case, table, 'facts', 'status')
        if found_read is None:
            return False
        rows = frame.index[frame[column].map(_plain) == entity]
        if reads_one(found_read[0]):
            return any(
                holds(found_read[1].get(int(row), []), 'paid') for row in rows
            )
        mine = {int(row) for row in rows}
        pairs = walk(grown.tables, found_read[0], table)
        when = times(case)
        status = grown.tables['facts']['status']
        return any(
            int(row) in mine
            and holds([_plain(status.loc[at])], 'paid')
            and bool(when.loc[at] <= anchor)
            for row, at in zip(pairs['row'], pairs['at'], strict=True)
        )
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
