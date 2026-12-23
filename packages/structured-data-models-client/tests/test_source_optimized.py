# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional operations through a real non-SQL Source, using in-memory rows."""

import pandas as pd
import pyarrow as pa
import pytest
from generated_sources import InMemorySource, _holds

from sdm_client import (
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client import provider as p

ANCHOR = pd.Timestamp('2024-03-01')


class OptimizedSource(InMemorySource):
    """Reference subset: exact path totals and typed relations, never SQL.

    Ordinary scans can deliberately over-return and shuffle. Masked/grouped
    relations and aggregates always evaluate their complete operation exactly.
    """

    def __init__(
        self, tables, *, paths=False, groups=False, times=False, extra=False
    ):
        super().__init__(tables)
        self.paths, self.groups, self.times, self.extra = (
            paths,
            groups,
            times,
            extra,
        )
        self.requests = []
        self.rows = 0
        self.limit = 10000

    def capabilities(self):
        return p.Capabilities(
            join_paths=self.paths,
            grouped_relations=self.groups,
            derived_times=self.times,
            fallback=p.Fallback(self.limit, 2**24),
            text_times=p.TextTimes.CLIENT_RULES,
            fallback_text_order=p.TextOrder.BINARY_UTF8,
            filters=frozenset({p.FilterKind.IN, p.FilterKind.COMPARE}),
        )

    def relation(self, relation):
        if relation.group is not None:
            # The distinct non-null values across sides, each with its
            # member rows' count and, where the members have a time, the
            # earliest one.
            group = relation.group
            values, members = set(), []
            dtype = None
            for side in group.sides:
                table = self.relation(side.table)
                dtype = table[side.columns[0]].type
                for row in table.to_pylist():
                    value = row[side.columns[0]]
                    if value is None:
                        continue
                    values.add(value)
                    if side.members:
                        time = (
                            row[side.columns[1]]
                            if len(side.columns) > 1
                            else None
                        )
                        if (
                            group.cutoff is None
                            or time is not None
                            and pd.Timestamp(time).value <= group.cutoff
                        ):
                            members.append((value, time))
            ordered = sorted(values)
            arrays = [
                pa.array(ordered, type=dtype),
                pa.array(
                    [sum(v == value for v, _ in members) for value in ordered],
                    type=pa.int64(),
                ),
            ]
            if len(group.columns) > 2:
                arrays.append(
                    pa.array(
                        [
                            min(
                                (
                                    t
                                    for v, t in members
                                    if v == value and t is not None
                                ),
                                default=None,
                            )
                            for value in ordered
                        ],
                        type=pa.timestamp('ns'),
                    )
                )
            table = pa.Table.from_arrays(arrays, names=group.columns)
        else:
            table = self.tables[relation.table]
        if relation.mask is not None:
            mask = relation.mask
            rows = table.to_pylist()
            values = [
                row[mask.column] if self.holds(row, mask.filter) else None
                for row in rows
            ]
            at = table.schema.get_field_index(mask.column)
            table = table.set_column(
                at, mask.column, pa.array(values, type=table[mask.column].type)
            )
        if relation.derived_time is not None:
            clock = relation.derived_time
            values = []
            for row in table.to_pylist():
                for step in clock.steps:
                    key = row.get(step.link)
                    row = next(
                        (
                            r
                            for r in self.relation(step.table).to_pylist()
                            if key is not None and r[step.key] == key
                        ),
                        {},
                    )
                value = row.get(clock.read)
                if (
                    value is not None
                    and clock.reading == p.TimeReading.YYYYMMDD
                ):
                    value = pd.to_datetime(
                        str(value), format='%Y%m%d', errors='coerce'
                    )
                values.append(None if pd.isna(value) else value)
            table = table.append_column(
                clock.column, pa.array(values, type=pa.timestamp('ns'))
            )
        return table

    def holds(self, row, condition):
        if isinstance(condition, p.Compare):
            a, b = row[condition.column], condition.value.value
            if a is None or b is None:
                return False
            return {
                p.CompareOp.EQ: lambda: a == b,
                p.CompareOp.NE: lambda: a != b,
                p.CompareOp.LT: lambda: a < b,
                p.CompareOp.LE: lambda: a <= b,
                p.CompareOp.GT: lambda: a > b,
                p.CompareOp.GE: lambda: a >= b,
            }[condition.op]()
        if isinstance(condition, p.IsNull):
            return row[condition.column] is None
        if isinstance(condition, p.In):
            return row[condition.column] is not None and row[
                condition.column
            ] in [v.value for v in condition.values]
        if isinstance(condition, (p.AllOf, p.AnyOf)):
            return (all if isinstance(condition, p.AllOf) else any)(
                self.holds(row, f) for f in condition.filters
            )
        raise AssertionError(condition)

    def totals(self, request):
        path, total = request.path, request.total
        rows = []
        groups = {}
        for seed in path.seeds.reader.read_all().to_pylist():
            held = {seed[p.SEED_KEY]}
            identity = ('entity', seed[p.SEED_KEY])
            reached = True
            for at, hop in enumerate(path.hops):
                held = {
                    r[hop.column]
                    for r in self.relation(hop.table).to_pylist()
                    if r[hop.key] in held and r[hop.column] is not None
                }
                if at + 1 == path.climb:
                    reached = bool(held)
                    if len(held) == 1:
                        identity = ('climb', next(iter(held)))
            group = (
                groups.setdefault(identity, len(groups)) if reached else None
            )
            values = []
            for row in self.relation(path.table).to_pylist():
                if row[path.key] not in held:
                    continue
                time = row[path.window.column]
                if time is None:
                    continue
                if any(
                    bound is not None
                    and (
                        seed[bound.seed_column] is None
                        or not (
                            (
                                time >= seed[bound.seed_column]
                                if bound.inclusive
                                else time > seed[bound.seed_column]
                            )
                            if lower
                            else (
                                time <= seed[bound.seed_column]
                                if bound.inclusive
                                else time < seed[bound.seed_column]
                            )
                        )
                    )
                    for lower, bound in [
                        (True, path.window.lower),
                        (False, path.window.upper),
                    ]
                ):
                    continue
                value = 1 if total.column is None else row[total.column]
                if value is not None:
                    values.append(value)
            summed = sum(values)
            high, low = divmod(summed, 2**32)
            extreme = (
                (
                    min(values)
                    if total.aggregation == p.PathAggregation.MIN
                    else max(values)
                )
                if values
                else None
            )
            rows.append(
                [seed[p.SEED_BATCH], group, len(values), high, low, extreme]
            )
        names = [
            p.BATCH_COLUMN,
            p.PATH_GROUP,
            p.PATH_COUNT,
            p.PATH_HIGH,
            p.PATH_LOW,
            p.PATH_VALUE,
        ]
        return pa.Table.from_arrays(
            [
                pa.array([row[i] for row in reversed(rows)], pa.int64())
                for i in range(6)
            ],
            names=names,
        )

    def answer(self, request, expected):
        self.requests.append(request)
        if isinstance(request, p.PathTotals):
            table = self.totals(request)
        elif isinstance(request, p.Scan):
            table = self.relation(request.table)
            for f in request.filters:
                if self.extra and not isinstance(f, p.NotNull):
                    continue
                if isinstance(f, (p.Compare, p.In, p.IsNull, p.AnyOf, p.AllOf)):
                    table = table.filter(
                        pa.array(
                            [self.holds(row, f) for row in table.to_pylist()]
                        )
                    )
                else:
                    table = table.filter(_holds(table, f))
            table = table.select(request.columns)
            if request.limit is not None:
                table = table.slice(0, request.limit)
        else:
            return super().answer(request, expected)
        self.rows += table.num_rows
        indices = pa.array(range(table.num_rows - 1, -1, -1), type=pa.int64())
        return table.take(indices).to_reader(max_chunksize=3)


def fixture(joined=False, **capabilities):
    """Six users in three segments and their events, on an
    `OptimizedSource` declaring `capabilities`; where `joined`, each user
    has a time column, `joined`, 100 days before ANCHOR."""
    users = pa.table(
        {
            'uid': range(6),
            'segment': [0, 0, 1, 1, 2, 2],
            'active': [1, 0, 1, 0, 1, 0],
        }
    )
    if joined:
        users = users.append_column(
            'joined', pa.array([ANCHOR - pd.Timedelta(days=100)] * 6)
        )
    events = pa.table(
        {
            'eid': range(42),
            'uid': list(range(6)) * 7,
            'day': pa.array(
                [
                    ANCHOR + pd.Timedelta(days=d)
                    for d in [-30, 0, 1, 1, 30, 31, 60]
                    for _ in range(6)
                ]
            ),
            'amount': [10] * 6
            + [99] * 6
            + [2] * 6
            + [-1] * 6
            + [5] * 6
            + [100] * 12,
        }
    )
    source = OptimizedSource({'users': users, 'events': events}, **capabilities)
    schema = Schema.from_source(
        source,
        primary_keys={'users': 'uid', 'events': 'eid'},
        time_columns={'events': 'day', 'users': 'joined' if joined else None},
        relationships=[Relationship('events', 'uid', 'users', 'uid')],
    )
    source.requests.clear()
    source.rows = 0
    return source, schema


@pytest.mark.parametrize(
    'aggregation, expected', [('COUNT', 3), ('SUM', 6), ('MIN', -1), ('MAX', 5)]
)
def test_optional_path_totals_match_bounded_fallback(aggregation, expected):
    reads = []
    for enabled in [False, True]:
        source, schema = fixture(paths=enabled, extra=True)
        query = f'PREDICT {aggregation}(events.amount, 0, 30, days) FOR EACH users.uid'
        result = PredictiveQuery(query, schema).labels(20, anchor_time=ANCHOR)
        assert result.set_index('ENTITY').TARGET.to_dict() == {
            i: expected for i in range(6)
        }
        assert (
            any(isinstance(r, p.PathTotals) for r in source.requests) == enabled
        )
        reads.append(source.rows)
    assert reads[1] < reads[0]


def test_a_condition_on_another_user_column_after_for_each_is_refused():
    """`FOR EACH users.segment WHERE users.active = 1` is refused, saying to
    move the condition inside an aggregation.

    Assumptions:
    - Users have no date, so the refusal names no count to write.
    """
    _, schema = fixture()
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(
            'PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.segment '
            'WHERE users.active = 1',
            schema,
        ).labels(20, anchor_time=ANCHOR)
    said = str(refused.value)
    reason = refused.value.details['reason']
    assert reason == 'PQL_JOIN_EVENT_COLUMN_IN_ENTITY_FILTER', said
    assert said.endswith('Move this condition inside an aggregation.'), said


@pytest.mark.parametrize(
    'capabilities',
    [{}, {'paths': True}, {'groups': True}, {'paths': True, 'groups': True}],
)
def test_grouped_paths_keep_duplicate_facts_and_filters(capabilities):
    """Each segment adds up its active users' events, duplicates kept,
    whatever the source declares; only a source declaring grouped relations
    is asked for the table of segments.

    Assumptions:
    - The condition on `users.active` sits inside the sum.
    - Each segment has one active user, whose events in the window amount
      to 2, -1 and 5 (counted by hand).
    - A grouped answer holds each value with its member rows' count.
    - Scans return extra rows (`extra`), so the core applies its filters.
    """
    source, schema = fixture(extra=True, **capabilities)
    labels = PredictiveQuery(
        'PREDICT SUM(events.amount WHERE users.active = 1, 0, 30, days) '
        'FOR EACH users.segment',
        schema,
    ).labels(20, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {0: 6, 1: 6, 2: 6}
    assert any(
        isinstance(r, p.Scan) and r.table.group is not None
        for r in source.requests
    ) == capabilities.get('groups', False)


@pytest.mark.parametrize(
    'joined, columns, side',
    [
        (False, ('segment', '__kumo_rows'), ('segment',)),
        (
            True,
            ('segment', '__kumo_rows', '__kumo_first'),
            ('segment', 'joined'),
        ),
    ],
    ids=['untimed', 'timed'],
)
def test_a_source_building_the_table_of_groups_counts_each_group_s_members(
    joined, columns, side
):
    """A source declaring grouped relations is asked for each segment with
    its member rows' count and, where the members have a time, the first
    one; the member side is marked, and no cutoff, stored time or mask is
    sent. Each segment adds up its users' events.

    Assumptions:
    - Each user's events in the window amount to 2, -1 and 5, and each
      segment holds two users: 12 a segment (counted by hand).
    - Where `joined`, every user joined 100 days before ANCHOR.
    """
    source, schema = fixture(joined=joined, extra=True, groups=True)
    labels = PredictiveQuery(
        'PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.segment',
        schema,
    ).labels(20, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {0: 12, 1: 12, 2: 12}
    grouped = [
        r.table
        for r in source.requests
        if isinstance(r, p.Scan) and r.table.group is not None
    ]
    assert grouped, source.requests
    for relation in grouped:
        group = relation.group
        assert group.columns == columns
        assert [(s.columns, s.members) for s in group.sides] == [(side, True)]
        assert (group.cutoff, group.stored, relation.mask) == (None, None, None)


def test_float_sum_checks_opposite_infinities_before_they_can_cancel():
    events = pa.table(
        {
            'eid': [0, 1, 2, 3],
            'uid': [0] * 4,
            'day': [ANCHOR + pd.Timedelta(days=d) for d in (-1, 1, 2, 31)],
            'amount': [0.0, float('inf'), float('-inf'), 0.0],
        }
    )
    source = OptimizedSource(
        {'users': pa.table({'uid': [0]}), 'events': events},
        paths=True,
        extra=True,
    )
    schema = Schema.from_source(
        source,
        primary_keys={'users': 'uid', 'events': 'eid'},
        time_columns={'events': 'day', 'users': None},
        relationships=[Relationship('events', 'uid', 'users', 'uid')],
    )
    source.requests.clear()
    query = PredictiveQuery(
        'PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.uid', schema
    )
    with pytest.raises(StructuredDataError) as caught:
        query.labels(1, anchor_time=ANCHOR)
    assert caught.value.details['reason'] == 'not_finite'
    assert caught.value.details['count'] == 2
    assert not any(isinstance(r, p.PathTotals) for r in source.requests)


def test_filtered_aggregate_does_not_use_path_totals_and_limits_still_apply():
    source, schema = fixture(paths=True, extra=True)
    result = PredictiveQuery(
        'PREDICT SUM(events.amount WHERE events.amount > 0, 0, 30, days) FOR EACH users.uid',
        schema,
    ).labels(20, anchor_time=ANCHOR)
    assert result.set_index('ENTITY').TARGET.to_dict() == {
        i: 7 for i in range(6)
    }
    assert not any(isinstance(r, p.PathTotals) for r in source.requests)
    source.limit = 2
    with pytest.raises(StructuredDataError, match='limit|budget|rows'):
        PredictiveQuery(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH users.uid', schema
        ).labels(20, anchor_time=ANCHOR)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('linked', [False, True])
def test_derived_clocks_apply_exact_windows(enabled, linked):
    source, _ = fixture(paths=True, times=enabled, extra=True)
    events = source.tables['events']
    dates = sorted(set(events['day'].to_pylist()))
    ids = [int(d.strftime('%Y%m%d')) for d in events['day'].to_pylist()]
    source.tables['events'] = events.drop(['day']).append_column(
        'date_id', pa.array(ids)
    )
    times: dict[str, str | None] = {'events': 'date_id'}
    keys = {'users': 'uid', 'events': 'eid'}
    links = [Relationship('events', 'uid', 'users', 'uid')]
    query = 'PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.uid'
    if linked:
        source.tables['dates'] = pa.table(
            {
                'date_id': [int(d.strftime('%Y%m%d')) for d in dates],
                'day': dates,
            }
        )
        keys['dates'] = 'date_id'
        links.append(Relationship('events', 'date_id', 'dates', 'date_id'))
        times = {'events': None, 'dates': 'day'}
        query = query.replace(
            'days)', 'days ON events.date_id -> dates.date_id -> dates.day)'
        )
    schema = Schema.from_source(
        source, primary_keys=keys, time_columns=times, relationships=links
    )
    source.requests.clear()
    labels = PredictiveQuery(query, schema).labels(20, anchor_time=ANCHOR)
    assert labels.set_index('ENTITY').TARGET.to_dict() == {
        i: 6 for i in range(6)
    }
    relations = [
        r.path.table if isinstance(r, p.PathTotals) else r.table
        for r in source.requests
        if isinstance(r, (p.PathTotals, p.Scan))
    ]
    assert any(r.derived_time is not None for r in relations) == enabled


@pytest.mark.parametrize('backend', ['duckdb', 'sqlite', 'postgres'])
def test_sql_and_non_sql_totals_agree(backend, tmp_path):
    from generated_sources import opened

    source, _ = fixture(paths=True)
    with opened(
        backend, {n: t.to_pandas() for n, t in source.tables.items()}, tmp_path
    ) as sql:
        schema = Schema.from_source(
            sql,
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'day'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
        )
        labels = PredictiveQuery(
            'PREDICT SUM(events.amount, 0, 30, days) FOR EACH users.uid', schema
        ).labels(20, anchor_time=ANCHOR)
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            i: 6 for i in range(6)
        }


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('broken', [False, True])
def test_whole_path_follows_climb_and_keeps_shared_parent_totals(
    enabled, broken
):
    """Each user's total is its group's events, summed along the written
    path that climbs twice; a source with path totals reads them in one
    request.

    Assumptions:
    - `user_groups` is keyed by `uid`, so a user's first hop reaches one
      row; user 5's group is null when `broken`.
    """
    source, _ = fixture(paths=enabled, extra=True)
    source.tables['groups'] = pa.table({'gid': [0, 1, 2]})
    # These facts point directly to groups, whose keys are only 0..2.
    # Keep the prior oracle's contributing rows and complete required links.
    events = source.tables['events']
    source.tables['events'] = events.filter(
        pa.compute.is_in(
            events['uid'], value_set=source.tables['groups']['gid']
        )
    )
    source.tables['user_groups'] = pa.table(
        {
            'uid': range(6),
            'gid': pa.array([0, 0, 1, 1, 2, None if broken else 2]),
        }
    )
    schema = Schema.from_source(
        source,
        primary_keys={
            'users': 'uid',
            'user_groups': 'uid',
            'groups': 'gid',
            'events': 'eid',
        },
        time_columns={'events': 'day'},
        relationships=[
            Relationship('users', 'uid', 'user_groups', 'uid'),
            Relationship('user_groups', 'gid', 'groups', 'gid'),
            Relationship('events', 'uid', 'groups', 'gid'),
        ],
    )
    source.requests.clear()
    result = PredictiveQuery(
        'PREDICT SUM(user_groups.uid -> user_groups.gid -> groups.gid -> '
        'events.uid -> events.amount, 0, 30, days) FOR EACH users.uid',
        schema,
    ).labels(20, anchor_time=ANCHOR)
    assert result.set_index('ENTITY').TARGET.to_dict() == {
        i: 6 for i in range(5 if broken else 6)
    }
    paths = [r.path for r in source.requests if isinstance(r, p.PathTotals)]
    assert bool(paths) == enabled
    if enabled:
        assert paths[0].climb == 2
        assert [(h.table.table, h.key, h.column) for h in paths[0].hops] == [
            ('user_groups', 'uid', 'gid'),
            ('groups', 'gid', 'gid'),
        ]
