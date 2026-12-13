# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Additional graphs for measuring generalization after freezing the skill."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sdm_client import Relationship


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    expected: str
    lookups: tuple[str, ...] = ()
    via: tuple[str, ...] = ()
    clock: str | None = None
    groups: tuple[str, ...] = ()
    broken: str = ''
    context: str | None = None


# Each domain uses a different set of identifiers. The seed also changes
# the shape of the graph, distractors, number of rows and time horizon.
DOMAINS = (
    (
        'parcels',
        'depots',
        'weight_kg',
        'service',
        'Express',
        'Economy',
        'Standard',
    ),
    (
        'repairs',
        'garages',
        'labor_hours',
        'severity',
        'Minor',
        'Major',
        'Critical',
    ),
    ('stays', 'hotels', 'nights', 'room_type', 'Suite', 'Studio', 'Loft'),
    ('transfers', 'branches', 'dollars', 'network', 'SWIFT', 'Wire', 'ACH'),
    (
        'loans',
        'libraries',
        'duration_days',
        'format',
        'Print',
        'Digital',
        'Audio',
    ),
    ('leases', 'agencies', 'rent', 'zone', 'Lake', 'Hill', 'Coast'),
    ('tickets', 'teams', 'effort_hours', 'priority', 'High', 'Medium', 'Low'),
    ('orders', 'cafes', 'portions', 'meal', 'Lunch', 'Dinner', 'Breakfast'),
    ('shipments', 'ports', 'tons', 'cargo', 'Dry', 'Refrigerated', 'Bulk'),
    ('runs', 'clusters', 'gpu_seconds', 'queue', 'Urgent', 'Batch', 'Normal'),
    (
        'trips',
        'stations',
        'distance_km',
        'class_name',
        'Basic',
        'Premium',
        'Flex',
    ),
    ('withdrawals', 'banks', 'amount', 'method', 'ATM', 'Card', 'Counter'),
    ('bookings', 'venues', 'attendees', 'category', 'Music', 'Sports', 'Art'),
    (
        'claims',
        'providers',
        'reimbursement',
        'plan',
        'Gold',
        'Silver',
        'Bronze',
    ),
    (
        'scans',
        'clinics',
        'duration_ms',
        'device',
        'Mobile',
        'Fixed',
        'Portable',
    ),
    ('payments', 'stores', 'tax', 'currency', 'USD', 'EUR', 'GBP'),
    ('streams', 'channels', 'minutes', 'quality', 'Ultra', 'High', 'Low'),
    ('contracts', 'vendors', 'fee', 'tier', 'Pro', 'Plus', 'Free'),
    ('requests', 'services', 'latency_ms', 'protocol', 'HTTP', 'TCP', 'UDP'),
    ('deliveries', 'warehouses', 'volume', 'packaging', 'Box', 'Crate', 'Bag'),
)


def holdout():
    for i, (events, groups, metric, kind, first, second, third) in enumerate(
        DOMAINS
    ):
        rng = np.random.default_rng(8800 + i)
        n = 380 + 7 * i
        days = 8 + i
        when = f'over the next {days} days'
        entity = f'{groups}.id'
        field = f'{events}.{kind}'
        target = f'{events}.{metric}'
        facts = pd.DataFrame(
            {
                'id': range(n),
                'recorded': pd.date_range('2023-02-01', periods=n),
                metric: rng.uniform(1, 500, n),
                kind: rng.choice([first, second, third], n),
                'flag': rng.choice(['On', 'Off'], n),
                'owner': rng.integers(0, 18, n),
            }
        )
        data = {
            events: facts,
            groups: pd.DataFrame(
                {'id': range(18), 'area': ['Central', 'East', 'West'] * 6}
            ),
        }
        links = [Relationship(events, 'owner', groups, 'id')]
        clocks = {events: 'recorded'}
        keys = {events: 'id', groups: 'id'}
        extra = []
        if i % 4 == 0:
            # A second time column on a different table on the same path.
            resources = f'{events}_assets'
            facts['asset'] = rng.integers(0, 47, n)
            data[resources] = pd.DataFrame(
                {
                    'id': range(47),
                    'registered': pd.date_range(
                        '2023-01-01', periods=47, freq='5D'
                    ),
                }
            )
            keys[resources] = 'id'
            clocks[resources] = 'registered'
            links.append(Relationship(events, 'asset', resources, 'id'))
            for table, stamp in clocks.items():
                extra.append(
                    Case(
                        f'{events}-time-{stamp}',
                        f'Count rows of {resources} per {entity} {when}, using {table}.{stamp} for the time window.',
                        f'PREDICT COUNT({resources}.*, 0, {days}, days) FOR EACH {entity}',
                        clock=table,
                    )
                )
        elif i % 4 == 1:
            # The same parent is reachable in two distinct roles.
            data['staff'] = pd.DataFrame(
                {'id': range(23), 'name': [f'person{n}' for n in range(23)]}
            )
            keys['staff'] = 'id'
            for role in ('author', 'approver'):
                facts[role] = rng.integers(0, 23, n)
                links.append(Relationship(events, role, 'staff', 'id'))
            extra = [
                Case(
                    f'{events}-role',
                    f'How many {events} will each staff member approve {when}? Use the approver relationship.',
                    f'PREDICT COUNT({events}.*, 0, {days}, days) FOR EACH staff.id',
                    via=(f'{events}.approver',),
                ),
                Case(
                    f'{events}-unspecified',
                    f'How many {events} per staff member {when}?',
                    'clarify',
                ),
            ]
        elif i % 4 == 2:
            depth = 2 + (i // 4) % 3
            parent = groups
            for layer in range(depth):
                name = f'division_{layer}'
                data[parent]['parent'] = rng.integers(0, 7, len(data[parent]))
                data[name] = pd.DataFrame(
                    {'id': range(7), 'size': rng.integers(1, 100, 7)}
                )
                keys[name] = 'id'
                links.append(Relationship(parent, 'parent', name, 'id'))
                parent = name
            extra = [
                Case(
                    f'{events}-deep-{op}',
                    f'For each {parent}.id, predict the {word} {metric} across {events} {when}.',
                    f'PREDICT {op}({target}, 0, {days}, days) FOR EACH {parent}.id',
                )
                for op, word in [('MIN', 'smallest'), ('MAX', 'largest')]
            ]
        else:
            data['targets'] = pd.DataFrame(
                {
                    'zone': list(range(8)) * 3,
                    'period': [1] * 8 + [2] * 8 + [3] * 8,
                    'quota': rng.uniform(1, 100, 24),
                }
            )
            keys['targets'] = ['zone', 'period']
            extra = [
                Case(
                    f'{events}-tuple',
                    'Predict quota per full zone and period key in targets, for the '
                    + events
                    + ' planning exercise.',
                    'PREDICT targets.quota FOR EACH targets.(zone, period)',
                    groups=('targets.zone', 'targets.period'),
                ),
                Case(
                    f'{events}-disconnected',
                    f'Total {metric} from {events} {when} linked to each targets.zone.',
                    'unsupported',
                ),
            ]
        if i % 3 == 0:
            # Repeated names on an unrelated table must not change the answer.
            data['archive'] = facts[['id', metric, kind]].copy()
            keys['archive'] = 'id'
        cases = [
            Case(
                f'{events}-count',
                f'How many {events} are expected {when} per {entity}?',
                f'PREDICT COUNT({events}.*, 0, {days}, days) FOR EACH {entity}',
            ),
            Case(
                f'{events}-total',
                f'Break down total {metric} for {events} by {kind} {when}.',
                f'PREDICT SUM({target}, 0, {days}, days) FOR EACH {field}',
            ),
            Case(
                f'{events}-mean',
                f'What is the expected average {metric} per {entity} {when} across {events}?',
                f'PREDICT AVG({target}, 0, {days}, days) FOR EACH {entity}',
            ),
            Case(
                f'{events}-distinct',
                f'Count distinct {kind} values in {events} {when} for each {entity}.',
                f'PREDICT COUNT_DISTINCT({field}, 0, {days}, days) FOR EACH {entity}',
            ),
            Case(
                f'{events}-list',
                f'Count {events} per {entity} {when} where {kind} is either {first.lower()} or {second.lower()}.',
                f"PREDICT COUNT({events}.* WHERE {field} IN ('{first}', '{second}'), 0, {days}, days) FOR EACH {entity}",
                (field,),
            ),
            Case(
                f'{events}-two-filters',
                f'Total {metric} from {events} per {entity} {when} with {kind} set to {third.lower()} and flag set to on.',
                f"PREDICT SUM({target} WHERE {field} = '{third}' AND {events}.flag = 'On', 0, {days}, days) FOR EACH {entity}",
                (field, f'{events}.flag'),
            ),
            Case(
                f'{events}-missing',
                f'Average {metric} in {events} per postal code {when}.',
                'unsupported',
            ),
            Case(
                f'{events}-horizon',
                f'Predict the future number of {events} for each {entity}.',
                'clarify',
            ),
            *extra,
        ]
        yield (
            data,
            dict(primary_keys=keys, relationships=links, time_columns=clocks),
            [field, f'{events}.flag'],
            cases,
        )
