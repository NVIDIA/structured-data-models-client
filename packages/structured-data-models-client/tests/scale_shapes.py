# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The cost-at-scale shapes: a fact table reached three ways that each
multiply what a label read holds, their tables (`data/scale_shapes.sql`),
and a direct DuckDB computation of their labels.

- **hub:** `facts.country_id -> countries`, `FOR EACH countries.country_id`;
  a tenth of the facts name one country.
- **shared parent:** `facts -> accounts -> branches <- cards`,
  `FOR EACH cards.card_id`; every card of a branch shares its facts. A
  card leaves by `branch_id`, not its key, so no path can be written and
  its queries are refused; the tests leave it out.
- **per value:** `facts -> customers`, `FOR EACH customers.country`; each
  country's facts are those of all its customers.

`test_cost_at_scale.py` runs them at 100,000 rows, and
`scripts/benchmarks/client_cost.py scale` at 10M and 1B. Nothing here
imports pytest or the client.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

SQL = Path(__file__).parent / 'data' / 'scale_shapes.sql'


def sizes(rows: int) -> dict[str, int]:
    """The other tables' sizes for a fact table of `rows` rows: a customer
    and a card for every ten facts, an account for every hundred, up to
    the sizes the design models (10M customers and cards, 1M accounts),
    and a branch for every thousand accounts, at least 100."""
    customers = min(rows // 10, 10_000_000)
    accounts = min(rows // 100, 1_000_000)
    return {
        'rows': rows,
        'customers': customers,
        'accounts': accounts,
        'branches': max(100, accounts // 1000),
        'cards': customers,
    }


def statements(rows: int) -> list[str]:
    """`scale_shapes.sql` for `rows` fact rows, one statement each."""
    text = '\n'.join(
        line
        for line in SQL.read_text().splitlines()
        if not line.startswith('--')
    )
    return [
        s.strip() for s in text.format(**sizes(rows)).split(';') if s.strip()
    ]


#: Each shape: the tables it reads, their keys, links (child table and
#: column, parent table and column) and entity, an entity it predicts
#: for, and the facts an entity aggregates, as SQL over `e.entity` and `f`.
SHAPES: dict[str, dict[str, Any]] = {
    'hub': {
        'tables': ['countries', 'facts'],
        'keys': {'countries': 'country_id', 'facts': 'fact_id'},
        'links': [('facts', 'country_id', 'countries', 'country_id')],
        'entity': 'countries.country_id',
        'predict': 0,
        'members': 'facts f WHERE f.country_id = e.entity',
    },
    'shared parent': {
        'tables': ['branches', 'accounts', 'cards', 'facts'],
        'keys': {
            'branches': 'branch_id',
            'accounts': 'account_id',
            'cards': 'card_id',
            'facts': 'fact_id',
        },
        'links': [
            ('facts', 'account_id', 'accounts', 'account_id'),
            ('accounts', 'branch_id', 'branches', 'branch_id'),
            ('cards', 'branch_id', 'branches', 'branch_id'),
        ],
        'entity': 'cards.card_id',
        'predict': 0,
        'members': (
            'facts f JOIN accounts a ON f.account_id = a.account_id '
            'JOIN cards c ON c.branch_id = a.branch_id '
            'WHERE c.card_id = e.entity'
        ),
    },
    'per value': {
        'tables': ['customers', 'facts'],
        'keys': {'customers': 'customer_id', 'facts': 'fact_id'},
        'links': [('facts', 'customer_id', 'customers', 'customer_id')],
        'entity': 'customers.country',
        'predict': 'country_000',
        'members': (
            'facts f JOIN customers c ON f.customer_id = c.customer_id '
            'WHERE c.country = e.entity'
        ),
    },
}
#: The shapes a query can be written for.
ANSWERED = [shape for shape in SHAPES if shape != 'shared parent']

#: Each target over a 30-day window, and the SQL aggregation of its
#: oracle; whether the label is exact (all but the float sum).
TARGETS: dict[str, tuple[str, bool]] = {
    'COUNT(facts.*, 0, 30, days)': ('COUNT(*)', True),
    'SUM(facts.qty, 0, 30, days)': ('SUM(f.qty)', True),
    'SUM(facts.amount, 0, 30, days)': ('SUM(CAST(f.amount AS FLOAT))', False),
    'MIN(facts.amount, 0, 30, days)': ('MIN(f.amount)', True),
    'MAX(facts.amount, 0, 30, days)': ('MAX(f.amount)', True),
}

#: The window with no start, as an entity filter: every fact before an
#: example's anchor is read for it.
OPEN = 'WHERE COUNT(facts.*, -INF, 0, days) > 0'


def query(shape: str, target: str, window_open: bool) -> str:
    text = f'PREDICT {target} FOR EACH {SHAPES[shape]["entity"]}'
    return f'{text} {OPEN}' if window_open else text


def oracle(
    connection: Any, shape: str, target: str, examples: Any
) -> list[tuple[float | None, float]]:
    """Each example's label (`examples`: a frame of `entity` and `anchor`,
    in order), computed by `connection`, a DuckDB connection holding the
    shape's tables, with the sum of the magnitudes of the float32 values
    it aggregates, which bounds a float sum's rounding."""
    aggregation = TARGETS[target][0]
    framed = examples[['entity', 'anchor']].reset_index(drop=True)
    framed['example'] = range(len(framed))
    connection.register('examples', framed)
    try:
        answer = connection.sql(
            f"""
            SELECT e.example, (
                SELECT {aggregation} FROM {SHAPES[shape]['members']}
                AND f.ts > e.anchor AND f.ts <= e.anchor + INTERVAL 30 DAY
            ) AS want, (
                SELECT COALESCE(SUM(ABS(CAST(f.amount AS FLOAT))), 0)
                FROM {SHAPES[shape]['members']}
                AND f.ts > e.anchor AND f.ts <= e.anchor + INTERVAL 30 DAY
            ) AS scale
            FROM examples e ORDER BY e.example
            """
        ).fetchall()
    finally:
        connection.unregister('examples')
    return [
        (None if want is None else float(want), float(scale))
        for _, want, scale in answer
    ]


def agrees(label: float, want: float | None, scale: float, exact: bool) -> bool:
    """Whether a label is the oracle's, which the client gives at float32:
    exactly that, or for a float sum, within the generated suite's
    tolerance (`generated_oracle.py`) or within the bound of a float32
    Kahan sum's error, two units of float32 rounding (2 ** -24 each) of
    the sum of the values' magnitudes."""
    import math

    import numpy as np

    if want is None:
        return False
    rounded = float(np.float32(want))
    if exact:
        return label == rounded
    return (
        math.isclose(label, rounded, rel_tol=1e-6, abs_tol=1e-6)
        or abs(label - want) <= 2 * 2.0**-24 * scale
    )
