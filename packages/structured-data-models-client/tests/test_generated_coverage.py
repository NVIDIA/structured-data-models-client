# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated coverage: every generated case answered as the oracle says,
or refused as the register allows, alike on frames and on a database.

Cases come from `generated_cases.py` (topologies covering every pair of
settings, each asked every question); the expected answer from
`generated_oracle.py`; allowed refusals from `generated_refusals.py`. The
design is `docs/development/designs/generated-coverage.md`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import generated_oracle as oracle
import pandas as pd
import pyarrow as pa
import pytest
from generated_cases import ANCHOR, Case, cases
from generated_refusals import expected_refusal, registered

from sdm_client import KumoRelational, PredictiveQuery, Schema
from sdm_client.errors import StructuredDataError

SOURCES = ['frames', 'duckdb']

#: What the generator found and is not fixed yet, each a predicate over a
#: case and why. Strict: a case that starts passing fails the run until its
#: entry is removed, so the list never outlives the fix.
KNOWN: list[tuple[Any, str]] = [
    (
        lambda c: (
            c.grown.topology.first == 'value' and c.grown.topology.depth > 1
        ),
        'route search walks links only upward and through one shared parent: '
        'a link to a repeated column cannot be a step of a longer route',
    ),
    (
        lambda c: (
            c.grown.topology.shared and c.grown.topology.entity == 'value'
        ),
        'route search walks links only upward and through one shared parent: '
        'the values of a column of a table reached through a shared parent',
    ),
]


def _param(case: Case) -> Any:
    """The case, marked with the first known gap it falls in, unless the
    register refuses it anyway."""
    known = [why for applies, why in KNOWN if applies(case)]
    marks = (
        [pytest.mark.xfail(strict=True, reason=known[0])]
        if known and expected_refusal(case) is None
        else []
    )
    return pytest.param(case, id=case.name, marks=marks)


CASES = [_param(case) for case in cases()]


def described(case: Case, source: str) -> Schema:
    grown = case.grown
    given = {
        'primary_keys': grown.keys,
        'time_columns': {'facts': 'at'},
        'relationships': grown.links,
    }
    if source == 'frames':
        return Schema.from_data(grown.tables, **given)
    duckdb = pytest.importorskip('duckdb')
    from sdm_client import DuckDBSource

    connection = duckdb.connect()
    for name, frame in grown.tables.items():
        connection.register(
            'frame', pa.Table.from_pandas(frame, preserve_index=False)
        )
        connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
        connection.unregister('frame')
    return Schema.from_source(DuckDBSource(connection), **given)


def context_rows(request: Any) -> pd.DataFrame:
    frames = []
    for payload in request.payloads:
        table = payload['context']['instance_table']
        frames.append(pd.DataFrame(table['rows'], columns=table['columns']))
    return pd.concat(frames, ignore_index=True)


def predicted(request: Any) -> list[Any]:
    out: list[Any] = []
    for payload in request.payloads:
        table = payload['predict']['instance_table']
        frame = pd.DataFrame(table['rows'], columns=table['columns'])
        out.extend(frame['__kumo_entity_ref_0'].tolist())
    return out


def same(a: Any, b: Any) -> bool:
    if a == b:
        return True
    try:
        return str(a) == str(b) or float(a) == float(b)
    except (TypeError, ValueError):
        return False


def run(case: Case, source: str) -> tuple[Any, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        schema = described(case, source)
        request = PredictiveQuery(case.query, schema).materialize(
            indices=case.grown.indices,
            model=KumoRelational(),
            anchor_time=ANCHOR + pd.Timedelta(days=90),
            context_anchor_time=ANCHOR,
        )
    return request, [str(w.message) for w in caught]


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('case', CASES)
def test_a_generated_case_is_answered_as_the_oracle_says(
    case: Case, source: str
):
    try:
        expected = oracle.answer(case)
    except oracle.NoAnswer:
        expected = None
    refusing = expected_refusal(case)
    try:
        request, said = run(case, source)
    except StructuredDataError as error:
        text = str(error)
        assert '__kumo_' not in text, f'{case.query}\n{text}'
        entry = registered(getattr(error, '_sentence', None), case)
        assert entry is not None, (
            f'refused, and no register entry allows it\n{case.query}\n{text}'
        )
        missing = [words for words in entry.says if words not in text]
        assert not missing, f'the refusal does not say {missing}\n{text}'
        return
    assert refusing is None, (
        f'answered where the register refuses: {refusing.why}\n{case.query}'
    )
    assert expected is not None, (
        f'answered where the oracle finds no route\n{case.query}'
    )
    leaked = [text for text in said if '__kumo_' in text]
    assert not leaked, f'{case.query}\n{leaked}'
    assert sorted(map(str, predicted(request))) == sorted(
        map(str, case.grown.indices)
    ), case.query
    rows = context_rows(request)
    assert len(rows), f'no context examples\n{case.query}'
    wrong = []
    for entity, anchor, target in zip(
        rows['__kumo_entity_ref_0'],
        rows['__kumo_anchor_time'],
        rows['TARGET'],
        strict=True,
    ):
        at = (
            pd.Timestamp(anchor).tz_localize(None)
            if pd.Timestamp(anchor).tzinfo
            else pd.Timestamp(anchor)
        )
        key = (
            entity
            if entity in expected.members or entity in expected.unlabelled
            else _match(entity, expected)
        )
        want = oracle.label(case, expected, key, at)
        got = (
            None
            if target is None
            or (isinstance(target, float) and math.isnan(target))
            else float(target)
        )
        if case.question.entity_filter and not oracle.passes_entity_filter(
            case, expected, key, at
        ):
            wrong.append(
                (entity, str(at.date()), 'fails the entity filter', got)
            )
        elif (
            want is None
            or got is None
            or not math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-4)
        ):
            wrong.append((entity, str(at.date()), want, got))
    assert not wrong, (
        f'{len(wrong)} of {len(rows)} labels differ from the oracle (entity, anchor, want, got)\n'
        f'{case.query}\nroute: {[link.named for link in expected.route.links]}\n{wrong[:8]}'
    )


def _match(entity: Any, expected: oracle.Answer) -> Any:
    for key in list(expected.members) + list(expected.unlabelled):
        if same(key, entity):
            return key
    return entity
