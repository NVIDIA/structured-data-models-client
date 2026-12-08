# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A built-in database adds up an exact aggregation along a join path in
one statement (`path_totals`) and labels every example bit for bit as the
step-by-step reads do.

Each case runs twice on the same database: as the client runs it, and
with the built-in kit's join path totals withheld, so the core walks the
route a read at a time. The two payloads must be identical, every float
label to its last bit. The cases are the generated suite's on DuckDB and
SQLite (and Postgres where its test service runs) and the cost-at-scale
shapes; a count or an integer's sum or least value must also have been
summed by a database with native clocks. SQLite text clocks use bounded
scans so the common date reader sees every value before filtering.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import scale_shapes
import test_cost_at_scale as scale
import test_generated_coverage as coverage
from generated_cases import cases
from generated_sources import opened
from step_reads import withhold_join_paths

from sdm_client._rust.sql_kit import KitRun

PATH_READS = frozenset({'path_totals'})

#: The scale targets the database sums: a count anywhere, an integer's sum
#: and least value where the source holds a type per column.
COUNTED = 'COUNT(facts.*, 0, 30, days)'
INTEGERS = ('SUM(facts.qty, 0, 30, days)', 'MIN(facts.qty, 0, 30, days)')


@contextmanager
def reads(monkeypatch: pytest.MonkeyPatch, in_one: bool) -> Iterator[list[str]]:
    """Runs the block with the kit's join path totals declared or withheld,
    and gives the names of the requests the kit answered as the core wrote
    them."""
    asked: list[str] = []
    answer = KitRun._answer_wire

    def answered(self: KitRun, wire: Any, keys: Any) -> Any:
        asked.append(wire.get('request'))
        return answer(self, wire, keys)

    with monkeypatch.context() as patched:
        if not in_one:
            withhold_join_paths(patched)
        patched.setattr(KitRun, '_answer_wire', answered)
        yield asked


def written(outcome: Any) -> str:
    """What a run gave, as text that holds every float to its last bit:
    its payloads, or its refusal."""
    if outcome.request is None:
        return f'refused: {outcome.error}'
    parts = outcome.request.parts or (outcome.request,)
    return json.dumps(
        [part.payloads for part in parts], default=str, sort_keys=True
    )


SOURCES = ('duckdb', 'sqlite', 'postgres')
CASES = [
    pytest.param(case, id=case.name)
    for case in cases(range(1))
    if case.source in SOURCES
]


@pytest.mark.parametrize('case', CASES)
def test_a_generated_case_is_labelled_alike_in_one_statement(
    case: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with reads(monkeypatch, in_one=False) as asked:
        before = coverage.run(case, tmp_path)
    assert not PATH_READS & set(asked)
    with reads(monkeypatch, in_one=True):
        after = coverage.run(case, tmp_path)
    assert written(after) == written(before)


#: Each shape's targets: the cost-at-scale ones and the other exact and
#: float aggregations, each over a 30-day window, and two of them with a
#: filter whose window is open to the past.
SCALE_TARGETS = [
    *((target, False) for target in scale_shapes.TARGETS),
    ('MIN(facts.qty, 0, 30, days)', False),
    ('AVG(facts.qty, 0, 30, days)', False),
    ('AVG(facts.amount, 0, 30, days)', False),
    ('SUM(facts.amount, 0, 30, days)', True),
    ('COUNT(facts.*, 0, 30, days)', True),
]


@pytest.mark.parametrize(('target', 'window_open'), SCALE_TARGETS)
@pytest.mark.parametrize('source', ['duckdb', 'sqlite'])
@pytest.mark.parametrize('shape', list(scale_shapes.SHAPES))
def test_a_scale_shape_is_labelled_alike_in_one_statement(
    scale_database: Any,
    shape: str,
    source: str,
    target: str,
    window_open: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if (shape, source) == ('per value', 'sqlite'):
        pytest.skip('the context read of this shape on SQLite takes minutes')
    tables = scale.frames(scale_database, shape)
    query = scale_shapes.query(shape, target, window_open)
    got = {}
    for in_one in (False, True):
        with (
            reads(monkeypatch, in_one) as asked,
            opened(source, tables, tmp_path) as db,
        ):
            got[in_one] = scale.labelled(shape, tables, db, query)
        # SQLite's text clock requires parsing before aggregation.
        summed = source != 'sqlite' and (
            window_open or target == COUNTED or target in INTEGERS
        )
        assert bool(PATH_READS & set(asked)) == (in_one and summed), asked
    if target in scale_shapes.TARGETS:
        scale.check(scale_database, shape, target, got[True])
    assert got[True].equals(got[False])
    # Every label to its last bit, a float's sign of zero included.
    assert (
        got[True]['label'].to_numpy().tobytes()
        == got[False]['label'].to_numpy().tobytes()
    )


@pytest.fixture(scope='module')
def scale_database() -> Iterator[Any]:
    duckdb = pytest.importorskip('duckdb')
    connection = duckdb.connect()
    for statement in scale_shapes.statements(scale.ROWS):
        connection.execute(statement)
    yield connection
    connection.close()
