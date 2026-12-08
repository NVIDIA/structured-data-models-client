# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A label read held to the memory the host reads its process may still
take (`HostFacts.memory`): past it, the entities are read in parts with the
same labels; one entity's rows past it are refused naming the step. Over
the cost-at-scale shapes (`scale_shapes.py`), at 100,000 facts, as
`test_cost_at_scale.py` reads them.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
import scale_shapes
from generated_sources import opened
from test_cost_at_scale import ROWS, frames, labelled

from sdm_client.errors import StructuredDataError


@pytest.fixture(scope='module')
def database() -> Any:
    duckdb = pytest.importorskip('duckdb')
    connection = duckdb.connect()
    for statement in scale_shapes.statements(ROWS):
        connection.execute(statement)
    yield connection
    connection.close()


def held_to(monkeypatch: Any, available: int) -> None:
    """Runs from now on read as though the process may take `available`
    bytes more."""
    from sdm_client._rust import facts

    monkeypatch.setattr(
        facts,
        'memory',
        lambda: {'available': available, 'read_from': 'meminfo'},
    )


@pytest.mark.parametrize('shape', list(scale_shapes.SHAPES))
def test_rows_past_the_memory_are_read_in_parts_with_the_same_labels(
    database, shape, tmp_path, monkeypatch
):
    target = 'SUM(facts.amount, 0, 30, days)'
    query = scale_shapes.query(shape, target, True)
    tables = frames(database, shape)
    with opened('duckdb', tables, tmp_path) as db:
        whole = labelled(shape, tables, db, query)
        # Two megabytes: less than the facts the examples' windows hold
        # together, more than those of any one entity or shared parent.
        held_to(monkeypatch, 2_000_000)
        parts = labelled(shape, tables, db, query)
    pd.testing.assert_frame_equal(parts, whole)


def test_rows_of_one_entity_past_the_memory_are_refused_naming_the_step(
    database, tmp_path, monkeypatch
):
    shape = 'hub'
    tables = frames(database, shape)
    held_to(monkeypatch, 1_000)
    # A float sum, which the client adds up from the rows; a count the
    # database adds up itself along the path, reading no rows.
    with (
        opened('duckdb', tables, tmp_path) as db,
        pytest.raises(StructuredDataError) as refused,
    ):
        labelled(
            shape,
            tables,
            db,
            scale_shapes.query(shape, 'SUM(facts.amount, 0, 30, days)', False),
        )
    assert refused.value.code == 'UNSUPPORTED_REQUEST'
    said = str(refused.value)
    assert 'facts.country_id' in said, said
    assert '1,000 bytes' in said, said
    assert 'FOR EACH' in said and 'WHERE' in said, said
