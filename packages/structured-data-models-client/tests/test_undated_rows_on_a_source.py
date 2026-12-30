# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rows with no date in a table's first time column, on a source.

Where a source is described with its keys checked, the core counts each
table's rows that hold no value of its first time column. The schema keeps
that count for the core, as it keeps the repeated keys, through each copy;
a time column moved to another column forgets it. A run leaves such rows
out, as frames leave them out of their graph, and says how many, also where
a window counts by a later date of the table.

The shop is the core's (`sdm-testkit/tests/undated_rows.rs`). Each label is
counted by hand.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from test_linked_dates import described
from test_schema_copy_provenance import _copies

from sdm_client import PredictiveQuery, Relationship, Schema
from sdm_client._rust import codec
from sdm_client._rust.spec import held_schema

#: Each store's orders shipped in the 7 days after an anchor.
SHIPPED = (
    'PREDICT COUNT(orders.store_id -> orders.*, 0, 7, days ON '
    'orders.shipped_at) FOR EACH stores.store_id'
)
ANCHOR = pd.Timestamp('2024-03-02')
#: The orders that hold no day ordered.
UNDATED = (3, 6)
#: What a run says of those orders.
DROPPED = (
    '[FRAME_SCHEMA] The graph was built without some of the rows: '
    '[orders: 2 of 10 rows dropped (2 with no time)]'
)
#: Each store's label at ANCHOR, counted by hand. The orders shipped in
#: the 7 days after 2024-03-02 are 1, 2, 4, 5 and 7: store 1 orders 2
#: and 4, store 2 orders 1, 5 and 7. Orders 3 (store 2) and 6 (store 1),
#: shipped on 2024-03-05 with no day ordered, would make 3 and 4.
LABELS = {1: 2.0, 2: 3.0}
OPTIONS = {
    'primary_keys': {'stores': 'store_id', 'orders': 'order_id'},
    'time_columns': {'stores': None, 'orders': ['ordered_at', 'shipped_at']},
    'relationships': [Relationship('orders', 'store_id', 'stores', 'store_id')],
}


def shop() -> dict[str, pd.DataFrame]:
    """Stores 1 and 2; orders 0 to 9, order `i` of store `i % 2 + 1`,
    ordered on 2024-03-01 plus `i` days and shipped a day later; but the
    orders `UNDATED` names hold no day ordered, and were shipped on
    2024-03-05."""
    first = pd.Timestamp('2024-03-01')
    orders = pd.DataFrame(
        {
            'order_id': range(10),
            'store_id': [i % 2 + 1 for i in range(10)],
            'ordered_at': [
                pd.NaT if i in UNDATED else first + pd.Timedelta(days=i)
                for i in range(10)
            ],
            'shipped_at': [
                pd.Timestamp('2024-03-05')
                if i in UNDATED
                else first + pd.Timedelta(days=i + 1)
                for i in range(10)
            ],
        }
    )
    return {'stores': pd.DataFrame({'store_id': [1, 2]}), 'orders': orders}


class Shop:
    """The shop on one database, open until the test ends."""

    def __init__(self, source: str, scratch: Path, held: ExitStack) -> None:
        self._source = source
        self._scratch = scratch
        self._held = held

    def schema(self, *, check_keys: bool = True) -> Schema:
        """The shop's schema, its keys checked where `check_keys`."""
        return self._held.enter_context(
            described(
                self._source,
                shop(),
                {**OPTIONS, 'check_keys': check_keys},
                self._scratch,
            )
        )


@pytest.fixture(params=['duckdb', 'sqlite'])
def source(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Shop]:
    """The shop in DuckDB and in SQLite."""
    with ExitStack() as held:
        yield Shop(request.param, tmp_path, held)


def counted(held: Schema, table: str) -> int | None:
    """The table's count of rows with no date, as the schema keeps it."""
    return getattr(held[table], '_null_time_rows', None)


def written(held: Schema) -> dict[str, Any]:
    """Each table's count of rows with no date in the schema the core is
    given, by table, where it writes one."""
    return {
        table['name']: table['null_time_rows']
        for table in held_schema(held)['tables']
        if 'null_time_rows' in table
    }


def labels(held: Schema) -> tuple[dict[Any, float], list[str]]:
    """Each store's label at ANCHOR, and what the run said."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = PredictiveQuery(SHIPPED, held).labels(100, anchor_time=ANCHOR)
    said = [str(w.message) for w in caught]
    return dict(zip(got.ENTITY, got.TARGET, strict=True)), said


def held_with(held: Schema, count: int | None) -> Schema:
    """`held`, its orders keeping `count` rows with no date."""
    object.__setattr__(held['orders'], '_null_time_rows', count)
    return held


# --- what the schema keeps, as any client of the core keeps it --------------


def test_a_count_is_written_into_the_schema_the_core_is_given(
    source: Shop,
) -> None:
    """A table's count of rows with no date is written into the schema the
    core is given, as a u64, and left out where the table holds none.

    Assumptions:
    - The orders keep a count of 2; the stores have no time column and
      keep none.
    """
    held = held_with(source.schema(), 2)

    assert written(held) == {'orders': codec.integer('u64', 2)}
    assert written(held_with(held, None)) == {}


@pytest.mark.parametrize('made', sorted(_copies()))
def test_a_count_survives_each_copy_of_the_schema(
    source: Shop, made: str
) -> None:
    """A table's count of rows with no date is kept by each copy of the
    schema: copied, snapshotted, rebuilt from its tables, or pickled and
    loaded.

    Assumptions:
    - The orders keep a count of 2.
    """
    copied = _copies()[made](held_with(source.schema(), 2))

    assert counted(copied, 'orders') == 2
    assert written(copied) == {'orders': codec.integer('u64', 2)}


def test_a_schema_pickled_before_the_count_loads_with_none(
    source: Shop,
) -> None:
    """A schema pickled before tables kept the count loads with none, and
    writes none into the schema the core is given.

    Assumptions:
    - Its tables hold no count at all, as tables pickled before did.
    """
    held = source.schema()
    for table in held.tables.values():
        vars(table).pop('_null_time_rows', None)

    loaded = _copies()['pickled'](held)

    assert counted(loaded, 'orders') is None
    assert written(loaded) == {}


# --- what a run does with it: from the engine build that counts --------------


def test_a_source_described_with_keys_checked_counts_its_undated_rows(
    source: Shop,
) -> None:
    """Described with its keys checked, a source's table with a time column
    keeps how many of its rows hold no date in it; one without, or a source
    described with its keys unchecked, keeps none.

    Assumptions:
    - Orders 3 and 6 hold no day ordered, their first time column.
    """
    checked = source.schema()
    unchecked = source.schema(check_keys=False)

    assert (counted(checked, 'orders'), counted(checked, 'stores')) == (2, None)
    assert counted(unchecked, 'orders') is None


def test_a_window_on_a_later_date_leaves_out_rows_with_no_first_date(
    source: Shop,
) -> None:
    """A window counting by a later date of a table leaves out the rows
    whose first date is missing, and the run says how many it left out, as
    frames do.

    Assumptions:
    - `ordered_at` is the orders' first time column, `shipped_at` their
      later one; keys checked.
    - The labels are counted by hand (`LABELS`).
    """
    got, said = labels(source.schema())

    assert got == LABELS
    assert DROPPED in said


@pytest.mark.parametrize('kind', ['frames', 'custom', 'partner', 'partial'])
def test_a_source_that_cannot_count_labels_a_later_date_as_frames_do(
    kind: str, tmp_path: Path
) -> None:
    """A window counting by a later date leaves out the rows with no first
    date on a source that cannot count rows with no value, as frames do.

    Assumptions:
    - custom, partner and partial declare no row count and no is-null
      filter; frames are in memory.
    - The labels are counted by hand (`LABELS`).
    """
    with described(kind, shop(), OPTIONS, tmp_path) as held:
        got, _ = labels(held)

    assert got == LABELS


def test_a_schema_that_counted_no_undated_rows_still_leaves_them_out(
    source: Shop,
) -> None:
    """A schema whose keys were not checked counted no rows with no date,
    and still leaves them out where a read meets them, and says so.

    Assumptions:
    - The labels are counted by hand (`LABELS`).
    """
    got, said = labels(source.schema(check_keys=False))

    assert got == LABELS
    assert DROPPED in said


def test_a_schema_pickled_before_the_count_runs_as_one_not_counted(
    source: Shop,
) -> None:
    """A schema pickled before tables kept the count runs as one that
    counted none: its rows with no date are left out, and said.

    Assumptions:
    - Its tables hold no count at all, as tables pickled before did.
    - The labels are counted by hand (`LABELS`).
    """
    held = source.schema()
    for table in held.tables.values():
        vars(table).pop('_null_time_rows', None)

    got, said = labels(_copies()['pickled'](held))

    assert got == LABELS
    assert DROPPED in said


def test_a_time_column_moved_forgets_the_count(source: Shop) -> None:
    """Set again to the same column, the time column keeps the table's
    count of rows with no date; taken off, the count is forgotten, and
    the column set back does not bring it back.

    Assumptions:
    - The orders, keys checked, count 2 rows with no `ordered_at`.
    """
    held = source.schema()
    orders = held['orders']

    orders.time_column = 'ordered_at'
    kept = counted(held, 'orders')
    orders.time_column = None
    cleared = counted(held, 'orders')
    orders.time_column = 'ordered_at'

    assert (kept, cleared, counted(held, 'orders')) == (2, None, None)
