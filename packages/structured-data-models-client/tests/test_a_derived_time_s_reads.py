# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a time the client derives is read: through a link (`ON
orders.date_id -> dates.date_id -> dates.date`), from `YYYYMMDD` numbers
(`'date_id'`), or from a table's key.

No source holds such a time, so the client computes it on the rows a source
returns. Each read still goes to the source with its key filter, and a
`YYYYMMDD` time's window as bounds on the numbers, so a large table is never
read whole: the source returns what a timestamp column of its own would
have it return, and the labels are the ones that column gives.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from generated_sources import arrow, opened
from shop_on_three_sources import ANCHOR, KEYS, LINKS, tables
from sql_source import Engine, SqlSource

from sdm_client import DuckDBSource, KumoRelational, PredictiveQuery, Schema
from sdm_client import provider as p
from sdm_client._rust.errors import render
from sdm_client.errors import StructuredDataError

COUNT = 'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id'


def shop() -> Any:
    connection = duckdb.connect()
    for name, frame in tables().items():
        connection.register('frame', arrow(frame))
        connection.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame')
        connection.unregister('frame')
    return connection


class Recording(SqlSource):
    """A source of the caller's own over DuckDB that keeps each scan of
    `orders` it answers, with the rows it returned."""

    def __init__(self, connection: Any, optional: tuple[Any, ...]) -> None:
        super().__init__(
            Engine(
                query=lambda sql: connection.sql(sql).to_arrow_table(),
                table=lambda name: f'"{name}"',
                hashed=lambda text: f'hash({text})',
                schema_name='main',
            ),
            optional=optional,
        )
        self.scans: list[tuple[Any, int]] = []

    def answer(self, request: Any, expected: pa.Schema | None) -> pa.Table:
        answered = super().answer(request, expected)
        if isinstance(request, p.Scan) and request.table.table == 'orders':
            self.scans.append((request, answered.num_rows))
        return answered


def labelled(
    source: Any, times: dict[str, str], query: str, indices: list[Any]
) -> tuple[set[Any], Any]:
    """The context's examples `query` gathers on `source`, and the request."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_source(
            source,
            primary_keys=KEYS,
            time_columns=times,
            relationships=LINKS,
        )
        if isinstance(source, Recording):
            source.scans.clear()
        request = PredictiveQuery(query, schema).materialize(
            indices=indices, model=KumoRelational(), anchor_time=ANCHOR
        )
    table = request.payloads[0]['context']['instance_table']
    at = {name: i for i, name in enumerate(table['columns'])}
    got = {
        (
            row[at['__kumo_entity_ref_0']],
            row[at['__kumo_anchor_time']],
            row[at['TARGET']],
        )
        for row in table['rows']
    }
    return got, request


#: Each order's date, read through its link to `dates`.
LINKED = 'orders.date_id -> dates.date_id -> dates.date'


def labels(source: Any, time: str | None, query: str = COUNT) -> set[Any]:
    """`query`'s examples with orders timed by `time`; with no time, the
    window counts by the linked date."""
    if time is None:
        query = query.replace(', 0, 30, days)', f', 0, 30, days ON {LINKED})')
    return labelled(source, {'orders': time}, query, [1, 2])[0]


OPTIONAL = {
    'scan-only': (),
    'lookup': (p.OptionalRequest.LOOKUP,),
    'draws': (p.OptionalRequest.SAMPLE_ENTITIES, p.OptionalRequest.LOOKUP),
}


@pytest.mark.parametrize('optional', list(OPTIONAL))
@pytest.mark.parametrize(
    'time', ['date_id', None], ids=['date_id', 'date_id.date']
)
def test_a_derived_time_s_rows_are_read_by_key(
    optional: str, time: str | None
) -> None:
    own = Recording(shop(), OPTIONAL[optional])
    got = Recording(shop(), OPTIONAL[optional])

    assert labels(got, time) == labels(own, 'at')

    # The source is never asked for the time it does not hold, and never
    # for the whole table: a read of its rows carries their keys.
    for scan, _ in got.scans:
        assert not any(c.startswith('__kumo') for c in scan.columns)
        if len(scan.columns) > 1:
            assert any(isinstance(f, p.KeyIn) for f in scan.filters), scan
    if time == 'date_id':
        # The window is sent as bounds on the numbers, so the source
        # returns the rows its own timestamp's window returns.
        assert any(
            isinstance(f, p.Compare) and f.column == 'date_id'
            for scan, _ in got.scans
            for f in scan.filters
        )
        assert sum(n for _, n in got.scans) == sum(n for _, n in own.scans)


def test_a_number_naming_no_date_inside_the_bounds_stops_the_run() -> None:
    """A `YYYYMMDD` number naming no date that sorts inside a window's
    bounds stops the run on every source, naming the number.

    Assumptions:
    - Three orders of user 1 hold 20240230, which sorts between two dates
      of the window and names none.
    """
    connection = shop()
    connection.execute(
        'UPDATE orders SET date_id = 20240230 WHERE order_id IN '
        '(SELECT order_id FROM orders WHERE user_id = 1 LIMIT 3)'
    )
    sources = [Recording(connection, given) for given in OPTIONAL.values()]

    for source in [*sources, DuckDBSource(connection)]:
        with pytest.raises(StructuredDataError) as error:
            labels(source, 'date_id')
        assert error.value.code == 'INVALID_REQUEST'
        assert error.value._sentence == 'time_number_no_date'
        assert error.value.details['example'] == '20240230'


def test_a_number_naming_no_date_is_said_on_every_source() -> None:
    """The run a number naming no date stops says the column and the
    number, on a source of the caller's own and on DuckDB.

    Assumptions:
    - Three orders of user 1 hold 20240230, which names no date.
    """
    connection = shop()
    connection.execute(
        'UPDATE orders SET date_id = 20240230 WHERE order_id IN '
        '(SELECT order_id FROM orders WHERE user_id = 1 LIMIT 3)'
    )
    for source in (Recording(connection, ()), DuckDBSource(connection)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            schema = Schema.from_source(
                source,
                primary_keys=KEYS,
                time_columns={'orders': 'date_id'},
                relationships=LINKS,
            )
            with pytest.raises(StructuredDataError) as error:
                PredictiveQuery(COUNT, schema).materialize(
                    indices=[1, 2], model=KumoRelational(), anchor_time=ANCHOR
                )
        assert error.value.message == render(
            'time_number_no_date',
            {
                'column': 'orders.date_id',
                'example': '20240230',
                'format': 'YYYYMMDD',
            },
        )


@pytest.mark.parametrize(
    'time', ['date_id', None], ids=['date_id', 'date_id.date']
)
def test_duckdb_computes_a_derived_time_itself(time: str | None) -> None:
    connection = shop()
    own = labels(DuckDBSource(shop()), 'at')
    connection.execute("CALL enable_logging('QueryLog')")

    got = labels(DuckDBSource(connection), time)

    assert got == own
    logged = [
        sql
        for (sql,) in connection.execute(
            "SELECT message FROM duckdb_logs WHERE type = 'QueryLog'"
        ).fetchall()
    ]
    # DuckDB 1.x logs each statement as it renders it back, its plain
    # identifiers unquoted; 2.x logs the text it was given. Either is read.
    computed = re.compile(r'"?__kumo_d0"?\.\*')
    # The time is a column DuckDB computes as it reads `orders`, as a
    # timestamp of the table's own would be read: the labels' totals are
    # summed along the path by DuckDB, never from rows read here.
    assert any(computed.search(sql) for sql in logged)
    assert any(computed.search(sql) and 'GROUP BY' in sql for sql in logged)
    # A read of `orders` with no condition asks one column at most (its
    # time's, for the table's time bounds): every other read is by key.
    whole = [
        sql
        for sql in logged
        if re.search(r'FROM "?orders"?\s*$', sql.strip().rstrip(';'))
    ]
    columns = ('order_id', 'user_id', 'at', 'amount', 'item', 'date_id')
    assert all(
        sum(bool(re.search(rf'\b{c}\b', sql)) for c in columns) <= 1
        for sql in whole
    ), whole


@pytest.mark.parametrize(
    'time', ['date_id', None], ids=['date_id', 'date_id.date']
)
def test_postgres_computes_a_derived_time_itself(
    time: str | None, tmp_path: Path
) -> None:
    # Postgres types a window's bounds by the table's own columns; a
    # derived time is none of them, and its bounds are read as timestamps.
    with opened('postgres', tables(), tmp_path) as source:
        assert labels(source, time) == labels(source, 'at')


@pytest.mark.parametrize('kind', ['DECIMAL(10, 0)', 'HUGEINT'])
def test_yyyymmdd_numbers_held_as_decimals_are_dates(kind: str) -> None:
    # A decimal of no fraction holds whole numbers: read as YYYYMMDD
    # dates, as integers are.
    connection = shop()
    connection.execute(f'ALTER TABLE orders ALTER date_id TYPE {kind}')
    want = labels(DuckDBSource(shop()), 'at')

    assert labels(DuckDBSource(connection), 'date_id') == want
    for optional in OPTIONAL.values():
        assert labels(Recording(connection, optional), 'date_id') == want


def test_yyyymmdd_numbers_with_a_fraction_are_refused_by_name() -> None:
    connection = shop()
    connection.execute('ALTER TABLE orders ALTER date_id TYPE DECIMAL(10, 2)')

    for source in (DuckDBSource(connection), Recording(connection, ())):
        with pytest.raises(StructuredDataError) as error:
            labels(source, 'date_id')
        assert error.value.code == 'INVALID_REQUEST'
        assert "'date_id'" in str(error.value)


@pytest.mark.parametrize('optional', ['draws', 'scan-only'])
def test_an_entity_timed_by_its_key_is_drawn_with_its_checks(
    optional: str,
) -> None:
    # `dates` is timed by its YYYYMMDD key. The filter counts rows in a
    # window, which a source drawing its own sample would be sent as a
    # check: the run draws this table itself, applies the check in memory,
    # and says no condition went with the draw. DuckDB computes such a time
    # itself, as a column of the table's own, so it is sent the check.
    query = (
        'PREDICT COUNT(orders.*, 0, 7, days) FOR EACH dates.date_id '
        'WHERE COUNT(orders.*, -INF, 0, days) > 0'
    )
    ordered = set(tables()['orders']['date_id'])
    for source in (Recording(shop(), OPTIONAL[optional]), DuckDBSource(shop())):
        got, request = labelled(
            source, {'orders': 'at', 'dates': 'date_id'}, query, [20240510]
        )

        assert len(got)
        # Only days some order fell on are examples.
        assert {day for day, _, _ in got} <= ordered
        in_source = isinstance(source, DuckDBSource)
        for part in request.context_report.parts:
            assert part.filtered_at_source is in_source
