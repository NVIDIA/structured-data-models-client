# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A context that comes out short says where its examples were lost.

Where fewer than half the examples asked for were collected, the old
client's sentence (``CONTEXT_COVERAGE``, once in a process) says so; a
second warning, ``CONTEXT_SHORT``, says on every run how many of the last
draw's candidate examples reach no row along the target's path, have no
answer in their window, or do not meet the query's conditions, and why no
larger draw followed. A ranking names the candidates whose context holds
no positive example (``CANDIDATES_WITHOUT_POSITIVES``), which ``predict``
leaves out. Each is checked on DuckDB and on a source of the caller's own
that only scans.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import duckdb
import pandas as pd
import pytest
from generated_sources import InMemorySource

from sdm_client import DuckDBSource, PredictiveQuery, Relationship, Schema

SOURCES = ('duckdb', 'scan only')


def _source(kind: str, connection: Any) -> Any:
    if kind == 'duckdb':
        return DuckDBSource(connection)
    names = connection.sql(
        'SELECT table_name FROM information_schema.tables '
        "WHERE table_schema = 'main'"
    ).fetchall()
    return InMemorySource(
        {
            name: connection.sql(f'SELECT * FROM "{name}"').to_arrow_table()
            for (name,) in names
        }
    )


def _said(call: Any) -> tuple[Any, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return result, [str(w.message) for w in caught]


def _short(said: list[str]) -> dict[str, int]:
    [text] = [s for s in said if s.startswith('[CONTEXT_SHORT]')]
    number = r'([\d,]+)'
    found = re.search(
        rf'{number} of the {number} context examples asked for were '
        rf'collected\. The last draw read {number} rows and made {number} '
        rf'candidate examples of them: {number} reach no row along the '
        rf'.*?, {number} have no answer in their window, and {number} do '
        r'not meet',
        text,
    )
    assert found, text
    names = (
        'kept',
        'asked',
        'rows',
        'candidates',
        'unreached',
        'unanswered',
        'filtered',
    )
    return {
        name: int(value.replace(',', ''))
        for name, value in zip(names, found.groups(), strict=True)
    }


@pytest.mark.parametrize('kind', SOURCES)
def test_short_first_draw_warns_when_few_rows_qualify(kind: str) -> None:
    with duckdb.connect() as db:
        db.execute(
            'CREATE TABLE users AS SELECT i AS id, i * 10.0 AS spend '
            'FROM range(10) t(i)'
        )
        schema = Schema.from_source(
            _source(kind, db), primary_keys={'users': 'id'}
        )
        query = PredictiveQuery(
            'PREDICT users.spend FOR EACH users.id WHERE users.id < 3', schema
        )
        request, said = _said(
            lambda: query.materialize(indices=[9], num_context_samples=100)
        )
        short = _short(said)
        assert short['kept'] == request.context_rows == 3
        assert short['asked'] == 100
        assert not any(s.startswith('[CONTEXT_COVERAGE]') for s in said)

        _, said = _said(
            lambda: query.materialize(indices=[9], num_context_samples=3)
        )
        assert not any(s.startswith('[CONTEXT_SHORT]') for s in said)


#: The written route from a card to its account's facts.
TO_FACTS = (
    'card_accounts.card_id -> card_accounts.account_id -> accounts.id -> '
    'facts.account_id'
)


def _cards() -> Any:
    """20,000 cards, a third with no row in `card_accounts`, so no account;
    one account in 300 has a fact every five days through October and
    November 2024."""
    connection = duckdb.connect()
    connection.execute(
        'CREATE TABLE accounts AS SELECT a AS id FROM range(6667) t(a)'
    )
    connection.execute(
        'CREATE TABLE cards AS SELECT c AS id FROM range(20000) t(c)'
    )
    connection.execute(
        'CREATE TABLE card_accounts AS SELECT c AS card_id, '
        'c // 3 AS account_id FROM range(20000) t(c) WHERE c % 3 <> 2'
    )
    connection.execute(
        'CREATE TABLE facts AS SELECT row_number() OVER () AS id, '
        "a AS account_id, TIMESTAMP '2024-10-01' + k * INTERVAL '5 days' AS at, "
        'CAST(k % 3 + 2 AS DOUBLE) AS amount '
        'FROM range(0, 6667, 300) x(a), range(12) y(k)'
    )
    return connection


def _materialize_cards(kind: str, query: str) -> tuple[Any, list[str]]:
    connection = _cards()
    try:
        source = _source(kind, connection)

        def call() -> Any:
            schema = Schema.from_source(
                source,
                primary_keys={
                    'accounts': 'id',
                    'cards': 'id',
                    'card_accounts': 'card_id',
                    'facts': 'id',
                },
                time_columns={'facts': 'at'},
                relationships=[
                    Relationship('cards', 'id', 'card_accounts', 'card_id'),
                    Relationship(
                        'card_accounts', 'account_id', 'accounts', 'id'
                    ),
                    Relationship('facts', 'account_id', 'accounts', 'id'),
                ],
            )
            # One draw only: the context stops short at the time limit.
            return PredictiveQuery(query, schema).materialize(
                indices=[0],
                anchor_time=pd.Timestamp('2024-12-01'),
                num_context_samples=1000,
                context_time_limit=0,
            )

        return _said(call)
    finally:
        connection.close()


@pytest.mark.parametrize('kind', SOURCES)
def test_a_short_context_counts_the_examples_each_cause_lost(
    kind: str,
) -> None:
    # A third of the cards reach no account, so no label; most accounts
    # have no facts in the past 30 days, which the condition leaves out.
    # Neither a sum's condition nor its window goes to the source.
    request, said = _materialize_cards(
        kind,
        f'PREDICT SUM({TO_FACTS} -> facts.amount, 0, 30, days) '
        f'FOR EACH cards.id WHERE SUM({TO_FACTS} -> facts.amount, '
        '-30, 0, days) > 3',
    )
    [part] = request.context_report.parts
    assert part.stopped == 'time_limit'
    # CONTEXT_COVERAGE comes before it the first time in a process only.
    short = _short(said)
    assert short['kept'] == part.kept == request.context_rows
    assert short['asked'] == 1000
    assert short['candidates'] == part.candidates
    assert short['unreached'] > 0
    assert short['unanswered'] == 0
    assert short['filtered'] > 0
    assert (
        short['unreached'] + short['filtered']
        == short['candidates'] - short['kept']
    )
    [text] = [s for s in said if s.startswith('[CONTEXT_SHORT]')]
    assert text.endswith(
        'The draws took the time context_time_limit allows; raise it to '
        'let a larger draw follow.'
    )


@pytest.mark.parametrize('kind', SOURCES)
def test_an_average_over_no_rows_is_counted_as_no_answer(kind: str) -> None:
    request, said = _materialize_cards(
        kind,
        f'PREDICT AVG({TO_FACTS} -> facts.amount, 0, 30, days) '
        'FOR EACH cards.id',
    )
    [part] = request.context_report.parts
    if kind == 'duckdb':
        # The window check went with the draw, along the path: every card
        # drawn answers, and none was lost.
        assert part.filtered_at_source is True
        assert part.kept == part.candidates
        assert not any(s.startswith('[CONTEXT_SHORT]') for s in said)
        return
    short = _short(said)
    assert short['unreached'] > 0
    assert short['unanswered'] > 0
    assert short['filtered'] == 0
    assert (
        short['unreached'] + short['unanswered']
        == short['candidates'] - short['kept']
    )


def _shop() -> Any:
    """200 users buying items 0 to 3 every few days; item 4 is never
    bought."""
    connection = duckdb.connect()
    connection.execute(
        'CREATE TABLE users AS SELECT u AS user_id FROM range(200) t(u)'
    )
    connection.execute(
        'CREATE TABLE items AS SELECT i AS item_id FROM range(5) t(i)'
    )
    connection.execute(
        'CREATE TABLE buys AS SELECT row_number() OVER () AS buy_id, '
        'u AS user_id, (u + k) % 4 AS item_id, '
        "TIMESTAMP '2024-01-01' + (u % 7 + k * 3) * INTERVAL '1 day' AS at "
        'FROM range(200) a(u), range(100) b(k)'
    )
    return connection


@pytest.mark.parametrize('kind', SOURCES)
def test_a_ranking_names_the_candidates_no_context_example_reaches(
    kind: str,
) -> None:
    connection = _shop()
    try:
        source = _source(kind, connection)

        def call() -> Any:
            schema = Schema.from_source(
                source,
                primary_keys={
                    'users': 'user_id',
                    'items': 'item_id',
                    'buys': 'buy_id',
                },
                time_columns={'buys': 'at'},
                relationships=[
                    Relationship('buys', 'user_id', 'users', 'user_id'),
                    Relationship('buys', 'item_id', 'items', 'item_id'),
                ],
            )
            return PredictiveQuery(
                'PREDICT LIST_DISTINCT(buys.item_id, 0, 30, days) RANK TOP 2 '
                'FOR EACH users.user_id',
                schema,
            ).materialize(
                indices=[0, 1],
                candidates=[0, 4, 1],
                anchor_time=pd.Timestamp('2024-08-01'),
            )

        _, said = _said(call)
    finally:
        connection.close()
    named = [s for s in said if s.startswith('[CANDIDATES_WITHOUT_POSITIVES]')]
    assert named == [
        '[CANDIDATES_WITHOUT_POSITIVES] candidate 4 has no positive example '
        'in its context: no entity drawn reaches it in the window, so a '
        'model has nothing to learn it from, and predict leaves it out of '
        'the ranking, unscored. Gather a wider context with '
        'num_context_samples if entities in the data do reach it.'
    ], said
