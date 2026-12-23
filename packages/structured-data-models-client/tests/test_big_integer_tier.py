# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""A big-integer column keeps its described tier, tested over real DuckDB.

A HUGEINT, UHUGEINT or VARINT column
is ``int64`` where every value fits it, else ``decimal128(38, 0)``, else
text, decided for the whole column at describe, never per fetch; a later
fetch wider than the described tier is refused VALUE_OUT_OF_RANGE naming
the column.
The regressions cover:

- a lossless HUGEINT described as ``int64``, then widened past it before
  materialize, is refused VALUE_OUT_OF_RANGE naming the column;
- on the 1,200-row witness whose wide values come after the 1,000 rows a
  preview reads (the type set's ``lossless.hugeint-wide-after-preview``),
  a failed ``column_ranges`` still allows the shared sample to widen
  the tier before it is saved. Later requests retain the chosen tier.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pytest

from sdm_client import (
    DuckDBSource,
    PredictiveQuery,
    Request,
    Schema,
    StructuredDataError,
)
from sdm_client._rust import providers as _rust_providers

ROOT = Path(__file__).resolve().parents[3]
QUERY = 'PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id'
ANCHOR = pd.Timestamp('2024-03-01')
LOSSLESS = 'SET arrow_lossless_conversion = true'
WIDE = '1000000000000000000000000000000'


def _shop() -> list[str]:
    fixture = Path(__file__).with_name('data') / 'shop.json'
    return json.loads(fixture.read_text())['statements']


def _type_set_witness(row_id: str) -> list[str]:
    loaded = json.loads(
        (ROOT / 'contract/type-set-vectors.json').read_text(encoding='utf-8')
    )
    [row] = [
        r for r in loaded['vectors'] + loaded['reached'] if r['id'] == row_id
    ]
    witness: list[str] = row['witness']
    return witness


def _connection(setup: list[str]) -> Any:
    connection = duckdb.connect()
    for statement in [*_shop(), *setup]:
        connection.execute(statement)
    return connection


def _described(connection: Any) -> Schema:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_source(DuckDBSource(connection))


def _materialized(schema: Schema) -> Request:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return PredictiveQuery(QUERY, schema).materialize(
            indices=[0, 1], anchor_time=ANCHOR
        )


def _refused_out_of_range(schema: Schema, column: str) -> None:
    with pytest.raises(StructuredDataError) as refused:
        _materialized(schema)
    assert refused.value.code == 'VALUE_OUT_OF_RANGE', refused.value
    details = getattr(refused.value, 'details', None) or {}
    assert details.get('column') == column, details


def test_a_hugeint_widened_after_describe_is_refused_by_name() -> None:
    connection = _connection(
        [
            LOSSLESS,
            'CREATE OR REPLACE TABLE users AS SELECT *, '
            'user_id::HUGEINT * 1000 AS f FROM users',
        ]
    )
    schema = _described(connection)
    # Control: as described, every value fits int64, and materialize reads.
    assert _materialized(schema)._payloads
    connection.execute(
        f'UPDATE users SET f = {WIDE}::HUGEINT WHERE user_id IN (0, 1)'
    )
    _refused_out_of_range(schema, 'f')


class _FailingRanges(_rust_providers.DuckDBProvider):
    r"""The DuckDB provider, failing every ``column_ranges`` it is asked."""

    asked: list[dict[str, Any]] = []

    def __call__(self, step: dict[str, Any], keys: Any = None) -> Any:
        if step['request']['request'] == 'column_ranges':
            _FailingRanges.asked.append(step['request'])
            raise RuntimeError('column_ranges failed (injected)')
        return super().__call__(step, keys)


def test_the_sample_widens_the_preview_when_column_ranges_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    witness = _type_set_witness('lossless.hugeint-wide-after-preview')
    # Control: the source answering, the whole column is decimal128(38, 0)
    # and materialize reads the wide rows.
    assert _materialized(_described(_connection(witness)))._payloads
    _FailingRanges.asked = []
    monkeypatch.setattr(_rust_providers, 'DuckDBProvider', _FailingRanges)
    connection = _connection(witness)
    schema = _described(connection)
    assert any('f' in r.get('columns', []) for r in _FailingRanges.asked), (
        _FailingRanges.asked
    )
    assert schema['users']['f']._source.received['type'] == 'decimal128'
    for _ in range(2):
        assert _materialized(schema)._payloads

    # Keep the only wide value outside both the preview and the seeded sample.
    missing = connection.execute(
        'SELECT user_id FROM users WHERE user_id < 200 EXCEPT '
        'SELECT user_id FROM (SELECT user_id FROM users '
        'ORDER BY hash(42, user_id), user_id LIMIT 1000) LIMIT 1'
    ).fetchone()[0]
    connection.execute(
        'UPDATE users SET f = CASE WHEN user_id = ? THEN ?::HUGEINT ELSE user_id END',
        [missing, WIDE],
    )
    schema = _described(connection)
    assert schema['users']['f']._source.received['type'] == 'int64'
    with pytest.raises(StructuredDataError) as refused:
        PredictiveQuery(QUERY, schema).materialize(
            indices=[missing], anchor_time=ANCHOR
        )
    assert refused.value.code == 'VALUE_OUT_OF_RANGE'
    assert refused.value.details['column'] == 'f'
