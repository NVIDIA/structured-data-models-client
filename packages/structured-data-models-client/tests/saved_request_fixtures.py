# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted model responses and observations for saved-request compatibility."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
ENDPOINT = ROOT / 'tests/support/scripted_endpoint.py'


ASKED: dict[str, tuple[list[str] | None, ...]] = {
    'regression': (None, ['prediction', 'explanation', 'quantiles']),
    'batched': (None, ['prediction', 'quantiles']),
    'binary': (None, ['prediction', 'probabilities']),
    'forecast': (None, ['prediction', 'explanation', 'quantiles']),
    'ranking': (None, ['rankings']),
}


def endpoint() -> Any:
    name = 'scripted_endpoint'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ENDPOINT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _plain(value: Any) -> Any:
    r"""``value`` as JSON holds it, a mapping's keys as text, in order."""
    return json.loads(json.dumps(value, default=str))


def _answer(result: Any) -> dict[str, Any]:
    r"""What a result says: each item, its outputs, its explanation, the
    candidates it left unscored and the endpoint's metadata, but the
    request id, which is drawn per call; what it says of its query apart."""
    items = []
    for item in result.items:
        fields = (
            item.model_dump() if hasattr(item, 'model_dump') else vars(item)
        )
        items.append(_plain({k: v for k, v in fields.items() if v is not None}))
    metadata = dict(result.metadata or {})
    metadata.pop('request_id', None)
    # What the result says of its query, kept apart from the endpoint's.
    query = metadata.pop('query', None)
    return {
        'items': items,
        'query': _plain(query),
        'outputs': list(result.outputs or ()),
        'explanation': _plain(result.explanation),
        'unscored': _plain(
            list(getattr(result, 'unscored_candidates', None) or [])
        ),
        'metadata': _plain(metadata),
        'frame': {
            'columns': list(result.to_pandas().columns),
            'dtypes': [str(dtype) for dtype in result.to_pandas().dtypes],
            'rows': _plain(result.to_pandas().values.tolist()),
        },
    }


def predicted(
    request: Any, outputs: list[str] | None, name: str
) -> dict[str, Any]:
    """Exercise saved payloads against scripted answers and verify wire continuity."""
    from sdm_client import KumoRelational, SDMClient

    original_payloads = _plain(copy.deepcopy(list(request.payloads)))
    saved = copy.deepcopy(original_payloads)
    if name == 'ranking':
        assert len(saved) == 4
        saved = [saved[i] for i in [0, 1, 3]]  # Candidate 9 is unscorable.

    with (
        endpoint().serve(
            probabilities=True, explanation=True, item_metadata=True
        ) as (url, received),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter('always')
        out: dict[str, Any] = {}
        try:
            with SDMClient(url, max_retries=0) as client:
                # This scripted endpoint implements predictions only. Declare
                # that capability so session probing does not change its
                # recorded prediction-call ordinals or payload inventory.
                client._transport.serves_sessions = False
                result = client.predict(
                    request, model=KumoRelational(), outputs=outputs
                )
            out['answer'] = _answer(result)
        except Exception as error:  # noqa: BLE001 - recorded
            out['refusal'] = [
                type(error).__name__,
                getattr(error, 'code', None),
            ]
        bodies = []
        for _, _, body in received.requests:
            parsed = json.loads(body)
            request_id = parsed.get('metadata', {}).pop('request_id', None)
            assert isinstance(request_id, str) and request_id
            bodies.append(parsed)
        assert len(bodies) == len(saved)
        for original, body in zip(saved, bodies, strict=True):
            expected = copy.deepcopy(original)
            expected.pop('client_generated_keys', None)
            expected.pop('client_analysis_delta', None)
            expected['model'] = 'kumo-relational'
            fields = (
                ['prediction', 'probabilities']
                if name == 'ranking'
                else outputs
                if outputs is not None
                else ['prediction', 'probabilities']
                if name == 'binary'
                else ['prediction']
            )
            output = {'fields': fields}
            if original['task']['kind'] == 'regression':
                output['prediction_statistic'] = (
                    original.get('output', {}).get('prediction_statistic')
                    or 'median'
                )
            expected['output'] = output
            expected.setdefault('metadata', {}).pop('request_id', None)
            # These authored requests set no caller inference options.
            expected.get('inference', {}).pop('inference_config', None)
            assert body == expected
        assert _plain(list(request.payloads)) == original_payloads
        out['bodies'] = bodies
    out['notices'] = sorted(
        re.sub(r'^\[[A-Z_]+\] ', '', str(w.message))
        for w in caught
        if type(w.message).__name__ == 'SDMWarning'
    )
    return out


def answers(request: Any, name: str) -> list[dict[str, Any]]:
    r"""``request``'s answer to each of :data:`ASKED`'s outputs."""
    return [predicted(request, outputs, name) for outputs in ASKED[name]]


SQL = (
    'CREATE TABLE users AS SELECT i::BIGINT AS user_id, (20 + i)::INTEGER '
    "AS age, ['US', 'DE', 'IN'][1 + i % 3] AS country FROM range(8) t(i)",
    'CREATE TABLE orders AS SELECT i::BIGINT AS order_id, (i % 8)::BIGINT '
    'AS user_id, (10 + i * 1.5)::DOUBLE AS price, TIMESTAMP '
    "'2023-01-01' + to_days((i * 7)::INTEGER) AS ts FROM range(80) t(i)",
    'CREATE TABLE items AS SELECT i::BIGINT AS item_id, '
    "['a', 'b', 'c', 'd'][1 + i] AS kind FROM range(4) t(i)",
    'CREATE TABLE buys AS SELECT i::BIGINT AS buy_id, (i % 8)::BIGINT AS '
    'user_id, ((i * 3) % 4)::BIGINT AS item_id, TIMESTAMP '
    "'2023-06-01' + to_days((i * 2)::INTEGER) AS ts FROM range(120) t(i)",
)


TABLES = {
    'users': 'users',
    'orders': 'orders',
    'items': 'items',
    'buys': 'buys',
}


ANCHOR = '2023-12-01'


REQUESTS: dict[str, tuple[str, dict[str, Any]]] = {
    'regression': (
        'PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id',
        # One entity: the model explains a call of one row only.
        {'indices': [3]},
    ),
    'batched': (
        'PREDICT SUM(orders.price, 0, 30, days) FOR EACH users.user_id',
        {'indices': [0, 1, 2, 3, 4, 5], 'rows_per_call': 2},
    ),
    'binary': (
        'PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH users.user_id',
        {'indices': [0, 1, 2, 3]},
    ),
    'forecast': (
        'PREDICT SUM(orders.price, 0, 30, days) FORECAST 2 TIMEFRAMES '
        'FOR EACH users.user_id',
        {'indices': [3]},
    ),
    'ranking': (
        'PREDICT LIST_DISTINCT(buys.item_id, 0, 30, days) RANK TOP 2 '
        'FOR EACH users.user_id',
        # A repeat, so a candidate's position among those given is not its
        # question's; and an item nobody buys, which no context teaches, so
        # it is left out unscored.
        {'indices': [0, 1], 'candidates': [2, 1, 1, 9, 0]},
    ),
}


def source() -> Any:
    r"""A DuckDB source holding :data:`SQL`'s tables."""
    import duckdb

    from sdm_client import DuckDBSource

    connection = duckdb.connect()
    for statement in SQL:
        connection.execute(statement)
    return DuckDBSource(connection)
