# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A date-keyed prediction joins the original rows on every result path."""

from __future__ import annotations

import pickle
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource, frame
from generated_sources import arrow, opened
from test_date_keys import world

from sdm_client import (
    KumoRelational,
    PredictionResult,
    PredictiveQuery,
    RelationalTask,
    Relationship,
    Request,
    Schema,
    SDMClient,
)


@pytest.mark.parametrize('kind', ['date', 'micro', 'zoned', 'nanos'])
@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_date_ids_survive_payload_reconstruction_and_result_merge(
    source, kind, tmp_path, requests_mock
):
    tables = world('micro' if kind == 'nanos' else kind)
    if kind == 'nanos':
        for name in ('balances', 'events'):
            tables[name]['snapshot'] = tables[name].snapshot.astype(
                'datetime64[ns]'
            ) + pd.Timedelta(nanoseconds=123)
    picked = list(tables['balances'].snapshot[150:153])
    connection = (
        nullcontext(
            PartialPartnerSource({n: arrow(f) for n, f in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    given = dict(
        primary_keys={
            'accounts': 'account_id',
            'balances': 'snapshot',
            'events': 'event_id',
        },
        time_columns={'balances': 'snapshot', 'events': 'at'},
        relationships=[
            Relationship('balances', 'account_id', 'accounts', 'account_id'),
            Relationship('events', 'snapshot', 'balances', 'snapshot'),
        ],
    )
    with connection as db:
        schema = (
            Schema.from_data(tables, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        request = PredictiveQuery(
            'PREDICT COUNT(events.*, 0, 30, days) FOR EACH balances.snapshot',
            schema,
        ).materialize(
            indices=picked,
            model=KumoRelational(),
            num_context_samples=8,
            anchor_time=pd.Timestamp('2024-06-04'),
        )
        supplied = schema.materialize_examples(
            RelationalTask('regression', 'balances'),
            pd.DataFrame(
                {'ENTITY': tables['balances'].snapshot[:2], 'TARGET': [1, 2]}
            ),
            pd.DataFrame({'ENTITY': picked}),
        )
    rebuilt = Request.materialized(
        payloads=deepcopy(request._envelopes),
        schema=request.schema,
        query=request.query,
        indices=[],
    )
    restored_request = (
        pickle.loads(pickle.dumps(rebuilt)) if source == 'frames' else rebuilt
    )

    def response(posted, context):
        assert 'client_entity_key' not in posted.json()
        rows = frame(posted.json()['predict']['instance_table'])
        # Service IDs identify transport rows, not the user's timestamp.
        # Different answers and shuffled positions also catch positional
        # restoration that attaches the right key to the wrong prediction.
        return {
            'object': 'prediction.response',
            'id': 'date-response',
            'model': 'kumo-relational',
            'metadata': {},
            'predictions': [
                {
                    'id': str(rows.iloc[i].instance_id),
                    'row_index': i,
                    'prediction': float(i + 10),
                }
                for i in [2, 0, 1]
            ],
        }

    requests_mock.post('http://localhost/v1/predictions', json=response)
    with SDMClient('http://localhost', max_retries=0) as client:
        direct = client.predict(request, model=KumoRelational())
        restored = client.predict(restored_request, model=KumoRelational())
        examples = client.predict(supplied, model=KumoRelational())
        results = [(direct, 1), (restored, 1), (examples, 1)]
        if source == 'frames' and kind == 'zoned':
            sessions = 'http://localhost/v1/sessions'
            requests_mock.post(sessions, json={'session_id': 'date-session'})
            requests_mock.post(
                sessions + '/date-session/predictions', json=response
            )
            requests_mock.delete(sessions + '/date-session', status_code=204)
            with client.fit(request, model=KumoRelational()) as fitted:
                results.append((fitted.predict(request), 1))
    merged = PredictionResult.merge([direct, restored])
    for result, repeats in [*results, (merged, 2)]:
        want = Counter(
            list(zip(picked, [10.0, 11.0, 12.0], strict=True)) * repeats
        )
        assert (
            Counter((item.id, item.prediction) for item in result.items) == want
        )
        assert (
            Counter(
                result.to_pandas()[['id', 'prediction']].itertuples(
                    index=False, name=None
                )
            )
            == want
        )
        if kind == 'zoned' and source in ('frames', 'partial'):
            assert {str(item.id.tzinfo) for item in result.items} == {
                'America/New_York'
            }
            assert str(pd.DatetimeIndex(result.to_pandas().id).tz) == (
                'America/New_York'
            )
