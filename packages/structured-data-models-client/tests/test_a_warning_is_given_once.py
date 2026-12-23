# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A call says each thing it notices once.

A ranking with `candidates=` is asked as one question per candidate, each
gathered on its own; what they notice in common, such as a table of the
schema no relationship connects, is said once for the call, not once per
candidate. The same case as `AWarningIsGivenOnceTest.java`.
"""

from __future__ import annotations

import json
import warnings

import pandas as pd

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    SDMWarning,
)
from sdm_client._rust import errors

ANCHOR = pd.Timestamp('2024-03-01')

#: The classes this client gives its warnings as: its own, and the
#: reference's classes it owns for the sampler's notices.
OWN = (SDMWarning, errors.UserWarning, errors.RuntimeWarning)


def described() -> Schema:
    customers = pd.DataFrame({'cid': range(4)})
    stores = pd.DataFrame({'sid': range(5)})
    notes = pd.DataFrame({'nid': range(2)})
    orders = pd.DataFrame(
        {
            'oid': range(20),
            'cid': [i % 4 for i in range(20)],
            'sid': [i % 5 for i in range(20)],
            'at': [ANCHOR + pd.Timedelta(days=i * 3 - 30) for i in range(20)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            {
                'customers': customers,
                'stores': stores,
                'orders': orders,
                'notes': notes,
            },
            relationships=[
                Relationship('orders', 'cid', 'customers', 'cid'),
                Relationship('orders', 'sid', 'stores', 'sid'),
            ],
            primary_keys={
                'customers': 'cid',
                'stores': 'sid',
                'orders': 'oid',
                'notes': 'nid',
            },
            time_columns={'orders': 'at'},
        )


def test_a_ranking_says_what_its_candidates_notice_once():
    """A ranking asked one question per candidate says each of its
    notices once: the table no relationship connects is said once, and no
    notice twice.

    Assumptions:
    - `notes` is in the schema, linked to nothing.
    - Only this client's warnings count (`OWN`). Another library's, such
      as a driver's `ResourceWarning` for a connection left to the garbage
      collector by an earlier test, is not this call's.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        PredictiveQuery(
            'PREDICT LIST_DISTINCT(orders.sid, 0, 30, days) RANK TOP 2 '
            'FOR EACH customers.cid',
            described(),
        ).materialize(
            indices=[0, 1],
            candidates=[0, 1, 2, 3, 4],
            model=KumoRelational(),
            anchor_time=ANCHOR,
            context_anchor_time=ANCHOR - pd.Timedelta(days=10),
        )
    said = [str(w.message) for w in caught if issubclass(w.category, OWN)]
    assert any('[CONTEXT_LEAKS]' in text for text in said)
    assert any('[DATA_COVERAGE_UNKNOWN]' in text for text in said)
    unlinked = [text for text in said if 'notes' in text]
    assert len(unlinked) == 1, said
    assert len(said) == len(set(said)), said


def test_ranking_reports_actual_call_count_before_contacting_the_endpoint():
    from test_decomposition_is_faithful import shop
    from test_tabular_direct_core import Endpoint, client

    request = PredictiveQuery(
        'PREDICT LIST_DISTINCT(buys.iid, 0, 30, days) RANK TOP 2 FOR EACH users.uid',
        shop(),
    ).materialize(indices=[1], candidates=[10, 10, 11, 999])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        class CountedEndpoint(Endpoint):
            def predict_body(self, body):
                notices = [
                    str(w.message)
                    for w in caught
                    if 'RANKING_CALLS' in str(w.message)
                ]
                assert notices == [
                    '[RANKING_CALLS] This ranking needs 2 model calls, one for each scored candidate.'
                ]
                payload = json.loads(body)
                self.calls.append(payload)
                rows = payload['predict']['instance_table']
                key = rows['columns'].index('instance_id')
                return json.dumps(
                    {
                        'model': 'kumo-relational',
                        'id': 'answer',
                        'metadata': {},
                        'predictions': [
                            {
                                'id': str(row[key]),
                                'row_index': i,
                                'probabilities': {'true': 0.75, 'false': 0.25},
                            }
                            for i, row in enumerate(rows['rows'])
                        ],
                    }
                ).encode()

        endpoint = CountedEndpoint()
        with client(endpoint) as model_client:
            result = model_client.predict(request, model=KumoRelational())
        assert len(endpoint.calls) == 2
        assert result.unscored_candidates == (999,)
