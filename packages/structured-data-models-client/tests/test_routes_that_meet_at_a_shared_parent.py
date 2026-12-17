# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An aggregation whose table and entity meet only at a shared parent.

`SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id`, where each
card and each transaction point at a customer, has no path that can be
written: it would leave cards by `cards.customer_id`, not by their key. It
is refused. A key from transactions to cards is followed.

Each label is checked against a direct computation in pandas, at every anchor
the context holds.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

ANCHOR = pd.Timestamp('2024-03-01')
WINDOW = pd.Timedelta(days=30)
# Relative to ANCHOR. 5, 15 and 25 fall in its window; none sits on an edge
# of the window at ANCHOR or at the anchors a month and two months earlier.
OFFSETS = [-20, 5, 15, 25, 40, 60]
CUSTOMERS = 5  # The last one has no transactions.
TRANSACTIONS = 40
# Cards 0 and 1 share customer 0. Card 5 has no customer; cards 6 and 7 name
# customers that do not exist.
CARD_CUSTOMERS = [0, 0, 1, 2, 3, None, 98, 99, 4]


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'customer_id': range(CUSTOMERS),
            'country_id': [i % 2 for i in range(CUSTOMERS)],
        }
    )


def cards() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'card_id': range(len(CARD_CUSTOMERS)),
            'customer_id': pd.array(CARD_CUSTOMERS, dtype='Int64'),
        }
    )


def merchants() -> pd.DataFrame:
    return pd.DataFrame({'merchant_id': range(3), 'country_id': [1, 0, 1]})


def transactions() -> pd.DataFrame:
    """Customer 4 has none. card_id disagrees with the customer's cards, so
    a label read along it differs from one read through customers."""
    return pd.DataFrame(
        {
            'transaction_id': range(TRANSACTIONS),
            'customer_id': [i % 4 for i in range(TRANSACTIONS)],
            'card_id': [(i * 3) % 5 for i in range(TRANSACTIONS)],
            'merchant_id': [i % 3 for i in range(TRANSACTIONS)],
            'amount': [i + 1.0 for i in range(TRANSACTIONS)],
            'at': [
                _days(OFFSETS[i % len(OFFSETS)]) for i in range(TRANSACTIONS)
            ],
        }
    )


FRAMES = {
    'customers': customers,
    'cards': cards,
    'merchants': merchants,
    'transactions': transactions,
}
KEYS = {
    'customers': 'customer_id',
    'cards': 'card_id',
    'merchants': 'merchant_id',
    'transactions': 'transaction_id',
}
TIMES = {'transactions': 'at'}

CARDS_TO_CUSTOMERS = Relationship(
    'cards', 'customer_id', 'customers', 'customer_id'
)
TRANSACTIONS_TO_CUSTOMERS = Relationship(
    'transactions', 'customer_id', 'customers', 'customer_id'
)
TRANSACTIONS_TO_CARDS = Relationship(
    'transactions', 'card_id', 'cards', 'card_id'
)
TRANSACTIONS_TO_MERCHANTS = Relationship(
    'transactions', 'merchant_id', 'merchants', 'merchant_id'
)

SHARED_CUSTOMER = [CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_CUSTOMERS]
QUERY = 'PREDICT SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id'


def schema(links: list[Relationship]) -> Schema:
    named = {link.source_table for link in links} | {
        link.target_table for link in links
    }
    data = {name: FRAMES[name]() for name in sorted(named)}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            data,
            relationships=links,
            primary_keys={k: v for k, v in KEYS.items() if k in data},
            time_columns={k: v for k, v in TIMES.items() if k in data},
        )


def context_labels(query: str, links: list[Relationship]) -> pd.DataFrame:
    """The context's labels, one row for each card at each anchor."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = PredictiveQuery(query, schema(links)).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    return pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )


def total(anchor: pd.Timestamp, column: str, key: object) -> float:
    """The amount of the transactions in the window at `anchor` whose
    `column` holds `key`."""
    frame = transactions()
    hits = frame[
        (frame['at'] > anchor)
        & (frame['at'] <= anchor + WINDOW)
        & (frame[column] == key)
    ]
    return float(hits['amount'].sum())


def through_customer(labels: pd.DataFrame) -> list[float]:
    """Each card's label, computed directly: the transactions of its
    customer in the window."""
    owner = dict(enumerate(CARD_CUSTOMERS))
    return [
        total(anchor, 'customer_id', owner[entity])
        for entity, anchor in zip(labels.entity, labels.anchor, strict=True)
    ]


def through_card(labels: pd.DataFrame) -> list[float]:
    """Each card's label along transactions.card_id, the upward route."""
    return [
        total(anchor, 'card_id', entity)
        for entity, anchor in zip(labels.entity, labels.anchor, strict=True)
    ]


# --- a shared parent ---------------------------------------------------------


def test_a_route_through_a_shared_parent_is_refused():
    """Cards and transactions meet only at customers: no path can be
    written, and the query is refused.

    Assumptions:
    - Cards and transactions each point at customers; nothing else links
      them.
    """
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(QUERY, schema(SHARED_CUSTOMER)).labels(
            10, anchor_time=ANCHOR
        )
    assert raised.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'


def test_an_upward_route_beats_a_shared_parent():
    """transactions.card_id points at cards directly: that one key is
    followed, not the route through customers.

    Assumptions:
    - The customer route would give other labels on this fixture.
    """
    labels = context_labels(QUERY, SHARED_CUSTOMER + [TRANSACTIONS_TO_CARDS])
    assert len(labels), 'no example was labelled'
    want = through_card(labels)
    assert want != through_customer(labels), 'the fixture tells nothing apart'
    assert labels.label.tolist() == want


def test_no_route_at_all_is_still_refused():
    """Cards point at customers and transactions at merchants: they meet
    nowhere."""
    with pytest.raises(StructuredDataError) as raised:
        context_labels(QUERY, [CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_MERCHANTS])
    assert raised.value.code == 'INVALID_REQUEST', str(raised.value)
