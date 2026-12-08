# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An aggregation whose table and entity meet at a shared parent.

`SUM(transactions.amount, 0, 30, days) FOR EACH cards.card_id`, where each
card and each transaction point at a customer, has no route of links going
only upward from transactions to cards. Both point up at customers, so each
card's label is the total over the transactions of its customer: two cards of
one customer carry the same total. A card with no customer, or with a
customer id that names no customer, gets no label.

A route going only upward always beats one through a shared parent; among
shared parents the nearest wins. A `ROUTE_CHOSEN` warning is always given for
a shared-parent route: it names the parent, lists every route found, and
counts the entity rows left without a label. It never suggests
`FOR EACH cards.customer_id`, which would change the entity.

Each label is checked against a direct computation in pandas, at every anchor
the context holds.
"""

from __future__ import annotations

import re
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
UNLABELLED_CARDS = {5, 6, 7}


def _days(n: int) -> pd.Timestamp:
    return ANCHOR + pd.Timedelta(days=n)


def countries() -> pd.DataFrame:
    return pd.DataFrame({'country_id': range(2)})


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
    'countries': countries,
    'customers': customers,
    'cards': cards,
    'merchants': merchants,
    'transactions': transactions,
}
KEYS = {
    'countries': 'country_id',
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
CUSTOMERS_TO_COUNTRIES = Relationship(
    'customers', 'country_id', 'countries', 'country_id'
)
MERCHANTS_TO_COUNTRIES = Relationship(
    'merchants', 'country_id', 'countries', 'country_id'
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


def labels_and_warnings(
    query: str, links: list[Relationship]
) -> tuple[pd.DataFrame, list[str]]:
    """The context's labels, and the route warnings materializing gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        request = PredictiveQuery(query, schema(links)).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=_days(90),
            context_anchor_time=ANCHOR,
        )
    table = request.payloads[0]['context']['instance_table']
    frame = pd.DataFrame(table['rows'], columns=table['columns'])
    labels = pd.DataFrame(
        {
            'entity': frame['__kumo_entity_ref_0'].astype(int),
            'anchor': pd.to_datetime(
                frame['__kumo_anchor_time']
            ).dt.tz_localize(None),
            'label': frame['TARGET'].astype(float),
        }
    )
    said = [str(w.message) for w in caught]
    return labels, [text for text in said if text.startswith('[ROUTE_CHOSEN]')]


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


def labelled_cards_at_the_anchor(labels: pd.DataFrame) -> list[int]:
    return sorted(labels[labels.anchor == ANCHOR].entity)


# --- a shared parent ---------------------------------------------------------


def test_cards_count_the_transactions_of_their_customer():
    labels, caught = labels_and_warnings(QUERY, SHARED_CUSTOMER)
    assert labelled_cards_at_the_anchor(labels) == sorted(
        set(range(len(CARD_CUSTOMERS))) - UNLABELLED_CARDS
    ), labels
    want = through_customer(labels)
    assert labels.label.tolist() == want
    assert any(want), 'nothing was reached'
    # The customer with no transactions reaches nothing.
    assert set(labels[labels.entity == 8].label) == {0.0}
    assert len(caught) == 1, caught
    assert 'customers' in caught[0], caught[0]
    assert 'FOR EACH cards.customer_id' not in caught[0], caught[0]


def test_two_cards_of_one_customer_both_carry_its_total():
    labels, _ = labels_and_warnings(QUERY, SHARED_CUSTOMER)
    first = labels[labels.entity == 0].set_index('anchor').label
    second = labels[labels.entity == 1].set_index('anchor').label
    assert len(first) and first.to_dict() == second.to_dict(), labels
    assert first.loc[ANCHOR] == total(ANCHOR, 'customer_id', 0)
    assert first.loc[ANCHOR] > 0


def test_a_card_with_no_customer_or_a_missing_one_gets_no_label():
    """Card 5 has no customer; cards 6 and 7 name customers that are not
    there. They get no label, not 0, and the warning counts the three."""
    labels, caught = labels_and_warnings(QUERY, SHARED_CUSTOMER)
    assert len(labels), 'no example was labelled'
    assert not UNLABELLED_CARDS & set(labels.entity), labels
    assert len(caught) == 1, caught
    assert re.search(rf'\b{len(UNLABELLED_CARDS)}\b', caught[0]), caught[0]


# --- ranking -----------------------------------------------------------------


def test_an_upward_route_beats_a_shared_parent():
    """transactions.card_id points at cards directly: that route is used,
    not the one through customers."""
    labels, _ = labels_and_warnings(
        QUERY, SHARED_CUSTOMER + [TRANSACTIONS_TO_CARDS]
    )
    assert len(labels), 'no example was labelled'
    want = through_card(labels)
    assert want != through_customer(labels), 'the fixture tells nothing apart'
    assert labels.label.tolist() == want


def test_the_nearer_shared_parent_is_used_and_both_are_listed():
    """Cards and transactions meet at customers, two links, and again at
    countries through merchants, four links. Customers is used."""
    links = SHARED_CUSTOMER + [
        CUSTOMERS_TO_COUNTRIES,
        TRANSACTIONS_TO_MERCHANTS,
        MERCHANTS_TO_COUNTRIES,
    ]
    labels, caught = labels_and_warnings(QUERY, links)
    assert len(labels), 'no example was labelled'
    assert labels.label.tolist() == through_customer(labels)
    assert len(caught) == 1, caught
    assert 'customers' in caught[0], caught[0]
    assert 'countries' in caught[0], caught[0]


def test_no_route_at_all_is_still_refused():
    """Cards point at customers and transactions at merchants: they meet
    nowhere."""
    with pytest.raises(StructuredDataError) as raised:
        labels_and_warnings(
            QUERY, [CARDS_TO_CUSTOMERS, TRANSACTIONS_TO_MERCHANTS]
        )
    assert raised.value.code == 'INVALID_REQUEST', str(raised.value)
