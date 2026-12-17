# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which tables an aggregation may be asked about.

A star schema is the commonest relational shape there is, and only one child of
a parent could be aggregated: whichever relationship happened to be declared
last. The refusal said "there is no foreign key from bureau to application" at a
moment when there was exactly one, and reversing the declaration order swapped
which child worked: same tables, same rows, same query.

A table two hops away was refused with the same "there is no foreign key"
sentence, which sent the caller to add a key that already exists one hop away.
It is now aggregated along the path the query writes. Two links between the
same tables, with no path written, are refused, and the refusal lists the
paths to write. A route that would leave the entity's table by another
column than its key cannot be written, and is refused.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest
from generated_sources import own_clock

from sdm_client import KumoRelational, PredictiveQuery, Relationship, Schema
from sdm_client.errors import StructuredDataError

DAYS = pd.to_datetime('1997-01-01') + pd.to_timedelta(
    [i % 300 for i in range(800)], unit='D'
)


def frames() -> dict[str, pd.DataFrame]:
    return {
        'A': pd.DataFrame(
            {'a_id': range(200), 'a_val': [i % 5 for i in range(200)]}
        ),
        'B': pd.DataFrame(
            {
                'b_id': range(400),
                'a_id': [i % 200 for i in range(400)],
                'b_amt': [float(i) for i in range(400)],
                'b_when': DAYS[:400],
            }
        ),
        'C': pd.DataFrame(
            {
                'c_id': range(800),
                'b_id': [i % 400 for i in range(800)],
                'c_amt': [float(i) for i in range(800)],
                'c_when': DAYS,
            }
        ),
        'D': pd.DataFrame(
            {
                'd_id': range(400),
                'a_id': [i % 200 for i in range(400)],
                'd_amt': [float(i) for i in range(400)],
                'd_when': DAYS[:400],
            }
        ),
        'E': pd.DataFrame(
            {
                'e_id': range(200),
                'a_id': [i % 200 for i in range(200)],
                'e_amt': [float(i) for i in range(200)],
                'e_when': DAYS[:200],
            }
        ),
    }


KEYS = {'A': 'a_id', 'B': 'b_id', 'C': 'c_id', 'D': 'd_id', 'E': 'e_id'}
TIMES = {'B': 'b_when', 'C': 'c_when', 'D': 'd_when', 'E': 'e_when'}


def build(tables, links) -> Schema:
    data = {name: frames()[name] for name in tables}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            data,
            relationships=links,
            primary_keys={k: v for k, v in KEYS.items() if k in data},
            time_columns={k: v for k, v in TIMES.items() if k in data},
        )


def materialize(query: str, tables, links):
    built = build(tables, links)
    return PredictiveQuery(query, built, **own_clock(query, built)).materialize(
        indices=[1, 2], model=KumoRelational()
    )


# --- every child of a parent, not just the last one declared ---------------


ONE = Relationship('B', 'a_id', 'A', 'a_id')
TWO = Relationship('D', 'a_id', 'A', 'a_id')
THREE = Relationship('E', 'a_id', 'A', 'a_id')


@pytest.mark.parametrize('order', [[ONE, TWO], [TWO, ONE]], ids=['B,D', 'D,B'])
@pytest.mark.parametrize('child', ['B.b_amt', 'D.d_amt'])
def test_any_child_of_a_parent_can_be_aggregated(order, child):
    """Which one worked used to be decided by declaration order, silently."""
    request = materialize(
        f'PREDICT SUM({child}, 0, 30, days) FOR EACH A.a_id',
        ['A', 'B', 'D'],
        order,
    )
    assert request.predict_rows == 2


@pytest.mark.parametrize('child', ['B.b_amt', 'D.d_amt', 'E.e_amt'])
def test_three_children_all_work(child):
    request = materialize(
        f'PREDICT SUM({child}, 0, 30, days) FOR EACH A.a_id',
        ['A', 'B', 'D', 'E'],
        [ONE, TWO, THREE],
    )
    assert request.predict_rows == 2


def test_two_keys_from_one_table_require_a_choice():
    users = pd.DataFrame(
        {'user_id': range(120), 'seg': [i % 3 for i in range(120)]}
    )
    messages = pd.DataFrame(
        {
            'm_id': range(240),
            'sender_id': [i % 120 for i in range(240)],
            'recipient_id': [(i * 7) % 120 for i in range(240)],
            'amt': [float(i) for i in range(240)],
            'when': DAYS[:240],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'users': users, 'messages': messages},
            relationships=[
                Relationship('messages', 'sender_id', 'users', 'user_id'),
                Relationship('messages', 'recipient_id', 'users', 'user_id'),
            ],
            primary_keys={'users': 'user_id', 'messages': 'm_id'},
            time_columns={'messages': 'when'},
        )
    assert_each_key_can_be_selected(schema)


def test_two_keys_in_separate_groups_are_both_seen():
    """They arrive as two column groups, one per relationship, so the keys
    have to be accumulated across groups: taking the last group's answer sees
    one key and silently hides the other choice."""
    users = pd.DataFrame(
        {'user_id': range(120), 'seg': [i % 3 for i in range(120)]}
    )
    messages = pd.DataFrame(
        {
            'm_id': range(240),
            'sender_id': [i % 120 for i in range(240)],
            'recipient_id': [(i * 7) % 120 for i in range(240)],
            'amt': [float(i) for i in range(240)],
            'when': DAYS[:240],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'users': users, 'messages': messages},
            relationships=[
                Relationship('messages', 'sender_id', 'users', 'user_id'),
                Relationship('messages', 'recipient_id', 'users', 'user_id'),
            ],
            primary_keys={'users': 'user_id', 'messages': 'm_id'},
            time_columns={'messages': 'when'},
        )
    assert len(schema.relationships) == 2
    assert_each_key_can_be_selected(schema)


def assert_each_key_can_be_selected(schema: Schema) -> None:
    """With no path the query is refused, listing a path for each key; each
    written path gives the sums along its key."""
    text = 'PREDICT SUM(messages.amt, 0, 30, days) FOR EACH users.user_id'
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(text, schema).labels(120, anchor_time=DAYS[0])
    assert caught.value.details['reason'] == 'PQL_JOIN_AMBIGUOUS_FOREIGN_KEY'
    for column in ('sender_id', 'recipient_id'):
        path = f'messages.{column} -> messages.amt'
        assert f"'{path}'" in str(caught.value)
        query = PredictiveQuery(text.replace('messages.amt', path), schema)
        labels = (
            query.labels(120, anchor_time=DAYS[0]).set_index('ENTITY').TARGET
        )
        # At the first day, messages 1 through 30 are in the answer window.
        expected = dict.fromkeys(range(120), 0.0)
        expected.update(
            {
                i if column == 'sender_id' else i * 7 % 120: float(i)
                for i in range(1, 31)
            }
        )
        assert labels.to_dict() == expected
        assert (
            query.materialize(
                indices=[1, 2], model=KumoRelational()
            ).predict_rows
            == 2
        )


def test_one_key_from_one_table_is_not_ambiguous():
    request = materialize(
        'PREDICT SUM(B.b_amt, 0, 30, days) FOR EACH A.a_id', ['A', 'B'], [ONE]
    )
    assert request.predict_rows == 2


# --- a table further away is refused for the right reason ------------------


CHAIN = [
    Relationship('B', 'a_id', 'A', 'a_id'),
    Relationship('C', 'b_id', 'B', 'b_id'),
]


def test_each_single_hop_of_a_chain_works():
    assert (
        materialize(
            'PREDICT SUM(B.b_amt, 0, 30, days) FOR EACH A.a_id',
            ['A', 'B', 'C'],
            CHAIN,
        ).predict_rows
        == 2
    )
    assert (
        materialize(
            'PREDICT SUM(C.c_amt, 0, 30, days) FOR EACH B.b_id',
            ['A', 'B', 'C'],
            CHAIN,
        ).predict_rows
        == 2
    )


def test_two_hops_are_aggregated_along_the_route():
    """Refused through 2.0 as "an aggregation joins on one key"; the route
    C -> B -> A, written in the query, is now followed."""
    assert (
        materialize(
            'PREDICT SUM(B.a_id -> B.b_id -> C.b_id -> C.c_amt, 0, 30, days) '
            'FOR EACH A.a_id',
            ['A', 'B', 'C'],
            CHAIN,
        ).predict_rows
        == 2
    )


def test_one_hop_from_the_route_still_works():
    """Aggregating C for each B, the remedy 2.0 named, keeps working."""
    assert (
        materialize(
            'PREDICT SUM(C.c_amt, 0, 30, days) FOR EACH B.b_id',
            ['A', 'B', 'C'],
            CHAIN,
        ).predict_rows
        == 2
    )


def test_a_table_with_no_route_is_refused_as_having_no_key():
    """When there really is no foreign key, that is the right thing to say.

    Assumptions:
    - Z is linked to nothing.
    """
    unrelated = pd.DataFrame(
        {
            'z_id': range(200),
            'z_amt': [float(i) for i in range(200)],
            'z_when': DAYS[:200],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'A': frames()['A'], 'B': frames()['B'], 'Z': unrelated},
            relationships=[ONE],
            primary_keys={'A': 'a_id', 'B': 'b_id', 'Z': 'z_id'},
            time_columns={'B': 'b_when', 'Z': 'z_when'},
        )
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(
            'PREDICT SUM(Z.z_amt, 0, 30, days) FOR EACH A.a_id', schema
        ).labels(10, anchor_time=DAYS[0])
    assert raised.value.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    assert 'reaches' not in str(raised.value)


# --- a route that leaves the entity by another column is refused -----------


def refused_down(query: str, tables: dict[str, pd.DataFrame], links):
    """The refusal of `query`, with A timed by `a_when`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            tables,
            relationships=links,
            primary_keys={k: v for k, v in KEYS.items() if k in tables},
            time_columns={
                'A': 'a_when',
                **{k: v for k, v in TIMES.items() if k in tables},
            },
        )
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(query, schema).labels(10, anchor_time=DAYS[0])
    return raised.value


def test_aggregating_a_parent_for_each_child_is_refused():
    """`SUM(A.a_val) FOR EACH B.b_id`, B a child of A: the path would leave
    B by `B.a_id`, not by its key, so none can be written.

    Assumptions:
    - B points at A; nothing points at B.
    """
    A = frames()['A'].assign(a_when=DAYS[:200])
    error = refused_down(
        'PREDICT SUM(A.a_val, 0, 30, days) FOR EACH B.b_id',
        {'A': A, 'B': frames()['B']},
        [ONE],
    )
    assert error.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'


def test_a_grandparent_is_refused_and_grandchildren_are_aggregated():
    """`SUM(A.a_val) FOR EACH C.c_id`, C a child of B and B of A, has no
    path to write and is refused. Children of a parent are still aggregated
    up, two links along the written path.

    Assumptions:
    - C points at B and B at A; D is a second child of A.
    """
    tables = {name: frames()[name] for name in ('A', 'B', 'C', 'D')}
    tables['A'] = tables['A'].assign(a_when=DAYS[: len(tables['A'])])
    links = [ONE, TWO, Relationship('C', 'b_id', 'B', 'b_id')]
    error = refused_down(
        'PREDICT SUM(A.a_val, 0, 30, days) FOR EACH C.c_id', tables, links
    )
    assert error.details['reason'] == 'PQL_JOIN_MISSING_FOREIGN_KEY'
    schema = build(['A', 'B', 'C', 'D'], links)
    for text in [
        'PREDICT SUM(B.b_amt, 0, 30, days) FOR EACH A.a_id',
        'PREDICT SUM(B.a_id -> B.b_id -> C.b_id -> C.c_amt, 0, 30, days) '
        'FOR EACH A.a_id',
    ]:
        assert (
            PredictiveQuery(text, schema, **own_clock(text, schema))
            .materialize(indices=[1, 2], model=KumoRelational())
            .predict_rows
            == 2
        )


def test_a_one_to_one_link_follows_the_declared_direction():
    """An extension table shares its parent's key, so both ends of the link
    are keys; the declared link, `profiles.user_id -> users.user_id`, says
    which extends which, and both tables are entities (owner, 1 Dec)."""
    users = pd.DataFrame(
        {'user_id': range(100), 'seg': [i % 3 for i in range(100)]}
    )
    profiles = pd.DataFrame(
        {'user_id': range(100), 'bio_len': [float(i) for i in range(100)]}
    )
    events = pd.DataFrame(
        {
            'e_id': range(200),
            'user_id': [i % 100 for i in range(200)],
            'amt': [float(i) for i in range(200)],
            'when': DAYS[:200],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {'users': users, 'profiles': profiles, 'events': events},
            relationships=[
                Relationship('profiles', 'user_id', 'users', 'user_id'),
                Relationship('events', 'user_id', 'users', 'user_id'),
            ],
            primary_keys={
                'users': 'user_id',
                'profiles': 'user_id',
                'events': 'e_id',
            },
            time_columns={'events': 'when'},
        )
        for text in [
            'PREDICT SUM(users.user_id -> events.user_id -> events.amt, '
            '0, 30, days) FOR EACH profiles.user_id',
            'PREDICT SUM(events.amt, 0, 30, days) FOR EACH users.user_id',
        ]:
            request = PredictiveQuery(text, schema).materialize(
                indices=[1, 2], model=KumoRelational()
            )
            assert request.predict_rows == 2


def test_a_column_two_hops_up_is_read_along_the_route():
    """Reading a column is not aggregating rows: a column of a table two
    links up is read on each entity's row along the path written, one
    value each."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data(
            {name: frames()[name] for name in ('A', 'B', 'C')},
            relationships=CHAIN,
            primary_keys={'A': 'a_id', 'B': 'b_id', 'C': 'c_id'},
            time_columns={'B': 'b_when', 'C': 'c_when'},
        )
        request = PredictiveQuery(
            'PREDICT C.b_id -> B.b_id -> B.a_id -> A.a_id -> A.a_val '
            'FOR EACH C.c_id',
            schema,
        ).materialize(indices=[1, 2], model=KumoRelational())
    table = request.payloads[0]['context']['instance_table']
    rows = pd.DataFrame(table['rows'], columns=table['columns'])
    assert len(rows)
    # C's row i links B's row i % 400, which links A's row i % 200.
    for entity, label in zip(
        rows['__kumo_entity_ref_0'], rows['TARGET'], strict=True
    ):
        assert float(label) == float(int(entity) % 5), (entity, label)
