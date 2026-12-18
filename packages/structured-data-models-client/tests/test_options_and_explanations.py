# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Things the SDK worked out and then did not act on, or did not say.

`exclude_cols_dict` was accepted, checked, and then not passed on. The count of
rows the engine dropped while building the graph was computed and shown only
when something else had already failed. The hook that names the column behind a
cardinality refusal was keyed on one of the two wordings deployments use. A key
containing a character above U+FFFF could never be matched back, because JSON
writes it as a surrogate pair and a Python literal reader takes the halves
apart. And an ordinary multiclass label was refused for having more than
sixty-four classes, naming a semantic type the caller never chose.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from sdm_client import (
    KumoRelational,
    KumoTabular,
    PredictiveQuery,
    Relationship,
    Request,
    Schema,
)
from sdm_client.adapters.relational import RelationalAdapter
from sdm_client.errors import NimRequestError, StructuredDataError

RNG = np.random.default_rng(11)


def graph(*, null_times: int = 0, duplicate_keys: int = 0) -> Schema:
    """A two-table graph, with as many repeated keys or null times as asked.

    600 users, so that a handful of repeats stays inside the tolerance
    inference allows. An explicit key is held to the same bar and refused
    above it, which is a different bug's territory.
    """
    users = pd.DataFrame(
        {
            'uid': [*range(600 - duplicate_keys), *range(duplicate_keys)],
            'seg': RNG.choice(list('xy'), 600),
            'private': range(600),
            'retained': [i % 7 for i in range(600)],
        }
    )
    events = pd.DataFrame(
        {
            'eid': range(600),
            'uid': RNG.integers(0, 600 - duplicate_keys, 600),
            'amt': RNG.gamma(2.0, 10.0, 600),
            'secret': RNG.normal(0, 1, 600),
            'ts': pd.to_datetime('2023-01-01')
            + pd.to_timedelta(RNG.integers(0, 200, 600), 'D'),
        }
    )
    if null_times:
        events.loc[events.index[:null_times], 'ts'] = pd.NaT
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data(
            {'users': users, 'events': events},
            primary_keys={'users': 'uid', 'events': 'eid'},
            time_columns={'events': 'ts'},
            relationships=[Relationship('events', 'uid', 'users', 'uid')],
        )


def gather(schema: Schema, **options):
    return PredictiveQuery(
        'PREDICT SUM(events.amt, 0, 30, days) FOR EACH users.uid', schema
    ).materialize(indices=[1, 2], model=KumoRelational(), **options)


def wire_columns(request, table: str = 'events') -> dict:
    return request.payloads[0]['schema']['related_tables'][table]['columns']


# --- an option the caller gave is used -------------------------------------


def test_a_column_the_caller_excluded_does_not_reach_the_model():
    """It was accepted, checked against the options this route takes, and then
    the query's own answer was sent in its place."""

    schema = graph()
    request = gather(schema, exclude_cols_dict={'events': ['secret']})

    columns = wire_columns(request)
    assert 'secret' not in columns
    assert 'amt' in columns


def test_a_text_column_does_not_reach_the_model():
    schema = graph()
    schema['users']['seg'].stype = 'text'
    with pytest.warns(UserWarning, match='users.seg is typed text'):
        request = gather(schema)

    assert 'seg' not in wire_columns(request, 'users')
    assert 'retained' in wire_columns(request, 'users')
    assert 'amt' in wire_columns(request)


def test_a_column_nobody_excluded_still_reaches_the_model():

    assert 'secret' in wire_columns(gather(graph()))


def test_excluding_one_column_keeps_the_rest():

    request = gather(graph(), exclude_cols_dict={'events': ['secret']})
    assert {'amt', 'ts'} <= set(wire_columns(request))


def test_the_caller_and_the_query_are_both_honoured():
    """Merged rather than replaced: the query excludes columns for reasons of
    its own, the target among them, and a caller's list must not stand in for
    that."""
    request = PredictiveQuery(
        'PREDICT users.seg FOR EACH users.uid', graph()
    ).materialize(
        indices=[1, 2],
        model=KumoRelational(),
        exclude_cols_dict={'events': ['secret'], 'users': ['private']},
    )
    assert 'private' not in wire_columns(request, 'users')
    assert 'retained' in wire_columns(request, 'users')
    assert 'secret' not in wire_columns(request, 'events')
    assert 'seg' not in wire_columns(request, 'users')


def test_no_exclusions_at_all_is_still_the_query_s_own():
    request = PredictiveQuery(
        'PREDICT users.seg FOR EACH users.uid', graph()
    ).materialize(
        indices=[1, 2],
        model=KumoRelational(),
    )
    assert 'seg' not in wire_columns(request, 'users')
    assert 'secret' in wire_columns(request, 'events')


# --- what the graph was built without --------------------------------------


def test_rows_dropped_for_a_missing_time_are_reported():
    """The count and the reason were worked out either way and shown only when
    something else had already failed."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gather(graph(null_times=120))
    said = [
        str(w.message)
        for w in caught
        if 'without some of the rows' in str(w.message)
    ]
    assert said, [str(w.message) for w in caught]
    assert '120 of 600 rows dropped' in said[0]
    assert 'no time' in said[0]


def test_rows_dropped_for_a_repeated_key_are_reported():
    """Inference tolerates a nearly-unique key, and the rows it tolerates are
    the ones the engine then drops."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gather(graph(duplicate_keys=5))
    said = [
        str(w.message)
        for w in caught
        if 'without some of the rows' in str(w.message)
    ]
    assert said
    assert 'repeated primary key' in said[0]
    assert 'users:' in said[0]


def test_a_graph_that_lost_nothing_says_nothing():

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        gather(graph())
    assert not any('without some of the rows' in str(w.message) for w in caught)


# --- a refusal that names the columns, whichever way it is worded ----------


def counted_payload() -> dict:
    """What the NIM's guard counts is the columns of strings only, across
    the predict half as well as the context. A numeric key is not a
    categorical column however many distinct values it holds, and counting
    it here would name a column the endpoint was not talking about. The
    schema declares each column's dtype, as a request's does."""
    return {
        'schema': {
            'instance_table': {
                'columns': {'id': {'dtype': 'int64', 'stype': 'ID'}},
                'primary_key': 'id',
            },
            'related_tables': {
                'biz': {
                    'columns': {
                        'bid': {'dtype': 'int64', 'nullable': False},
                        'addr': {'dtype': 'string', 'stype': 'text'},
                        'city': {'dtype': 'string', 'stype': 'categorical'},
                    },
                    'primary_key': ['instance_id', 'bid'],
                }
            },
        },
        'context': {
            'instance_table': {
                'columns': ['id'],
                'rows': [[i] for i in range(50)],
            },
            'related_tables': {
                'biz': {
                    'columns': ['bid', 'addr', 'city'],
                    'rows': [
                        [i, f'{i} Main St', 'PHL' if i % 2 else 'NYC']
                        for i in range(120)
                    ],
                }
            },
        },
        'predict': {
            'instance_table': {'columns': ['id'], 'rows': [[0]]},
        },
    }


def named_payload() -> dict:
    return {
        'schema': {
            'instance_table': {'columns': {'id': {'stype': 'ID'}}},
            'related_tables': {'biz': {'columns': {'addr': {'stype': 'text'}}}},
        }
    }


def refusal(message: str, status: int = 422) -> NimRequestError:
    return NimRequestError(status, code='UNSUPPORTED_SHAPE', message=message)


def _counted_refusal():
    """The explained cardinality refusal the three checks below are about."""
    return RelationalAdapter().explain_error(
        refusal('categorical cardinality 120 exceeds limit 100.'),
        counted_payload(),
    )


def test_a_cardinality_refusal_names_the_columns_that_are_over():
    """The deployments word this two ways and only one was matched, so on the
    one that counts, the hook never ran."""
    explained = str(_counted_refusal())
    assert 'the feature biz.addr holds 120 distinct values' in explained
    assert 'biz.city' not in explained
    assert 'biz.bid' not in explained


def test_a_cardinality_refusal_advises_something_that_helps():
    """These columns are already categorical, so telling their owner to make
    them categorical would change nothing."""
    explained = str(_counted_refusal())
    assert 'exclude_cols_dict' in explained
    assert "stype = 'categorical'" not in explained


def test_a_refusal_keeps_its_status_and_code():
    explained = _counted_refusal()
    assert explained.status_code == 422
    assert explained.code == 'UNSUPPORTED_SHAPE'


def test_the_stype_wording_still_names_its_columns():
    explained = RelationalAdapter().explain_error(
        refusal("semantic type 'text' is unsupported"), named_payload()
    )
    assert 'biz.addr' in str(explained)
    assert "stype = 'categorical'" in str(explained)


def test_an_unrelated_error_is_returned_untouched():
    error = refusal('Unexpected server error.', status=500)
    assert RelationalAdapter().explain_error(error, counted_payload()) is error


# --- a key above the basic plane -------------------------------------------


@pytest.mark.parametrize('key', ['😀key', 'plain', 'ünïcøde', '😀😁', '3'])
@pytest.mark.parametrize('render', [json.dumps, repr], ids=['json', 'python'])
def test_a_key_survives_the_endpoint_rendering(key, render):
    """The public result preserves the scored key across endpoint ID spellings."""
    from test_tabular_direct_core import Endpoint, client

    request = Request(
        pd.DataFrame(
            {'row_id': ['a', 'b'], 'feature': [1, 2], 'target': [0, 1]}
        ),
        pd.DataFrame({'row_id': [key], 'feature': [3]}),
        target='target',
        task='classification',
    )
    endpoint = Endpoint(
        {
            'model': 'kumo-tabular',
            'id': 'answer',
            'metadata': {},
            'predictions': [
                {'row_index': 0, 'id': render([key]), 'prediction': 0}
            ],
        }
    )
    result = client(endpoint).predict(request, model=KumoTabular()).to_pandas()
    assert result['id'].tolist() == [key]
    assert result['row_index'].tolist() == [0]


@pytest.mark.parametrize(
    'rendered', ['hello', '[1, 2]', '[]', '{"a": 1}', 'x' * 2000]
)
def test_a_service_identifier_is_aligned_by_row_index(rendered):
    from test_tabular_direct_core import Endpoint, client

    request = Request(
        pd.DataFrame(
            {'row_id': ['a', 'b'], 'feature': [1, 2], 'target': [0, 1]}
        ),
        pd.DataFrame({'row_id': ['scored'], 'feature': [3]}),
        target='target',
        task='classification',
    )
    endpoint = Endpoint(
        {
            'model': 'kumo-tabular',
            'id': 'answer',
            'metadata': {},
            'predictions': [{'row_index': 0, 'id': rendered, 'prediction': 0}],
        }
    )
    result = client(endpoint).predict(request, model=KumoTabular()).to_pandas()
    assert result['id'].tolist() == ['scored']


# --- a label with more classes than the threshold --------------------------


def labelled(classes: int) -> Schema:
    rows = classes * 8
    frame = pd.DataFrame(
        {
            'rid': range(rows),
            'x': RNG.normal(0, 1, rows),
            'cat': [f'c{i % classes}' for i in range(rows)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Schema.from_data({'t': frame}, primary_keys={'t': 'rid'})


def test_a_label_typed_text_is_refused_with_the_reason_and_the_fix():
    """It named a semantic type the caller never chose, and whether it happened
    depended on how many rows were handed to `from_data`."""
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery(
            'PREDICT t.cat FOR EACH t.rid', labelled(200)
        ).materialize(indices=[1, 2], model=KumoTabular())
    message = str(raised.value)
    assert '200 distinct values' in message
    assert "schema['t']['cat'].stype = 'categorical'" in message


def test_the_fix_the_refusal_names_makes_the_query_answerable():
    schema = labelled(200)
    schema['t']['cat'].stype = 'categorical'
    request = PredictiveQuery(
        'PREDICT t.cat FOR EACH t.rid', schema
    ).materialize(indices=[1, 2], model=KumoTabular())
    assert request.predict_rows == 2


def test_a_label_under_the_threshold_is_untouched():
    request = PredictiveQuery(
        'PREDICT t.cat FOR EACH t.rid', labelled(60)
    ).materialize(indices=[1, 2], model=KumoTabular())
    assert request.predict_rows == 2


def test_a_declared_text_column_is_not_second_guessed():
    """Only an inferred `text` is explained; a caller who said `text` meant
    it."""
    schema = labelled(200)
    schema['t']['cat'].stype = 'text'
    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery('PREDICT t.cat FOR EACH t.rid', schema).materialize(
            indices=[1, 2], model=KumoTabular()
        )
    assert 'distinct values' not in str(raised.value)


def test_a_numeric_column_is_not_named_however_many_values_it_holds():
    """The guard counts string cells. Counting every cell instead named a
    numeric key as the offender, which is a column the endpoint was not
    talking about."""
    explained = RelationalAdapter().explain_error(
        refusal('categorical cardinality 120 exceeds limit 100.'),
        counted_payload(),
    )
    assert 'bid' not in str(explained)


def test_a_payload_with_nothing_over_the_limit_is_left_alone():
    error = refusal('categorical cardinality 120 exceeds limit 100000.')
    assert RelationalAdapter().explain_error(error, counted_payload()) is error


# --- a key or a feature over the limit, as the request declares it ---------

#: The service's refusal these tests explain: 120 rows a table is over it.
OVER = 'categorical cardinality 120 exceeds limit 100'
ROWS = 120
#: The key `(order_id, line_no)` folded into one column, as this client
#: folds a key of several columns: each name's UTF-8 in hexadecimal.
FOLDED = '__kumo_key_' + b'order_id'.hex() + '_' + b'line_no'.hex()


def stamp(i: int) -> str:
    """The `i`th of 120 instants, as ISO text, as a request sends a
    timestamp."""
    return f'2024-01-01T00:{i // 60:02d}:{i % 60:02d}.000000Z'


def members() -> tuple[dict, list[str], list[list]]:
    """`members`, keyed by an email: 120 keys, each joined at its own
    instant."""
    return (
        {
            'email': {'dtype': 'string', 'nullable': False},
            'joined': {'dtype': 'timestamp[us]', 'stype': 'timestamp'},
        },
        ['email'],
        [[f'm{i}@example.com', stamp(i)] for i in range(ROWS)],
    )


def visits() -> tuple[dict, list[str], list[list]]:
    """`visits`, keyed by a number, each at its own instant: 120
    instants."""
    return (
        {
            'vid': {'dtype': 'int64', 'nullable': False},
            'at': {'dtype': 'timestamp[us]', 'stype': 'timestamp'},
        },
        ['vid'],
        [[i, stamp(i)] for i in range(ROWS)],
    )


def shops() -> tuple[dict, list[str], list[list]]:
    """`shops`, keyed by a number, with 120 street addresses and two
    cities."""
    return (
        {
            'sid': {'dtype': 'int64', 'nullable': False},
            'addr': {'dtype': 'string', 'stype': 'text'},
            'city': {'dtype': 'string', 'stype': 'categorical'},
        },
        ['sid'],
        [[i, f'{i} Main St', 'PHL' if i % 2 else 'NYC'] for i in range(ROWS)],
    )


def lines() -> tuple[dict, list[str], list[list]]:
    """`lines`, keyed by `(order_id, line_no)` folded into one column:
    120 keys. `order_id` links each line to one of 60 orders."""
    return (
        {
            'order_id': {'dtype': 'string', 'stype': 'ID'},
            'line_no': {'dtype': 'int64', 'stype': 'ID'},
            FOLDED: {'dtype': 'string', 'nullable': False},
        },
        [FOLDED],
        [[f'o{i // 2}', i % 2, f'so{i // 2}\x1fi{i % 2}'] for i in range(ROWS)],
    )


def sent(**tables: tuple[dict, list[str], list[list]]) -> dict:
    """A request holding `tables` in its context: each as its schema
    declares it (each column's dtype and semantic type, and its key) and
    with its rows."""
    return {
        'task': {'entity_table_names': ['members']},
        'schema': {
            'instance_table': {
                'columns': {'instance_id': {'dtype': 'int64', 'stype': 'ID'}},
                'primary_key': 'instance_id',
            },
            'related_tables': {
                name: {
                    'columns': declared,
                    'primary_key': ['instance_id', *key],
                }
                for name, (declared, key, _) in tables.items()
            },
        },
        'context': {
            'instance_table': {'columns': ['instance_id'], 'rows': [[0]]},
            'related_tables': {
                name: {'columns': list(declared), 'rows': rows}
                for name, (declared, _, rows) in tables.items()
            },
        },
    }


def explained(payload: dict) -> str:
    """The message of `OVER` explained over `payload`."""
    error = RelationalAdapter().explain_error(refusal(OVER), payload)
    assert isinstance(error, NimRequestError)
    return error.message


def test_a_string_key_over_the_limit_is_named_as_its_table_s_key():
    """A key of strings over the limit is named as its table's key, with
    what makes a request hold fewer keys, and not as a column to leave out:
    a key cannot be left out.

    Assumptions:
    - `members` is keyed by its 120 emails; its 120 days joined are a
      timestamp, which the service does not count.
    """
    assert explained(sent(members=members())) == (
        f'{OVER}. In this request, the key of members, email, holds 120 '
        'distinct values. The request holds more than 100 distinct keys of '
        'members, and a key cannot be left out: ask for fewer entities per '
        'call (rows_per_call), fewer context examples (num_context_samples) '
        'or fewer hops (num_hops).'
    )


def test_a_timestamp_column_is_not_named_however_many_values_it_holds():
    """A timestamp travels as text, but the request declares it a
    timestamp, which the service does not count, so it is never named:
    the refusal is left as the service gave it.

    Assumptions:
    - `visits` is keyed by a number; its 120 instants are the one column
      over the limit.
    """
    error = refusal(OVER)

    said = RelationalAdapter().explain_error(error, sent(visits=visits()))

    assert said is error


def test_a_string_feature_over_the_limit_is_named_with_the_way_to_leave_it_out():
    """A feature of strings over the limit is named as a feature, with the
    `exclude_cols_dict` that leaves it out. One under the limit is not.

    Assumptions:
    - `shops` holds 120 street addresses and two cities; its key is a
      number.
    """
    assert explained(sent(shops=shops())) == (
        f'{OVER}. In this request, the feature shops.addr holds 120 distinct '
        'values. Leave it out with materialize(..., '
        "exclude_cols_dict={'shops': ['addr']}), or replace it with "
        'something coarser.'
    )


def test_a_key_of_several_columns_is_shown_as_its_columns():
    """A key of several columns, folded into one column of strings, is
    named as its columns, never by the folded column's name. The column
    linking each line to its order is no key or feature, and is not named.

    Assumptions:
    - `lines` is keyed by `(order_id, line_no)`: 120 keys of 60 orders.
    """
    said = explained(sent(lines=lines()))

    assert 'the key of lines, (order_id, line_no), holds 120 distinct' in said
    assert '__kumo_' not in said and 'lines.order_id' not in said
    assert 'exclude_cols_dict' not in said


# --- a request refused for its size -----------------------------------------

#: The service's refusal of a body over its limit, as it words it.
TOO_LARGE = 'request body exceeds configured limit 31457280 bytes'
#: What a request the client makes for a group is called on the wire: a
#: table of values and a membership table.
GROUP_TABLES = (
    '__kumo_values_' + b'customers'.hex() + '_' + b'city'.hex(),
    '__kumo_members_'
    + '_'.join(s.hex() for s in (b'customers', b'gender', b'sales', b'id')),
)


def heavy() -> dict:
    """A request of 3 entities and 5 context examples. Over both halves,
    `order_lines` holds 120 rows, `orders` 60 and `customers` 8, and the
    group's own two tables 80."""

    def table(rows: int) -> dict:
        return {'columns': ['k'], 'rows': [[i] for i in range(rows)]}

    def half(examples: int, *rows: int) -> dict:
        names = ('customers', 'orders', 'order_lines', *GROUP_TABLES)
        return {
            'instance_table': table(examples),
            'related_tables': {
                name: table(n) for name, n in zip(names, rows, strict=True)
            },
        }

    return {
        'context': half(5, 5, 40, 90, 30, 20),
        'predict': half(3, 3, 20, 30, 20, 10),
    }


def too_large(sent: int | None = 41_836_520) -> NimRequestError:
    """The service's refusal of a body of `sent` bytes, as the transport
    that sent it records the size."""
    error = NimRequestError(413, code='PAYLOAD_TOO_LARGE', message=TOO_LARGE)
    error._request_bytes = sent
    return error


#: What every refusal for size advises.
SMALLER = (
    'Ask for fewer entities per call (rows_per_call), fewer context '
    'examples (num_context_samples), fewer hops (num_hops) or fewer rows '
    'per hop (num_neighbors).'
)


def test_a_request_refused_for_its_size_says_what_it_held():
    """A request refused as too large keeps the service's sentence, then
    says how large it was, its entities and context examples, its three
    largest tables, and what makes a request smaller.

    Assumptions:
    - The transport recorded the 41,836,520 bytes it sent.
    - The tables a group's request is given go by `the group's own
      tables`, never by their internal names.
    """
    explained = RelationalAdapter().explain_error(too_large(), heavy())

    assert isinstance(explained, NimRequestError)
    assert explained.message == (
        f'{TOO_LARGE}. This request was 41.8 MB. It held 3 entities and 5 '
        'context examples. Its largest tables were order_lines (120 rows), '
        "the group's own tables (80 rows) and orders (60 rows). " + SMALLER
    )
    assert str(explained).startswith(f'[413 PAYLOAD_TOO_LARGE] {TOO_LARGE}.')
    assert '__kumo_' not in explained.message


def test_a_size_no_transport_recorded_is_not_said():
    """Where the transport did not record the bytes it sent, the request's
    size is left out, and the rest is said.

    Assumptions:
    - The same request as `test_a_request_refused_for_its_size_says_what_it_held`.
    """
    explained = RelationalAdapter().explain_error(too_large(None), heavy())

    assert isinstance(explained, NimRequestError)
    assert explained.message.startswith(
        f'{TOO_LARGE}. It held 3 entities and 5 context examples.'
    )
    assert 'MB' not in explained.message


def test_a_refusal_of_another_kind_is_left_as_the_service_gave_it():
    """A refusal that is not of the request's size is left alone, however
    large the request.

    Assumptions:
    - The same request as `test_a_request_refused_for_its_size_says_what_it_held`.
    """
    error = refusal('Unexpected server error.', status=500)

    assert RelationalAdapter().explain_error(error, heavy()) is error


def test_the_size_said_is_that_of_the_body_sent(requests_mock):
    """Over HTTP, the size said is that of the body the client sent.

    Assumptions:
    - The endpoint refuses every call with a 413 and the service's words.
    """
    from sdm_client import SDMClient

    requests_mock.post(
        'http://localhost/v1/predictions',
        status_code=413,
        json={'code': 'PAYLOAD_TOO_LARGE', 'detail': TOO_LARGE},
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        request = gather(graph())
    with SDMClient('http://localhost', max_retries=0) as client:
        with pytest.raises(NimRequestError) as refused:
            client.predict(request, model=KumoRelational())

    sent = len(requests_mock.last_request.body)
    assert refused.value.message.startswith(
        f'{TOO_LARGE}. This request was {sent / 1_000_000:.1f} MB. It held '
        '2 entities and '
    )
    assert refused.value.message.endswith(SMALLER)


# --- an override is held to the limits the query was -----------------------


def ranked(**options):
    users = pd.DataFrame({'uid': range(40), 'value': range(40)})
    items = pd.DataFrame({'iid': range(30), 'price': range(30)})
    events = pd.DataFrame(
        {
            'eid': range(1200),
            'uid': [i % 40 for i in range(1200)],
            'iid': [i % 30 for i in range(1200)],
            'ts': pd.date_range('2023-01-01', periods=1200, freq='h'),
        }
    )
    schema = Schema.from_data(
        {'users': users, 'items': items, 'events': events},
        primary_keys={'users': 'uid', 'items': 'iid', 'events': 'eid'},
        time_columns={'events': 'ts'},
        relationships=[
            Relationship('events', 'uid', 'users', 'uid'),
            Relationship('events', 'iid', 'items', 'iid'),
        ],
    )
    return PredictiveQuery(
        'PREDICT LIST_DISTINCT(events.iid, 0, 30, days) RANK TOP 7 '
        'FOR EACH users.uid',
        schema,
    ).materialize(
        indices=[1],
        candidates=list(range(8)),
        num_context_samples=20,
        **options,
    )


@pytest.mark.parametrize('given', [0, -1, 1.5, True, 'five'])
def test_a_top_k_that_is_not_a_count_is_refused(given):
    with pytest.raises(StructuredDataError) as raised:
        ranked(top_k=given)
    assert 'top_k' in str(raised.value)


@pytest.mark.parametrize('given', [1, 5, 20, 21, 999])
def test_a_top_k_over_named_candidates_is_used(given):
    assert ranked(top_k=given)._decomposition.top == given


def test_no_override_leaves_the_query_s_own():
    assert ranked()._decomposition.top == 7


@pytest.mark.parametrize(
    'given',
    [
        ['events'],
        'events',
        {'events': 'secret'},
        {'events': 3},
        [],
        '',
        False,
        0,
    ],
    ids=[
        'list',
        'string',
        'string value',
        'number value',
        'empty list',
        'empty string',
        'false',
        'zero',
    ],
)
def test_an_exclusion_that_is_not_a_mapping_of_names_is_refused(given):
    """It reached the engine and raised `AttributeError` from inside the guard
    that turns engine failures into client errors, so a bad argument came back
    as an internal failure."""
    with pytest.raises(StructuredDataError) as raised:
        gather(graph(), exclude_cols_dict=given)
    assert raised.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('given', [None, {}])
def test_nothing_to_exclude_is_allowed(given):
    request = PredictiveQuery(
        'PREDICT users.seg FOR EACH users.uid', graph()
    ).materialize(
        indices=[1, 2],
        model=KumoRelational(),
        exclude_cols_dict=given,
    )
    assert 'seg' not in wire_columns(request, 'users')
    assert 'secret' in wire_columns(request, 'events')


def test_the_refusal_names_a_target_and_not_the_first_text_column():
    """A schema with a free-text feature and a many-class label has two text
    columns, and naming the wrong one is a remedy that changes nothing."""
    classes = 200
    rows = classes * 8
    frame = pd.DataFrame(
        {
            'rid': range(rows),
            'free_text': [f'a long note number {i}' for i in range(rows)],
            'cat': [f'c{i % classes}' for i in range(rows)],
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        schema = Schema.from_data({'t': frame}, primary_keys={'t': 'rid'})
    assert schema['t']['free_text'].stype == 'text'

    with pytest.raises(StructuredDataError) as raised:
        PredictiveQuery('PREDICT t.cat FOR EACH t.rid', schema).materialize(
            indices=[1, 2], model=KumoTabular()
        )
    message = str(raised.value)
    assert "schema['t']['cat'].stype = 'categorical'" in message
    assert 'free_text' not in message
