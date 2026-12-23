# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Excluded inputs must stay out of source reads as well as model requests."""

import json
import warnings

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource
from generated_sources import InMemorySource, arrow
from test_linked_dates import described

from sdm_client import (
    KumoRelational,
    PredictiveQuery,
    Relationship,
    Schema,
    StructuredDataError,
)
from sdm_client.provider import Describe


def inputs():
    customers = pd.DataFrame(
        {
            'CustomerKey': range(101, 125),
            'Visits': range(24),
            'Email': ['private@example.test', 'other@example.test'] * 12,
            'EmailCount': [0, 1, 3] * 8,
            'Spend': [float(i * 2 + 3) for i in range(24)],
        }
    )
    credentials = pd.DataFrame(
        {
            'Key': range(201, 225),
            'CustomerKey': range(101, 125),
            'ApiToken': ['never-send', 'other-token'] * 12,
        }
    )
    return {'Customers': customers, 'Credentials': credentials}


GRAPH = dict(
    primary_keys={'Customers': 'CustomerKey', 'Credentials': 'Key'},
    relationships=[
        Relationship('Credentials', 'CustomerKey', 'Customers', 'CustomerKey')
    ],
    time_columns={'Customers': None, 'Credentials': None},
)


def score(schema):
    query = PredictiveQuery(
        'PREDICT Customers.Spend FOR EACH Customers.CustomerKey', schema
    )
    return query.materialize(
        indices=[102, 101],
        model=KumoRelational(),
        num_context_samples=6,
        random_seed=4,
    ).payloads[0]


@pytest.mark.parametrize('backend', SOURCES)
def test_exclude_secrets_and_personal_data_before_inference(backend, tmp_path):
    data = inputs()
    graph = {
        **GRAPH,
        'relationships': [
            *GRAPH['relationships'],
            Relationship('Customers', 'CustomerKey', 'Credentials', 'Key'),
        ],
    }
    with (
        warnings.catch_warnings(record=True) as notices,
        described(
            backend,
            data,
            {**graph, 'unique_columns': {'Credentials': ['Key']}},
            tmp_path,
        ) as schema,
    ):
        assert list(schema.tables) == ['Customers']
        assert not schema.relationships
        assert schema['Customers']['CustomerKey'].stype == 'ID'
        payload = score(schema)
    message = ' '.join(str(n.message) for n in notices)
    assert 'Credentials' in message and 'Email' in message
    sent = json.dumps(payload)
    assert all(
        value not in sent + message
        for value in ('never-send', 'other-token', '@example.test')
    )
    assert all(
        value not in sent for value in ('Credentials', '"Email"', 'ApiToken')
    )
    table = payload['predict']['related_tables']['Customers']
    assert 'EmailCount' in table['columns']
    assert [
        row[table['columns'].index('CustomerKey')] for row in table['rows']
    ] == [102, 101]
    assert (
        'stype'
        not in payload['schema']['related_tables']['Customers']['columns'][
            'CustomerKey'
        ]
    )
    assert 'Email' in data['Customers']


class CheckedSource(PartialPartnerSource):
    def answer(self, request, expected):
        if not isinstance(request, Describe):
            assert 'Credentials' not in repr(request)
            assert "'Email'" not in repr(request)
            assert 'Unlisted' not in repr(request)
        return super().answer(request, expected)


def test_catalog_permissions_survive_inference_and_scan_fallback():
    data = inputs()
    data['Credentials'].rename(columns={'ApiToken': 'Opaque'}, inplace=True)
    data['Customers']['Unlisted'] = ['not-for-model'] * 24
    source = CheckedSource({k: arrow(v) for k, v in data.items()})
    schema = Schema.from_source(
        source,
        **GRAPH,
        column_permissions={
            'Credentials': {'Opaque': 'secret'},
            'Customers': {'Unlisted': 'exclude'},
        },
    )
    payload = score(schema.infer_links())
    assert 'not-for-model' not in json.dumps(payload)
    assert 'scan' in source.asked and 'preview' in source.asked


def test_classified_values_and_explicit_purpose():
    data = inputs()
    data['Credentials'].rename(columns={'ApiToken': 'Blob'}, inplace=True)
    data['Credentials'].attrs['sdm_sensitivity'] = {'Blob': 'secret'}
    data['Customers'].attrs['sdm_sensitivity'] = {'Visits': 'personal'}
    schema = Schema.from_data(
        data,
        **GRAPH,
        column_permissions={
            'Customers': {'Email': {'feature': 'Predict contact preference'}}
        },
    )
    assert 'Credentials' not in schema.tables
    assert 'Visits' not in schema['Customers']
    payload = json.dumps(score(schema))
    assert (
        '@example.test' in payload
        and 'Predict contact preference' not in payload
    )


@pytest.mark.parametrize(
    'rules, reason',
    [
        ([], 'map table names'),
        ({'Customers': []}, 'map table names'),
        ({'Customers': {1: 'exclude'}}, 'names must be strings'),
        ({'Customers': {'Email': 'unrecognized'}}, 'Email'),
        ({'Customers': {'Email': {'feature': 123}}}, 'Email'),
        ({'Customers': {'Email': {'feature': '  '}}}, 'Email'),
        ({'Customers': {'Email': {'key': 'link orders'}}}, 'Email'),
    ],
)
def test_invalid_permissions_fail_before_preview(rules, reason):
    source = CheckedSource({'Customers': arrow(inputs()['Customers'])})
    with pytest.raises(StructuredDataError, match=reason):
        Schema.from_source(
            source,
            primary_keys={'Customers': 'CustomerKey'},
            column_permissions=rules,
        )
    assert 'preview' not in source.asked


@pytest.fixture
def contacts():
    customers = inputs()['Customers']
    customers['Email'] = [f'{i}@example.test' for i in range(len(customers))]
    return {'Customers': customers}


def test_personal_key_requires_key_approval(contacts):
    graph = dict(primary_keys={'Customers': 'Email'})
    with pytest.raises(StructuredDataError, match='Email.*excluded.*required'):
        Schema.from_data(contacts, **graph)
    with pytest.raises(StructuredDataError, match='Email'):
        Schema.from_data(
            contacts,
            **graph,
            column_permissions={
                'Customers': {
                    'Email': {'feature': 'Predict contact preference'}
                }
            },
        )


def test_excluded_fields_preserve_invalid_schema_diagnostics(contacts):
    with pytest.raises(StructuredDataError) as caught:
        Schema.from_data(contacts, time_columns={'Customers': {'x' * 3000: 1}})
    assert caught.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('name', ['ApiToken', 'secret'])
def test_secret_beats_permission_even_if_missing(name):
    frame = inputs()['Credentials']
    frame.rename(columns={'ApiToken': name}, inplace=True)
    frame[name] = None
    with pytest.raises(StructuredDataError, match='secret'):
        Schema.from_data(
            {'Credentials': frame},
            column_permissions={
                'Credentials': {name: {'feature': 'group customers'}}
            },
        )


def test_explicit_exclusion_handles_a_name_match_but_never_a_secret_label():
    data = inputs()
    data['Customers']['has_password'] = True
    data['Credentials'].attrs['sdm_sensitivity'] = {'ApiToken': 'secret'}
    schema = Schema.from_data(
        data,
        **GRAPH,
        column_permissions={
            'Customers': {'has_password': 'exclude'},
            'Credentials': {'ApiToken': 'exclude'},
        },
    ).infer_links()
    assert list(schema.tables) == ['Customers']
    assert 'has_password' not in schema['Customers']


def test_source_labels_apply_to_physical_tables_even_under_aliases():
    class Tagged(CheckedSource):
        def column_sensitivity(self):
            return {
                'Credentials': {'Blob': 'secret'},
                'Customers': {'Unlisted': 'personal'},
            }

    data = inputs()
    data['Credentials'].rename(columns={'ApiToken': 'Blob'}, inplace=True)
    data['Customers']['Unlisted'] = ['sensitive'] * 24
    source = Tagged({n: arrow(v) for n, v in data.items()})
    schema = Schema.from_source(
        source, {'people': 'Customers', 'other': 'Credentials'}
    )
    assert list(schema.tables) == ['people']
    assert set(schema['people'].columns) == {
        'CustomerKey',
        'Visits',
        'Spend',
        'EmailCount',
    }


def test_unapproved_catalog_key_fails_before_preview():
    import duckdb

    from sdm_client import DuckDBSource

    with duckdb.connect() as db:
        db.execute('create table users(email varchar primary key, age integer)')
        db.execute(
            "insert into users values ('a@example.test',10), ('b@example.test',20)"
        )
        source = DuckDBSource(db)
        with pytest.raises(StructuredDataError, match='email'):
            Schema.from_source(source)
        for primary in ('age', None):
            projected = Schema.from_source(
                source, primary_keys={'users': primary}
            )
            assert 'email' not in projected.infer_links()['users']
            assert projected['users'].primary_key == primary
        schema = Schema.from_source(
            source,
            column_permissions={'users': {'email': {'key': 'match signups'}}},
        )
        refined = schema.infer_links().infer_metadata()
        assert refined['users']['email'].stype == 'ID'
        assert refined._inference['input_roles']['users']['email'] == 'key'
        with pytest.raises(StructuredDataError, match='approved'):
            refined.with_sql_column('users', 'copy', '"email"')


@pytest.mark.parametrize('backend', ['frames', 'partial'])
def test_key_only_approval_cannot_turn_into_feature(
    backend, tmp_path, contacts
):
    options = dict(
        primary_keys={'Customers': 'Email'},
        column_permissions={'Customers': {'Email': {'key': 'Match contacts'}}},
    )
    with described(backend, contacts, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='Email'):
            schema.snapshot()['Customers'].primary_key = 'CustomerKey'
        assert schema['Customers']['Email'].stype == 'ID'


def test_unapproved_target_and_link_fail_closed():
    data = inputs()
    data['Customers']['Spend'] = None
    with pytest.raises(StructuredDataError, match='Email'):
        Schema.from_data(
            {'Customers': data['Customers']},
            relationships=[
                Relationship('Customers', 'Email', 'Customers', 'CustomerKey')
            ],
        )
    with pytest.raises(StructuredDataError, match='Email'):
        score_schema = Schema.from_data(
            {'Customers': data['Customers']},
            primary_keys={'Customers': 'CustomerKey'},
        )
        PredictiveQuery(
            'PREDICT Customers.Email FOR EACH Customers.CustomerKey',
            score_schema,
        ).materialize(indices=[101])


def test_approval_follows_key_edits_only_while_column_still_joins():
    data = inputs()
    people = data['Customers'].drop(columns='Email')
    orders = pd.DataFrame(
        {
            'OrderKey': range(24),
            'CustomerKey': people.CustomerKey,
            'cost': [12, 14] * 12,
        }
    )
    schema = Schema.from_data(
        {'Customers': people, 'Orders': orders},
        primary_keys={'Customers': 'CustomerKey', 'Orders': 'OrderKey'},
        relationships=[
            Relationship('Orders', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
        column_permissions={'Orders': {'CustomerKey': {'key': 'Link orders'}}},
    )
    with pytest.raises(StructuredDataError, match='CustomerKey'):
        schema.relationships.clear()


def test_direct_request_cannot_send_unreviewed_data():
    from sdm_client import Request

    data = inputs()['Customers']
    predict = data.drop(columns='Spend').iloc[:2]
    with pytest.raises(StructuredDataError, match='Email'):
        Request(data, predict, target='Spend', task='regression')
    with pytest.raises(StructuredDataError, match='predict.*secret'):
        Request(
            data.drop(columns='Email'),
            predict.rename(columns={'Email': 'ApiToken'}),
            target='Spend',
            task='regression',
        )


def test_grants_are_local_to_the_schema_and_survive_refinement():
    from sdm_client import Request

    data = inputs()
    frame = data['Customers']
    schema = Schema.from_data(
        data,
        **GRAPH,
        column_permissions={
            'Customers': {'Email': {'feature': 'Approved contact study'}}
        },
    )
    refined = schema.infer_links()
    assert '@example.test' in json.dumps(score(refined))
    request = Request(
        frame,
        frame.drop(columns='Spend').iloc[:1],
        target='Spend',
        task='regression',
        schema=refined,
        entity_table='Customers',
    )
    assert 'Email' in request.schema['Customers']
    assert 'Email' not in Schema.from_data({'Customers': frame})['Customers']


def test_calculated_columns_cannot_restore_excluded_values(tmp_path):
    data = inputs()['Customers'].rename(columns={'Email': 'Contact'})
    options = {'column_permissions': {'Customers': {'Contact': 'exclude'}}}
    with described('duckdb', {'Customers': data}, options, tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='approved'):
            schema.infer_links().with_sql_column(
                'Customers', 'copy', '"Contact"'
            )


def test_unknown_columns_and_conflicting_aliases_fail_before_preview():
    source = CheckedSource({'Customers': arrow(inputs()['Customers'])})
    single = {'left': 'Customers'}
    for tables, table, name, reason in [
        (single, 'Wrong', 'Email', 'unknown table'),
        (single, 'left', 'Missing', 'unknown column'),
        ({**single, 'right': 'Customers'}, 'left', 'Visits', 'Aliases'),
    ]:
        with pytest.raises(StructuredDataError, match=reason):
            Schema.from_source(
                source,
                tables,
                column_permissions={table: {name: 'exclude'}},
            )
    assert 'preview' not in source.asked


def test_sensitivity_labels_require_the_full_physical_name():
    class Tagged(InMemorySource):
        def column_sensitivity(self):
            return {'Users': {'Opaque': 'secret'}}

    data = arrow(pd.DataFrame({'id': [1, 2], 'Opaque': ['a', 'b']}))
    with pytest.raises(StructuredDataError, match='sensitivity'):
        Schema.from_source(
            Tagged({'public.Users': data}), {'people': 'public.Users'}
        )


def test_opaque_label_cannot_be_bypassed_by_case_on_source():
    import duckdb

    from sdm_client import DuckDBSource

    class Tagged(DuckDBSource):
        def column_sensitivity(self):
            return {'Users': {'Opaque': 'secret'}}

    with duckdb.connect() as db:
        db.execute("create table Users as select 1 id, 'blocked' as Opaque")
        with pytest.raises(StructuredDataError, match='secret|sensitivity'):
            Schema.from_source(Tagged(db), {'alias': 'users'})
