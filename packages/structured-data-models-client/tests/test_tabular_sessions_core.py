# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public fitted Tabular lifecycle through the explicit core session routes."""

import copy
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from sdm_connectors import read

from sdm_client import KumoTabular, Request, Schema, SDMClient
from sdm_client.errors import StructuredDataError

ROUTES = 'client.fit/tabular/frames,fitted.predict/tabular/frames'


class SessionEndpoint:
    url = 'http://localhost'
    serves_sessions = True

    def __init__(self):
        self.created = []
        self.scored = []
        self.deleted = []
        self.delete_failures = 0
        self.closed = False

    def create_session(self, payload):
        self.created.append(copy.deepcopy(payload))
        return {'session_id': f'session-{len(self.created)}'}

    def session_predict(self, session_id, payload):
        self.scored.append((session_id, copy.deepcopy(payload)))
        rows = payload['predict']['instance_table']['rows']
        return {
            'model': 'kumo-tabular',
            'id': 'session-answer',
            'predictions': [
                {'row_index': i, 'prediction': 10.0 + i}
                for i in range(len(rows))
            ],
            'metadata': {},
        }

    def delete_session(self, session_id):
        self.deleted.append(session_id)
        if self.delete_failures:
            self.delete_failures -= 1
            raise StructuredDataError('retry deletion', code='INVALID_REQUEST')

    def close(self):
        self.closed = True


def frame():
    return pd.DataFrame(
        {'id': [1, 2, 3], 'x': [1.0, 2.0, 3.0], 'y': [4.0, 5.0, 6.0]}
    )


def request(context, scores):
    schema = Schema.from_data(
        {'instance': context}, primary_keys={'instance': 'id'}
    )
    return Request(
        context, scores, target='y', task='regression', schema=schema
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('SDM_CORE_ROUTES', ROUTES)
    endpoint = SessionEndpoint()
    client = SDMClient.__new__(SDMClient)
    client._start(endpoint)
    try:
        yield client, endpoint
    finally:
        client.close()


def test_fit_two_scores_holdout_and_idempotent_close(client):
    client, endpoint = client
    context = frame()
    opening = request(context, pd.DataFrame({'id': [4], 'x': [4.5]}))
    assert opening.sanitization_report.status == 'not_applicable'
    fitted = client.fit(opening, model=KumoTabular(), holdout=[2])
    assert fitted.sanitization_report == opening.sanitization_report
    assert fitted._tabular_session is not None
    uploaded = endpoint.created[0]
    assert 'predict' not in uploaded
    table = uploaded['context']['instance_table']
    key = table['columns'].index('id')
    assert [row[key] for row in table['rows']] == [1, 3]
    for entity in (4, 5):
        answer = fitted.predict(
            request(context, pd.DataFrame({'id': [entity], 'x': [9.5]}))
        )
        assert answer.to_pandas()['prediction'].tolist() == [10.0]
    assert len(endpoint.created) == 1
    assert [sid for sid, _ in endpoint.scored] == ['session-1', 'session-1']
    assert all(
        'context' not in payload and 'schema' not in payload
        for _, payload in endpoint.scored
    )
    fitted.close()
    fitted.close()
    assert endpoint.deleted == ['session-1']


def test_empty_scoring_does_not_send_model_call(client):
    client, endpoint = client
    context = frame()
    fitted = client.fit(
        request(context, context[['id', 'x']].iloc[:1]), model=KumoTabular()
    )
    result = fitted.predict(request(context, context[['id', 'x']].iloc[:0]))
    assert result.to_pandas().empty
    assert endpoint.scored == []


def test_failed_delete_remains_retryable(client):
    client, endpoint = client
    context = frame()
    fitted = client.fit(
        request(context, pd.DataFrame({'id': [4], 'x': [4.0]})),
        model=KumoTabular(),
    )
    endpoint.delete_failures = 1
    with pytest.raises(StructuredDataError, match='retry deletion'):
        fitted.close()
    fitted.close()
    fitted.close()
    assert endpoint.deleted == ['session-1', 'session-1']


def test_client_cleanup_closes_transport_after_delete_failure(client):
    client, endpoint = client
    context = frame()
    client.fit(
        request(context, pd.DataFrame({'id': [4], 'x': [4.0]})),
        model=KumoTabular(),
    )
    endpoint.delete_failures = 1
    with pytest.raises(StructuredDataError, match='retry deletion'):
        client.close()
    assert endpoint.closed
    assert endpoint.deleted == ['session-1']


@pytest.mark.parametrize('extension', ['csv', 'parquet'])
def test_existing_file_reader_feeds_fitted_predictions(
    client, tmp_path, extension
):
    client, endpoint = client
    path = tmp_path / f'context.{extension}'
    original = frame()
    if extension == 'csv':
        original.to_csv(path, index=False)
    else:
        original.to_parquet(path, index=False)
    context = read(path)
    fitted = client.fit(
        request(context, pd.DataFrame({'id': [4], 'x': [4.0]})),
        model=KumoTabular(),
    )
    result = fitted.predict(
        request(context, pd.DataFrame({'id': [5], 'x': [5.0]}))
    )
    assert result.to_pandas()['prediction'].tolist() == [10.0]
    assert len(endpoint.created) == len(endpoint.scored) == 1


def test_fit_resolves_both_frames_and_later_scores_use_pinned_types(client):
    client, endpoint = client
    context = frame().astype({'x': 'int32'})
    first = pd.DataFrame({'id': [4], 'x': pd.Series([4.5], dtype='float64')})
    fitted = client.fit(request(context, first), model=KumoTabular())
    columns = endpoint.created[0]['schema']['instance_table']['columns']
    assert columns['x']['dtype'] == 'float64'
    later = pd.DataFrame({'id': [5], 'x': pd.Series([7], dtype='int32')})
    fitted.predict(request(context, later))
    table = endpoint.scored[-1][1]['predict']['instance_table']
    assert table['rows'][0][table['columns'].index('x')] == 7.0
    assert (
        endpoint.created[0]['schema']['instance_table']['columns']['x']['dtype']
        == 'float64'
    )


def test_incompatible_pinned_column_fails_before_scoring_call(client):
    client, endpoint = client
    context = frame()
    fitted = client.fit(
        request(context, pd.DataFrame({'id': [4], 'x': [4.0]})),
        model=KumoTabular(),
    )
    invalid = pd.DataFrame({'id': [5], 'x': ['not-a-number']})
    with pytest.raises((StructuredDataError, ValueError, TypeError)):
        fitted.predict(request(context, invalid))
    assert endpoint.scored == []


@pytest.mark.parametrize(
    ('ids', 'kept'),
    [
        (
            pd.date_range(
                '2024-11-03 08:30', periods=4, freq='h', tz='UTC'
            ).tz_convert('America/Los_Angeles'),
            [1.0, 3.0],
        ),
        (pd.to_datetime([-2, -1, 0, 1000], unit='ns'), [3.0]),
        # The first two IDs share one float64 wire value. The third does not.
        (
            list(
                map(
                    Decimal,
                    [
                        '0.12345678901234567891',
                        '0.12345678901234567892',
                        '0.12345678901234568899',
                        '0.4',
                    ],
                )
            ),
            [3.0],
        ),
        # Whole decimals beyond int64 are sent as fixed-point text.
        ([Decimal(f'1234567890123456789{i}.00') for i in range(4)], [1.0, 3.0]),
        (pd.Index([0.1, 1048576.25, 0.3, 0.4], dtype='float32'), [1.0, 3.0]),
    ],
)
def test_holdout_matches_the_encoded_tabular_key(client, ids, kept):
    client, endpoint = client
    context = frame().assign(id=ids[:3])
    opening = request(context, pd.DataFrame({'id': ids[3:], 'x': [4.0]}))
    with client.fit(opening, model=KumoTabular(), holdout=[ids[1]]):
        table = endpoint.created[0]['context']['instance_table']
        x = table['columns'].index('x')
        assert [row[x] for row in table['rows']] == kept


@pytest.mark.parametrize(
    ('ids', 'held', 'kept'),
    [
        ([0.2, float(np.float32(0.2)), 0.3], [np.float32(0.2)], [1.0, 3.0]),
        # The double is exactly 2**60. Its shortest decimal is a different integer.
        ([float(2**60), 2.0, 3.0], [2**60], [2.0, 3.0]),
        ([float(2**60), 2.0, 3.0], [1152921504606847000, 2], [1.0, 3.0]),
        ([0.2, 1.0, 3.0], [Decimal.from_float(0.2), True], [3.0]),
    ],
)
def test_holdout_matches_numeric_ids_without_rounding_neighbors(
    client, ids, held, kept
):
    client, endpoint = client
    context = frame().assign(id=ids)
    opening = request(context, pd.DataFrame({'id': [0.4], 'x': [4.0]}))
    with client.fit(opening, model=KumoTabular(), holdout=held):
        table = endpoint.created[0]['context']['instance_table']
        at = table['columns'].index('x')
        assert [row[at] for row in table['rows']] == kept


@pytest.mark.parametrize('power', [60, 64])
def test_whole_float_holds_out_the_exact_decimal_before_and_beyond_int64(
    client, power
):
    import pyarrow as pa

    client, endpoint = client
    held = float(2**power)
    ids = pd.Series(
        [Decimal.from_float(held), Decimal(str(held)), Decimal(3), Decimal(4)],
        dtype=pd.ArrowDtype(pa.decimal128(38, 0)),
    )
    context = frame().assign(id=ids[:3])
    scoring = pd.DataFrame({'id': ids[3:], 'x': [4.0]})
    with client.fit(
        request(context, scoring), model=KumoTabular(), holdout=[held]
    ):
        table = endpoint.created[0]['context']['instance_table']
        x = table['columns'].index('x')
        assert [row[x] for row in table['rows']] == [2.0, 3.0]


@pytest.mark.parametrize(
    ('ids', 'held', 'score', 'kept'),
    [
        (
            [Decimal('-0.00'), '0.00', '007'],
            Decimal('-0.00'),
            Decimal('-0.00'),
            ['0.00', '007'],
        ),
        ([Decimal('1.00'), '1', '007'], '1', '1', ['1.00', '007']),
        ([Decimal('1.00'), '1', '007'], '1.00', '1.00', ['1', '007']),
        (
            [float(2**64), str(2**64), 2],
            float(2**64),
            float(2**64),
            [str(2**64), '2'],
        ),
        ([1.0, '1', 2], 1, 1, ['1.0', '2']),
        ([1.0, '1', 2], 1.0, 1.0, ['1', '2']),
        (
            [Decimal(2**64), '007', 2],
            float(2**64),
            Decimal(2**64),
            ['007', '2'],
        ),
    ],
)
def test_mixed_text_holdout_preserves_other_ids(client, ids, held, score, kept):
    client, endpoint = client
    context = frame().assign(id=pd.Series(ids, dtype=object))
    opening = request(context, pd.DataFrame({'id': [score], 'x': [4.0]}))
    with client.fit(opening, model=KumoTabular(), holdout=[held]) as fitted:
        fitted.predict(opening)
        training = endpoint.created[0]['context']['instance_table']
        scoring = endpoint.scored[0][1]['predict']['instance_table']
        assert [
            row[training['columns'].index('id')] for row in training['rows']
        ] == kept
        assert scoring['rows'][0][scoring['columns'].index('id')] == str(score)


@pytest.mark.parametrize(
    ('ids', 'scores', 'expected', 'kept'),
    [
        ([1.0, 2.0, 3.0], [1.0, 'A7'], '1.0', ['2.0', '3.0']),
        (
            [Decimal('-0'), Decimal(2), Decimal(3)],
            [Decimal('-0'), 'A7'],
            '-0',
            ['2', '3'],
        ),
        (
            [Decimal('12345678901.5'), Decimal('12345678901.51'), Decimal(3)],
            [12345678901.5, 'A7'],
            '12345678901.5',
            ['12345678901.51', '3'],
        ),
        (
            [Decimal('0.2'), Decimal('0.20000000298023224'), Decimal(3)],
            pd.Series([np.float32(0.2)], dtype='category'),
            '0.20000000298023224',
            ['0.2', '3'],
        ),
        (
            [Decimal('0.2'), Decimal('0.199951171875'), Decimal(3)],
            [np.float16(0.2), 'A7'],
            '0.2',
            ['0.199951171875', '3'],
        ),
        (
            [0.2, float(np.float32(0.2)), Decimal('0.3')],
            [np.float32(0.2)],
            str(float(np.float32(0.2))),
            ['0.2', '0.3'],
        ),
        (
            [0.2, float(np.float32(0.2)), Decimal('0.3')],
            [np.float32(0.2), 'A7'],
            '0.2',
            [str(float(np.float32(0.2))), '0.3'],
        ),
    ],
)
def test_numeric_id_widened_to_text_is_held_by_its_transmitted_spelling(
    client, ids, scores, expected, kept
):
    client, endpoint = client
    context = frame().assign(id=ids)
    opening = request(context, pd.DataFrame({'id': scores, 'x': 4.0}))
    with client.fit(
        opening, model=KumoTabular(), holdout=[scores[0]]
    ) as fitted:
        fitted.predict(opening)
        training = endpoint.created[0]['context']['instance_table']
        scoring = endpoint.scored[0][1]['predict']['instance_table']
        assert [
            r[training['columns'].index('id')] for r in training['rows']
        ] == kept
        assert scoring['rows'][0][scoring['columns'].index('id')] == expected


def test_rounded_whole_float_prefers_matching_text_within_tenant(client):
    client, endpoint = client
    held = np.float16(65504)
    # Older NumPy writes 65500.0. Newer versions use an exponent
    # that cannot be a fixed-point cell, so only the native ID matches.
    ids = [Decimal(65504), Decimal('65500.0'), Decimal(65504)]
    context = frame().assign(id=ids, tenant=['a', 'a', 'b'])
    schema = Schema.from_data(
        {'instance': context}, primary_keys={'instance': ('id', 'tenant')}
    )
    scores = pd.DataFrame(
        {'id': [held, held, 'A7'], 'tenant': ['a', 'b', 'a'], 'x': 4.0}
    )
    opening = Request(
        context, scores, target='y', task='regression', schema=schema
    )
    with client.fit(
        opening, model=KumoTabular(), holdout=[(held, 'a'), (held, 'b')]
    ) as fitted:
        fitted.predict(opening)
        train = endpoint.created[0]['context']['instance_table']
        score = endpoint.scored[0][1]['predict']['instance_table']
        sent = score['rows'][0][score['columns'].index('id')]
        kept = '65504' if sent == '65500.0' else '65500.0'
        assert [row[train['columns'].index('id')] for row in train['rows']] == [
            kept
        ]


@pytest.mark.parametrize(
    ('ids', 'selected'),
    [
        ([Decimal('0.2'), np.float32(0.2), '007'], 0),
        ([1, '1', Decimal('1.00')], 1),
    ],
)
def test_mixed_key_types_belong_to_each_tenant(client, ids, selected):
    client, endpoint = client
    rows = frame().assign(
        id=pd.Series(ids, dtype=object), tenant=['a', 'b', 'b']
    )
    score = rows.iloc[[selected]].drop(columns='y')
    held = (ids[selected], rows.tenant.iloc[selected])
    for context in (rows, rows.iloc[::-1]):
        schema = Schema.from_data(
            {'instance': context}, primary_keys={'instance': ('id', 'tenant')}
        )
        opening = Request(
            context, score, target='y', task='regression', schema=schema
        )
        with client.fit(opening, model=KumoTabular(), holdout=[held]) as fitted:
            fitted.predict(opening)
            table = endpoint.created[-1]['context']['instance_table']
            kept = [row[table['columns'].index('x')] for row in table['rows']]
            assert kept == context.drop(index=selected).x.tolist()


@pytest.mark.parametrize(
    'tenants',
    [
        ['a', 'b', 'b', 'b'],
        pd.to_datetime([5000, 1, 10000, 2], unit='ns', origin='2024-01-01'),
        list(
            map(
                Decimal,
                [
                    '0.5',
                    '0.12345678901234567891',
                    '0.3',
                    '0.12345678901234567892',
                ],
            )
        ),
    ],
)
def test_decimal_holdout_compares_the_whole_encoded_key(client, tenants):
    client, endpoint = client
    value = 12345678901234567890
    ids = [Decimal(f'{value}.0'), Decimal(f'{value}.00'), Decimal(value + 1)]
    context = frame().assign(id=ids, tenant=tenants[:3])
    schema = Schema.from_data(
        {'instance': context}, primary_keys={'instance': ('id', 'tenant')}
    )
    scores = pd.DataFrame({'id': [ids[1]], 'tenant': tenants[3:], 'x': [4.0]})
    opening = Request(
        context, scores, target='y', task='regression', schema=schema
    )
    with client.fit(
        opening, model=KumoTabular(), holdout=[(value, tenants[3])]
    ) as fitted:
        table = endpoint.created[0]['context']['instance_table']
        at = table['columns'].index('x')
        assert [row[at] for row in table['rows']] == [1.0, 3.0]
        fitted.predict(opening)
        scored = endpoint.scored[0][1]['predict']['instance_table']
        assert scored['rows'][0][scored['columns'].index('id')] == str(ids[1])


def test_holdout_does_not_round_high_precision_entity_identity(client):
    from decimal import localcontext

    client, endpoint = client
    keys = [
        '1.12345678901234567890123456781',
        '1.12345678901234567890123456782',
    ]
    context = pd.DataFrame({'id': keys, 'x': [1.0, 2.0], 'y': [3.0, 4.0]})
    opening = request(context, pd.DataFrame({'id': ['new'], 'x': [5.0]}))
    with localcontext() as decimal_context:
        decimal_context.prec = 28
        fitted = client.fit(
            opening, model=KumoTabular(), holdout=[Decimal(keys[0])]
        )
    table = endpoint.created[0]['context']['instance_table']
    key_at = table['columns'].index('id')
    assert [row[key_at] for row in table['rows']] == keys[1:]
    fitted.close()


def test_ordinary_session_replies_are_batched(client, monkeypatch):
    from sdm_client._rust import direct

    client, _ = client
    context = frame()
    opening = request(
        context, pd.DataFrame({'id': range(100, 200), 'x': [4.5] * 100})
    )
    fitted = client.fit(opening, model=KumoTabular())
    operations = []
    original = direct._run

    def observed(op, *args, **kwargs):
        operations.append(op)
        return original(op, *args, **kwargs)

    monkeypatch.setattr(direct, '_run', observed)
    result = fitted.predict(opening)
    assert len(result) == 100
    assert operations.count('decode_direct_response') == 1
    assert operations.count('check_direct_rows') == 1
    assert 'check_direct_response_field' not in operations
    assert len(operations) < 20


@pytest.mark.parametrize('custom', [False, True])
def test_session_reply_preserves_nested_native_owners(client, custom):
    client, endpoint = client
    context = frame()
    opening = request(context, pd.DataFrame({'id': [4], 'x': [4.5]}))
    fitted = client.fit(opening, model=KumoTabular())
    nested = {'values': [1, 2]}

    class Native(dict):
        pass

    metadata = Native(nested=nested) if custom else {'nested': nested}
    endpoint.session_predict = lambda *_: {
        'id': 'reply',
        'model': 'kumo-tabular',
        'metadata': metadata,
        'predictions': [
            {'row_index': 0, 'prediction': 1.0, 'metadata': metadata}
        ],
    }
    result = fitted.predict(opening)
    assert result.metadata['nested'] is nested
    assert result.items[0].metadata['nested'] is nested


@pytest.mark.parametrize(
    'row',
    [{}, {'row_index': 'bad'}, {'row_index': 0, 'probabilities': {'x': 'bad'}}],
)
def test_session_invalid_reply_keeps_native_diagnostic(monkeypatch, row):
    outcomes = []
    for routes in ('', ROUTES):
        monkeypatch.setenv('SDM_CORE_ROUTES', routes)
        endpoint = SessionEndpoint()
        endpoint.session_predict = lambda *_: {
            'id': 'reply',
            'model': 'kumo-tabular',
            'metadata': {},
            'predictions': [row],
        }
        client = SDMClient.__new__(SDMClient)
        client._start(endpoint)
        opening = request(frame(), pd.DataFrame({'id': [4], 'x': [4.5]}))
        with client, client.fit(opening, model=KumoTabular()) as fitted:
            with pytest.raises(StructuredDataError) as caught:
                fitted.predict(opening)
            outcomes.append((type(caught.value), str(caught.value)))
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize(
    'task,value',
    [
        ('regression', '1.5'),
        ('regression', True),
        ('regression', [1, 2]),
        ('regression', {'answer': 1}),
        ('regression', 2**80),
        ('classification', str(2**63)),
    ],
)
def test_session_unbounded_native_answers_keep_old_behavior(
    monkeypatch, task, value
):
    answers = []
    for routes in ('', ROUTES):
        monkeypatch.setenv('SDM_CORE_ROUTES', routes)
        endpoint = SessionEndpoint()
        endpoint.session_predict = lambda *_: {
            'id': 'reply',
            'model': 'kumo-tabular',
            'metadata': {},
            'predictions': [{'row_index': 0, 'prediction': value}],
        }
        client = SDMClient.__new__(SDMClient)
        client._start(endpoint)
        opening = Request(
            pd.DataFrame({'x': [1, 2], 'y': [0, 1]}),
            pd.DataFrame({'x': [3]}),
            target='y',
            task=task,
        )
        with client, client.fit(opening, model=KumoTabular()) as fitted:
            answer = fitted.predict(opening).items[0].prediction
            answers.append((type(answer), answer))
    assert answers[0] == answers[1]


@pytest.mark.parametrize(
    'targets,key,expected',
    [([0.0, 1.0], '1_0', '10.0'), ([False, True], '\x1c1', 'True')],
)
def test_class_probability_spelling_retains_native_conversion(
    monkeypatch, targets, key, expected
):
    answers = []
    for routes in ('', ROUTES):
        monkeypatch.setenv('SDM_CORE_ROUTES', routes)
        endpoint = SessionEndpoint()
        endpoint.session_predict = lambda *_: {
            'id': 'reply',
            'model': 'kumo-tabular',
            'metadata': {},
            'predictions': [
                {
                    'row_index': 0,
                    'prediction': targets[1],
                    'probabilities': {key: 0.5},
                }
            ],
        }
        client = SDMClient.__new__(SDMClient)
        client._start(endpoint)
        opening = Request(
            pd.DataFrame({'x': [1, 2], 'y': targets}),
            pd.DataFrame({'x': [3]}),
            target='y',
            task='classification',
        )
        with client, client.fit(opening, model=KumoTabular()) as fitted:
            answers.append(fitted.predict(opening).items[0].probabilities)
    assert answers == [{expected: 0.5}, {expected: 0.5}]


def test_session_string_holdout_is_refused(client):
    client, endpoint = client
    with pytest.raises(StructuredDataError, match='string'):
        client.fit(
            request(frame(), frame().head(1).drop(columns='y')),
            model=KumoTabular(),
            holdout='one',
        )
    assert not endpoint.created


def test_session_unsupported_endpoint_is_explained(client, monkeypatch):
    client, endpoint = client

    def unsupported(payload):
        error = RuntimeError('not implemented')
        error.status_code = 501
        raise error

    monkeypatch.setattr(endpoint, 'create_session', unsupported)
    with pytest.raises(StructuredDataError) as refused:
        client.fit(
            request(frame(), frame().head(1).drop(columns='y')),
            model=KumoTabular(),
        )
    assert refused.value.code == 'SESSIONS_UNSUPPORTED'


def test_session_missing_identifier_is_refused(client, monkeypatch):
    client, endpoint = client
    monkeypatch.setattr(endpoint, 'create_session', lambda payload: {})
    with pytest.raises(StructuredDataError) as refused:
        client.fit(
            request(frame(), frame().head(1).drop(columns='y')),
            model=KumoTabular(),
        )
    assert refused.value.code == 'INVALID_RESPONSE'


@pytest.mark.parametrize(
    'name, value', [('active', 'false'), ('id', float(2**53))]
)
def test_fitted_session_rechecks_edited_scoring_values(client, name, value):
    client, endpoint = client
    context = frame().assign(active=[True, False, True])
    rows = request(
        context, pd.DataFrame({'id': [4.0], 'x': [4.0], 'active': [False]})
    )
    fitted = client.fit(rows, model=KumoTabular())
    rows.predict.instance_table[name] = [value]
    with pytest.raises(StructuredDataError, match=name):
        fitted.predict(rows)
    assert endpoint.scored == []


def test_fitted_session_reuses_verified_feature_types(client, monkeypatch):
    from sdm_client._rust import direct

    client, endpoint = client
    context = frame().assign(x=[1, 2, 3])
    rows = request(
        context,
        pd.DataFrame({'id': [4], 'x': pd.Series([4.5], dtype='Float64')}),
    )
    fitted = client.fit(rows, model=KumoTabular())
    checks = []
    original = direct._run

    def observe(operation, *args, **kwargs):
        if (
            operation == 'check_direct_preparation'
            and args[0].get('kind') == 'scored_column'
        ):
            checks.append(args[0]['name'])
        return original(operation, *args, **kwargs)

    monkeypatch.setattr(direct, '_run', observe)
    fitted.predict(rows)
    assert checks == []
    assert endpoint.scored[0][1]['predict']['instance_table']['rows'] == [
        [4, 4.5]
    ]
