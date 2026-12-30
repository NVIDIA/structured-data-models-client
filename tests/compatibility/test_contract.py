# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Permanent evidence gates cannot turn missing or partial checks green."""

import copy
import json

import pytest
from compare import assess as compare_assess
from compare import difference, matrix
from shop_fixtures import load_fixture

from contract import (
    HERE,
    cells,
    digest,
    fixture_hash,
    manifest,
    records,
)


def assess(data, python, java, **kwargs):
    return compare_assess(
        data, {**python, **java}, candidate_commit='candidate', **kwargs
    )


def one():
    data = manifest()
    data['scenarios'] = [copy.deepcopy(data['scenarios'][0])]
    data['scenarios'][0]['connectors'] = ['memory']
    data['scenarios'][0]['models'] = ['relational']
    data['scenarios'][0]['comparison'] = 'exact'
    return data


def observation(case, phase='candidate', language='python'):
    fixture = load_fixture(HERE / case['fixture'])
    record = {
        'version': 1,
        'case': case['id'],
        'connector': 'memory',
        'model': 'relational',
        'language': language,
        'phase': phase,
        'status': 'passed',
        'execution': 'live',
        'fixture_hash': fixture_hash(case),
        'artifact': {
            'commit': 'candidate',
            'package_hash': 'package',
            'native_hash': 'native',
            'contract': 54,
        },
        'source_snapshot': 'snapshot',
        'reader': {
            name: {
                'schema': [[col, 'fixture-type'] for col in table['columns']],
                'data': table,
            }
            for name, table in fixture['tables'].items()
        },
        'endpoint': {
            'kind': 'live',
            'model': 'relational',
            'version': 'model-v1',
            'transport': 'nim',
        },
        'error': None,
        'semantic': {
            'schema': {'users': {}},
            'request': {},
            'results': [[1, 2.0]],
            'lifecycle': ['materialize', 'predict'],
        },
    }

    if case.get('input_mode') == 'raw-reader':
        record['semantic']['wire_calls'] = [
            {
                'operation': 'predict',
                'payload': {
                    'metadata': {'request_id': 'sdm-000000000001'},
                    'value': 1,
                },
            }
        ]
    return record


def paired(data):
    case = data['scenarios'][0]
    identity = tuple(next(cells(data)))
    return {(*identity[:3], 'python'): observation(case)}, {
        (*identity[:3], 'java'): observation(case, language='java'),
    }


def current_records(data):
    python, java = paired(data)
    return {**python, **java}


def test_missing_scope_and_local_runs_cannot_finish_the_goal():
    data = one()
    old, new = paired(data)
    assert assess(data, old, new)['goal_complete']
    selected = {next(iter(new))}
    scoped = assess(data, old, new, selected=selected)
    assert scoped['scope_complete'] and not scoped['goal_complete']
    assert not assess(data, old, {}, selected=selected)['scope_complete']
    assert not assess(data, old, new, live=False)['goal_complete']


@pytest.mark.parametrize(
    'field,value',
    [
        ('status', 'incomplete'),
        ('status', 'deferred'),
        ('fixture_hash', 'other'),
        ('source_snapshot', 'other'),
        ('execution', 'local'),
        ('endpoint', {'kind': 'stub'}),
        ('artifact', {'commit': 'candidate'}),
    ],
)
def test_incomplete_or_mismatched_evidence_never_passes(field, value):
    data = one()
    old, new = paired(data)
    next(iter(new.values()))[field] = value
    assert not assess(data, old, new)['goal_complete']


def test_refusal_requires_expected_stage_code_and_rule():
    data = one()
    case = data['scenarios'][0]
    case['expected'] = {
        'status': 'refused',
        'stage': 'materialize',
        'code': 'UNSUPPORTED_REQUEST',
        'rule': 'model',
    }
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        record.update(
            status='refused',
            error={k: case['expected'][k] for k in ('stage', 'code', 'rule')},
        )
    assert assess(data, old, new)['goal_complete']
    next(iter(new.values()))['error']['stage'] = 'predict'
    assert not assess(data, old, new)['goal_complete']


def test_numbers_preserve_identity_order_and_explicit_tolerances():
    exact = {'absolute': 0, 'relative': 0}
    assert difference([True], [1], exact)
    assert difference([2**60], [2**60 + 1], exact)
    assert difference([1, 2], [2, 1], exact)
    assert difference([1.0], [1.0001], exact)
    assert (
        difference([1.0], [1.0001], {'absolute': 0.001, 'relative': 0}) is None
    )
    assert difference([float('nan')], [float('nan')], exact)


def test_duplicate_records_fail_and_generated_matrix_is_reproducible(tmp_path):
    data = one()
    old, new = paired(data)
    path = tmp_path / 'duplicate.jsonl'
    line = json.dumps(next(iter(new.values()))) + '\n'
    path.write_text(line * 2)
    with pytest.raises(ValueError, match='duplicate'):
        records(path)
    report = assess(data, old, new)
    assert matrix(report) == matrix(copy.deepcopy(report))
    assert 'Python Relational' in matrix(report) and 'Java Tabular' in matrix(
        report
    )


def test_fixture_hash_covers_options_schema_rows_and_order():
    case = copy.deepcopy(manifest()['scenarios'][0])
    initial = fixture_hash(case)
    case['options']['random_seed'] += 1
    assert fixture_hash(case) != initial
    fixture = load_fixture(HERE / case['fixture'])
    changed = copy.deepcopy(fixture)
    changed['tables']['users']['rows'].reverse()
    assert digest(fixture) != digest(changed)


def test_python_api_mappings_exist_on_installed_public_surface():
    import sdm_client

    for case in manifest()['scenarios']:
        for reference in case['apis']['python']:
            cls, method = reference.split('.')
            if cls == 'PredictionResult' and method in {
                'items',
                'metadata',
                'explanation',
            }:
                result = sdm_client.PredictionResult(
                    model='kumo-relational', request_id='inspection', items=[]
                )
                assert hasattr(result, method), reference
            else:
                assert callable(getattr(getattr(sdm_client, cls), method)), (
                    reference
                )


def test_helper_api_registry_has_real_behavior_tests_and_declared_scope():
    from api_contracts import validate

    assert validate(manifest()) == {
        'schema-edits',
        'direct-dtypes-options',
        'readiness-discovery',
        'results-merge',
        'persistence',
        'readers',
        'provider-contract',
        'data-providers',
        'large-values',
        'public-serving-refusals',
        'result-items',
        'request-inspection',
        'sessions',
        'errors',
        'wire-vocabulary',
        'sql-helpers',
        'release-metadata',
        'relational-materialization',
        'in-process-models',
        'relbench',
        'sanitization-reports',
        'context-reports',
        'schema-notebook-display',
        'schema-visualization',
        'metadata-explanation-reports',
        'timeseries-preparation',
        'schema-refinement',
        'labels-only',
        'end-time',
        'sql-columns',
        'custom-examples',
        'connection-rebinding',
        'automatic-batch-sessions',
        'typed-inference-settings',
        'explanation-summaries',
        'text2pql',
        'gradient-explanations',
        'column-explanations',
        'window-clock',
        'path-choice',
        'static-range-labels',
        'accuracy-report',
        'query-validation',
    }


def test_candidate_commit_and_artifact_mixing_fail_closed():
    data = one()
    old, new = paired(data)
    next(iter(new.values()))['artifact']['commit'] = 'another-commit'
    with pytest.raises(ValueError, match='requested commit'):
        assess(data, old, new)


def test_model_tolerance_never_changes_input_or_reader_comparison():
    data = one()
    data['scenarios'][0]['tolerance'] = {'absolute': 0.1, 'relative': 0}
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        record['semantic']['request'] = {'feature': 1.0}
    next(iter(new.values()))['semantic']['request']['feature'] = 1.01
    assert not assess(data, old, new)['goal_complete']


def test_declared_language_difference_still_checks_exact_errors():
    data = one()
    case = data['scenarios'][0]
    case['expected'] = {
        'status': 'refused',
        'outcome': 'failed',
        'stage': 'restore',
        'code': 'TypeError',
        'rule': None,
    }
    case['expected_by_language'] = {
        'java': {
            'status': 'refused',
            'stage': 'restore',
            'code': 'UNSUPPORTED_REQUEST',
            'rule': None,
            'verdict': 'Improvement',
        }
    }
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        spec = case['expected_by_language'].get(
            record['language'], case['expected']
        )
        record.update(
            status=spec.get('outcome', 'refused'),
            error={field: spec[field] for field in ('stage', 'code', 'rule')},
        )
    assert assess(data, old, new)['goal_complete']
    next(iter(old.values()))['error']['code'] = 'ConnectionError'
    assert not assess(data, old, new)['goal_complete']


def test_connector_variant_is_explicit_and_does_not_change_other_cells():
    from contract import effective_case

    case = manifest()['scenarios'][0]
    standard = effective_case(case, 'memory')
    variant = effective_case(case, 'snowflake-semantic')
    assert 'users.VALUE' in variant['pql']
    assert 'users.value' in standard['pql']
    assert fixture_hash(standard) == fixture_hash(case)
    assert fixture_hash(variant) != fixture_hash(standard)


def test_identity_mapping_is_bijective_and_does_not_hide_feature_edge_or_order_changes():
    from identity import IdentityError, canonical

    fixture = load_fixture(HERE / 'fixtures/shop.json')

    def envelope(synthetic):
        definitions, tables = {}, {}
        for name, positions in [
            ('users', [1]),
            ('events', [1, 25]),
            ('items', [1]),
        ]:
            source = fixture['tables'][name]
            key = fixture['primary_keys'][name]
            wire_key = '__node_id' if synthetic and name != 'users' else key
            columns = [
                'instance_id',
                *[wire_key if col == key else col for col in source['columns']],
            ]
            rows = []
            for wire_id, position in enumerate(positions):
                values = dict(
                    zip(
                        source['columns'], source['rows'][position], strict=True
                    )
                )
                if synthetic and name != 'users':
                    values[key] = wire_id
                if synthetic and name == 'events':
                    values['item'] = 0
                rows.append([0, *[values[col] for col in source['columns']]])
            types = {
                col: {
                    'dtype': 'timestamp[us]'
                    if col == 'event_time'
                    else 'string'
                    if col == 'class'
                    else 'bool'
                    if col == 'flag'
                    else 'float64'
                    if col in ('value', 'feature', 'price')
                    else 'int64'
                }
                for col in columns
            }
            definitions[name] = {
                'columns': types,
                'primary_key': ['instance_id', wire_key],
            }
            tables[name] = {
                'columns': columns,
                'rows': rows,
                'format': 'arrays',
            }
        links = [
            {
                'source_table': 'events',
                'source_columns': ['id'],
                'target_table': 'users',
                'target_columns': ['id'],
            },
            {
                'source_table': 'events',
                'source_columns': ['item'],
                'target_table': 'items',
                'target_columns': ['__node_id' if synthetic else 'item'],
            },
        ]
        return [
            {
                'schema': {
                    'related_tables': definitions,
                    'relationships': links,
                },
                'context': {'related_tables': tables},
            }
        ]

    old, new = envelope(True), envelope(False)
    expected = canonical(old, fixture)
    assert canonical(new, fixture) == expected
    corrupted = copy.deepcopy(new)
    table = corrupted[0]['context']['related_tables']['events']
    table['rows'][0][table['columns'].index('item')] = 2
    with pytest.raises(IdentityError, match='edge'):
        canonical(corrupted, fixture)
    reordered = copy.deepcopy(new)
    reordered[0]['context']['related_tables']['events']['rows'].reverse()
    assert canonical(reordered, fixture) != expected
    duplicated = copy.deepcopy(old)
    duplicated[0]['context']['related_tables']['events']['rows'].append(
        old[0]['context']['related_tables']['events']['rows'][0]
    )
    with pytest.raises(IdentityError, match='bijective'):
        canonical(duplicated, fixture)

    from identity import canonical_scoring_payload

    old_score = {'predict': old[0]['context']}
    new_score = {'predict': new[0]['context']}
    assert canonical_scoring_payload(
        old_score, old[0]['schema'], fixture
    ) == canonical_scoring_payload(new_score, new[0]['schema'], fixture)
    with pytest.raises(IdentityError, match='edge'):
        canonical_scoring_payload(
            {'predict': corrupted[0]['context']}, new[0]['schema'], fixture
        )
    with pytest.raises(IdentityError, match='redeclares'):
        canonical_scoring_payload(
            {'schema': new[0]['schema'], **new_score}, new[0]['schema'], fixture
        )


def test_manifest_rejects_nonzero_unscoped_model_tolerance(tmp_path):
    data = manifest()
    data['scenarios'][0]['tolerance']['absolute'] = 0.001
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match='prediction-column policy'):
        manifest(path)


def test_runner_accepts_only_explicit_expected_failure():
    from python_runner import expected_outcome

    case = {
        'expected': {
            'status': 'refused',
            'outcome': 'failed',
            'stage': 'restore',
            'code': 'TypeError',
            'rule': None,
        }
    }
    record = {
        'phase': 'candidate',
        'model': 'relational',
        'status': 'failed',
        'error': {'stage': 'restore', 'code': 'TypeError', 'rule': None},
    }
    assert expected_outcome(case, record)
    record['error']['stage'] = 'predict'
    assert not expected_outcome(case, record)
    record['status'] = 'passed'
    assert not expected_outcome(case, record)
    assert not expected_outcome(
        {'expected': {'status': 'supported'}},
        {'phase': 'candidate', 'model': 'relational', 'status': 'refused'},
    )


def test_zero_tolerance_never_rounds_mixed_numeric_values():
    exact = {'absolute': 0, 'relative': 0}
    assert difference(2**53 + 1, float(2**53), exact) is not None
    assert difference(1.0, 1.0000000000000002, exact) is not None
    assert difference(2, 2.0, exact) is None


def test_reader_timestamp_units_require_identical_values_and_exact_precision():
    from compare import equivalent_reader_time_units

    def reading(unit, value='2024-01-01T00:00:00.123456', zone=''):
        return {
            'schema': [['time', f'timestamp[{unit}{zone}]']],
            'data': {'columns': ['time'], 'rows': [[value]]},
        }

    old, new = reading('us'), reading('ns')
    equivalent_reader_time_units(old, new)
    assert old == new
    for new in (
        reading('ns', '2024-01-01T00:00:00.123457'),
        reading('ns', zone=', tz=UTC'),
    ):
        old = reading('us')
        equivalent_reader_time_units(old, new)
        assert old != new
    old = reading('us', '2024-01-01T00:00:00.123456789')
    new = reading('ns', '2024-01-01T00:00:00.123456789')
    equivalent_reader_time_units(old, new)
    assert old != new


def test_equal_raw_requests_do_not_need_fixture_identity_rewriting(monkeypatch):
    import compare

    data = one()
    data['scenarios'][0]['comparison'] = 'fixture-source-identity'
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        record['semantic']['request'] = {'already': 'identical'}

    def unexpected(*args):
        raise AssertionError('identical raw requests need no identity rewrite')

    monkeypatch.setattr(compare, 'canonical', unexpected)
    assert assess(data, old, new)['goal_complete']


def test_snowflake_reader_integer_encoding_requires_lossless_ordered_values():
    from compare import equivalent_snowflake_reader_integers

    def reading(dtype, values):
        return {
            'schema': [['id', dtype]],
            'data': {'columns': ['id'], 'rows': [[v] for v in values]},
        }

    for connector in ('snowflake', 'snowflake-semantic'):
        for dtype in ('int16', 'int64', 'decimal128(38, 0)'):
            old, new = (
                reading('int8', [1, None, 127]),
                reading(dtype, [1, None, 127]),
            )
            assert equivalent_snowflake_reader_integers(old, new, connector)
            assert old == new
    for dtype, before, after, connector in (
        ('decimal128(38, 0)', [1], [2], 'snowflake'),
        ('decimal128(38, 0)', [128], [128], 'snowflake'),
        ('decimal128(1, 0)', [10], [10], 'snowflake'),
        ('decimal128(38, 1)', [1], [1], 'snowflake'),
        ('decimal128(38, 0)', [1.0], [1.0], 'snowflake'),
        ('decimal128(38, 0)', [True], [True], 'snowflake'),
        ('decimal128(38, 0)', [1, None], [None, 1], 'snowflake'),
        ('decimal128(38, 0)', [1, 2], [2, 1], 'snowflake'),
        ('decimal128(38, 0)', [1], [1], 'postgres'),
    ):
        old, new = reading('int8', before), reading(dtype, after)
        assert not equivalent_snowflake_reader_integers(old, new, connector)
        assert new['schema'][0][1] == dtype


@pytest.mark.parametrize('outcome', ['passed', 'refused'])
def test_raw_reader_identity_uses_equal_observations_and_rejects_changed_rows(
    monkeypatch,
    outcome,
):
    import compare

    data = one()
    case = data['scenarios'][0]
    case['input_mode'] = 'raw-reader'
    case['comparison'] = 'fixture-source-identity'
    if outcome == 'refused':
        case['expected'] = {
            'status': 'refused',
            'stage': 'predict',
            'code': 'UNSUPPORTED_DTYPE',
            'rule': None,
        }
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        record['status'] = outcome
        if outcome == 'refused':
            record['error'] = {
                'stage': 'predict',
                'code': 'UNSUPPORTED_DTYPE',
                'rule': None,
            }
        record['reader']['users']['data']['rows'][0][2] = 0
        record['semantic']['request'] = [{'tag': record['language']}]
    captured = []

    def checked(payload, fixture):
        captured.append(copy.deepcopy(fixture))
        assert fixture['tables']['users']['rows'][0][2] == 0
        return ['proven equivalent identity']

    monkeypatch.setattr(compare, 'canonical', checked)
    before = copy.deepcopy((old, new))
    assert assess(data, old, new)['goal_complete']
    assert captured
    assert (old, new) == before
    for record in new.values():
        record['reader']['users']['data']['rows'][0][1] = 999.0
    captured.clear()
    report = assess(data, old, new)
    assert not report['goal_complete']
    assert not captured
    assert (
        next(row for row in report['cells'] if row['cell'][3] == 'java')[
            'reason'
        ]
        == 'raw reader rows differ before identity proof'
    )


def test_model_expectations_do_not_leak_across_models_or_languages():
    from contract import expectation

    supported = {'status': 'supported'}
    refused = {
        'status': 'refused',
        'stage': 'predict',
        'code': 'UNSUPPORTED_DTYPE',
        'rule': None,
    }
    improved = {
        'status': 'refused',
        'stage': 'schema',
        'code': 'UNSUPPORTED_REQUEST',
        'rule': None,
    }
    case = {
        'expected': supported,
        'expected_by_model': {'tabular': refused},
        'expected_by_language': {'java': improved},
    }
    assert expectation(case, 'relational') == supported
    assert expectation(case, 'tabular') == refused
    assert expectation(case, 'tabular', 'python') == refused
    assert expectation(case, 'tabular', 'java') == improved
    assert expectation(case, 'relational') == supported


def test_model_supported_override_and_endpoint_refusals_require_live_evidence():
    data = one()
    case = data['scenarios'][0]
    case['expected'] = {
        'status': 'refused',
        'stage': 'schema',
        'code': 'UNSUPPORTED_REQUEST',
        'rule': None,
    }
    case['expected_by_model'] = {'relational': {'status': 'supported'}}
    old, new = paired(data)
    assert assess(data, old, new)['goal_complete']
    next(iter(new.values()))['execution'] = 'local'
    assert not assess(data, old, new)['goal_complete']

    case['expected_by_model']['relational'] = {
        'status': 'refused',
        'stage': 'predict',
        'code': 'UNSUPPORTED_DTYPE',
        'rule': None,
    }
    old, new = paired(data)
    for record in [*old.values(), *new.values()]:
        record['status'] = 'refused'
        record['error'] = {
            'stage': 'predict',
            'code': 'UNSUPPORTED_DTYPE',
            'rule': None,
        }
    assert assess(data, old, new)['goal_complete']
    next(iter(new.values()))['endpoint'] = None
    assert not assess(data, old, new)['goal_complete']


def test_source_identity_conversion_proofs_are_typed_and_exact():
    from identity import same

    assert same(None, {'float': 'nan'}, 'float64')
    assert not same(None, {'float': 'inf'}, 'float64')
    assert not same(None, {'float': 'nan'}, 'string')
    assert same('9007199254740993', 9007199254740993, 'int64')
    assert not same('9007199254740992', 9007199254740993, 'int64')
    assert not same('01', 1, 'int64')
    assert not same(str(2**63), 2**63, 'int64')
    assert not same('1', 1, 'string')
    assert same(15.123456, {'decimal': '15.123456'}, 'float64')
    assert not same(15.123457, {'decimal': '15.123456'}, 'float64')
    assert not same(float('inf'), {'decimal': '1e999'}, 'float64')
    assert not same(15.123456, {'decimal': '15.123456'}, 'string')
    assert same(
        '2024-03-10T10:00:00.987654321Z',
        '2024-03-10T03:00:00.987654321-07:00',
        'timestamp[ns]',
    )
    assert not same(
        '2024-03-10T10:00:00.987654321Z',
        '2024-03-10T10:00:00.987654320Z',
        'timestamp[ns]',
    )


def test_tokenized_text_is_not_an_identity_anchor_but_stays_exact_payload_data():
    from identity import IdentityError, canonical

    fixture = {
        'primary_keys': {'users': 'id'},
        'links': [],
        'tables': {
            'users': {
                'columns': ['id', 'score', 'description'],
                'rows': [[7, 1.25, 'Original sentence.'], [8, 2.5, None]],
            }
        },
    }
    payload = [
        {
            'schema': {
                'related_tables': {
                    'users': {
                        'primary_key': ['instance_id', '__node_id'],
                        'columns': {
                            'instance_id': {'dtype': 'int64'},
                            '__node_id': {'dtype': 'int64'},
                            'score': {'dtype': 'float64'},
                            'description': {'dtype': 'stringlist'},
                        },
                    }
                }
            },
            'context': {
                'related_tables': {
                    'users': {
                        'columns': [
                            'instance_id',
                            '__node_id',
                            'score',
                            'description',
                        ],
                        'rows': [
                            [0, 0, 1.25, ['original', 'sentence']],
                            [0, 1, 2.5, []],
                        ],
                    }
                }
            },
        }
    ]
    original = canonical(payload, fixture)
    changed = copy.deepcopy(payload)
    changed[0]['context']['related_tables']['users']['rows'][0][3] = ['changed']
    assert canonical(changed, fixture) != original
    ambiguous = copy.deepcopy(fixture)
    ambiguous['tables']['users']['rows'][1][1] = 1.25
    ambiguous['tables']['users']['rows'][1][2] = 'Different text.'
    with pytest.raises(IdentityError, match='not uniquely'):
        canonical(payload, ambiguous)


def test_timestamp_source_identity_uses_only_the_declared_wire_precision():
    from identity import same

    assert same(
        '2024-03-10T10:00:00.987654Z',
        '2024-03-10T03:00:00.987654321-07:00',
        'timestamp[us]',
    )
    assert not same(
        '2024-03-10T10:00:00.987654Z',
        '2024-03-10T10:00:00.987653999Z',
        'timestamp[us]',
    )
    assert not same(
        '2024-03-10T10:00:00.987654Z',
        '2024-03-10T10:00:00.987654321Z',
        'timestamp[ns]',
    )


def test_raw_observation_equivalence_is_slot_typed_exact_and_detached():
    import copy

    from compare import difference, equivalent_raw_observations

    fixture = {
        'primary_keys': {'users': 'id'},
        'tables': {
            'users': {
                'columns': [
                    'id',
                    'number',
                    'empty',
                    'fraction',
                    'time',
                    'label',
                ],
                'types': {'time': 'timestamp[ns,America/Los_Angeles]'},
                'rows': [
                    [
                        1,
                        None,
                        None,
                        '1.123456',
                        '2024-03-10T03:00:00.987654321-07:00',
                        None,
                    ]
                ],
            }
        },
    }
    frame = {
        'columns': fixture['tables']['users']['columns'],
        'rows': [
            [
                1,
                {'float': 'nan'},
                None,
                {'decimal': '1.123456'},
                '2024-03-10T03:00:00.987654321-07:00',
                {'float': 'nan'},
            ]
        ],
    }
    old = {
        'reader': {
            'users': {
                'schema': [
                    ['id', 'int64'],
                    ['number', 'double'],
                    ['empty', 'null'],
                    ['fraction', 'decimal128(7, 6)'],
                    ['time', 'timestamp[ns, tz=America/Los_Angeles]'],
                    ['label', 'string'],
                ],
                'raw_schema': [['label', 'str']],
                'data': frame,
            }
        },
        'semantic': {
            'request': {
                'context': copy.deepcopy(frame),
                'predict': copy.deepcopy(frame),
                'target': 'value',
                'task': 'regression',
            },
            'results': [{'float': 'nan'}],
        },
    }
    new = copy.deepcopy(old)
    new['reader']['users']['schema'][2][1] = 'string'
    new['reader']['users']['schema'][3][1] = 'decimal128(20, 6)'
    for data in [
        new['reader']['users']['data'],
        *[new['semantic']['request'][x] for x in ('context', 'predict')],
    ]:
        data['rows'][0][1] = None
        data['rows'][0][5] = None
        data['rows'][0][4] = 1710064800987654321
    untouched = copy.deepcopy((old, new))
    a, b = copy.deepcopy((old, new))
    equivalent_raw_observations(a, b, fixture)
    assert difference(a, b, {'absolute': 0, 'relative': 0}) is None
    assert (old, new) == untouched
    assert a['reader']['users']['raw_schema'] == [['label', 'str']]
    assert a['semantic']['results'] == [{'float': 'nan'}]

    for mutation in (
        'nonnull',
        'tick',
        'scale',
        'precision',
        'key',
        'zone',
        'literal_nan',
        'object_dtype',
        'infinity',
    ):
        a, b = copy.deepcopy((old, new))
        declared = copy.deepcopy(fixture)
        if mutation == 'nonnull':
            declared['tables']['users']['rows'][0][1] = 2.0
        elif mutation == 'tick':
            b['reader']['users']['data']['rows'][0][4] += 1
        elif mutation == 'scale':
            b['reader']['users']['schema'][3][1] = 'decimal128(20, 5)'
        elif mutation == 'precision':
            a['reader']['users']['schema'][3][1] = 'decimal128(6, 6)'
        elif mutation == 'key':
            b['reader']['users']['data']['rows'][0][0] = 2
        elif mutation == 'zone':
            b['reader']['users']['schema'][4][1] = 'timestamp[ns, tz=Not/AZone]'
        elif mutation == 'literal_nan':
            a['reader']['users']['data']['rows'][0][5] = 'nan'
        elif mutation == 'object_dtype':
            for record in (a, b):
                record['reader']['users']['raw_schema'] = [['label', 'object']]
        else:
            a['reader']['users']['data']['rows'][0][1] = {'float': 'inf'}
        equivalent_raw_observations(a, b, declared)
        assert difference(a, b, {'absolute': 0, 'relative': 0}) is not None, (
            mutation
        )


def test_timezone_display_labels_require_exact_instants_and_keep_raw_metadata():
    from compare import equivalent_raw_observations

    fixture = {
        'primary_keys': {'users': 'id'},
        'tables': {
            'users': {
                'columns': ['id', 'time'],
                'types': {'time': 'timestamp[ns,America/Los_Angeles]'},
                'rows': [[1, '2024-03-10T03:00:00.987654321-07:00']],
            }
        },
    }
    old = {
        'reader': {
            'users': {
                'schema': [
                    ['id', 'int64'],
                    ['time', 'timestamp[ns, tz=America/Los_Angeles]'],
                ],
                'raw_schema': [['time', 'original']],
                'data': {
                    'columns': ['id', 'time'],
                    'rows': [[1, '2024-03-10T03:00:00.987654321-07:00']],
                },
            }
        }
    }
    new = copy.deepcopy(old)
    new['reader']['users']['schema'][1][1] = 'timestamp[ns, tz=Etc/UTC]'
    new['reader']['users']['data']['rows'][0][1] = 1710064800987654321
    notes = equivalent_raw_observations(old, new, fixture)
    assert old == new
    assert 'timezone display label differs; exact instants preserved' in notes
    assert old['reader']['users']['raw_schema'] == [['time', 'original']]


def test_date_inspection_and_list_null_proofs_do_not_erase_times_or_numbers():
    from compare import equivalent_raw_observations

    fixture = {
        'primary_keys': {'users': 'id'},
        'tables': {
            'users': {
                'columns': ['id', 'date', 'sequence'],
                'types': {'date': 'date32', 'sequence': 'list<float64>'},
                'rows': [[1, '1969-12-31', [3.0, None]]],
            }
        },
    }
    frame = {
        'columns': ['id', 'date', 'sequence'],
        'rows': [[1, '1969-12-31', [3.0, {'float': 'nan'}]]],
    }
    old = {
        'reader': {
            'users': {
                'schema': [
                    ['id', 'int64'],
                    ['date', 'date32[day]'],
                    ['sequence', 'list<item: double>'],
                ],
                'data': frame,
            }
        },
        'semantic': {
            'request': {
                'context': copy.deepcopy(frame),
                'predict': copy.deepcopy(frame),
                'target': 'label',
                'task': 'regression',
            }
        },
    }
    new = copy.deepcopy(old)
    new['reader']['users']['data']['rows'][0][2][1] = None
    for half in ['context', 'predict']:
        new['semantic']['request'][half]['rows'][0][1] = '1969-12-31T00:00:00'
        new['semantic']['request'][half]['rows'][0][2][1] = None
    a, b = copy.deepcopy((old, new))
    equivalent_raw_observations(a, b, fixture)
    assert a == b
    for mutation in ['hour', 'number', 'unexpected_nan']:
        a, b = copy.deepcopy((old, new))
        if mutation == 'hour':
            b['semantic']['request']['context']['rows'][0][1] = (
                '1969-12-31T12:00:00'
            )
        elif mutation == 'number':
            b['reader']['users']['data']['rows'][0][2][1] = 7.0
        else:
            a['reader']['users']['data']['rows'][0][2][0] = {'float': 'nan'}
        equivalent_raw_observations(a, b, fixture)
        assert a != b
