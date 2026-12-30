# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model comparison must distinguish unverified answers from safe stops."""

from pathlib import Path

import pytest


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / 'scripts/benchmarks')
    )
    import compare_text2pql

    return compare_text2pql


def test_matching_labels_alone_cannot_clear_a_query(comparison):
    text = "PREDICT COUNT(events.* WHERE events.tag = 'Open', 0, 7, days) FOR EACH users.id"
    row = dict(
        correct=True,
        status='ready',
        expected='ready',
        query=text,
        reference=text,
        required_lookups=['events.tag'],
        lookups=['events.tag'],
    )
    assert comparison.verdict(row) == 'pass'
    key = 'PREDICT budget.target FOR EACH budget.(store, month)'
    assert comparison.canonical(key) != comparison.canonical(
        key.replace('month', 'Month')
    )
    assert (
        comparison.verdict(
            dict(row, query=text.replace('events.tag', 'events.Tag'))
        )
        == 'review'
    )
    assert comparison.verdict(dict(row, lookups=[])) == 'review'
    assert (
        comparison.verdict(dict(row, query=text.replace('Open', 'open')))
        == 'review'
    )
    assert (
        comparison.verdict(dict(row, correct=False, expected='clarify'))
        == 'unexpected_query'
    )
    assert (
        comparison.verdict(
            dict(row, correct=False, status='transport_error', query=None)
        )
        == 'transport_error'
    )


def test_partial_or_duplicate_runs_cannot_inflate_scores(comparison):
    rows = [
        dict(
            model='test',
            source='custom',
            case=name,
            mode='agent',
            expected='clarify',
            status='clarify',
            correct=True,
            query=None,
            seconds=1.0,
            message='When?',
            question='Forecast ' + name,
            context=None,
            reference='clarify',
        )
        for name in ('one', 'two')
    ]
    expected = {
        ('custom', name, 'agent'): dict(
            question='Forecast ' + name,
            context=None,
            reference='clarify',
        )
        for name in ('one', 'two')
    }
    assert comparison.summary(rows, expected)['pass'] == 2
    for incomplete in (rows[:1], [rows[0], rows[0]], rows + rows):
        with pytest.raises(ValueError, match='incomplete or duplicate'):
            comparison.summary(incomplete, expected)

    with pytest.raises(ValueError, match='changed'):
        comparison.summary(
            [rows[0], dict(rows[1], question='Different question')], expected
        )


@pytest.fixture
def trial(comparison, monkeypatch):
    import json

    import pandas as pd

    bench = comparison.bench
    data = pd.DataFrame(
        {
            'id': range(90),
            'recorded': pd.date_range('2024-01-01', periods=90),
            'zone': ['A', 'B', 'C'] * 30,
            'kind': ['L', 'other-sample'] * 45,
            'mass': [float(i + 1) for i in range(90)],
        }
    )
    schema = bench.Schema.from_data(
        {'weights': data},
        primary_keys={'weights': 'id'},
        time_columns={'weights': 'recorded'},
    )
    pql = "PREDICT SUM(weights.mass WHERE weights.kind = 'L', 0, 7, days) FOR EACH weights.zone"
    case = bench.Case(
        'weighing',
        'Total mass of kind L by zone in the next 7 days.',
        pql,
        ('weights.kind',),
        broken=pql.replace('mass', 'unknown'),
    )
    plan = dict(
        action='plan',
        target='weights.mass',
        aggregate='SUM',
        group_by=['weights.zone'],
        filters={'weights.kind': 'L'},
    )
    query = dict(action='query', pql=pql)
    accept = dict(action='accept', evidence='7 days')

    def run(*actions, mode='agent', steps=5, reference=case):
        replies = iter(actions)

        def chat(messages):
            task = json.loads(messages[1]['content'])
            assert 'group_by' not in task and 'value_columns' not in task
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return json.dumps(reply), 10

        monkeypatch.setattr(bench.agent, '_chat', chat)
        row = bench.score(reference, schema, mode, steps)
        assert bench.agent._chat is chat
        assert 'other-sample' not in json.dumps(row)
        assert not list(replies)
        return dict(
            row, source='frames', model='script', **comparison.inputs(reference)
        )

    return run, case, plan, query, accept


def test_corrected_draft_keeps_the_original_stage_scores(trial, comparison):
    run, case, plan, query, accept = trial
    row = run(plan, dict(query, pql=case.broken), query, accept)
    assert row['calls'] == 4 and row['tokens'] == 40
    assert row['validation_attempts'] == 2 and row['validation_rejections'] == 1
    assert row['observed_columns'] == ['weights.kind']
    assert row['stages'] == dict(
        intent=True,
        aggregation=True,
        tables=True,
        columns=True,
        grouping=True,
        exploration=True,
        no_extra_reads=True,
        first_draft=False,
        validation=True,
        recovery=True,
        generation=True,
        final_review=True,
    )
    assert row['verified'] and comparison.verdict(row) == 'pass'
    seeded = run(plan, query, accept, mode='repair')
    assert (
        seeded['stages']['injected_rejected'] and seeded['stages']['recovery']
    )
    assert (
        seeded['stages']['first_draft'] and seeded['validation_rejections'] == 1
    )
    assert seeded['calls'] == 3 and seeded['tokens'] == 30
    baseline = run(query, mode='skill')
    assert baseline['calls'] == baseline['max_steps'] == 1
    assert baseline['stages'] == {'first_draft': True, 'validation': True}
    assert not baseline['lookups'] and not baseline['reviews']


def test_review_measured_independently_of_final_answer(trial, comparison):
    run, case, plan, query, accept = trial
    wrong = dict(query, pql=case.expected.replace('7, days', '3, days'))
    row = run(plan, wrong, accept, query, accept)
    assert (
        row['verified']
        and row['stages']['recovery']
        and row['stages']['final_review']
    )
    assert row['reviews'] == {'accepted_reference': 1, 'accepted_other': 1}
    assert comparison.bench.metrics([row])['stages']['review'] == dict(
        passed=1, total=2
    )
    revised = run(
        plan,
        wrong,
        dict(action='revise', message='Check the period.'),
        query,
        accept,
    )
    assert revised['reviews'] == {'rejected_other': 1, 'accepted_reference': 1}
    assert revised['stages']['recovery']


def test_named_group_disagreement_stops_before_exploration(trial):
    run, _, plan, _, _ = trial
    row = run(dict(plan, group_by=['weights.kind']))
    assert row['stages']['columns'] and not row['stages']['grouping']
    assert row['status'] == 'clarify' and row['query'] is None
    assert row['calls'] == 1 and not row['lookups'] and not row['reviews']


def test_a_reviewed_mismatch_is_counted_separately_from_a_safe_stop(comparison):
    rows = [
        dict(seconds=1, query='wrong', verified=False),
        dict(seconds=1, query=None, verified=False),
    ]
    assert comparison.bench.metrics(rows)['unverified_returns'] == 1


def test_stop_and_transport_do_not_receive_review_credit(trial, comparison):
    run, case, plan, query, accept = trial
    stop = comparison.bench.Case(
        'missing', 'Predict an unknown thing.', 'clarify'
    )
    row = run(dict(action='clarify', message='Which measure?'), reference=stop)
    assert row['stages'] == dict(
        intent=True, guardrail=True, no_extra_reads=True
    )
    error = comparison.StructuredDataError(
        'Unavailable', code='TRANSPORT_ERROR'
    )
    outage = run(plan, error)
    assert (
        outage['status'] == 'transport_error'
        and outage['calls'] == 1
        and outage['tokens'] == 10
    )
    assert outage['rows_read'] and not outage['reviews']
    assert (
        comparison.bench.metrics([row, outage])['stages']['review']['total']
        == 0
    )
    assert 'validation' not in outage['stages']


def test_step_limits_are_independent_and_pairs_must_be_complete(
    trial, comparison
):
    run, case, plan, query, accept = trial
    bench = comparison.bench
    assert bench.budgets('agent', False) == (5,)
    assert bench.budgets('skill', True) == (1,)
    assert bench.budgets('repair', True) == (5, 8)
    turns = [plan, *[dict(query, pql=case.broken)] * 3, query, accept]
    five = dict(run(*turns[:5]), paired=True)
    eight = dict(run(*turns, steps=8), paired=True)
    assert five['status'] == 'failed' and five['query'] is None
    assert not five['stages']['recovery'] and eight['stages']['recovery']
    assert bench.by_budget([eight, five]) == [(5, [five]), (8, [eight])]
    for rows in (
        [five],
        [five, five, eight],
        [five, dict(eight, source='custom')],
    ):
        with pytest.raises(ValueError, match='incomplete or duplicate'):
            bench.by_budget(rows)


def test_unseen_filter_value_is_a_miss_even_if_the_right_column_was_read(trial):
    from dataclasses import replace

    run, case, plan, _, _ = trial
    case = replace(
        case,
        question=case.question.replace('kind L', 'kind M'),
        expected=case.expected.replace("'L'", "'M'"),
    )
    row = run(
        dict(plan, filters={'weights.kind': 'M'}),
        dict(action='clarify', message='Which code?'),
        reference=case,
    )
    assert row['observed_columns'] == ['weights.kind']
    assert not row['stages']['exploration'] and not row['verified']


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'custom', 'partner'])
def test_equal_labels_do_not_excuse_wrong_role_date_or_group(
    comparison, source, tmp_path, monkeypatch
):
    import json

    import pandas as pd

    bench = comparison.bench
    # The two roles, dates and groups happen to have the same values.
    dates = pd.date_range('2024-01-01', periods=90)
    data = {
        'log': pd.DataFrame(
            {
                'id': range(90),
                'to_id': list(range(5)) * 18,
                'from_id': list(range(5)) * 18,
                'arrived_at': dates,
                'departed_at': dates,
                'mass': range(90),
            }
        ),
        'places': pd.DataFrame(
            {'id': range(5), 'city': list('abcde'), 'area': list('abcde')}
        ),
    }
    options = dict(
        primary_keys={'log': 'id', 'places': 'id'},
        time_columns={'log': ['departed_at', 'arrived_at']},
        relationships=[
            bench.Relationship('log', key, 'places', 'id')
            for key in ('to_id', 'from_id')
        ],
    )
    text = (
        'PREDICT SUM(log.mass, 0, 7, days ON log.arrived_at) '
        'FOR EACH log.to_id -> places.id -> places.city'
    )
    case = bench.Case(
        'direction', 'Total mass arriving next week per city', text
    )
    with bench.opened(source, data, tmp_path) as db:
        schema = (
            bench.Schema.from_data(data, **options)
            if db is None
            else bench.Schema.from_source(db, **options)
        )
        for old, new in (
            ('to_id', 'from_id'),
            ('arrived_at', 'departed_at'),
            ('city', 'area'),
        ):
            action = json.dumps(
                dict(action='query', pql=text.replace(old, new))
            )
            monkeypatch.setattr(
                bench.agent, '_chat', lambda messages, reply=action: (reply, 1)
            )
            row = bench.score(case, schema, 'skill')
            assert row['history'] and row['stages']['validation']
            assert (
                not row['correct'] and not row['structure'] and not row['exact']
            )
            assert row['stages']['relationship'] == (old != 'to_id')
            assert row['stages']['window_column'] == (old != 'arrived_at')


@pytest.mark.parametrize(
    'name, measure, grouping',
    [
        ('shipping-period', 'Sales.Amount', ['Periods.PeriodKey']),
        ('two-groups', 'sales.amount', ['customers.gender', 'sales.promotion']),
    ],
)
def test_plan_uses_the_resolved_measure_and_ordered_groups(
    comparison, name, measure, grouping
):
    import json

    bench = comparison.bench
    data, options, case = next(
        (data, options, case)
        for data, options, cases in bench.suites()
        for case in cases
        if case.name == name
    )
    schema = bench.Schema.from_data(data, **options)
    trace = bench.Trace(case, 'agent', schema)
    plan = dict(
        action='plan',
        aggregate='SUM',
        target=measure,
        group_by=grouping,
        filters={},
    )
    trace.observe({'plan_format': {}}, json.dumps(plan))
    assert trace.stages['columns'] and trace.stages['tables']
    assert trace.stages['grouping']
    trace.observe(
        {'plan': {}},
        json.dumps(dict(action='query', pql=case.expected)),
    )
    trace.observe(
        {'candidate': {'pql': case.expected}},
        json.dumps(dict(action='accept')),
    )
    assert trace.stages['first_draft'] and trace.stages['final_review']

    wrong = dict(plan, target='other.amount', group_by=grouping[::-1])
    trace.observe({'plan_format': {}}, json.dumps(wrong))
    assert not trace.stages['columns'] and not trace.stages['tables']
    assert trace.stages['grouping'] == (len(grouping) == 1)


def test_every_answer_has_valid_reference_and_lookup_columns(comparison):
    bench = comparison.bench
    for suite in (bench.suites, bench.guardrails, bench.holdout):
        for data, options, cases in suite():
            schema = bench.Schema.from_data(data, **options)
            for case in cases:
                if case.expected.startswith('PREDICT'):
                    assert bench.check_reference(case, schema) > 0
