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
            expected_clock=None,
            expected_via=[],
        )
        for name in ('one', 'two')
    ]
    expected = {
        ('custom', name, 'agent'): dict(
            question='Forecast ' + name,
            context=None,
            reference='clarify',
            expected_clock=None,
            expected_via=[],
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
        groups=('weights.zone',),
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


def test_role_and_clock_are_scored_independently_of_the_query_text(comparison):
    import json

    bench = comparison.bench
    text = 'PREDICT SUM(log.mass, 0, 7, days) FOR EACH places.id'
    case = bench.Case(
        'direction',
        'Total mass arriving next week per place',
        text,
        via=('log.to_id',),
        clock='log',
    )
    trace = bench.Trace(case, 'agent')
    trace.observe(
        {'plan_format': {}},
        json.dumps(
            dict(
                action='plan',
                aggregate='SUM',
                target='other.mass',
                group_by=['places.id'],
                filters={},
            )
        ),
    )
    trace.observe(
        {'plan': {}},
        json.dumps(
            dict(action='query', pql=text, via=['log.from_id'], window_on='log')
        ),
    )
    assert trace.stages['grouping'] and trace.stages['window_on']
    for stage in ('tables', 'columns', 'relationship', 'first_draft'):
        assert not trace.stages[stage]
