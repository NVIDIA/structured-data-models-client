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
