# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Literal graph controls for the independent generated-case oracle."""

from dataclasses import replace

import generated_oracle as oracle
import pandas as pd
import pytest
from generated_cases import ANCHOR, Case, Grown, Question, Topology

from sdm_client import Relationship


def fixture(shape='chain'):
    tables = {
        'facts': pd.DataFrame(
            {
                'fid': [1, 2],
                'p1_id': [1, 1],
                'value': [10.0, 10.0],
                'at': [ANCHOR + pd.Timedelta(days=15)] * 2,
            }
        ),
        'p1': pd.DataFrame({'p1_id': [1, 2], 'p2_id': [1, 2]}),
        'p2': pd.DataFrame({'p2_id': [1, 2]}),
    }
    links = [
        Relationship('facts', 'p1_id', 'p1', 'p1_id'),
        Relationship('p1', 'p2_id', 'p2', 'p2_id'),
    ]
    entity = 'p2'
    if shape == 'bridge':
        tables['bridge'] = pd.DataFrame(
            {'bridge_id': [1, 2, 3], 'fid': [1, 1, 2], 'p2_id': [1, 1, 1]}
        )
        links = [
            Relationship('bridge', 'fid', 'facts', 'fid'),
            Relationship('bridge', 'p2_id', 'p2', 'p2_id'),
        ]
    elif shape == 'shared':
        tables['cards'] = pd.DataFrame({'cards_id': [1], 'p1_id': [2]})
        links = [links[0], Relationship('cards', 'p1_id', 'p1', 'p1_id')]
        entity = 'cards'
    elif shape == 'single':
        links = links[:1]
        entity = 'p1'
    grown = Grown(
        topology=Topology(),
        tables=tables,
        keys={t: 'fid' if t == 'facts' else f'{t}_id' for t in tables},
        links=links,
        times={'facts': 'at'},
        stypes={('facts', 'value'): 'numerical'},
        entity=f'{entity}.{entity}_id',
        entity_table=entity,
        indices=tables[entity][f'{entity}_id'].tolist(),
        candidates=None,
    )
    return Case(grown, Question(), 'frames', 0)


@pytest.mark.parametrize('shape', ['chain', 'bridge'])
@pytest.mark.parametrize(
    'target,want,empty',
    [('SUM', 20.0, 0.0), ('COUNT', 2.0, 0.0), ('AVG', 10.0, None)],
)
def test_complete_paths_count_distinct_equal_valued_facts_once(
    shape, target, want, empty
):
    case = fixture(shape)
    case.question = replace(case.question, target=target)
    found = oracle.answer(case, context_anchor=ANCHOR)
    assert oracle.label(case, found, 1, ANCHOR) == want
    assert oracle.label(case, found, 2, ANCHOR) == empty


@pytest.mark.parametrize(
    'broken',
    [
        'null',
        'missing-parent',
        'missing-category',
        'missing-bridge',
        'broken-extra-bridge',
    ],
)
def test_required_links_refuse_incomplete_paths(broken):
    case = fixture('bridge' if 'bridge' in broken else 'chain')
    tables = case.grown.tables
    if broken == 'null':
        tables['facts']['p1_id'] = pd.Series([None, 1], dtype='Int64')
    elif broken == 'missing-parent':
        tables['facts'].loc[0, 'p1_id'] = 99
    elif broken == 'missing-category':
        tables['p1'].loc[0, 'p2_id'] = 99
    elif broken == 'missing-bridge':
        tables['bridge'] = tables['bridge'][tables['bridge'].fid != 2]
    else:
        # The same sale also has a good edge: set membership alone cannot
        # establish that every required link is intact.
        tables['bridge'].loc[0, 'p2_id'] = 99
    with pytest.raises(oracle.NoAnswer, match='required-links'):
        oracle.answer(case, context_anchor=ANCHOR)


def test_final_optional_child_absence_keeps_zero():
    case = fixture('shared')
    found = oracle.answer(case, context_anchor=ANCHOR)
    assert oracle.label(case, found, 1, ANCHOR) == 0.0


def test_single_hop_preserves_permissive_unlinked_rows():
    case = fixture('single')
    case.grown.tables['facts'].loc[0, 'p1_id'] = 99
    found = oracle.answer(case, context_anchor=ANCHOR)
    assert oracle.label(case, found, 1, ANCHOR) == 10.0


@pytest.mark.parametrize('days,refuses', [(0, False), (30, True), (31, False)])
def test_completeness_uses_open_lower_closed_upper_window(days, refuses):
    case = fixture()
    case.grown.tables['facts'].loc[0, ['p1_id', 'at']] = [
        99,
        ANCHOR + pd.Timedelta(days=days),
    ]
    if refuses:
        with pytest.raises(oracle.NoAnswer, match='required-links'):
            oracle.answer(case, context_anchor=ANCHOR)
    else:
        oracle.answer(case, context_anchor=ANCHOR)


def test_target_filter_does_not_waive_required_link_integrity():
    case = fixture()
    case.question = replace(case.question, filter='key')
    case.grown.tables['facts'].loc[0, 'p1_id'] = 99
    with pytest.raises(oracle.NoAnswer, match='required-links'):
        oracle.answer(case, context_anchor=ANCHOR)


def test_future_intermediate_exists_but_does_not_require_later_links():
    case = fixture()
    case.grown.tables['p1']['at'] = ANCHOR + pd.Timedelta(days=31)
    case.grown.tables['p1'].loc[0, 'p2_id'] = 99
    case.grown.times['p1'] = 'at'
    oracle.answer(case, context_anchor=ANCHOR)


def test_both_refusals_are_proved_when_no_context_and_links_are_missing():
    case = fixture()
    case.question = replace(case.question, target='AVG')
    case.grown.tables['facts']['p1_id'] = 99
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == 'required-links-or-no-context'


def test_both_refusals_are_proved_when_filters_remove_all_labels():
    case = fixture()
    case.question = replace(case.question, target='AVG', filter='key')
    case.grown.tables['facts'].loc[0, 'p1_id'] = 99
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == 'required-links-or-no-context'


def test_complete_graph_with_no_label_only_allows_no_context():
    case = fixture()
    case.question = replace(case.question, target='AVG', filter='key')
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == 'no-context'
