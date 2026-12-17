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
    # The route each query writes, from the entity's key to `facts`.
    route = (('p2.p2_id', 'p1.p2_id'), ('p1.p1_id', 'facts.p1_id'))
    if shape == 'bridge':
        tables['bridge'] = pd.DataFrame(
            {'bridge_id': [1, 2, 3], 'fid': [1, 1, 2], 'p2_id': [1, 1, 1]}
        )
        links = [
            Relationship('bridge', 'fid', 'facts', 'fid'),
            Relationship('bridge', 'p2_id', 'p2', 'p2_id'),
        ]
        route = (('p2.p2_id', 'bridge.p2_id'), ('bridge.fid', 'facts.fid'))
    elif shape == 'extension':
        # A card is keyed by the `p1` row it extends, so the route leaves it
        # by its key and ends in a step down into it. Card 1's row has no
        # facts; the facts' row has no card.
        tables['facts']['p1_id'] = [2, 2]
        tables['cards'] = pd.DataFrame({'p1_id': [1]})
        links = [links[0], Relationship('cards', 'p1_id', 'p1', 'p1_id')]
        entity = 'cards'
        route = (('cards.p1_id', 'p1.p1_id'), ('p1.p1_id', 'facts.p1_id'))
    elif shape == 'single':
        links = links[:1]
        entity = 'p1'
        route = None
    keys = {t: 'fid' if t == 'facts' else f'{t}_id' for t in tables}
    if shape == 'extension':
        keys['cards'] = 'p1_id'
    grown = Grown(
        topology=Topology(),
        tables=tables,
        keys=keys,
        links=links,
        times={'facts': 'at'},
        stypes={('facts', 'value'): 'numerical'},
        entity=f'{entity}.{keys[entity]}',
        entity_table=entity,
        indices=tables[entity][keys[entity]].tolist(),
        candidates=None,
        route=route,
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
    """An entity whose row reaches no fact sums to 0, and a fact whose row
    has no entity is no missing link.

    Assumptions:
    - The route's last step goes down into the entity's table.
    """
    case = fixture('extension')
    found = oracle.answer(case, context_anchor=ANCHOR)
    assert oracle.label(case, found, 1, ANCHOR) == 0.0


@pytest.mark.parametrize(
    'links,reason',
    [('none', 'missing-foreign-key'), ('two', 'ambiguous-foreign-key')],
)
def test_with_no_path_one_foreign_key_into_the_entity_key_is_needed(
    links, reason
):
    """With no path written, an aggregation has no answer where no
    foreign key of its table points at the entity's key, or two do.

    Assumptions:
    - `none`: the entity is `p2`, two links up from `facts`.
    - `two`: `facts.ship_p1_id` also points at `p1`'s key.
    """
    if links == 'none':
        case = fixture()
        case.grown.route = None
    else:
        case = fixture('single')
        case.grown.tables['facts']['ship_p1_id'] = [2, 2]
        case.grown.links.append(
            Relationship('facts', 'ship_p1_id', 'p1', 'p1_id')
        )
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == reason


def test_a_column_read_across_one_of_two_links_has_no_answer():
    """A filter on `p1`, which two links of `facts` point at, has no
    answer, though the path written follows one of them.

    Assumptions:
    - The path written is `facts.p1_id`.
    """
    case = fixture('single')
    tables = case.grown.tables
    tables['p1']['city'] = ['Paris', 'Lyon']
    tables['facts']['ship_p1_id'] = [2, 2]
    case.grown.links.append(Relationship('facts', 'ship_p1_id', 'p1', 'p1_id'))
    case.grown.route = (('p1.p1_id', 'facts.p1_id'),)
    case.question = replace(case.question, filter='linked-role')
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == 'ambiguous-foreign-key'


def test_a_column_read_across_one_of_two_links_follows_its_written_path():
    """A filter on `p1` written after `facts.p1_id` reads the city that
    link reaches: both facts of entity 1 are in Paris.

    Assumptions:
    - Both facts name `p1` row 1 (Paris) by `p1_id` and row 2 (Lyon) by
      `ship_p1_id`, inside the window.
    """
    case = fixture('single')
    tables = case.grown.tables
    tables['p1']['city'] = ['Paris', 'Lyon']
    tables['facts']['ship_p1_id'] = [2, 2]
    case.grown.links.append(Relationship('facts', 'ship_p1_id', 'p1', 'p1_id'))
    case.grown.route = (('p1.p1_id', 'facts.p1_id'),)
    case.grown.read = (('facts.p1_id', 'p1.p1_id'),)
    case.question = replace(case.question, filter='linked-role')
    found = oracle.answer(case, context_anchor=ANCHOR)
    assert oracle.label(case, found, 1, ANCHOR) == 20.0


@pytest.mark.parametrize(
    'linked,reason',
    [(True, 'linked-target'), (False, 'missing-foreign-key')],
)
def test_a_column_read_for_each_value_has_no_answer(linked, reason):
    """A column of `d0` read for each kind of fact has no answer, though
    each fact links up to `d0`: a kind holds many facts. Refused as many
    rows where facts link to `d0`, else as no foreign key.

    Assumptions:
    - The table of the kinds leads only down to the facts holding them.
    """
    case = fixture('single')
    tables = case.grown.tables
    tables['facts']['kind'] = ['a', 'a']
    tables['d0'] = pd.DataFrame({'d0_id': [1], 'city': ['Rome']})
    case.grown.keys['d0'] = 'd0_id'
    if linked:
        tables['facts']['d0_id'] = [1, 1]
        case.grown.links.append(Relationship('facts', 'd0_id', 'd0', 'd0_id'))
    case.grown.entity = 'facts.kind'
    case.grown.topology = replace(case.grown.topology, entity='value')
    case.question = replace(case.question, target='linked-static')
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == reason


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


def test_a_middle_row_dated_after_the_window_still_requires_later_links():
    """A fact in the window whose `p1` row names no `p2` has no complete
    answer, whenever that `p1` row is dated.

    Assumptions:
    - A middle table's time plays no part: `p1` is dated after the
      window, yet its missing `p2` still refuses.
    """
    case = fixture()
    case.grown.tables['p1']['at'] = ANCHOR + pd.Timedelta(days=31)
    case.grown.tables['p1'].loc[0, 'p2_id'] = 99
    case.grown.times['p1'] = 'at'
    with pytest.raises(oracle.NoAnswer) as error:
        oracle.answer(case, context_anchor=ANCHOR)
    assert error.value.reason == 'required-links'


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
