# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A historical input must have been available at the example's own cutoff."""

import runpy
from pathlib import Path

import pandas as pd
import pytest
from customer_journeys import SOURCES
from test_linked_dates import described
from test_per_value_entities import labels_of, related

from sdm_client import PredictiveQuery, Relationship

MARCH = pd.Timestamp('2024-03-01')
APRIL = pd.Timestamp('2024-04-01')
GRAPH = dict(
    primary_keys={'Stores': 'id', 'Sales': 'id', 'History': 'id'},
    relationships=[
        Relationship(name, 'EntityId', 'Stores', 'id')
        for name in ('Sales', 'History')
    ],
    time_columns={'Stores': None, 'Sales': 'SoldAt', 'History': 'AsOf'},
)

prepare = runpy.run_path(
    Path(__file__).resolve().parents[3] / 'examples/local/prepared_features.py'
)['prepare_features']


def inputs():
    ids = list(range(8))
    cutoffs = pd.DataFrame(
        {
            'EntityId': ids * 2,
            'AsOf': [MARCH] * 8 + [APRIL] * 8,
            'Complete': True,
            'Status': 'Open',
            'LifetimeSpend': 80,
        }
    )
    sales = pd.DataFrame(
        {
            'id': range(16),
            'EntityId': ids * 2,
            'Amount': [50] * 8 + [30] * 8,
            'SoldAt': [pd.Timestamp('2024-02-20')] * 8
            + [pd.Timestamp('2024-03-10')] * 8,
        }
    )
    return cutoffs, sales.assign(KnownAt=sales.SoldAt)


def scores():
    return pd.DataFrame(
        {
            'EntityId': range(8),
            'Score': 0.8,
            'Model': 'v1',
            'TrainingCutoff': pd.Timestamp('2024-01-01'),
            'Inputs': 'February visits v2',
            'InputsKnownAt': MARCH,
            'KnownAt': pd.Timestamp('2024-03-04'),
            'Independent': True,
        }
    )


def statuses():
    return pd.DataFrame(
        {
            'EntityId': range(1, 8),
            'Status': 'Closed',
            'ValidFrom': MARCH,
            'ValidTo': APRIL,
            'ValidToKnownAt': APRIL,
            'KnownAt': MARCH,
        }
    )


def test_totals_choose_one_source_and_preserve_unknowns():
    cutoffs, sales = inputs()
    cutoffs['Complete'] = cutoffs.EntityId.isin([0, 1, 2])
    sales = sales[sales.EntityId != 1].copy()
    sales.loc[2, 'KnownAt'] = APRIL
    sales['KnownAt'] = sales.KnownAt.dt.tz_localize('UTC').dt.tz_convert(
        'Asia/Tokyo'
    )
    reports = pd.DataFrame(
        [
            (0, 'period', 'Feb sales', MARCH, MARCH + pd.Timedelta(days=2), 50),
            (0, 'lifetime', 'Sales', APRIL, APRIL, 80),
            (3, 'lifetime', 'Sales', MARCH, MARCH, 50),
            (3, 'lifetime', 'Revised', MARCH, APRIL, 45),
            (3, 'lifetime', 'Late', MARCH - pd.Timedelta(days=1), APRIL, 20),
            (4, 'lifetime', 'Sales', MARCH, pd.NaT, 80),
            (5, 'period', 'Feb sales', MARCH, MARCH, 50),
            (6, 'lifetime', '', MARCH, MARCH, 80),
            (7, 'lifetime', 'Sales', APRIL, MARCH, 80),
        ],
        columns=['EntityId', 'Scope', 'Source', 'Through', 'KnownAt', 'Amount'],
    )
    with pytest.warns(UserWarning, match='unknown availability'):
        history, audit = prepare(
            cutoffs.iloc[::-1], sales.iloc[::-1], reports=reports.iloc[::-1]
        )
    march = history[history.AsOf == MARCH].set_index('EntityId')
    april = history[history.AsOf == APRIL].set_index('EntityId')
    assert march.Spend.loc[[0, 1, 2, 3]].tolist() == [50, 0, 0, 50]
    assert april.Spend.loc[[0, 1, 2, 3]].tolist() == [80, 0, 80, 45]
    assert march.Spend.loc[[4, 5, 6, 7]].isna().all()
    assert april.Spend.loc[[4, 5, 6, 7]].isna().all()
    assert audit.loc[history.EntityId == 3, 'SpendSource'].tolist() == [
        'Sales',
        'Revised',
    ]
    assert audit.loc[history.EntityId == 4, 'SpendSource'].isna().all()
    assert audit.loc[history.EntityId == 0, 'SpendSource'].eq('events').all()
    with pytest.raises(ValueError, match='Conflicting'):
        prepare(cutoffs, sales, reports=reports.iloc[[2, 2]])
    assert history.loc[history.EntityId == 3, 'SpendThrough'].eq(MARCH).all()
    assert not {'Status', 'LifetimeSpend', 'Complete', 'Source'} & set(history)
    assert 'KnownAt' in sales and 'LifetimeSpend' in cutoffs


def test_missing_publication_dates_do_not_substitute_today():
    cutoffs, sales = inputs()
    undated = cutoffs.assign(
        Scope='lifetime', Source='Sales', Through=MARCH, KnownAt=None, Amount=80
    )
    with pytest.warns(UserWarning, match='unknown availability'):
        history, _ = prepare(
            cutoffs.assign(Complete=False),
            sales,
            reports=undated,
            scores=scores().drop(columns='KnownAt'),
            score_model='v1',
            statuses=statuses().assign(KnownAt=None),
        )
    assert len(history) == len(cutoffs)
    assert history[['Spend', 'Score', 'Status']].isna().all().all()


def test_events_need_exact_amounts_dates_and_keys():
    cutoffs, sales = inputs()
    sales['EntityId'] += 2**53
    cutoffs['EntityId'] += 2**53
    sales.loc[1, 'Amount'] = 2**53 + 1
    sales.loc[8, 'Amount'] = -10
    history, _ = prepare(cutoffs, sales)
    assert history.Spend.iloc[[8, 9]].tolist() == [40, 2**53 + 31]
    with pytest.raises(OverflowError, match='running total'):
        prepare(cutoffs, sales.assign(Amount=2**62))
    with pytest.raises(OverflowError, match='Amount'):
        prepare(cutoffs, sales.assign(Amount=2**63))
    with pytest.raises(ValueError, match='whole units'):
        prepare(cutoffs, sales.assign(Amount=1.5))
    with pytest.raises(ValueError, match='event IDs'):
        prepare(cutoffs, sales.assign(id=1))
    with pytest.raises(ValueError, match='KnownAt'):
        prepare(cutoffs, sales.assign(KnownAt=pd.NaT))


@pytest.mark.parametrize(
    'change, reason',
    [
        ({'EntityId': None}, 'EntityId'),
        ({'AsOf': '2024-03-01'}, 'parsed dates'),
        ({'AsOf': MARCH}, 'one row'),
        ({'Complete': 'False'}, 'boolean'),
    ],
)
def test_cutoffs_require_unambiguous_history(change, reason):
    cutoffs, sales = inputs()
    with pytest.raises(ValueError, match=reason):
        prepare(cutoffs.assign(**change), sales)


def test_scores_need_task_opt_in_and_verified_inputs():
    cutoffs, sales = inputs()
    prior = scores()
    history, _ = prepare(cutoffs, sales, scores=prior)
    assert 'Score' not in history
    with pytest.raises(ValueError, match='model version'):
        prepare(cutoffs, sales, scores=prior, score_model=' ')
    prior.loc[1, 'TrainingCutoff'] = APRIL
    prior.loc[2, 'InputsKnownAt'] = APRIL
    prior.loc[3, 'Inputs'] = ' '
    prior.loc[4, 'Independent'] = False
    prior.loc[5, 'Model'] = 'another'
    prior.loc[6, 'KnownAt'] = pd.NaT
    prior.loc[7, 'TrainingCutoff'] = pd.NaT
    history, audit = prepare(cutoffs, sales, scores=prior, score_model='v1')
    selected = history.Score.notna()
    assert list(
        history.loc[selected, ['EntityId', 'AsOf', 'Score']].itertuples(
            index=False, name=None
        )
    ) == [(0, APRIL, 0.8)]
    assert audit.loc[selected, 'Inputs'].tolist() == ['February visits v2']
    assert audit.loc[selected, 'ScoreKnownAt'].tolist() == [
        pd.Timestamp('2024-03-04')
    ]
    with pytest.raises(ValueError, match='one score'):
        prepare(cutoffs, sales, scores=prior.iloc[[0, 0]], score_model='v1')
    with pytest.raises(ValueError, match='Independent'):
        prepare(
            cutoffs,
            sales,
            scores=prior.assign(Independent='False'),
            score_model='v1',
        )


def test_status_needs_both_availability_and_validity():
    cutoffs, sales = inputs()
    states = statuses()
    states.loc[0, 'KnownAt'] = APRIL
    states.loc[1, 'KnownAt'] = pd.NaT
    states.loc[2, 'ValidTo'] = pd.NaT
    states.loc[3, 'ValidFrom'] = MARCH + pd.Timedelta(seconds=1)
    states.loc[3, 'ValidTo'] = APRIL + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match='ValidToKnownAt'):
        prepare(
            cutoffs, sales, statuses=statuses().drop(columns='ValidToKnownAt')
        )
    with pytest.warns(UserWarning, match='unknown availability'):
        history, _ = prepare(cutoffs, sales, statuses=states.iloc[::-1])
    assert history.loc[history.Status.notna(), 'EntityId'].tolist() == [
        3,
        5,
        6,
        7,
        3,
        4,
    ]
    assert len(history) == len(cutoffs)
    with pytest.raises(ValueError, match='ValidTo'):
        prepare(cutoffs, sales, statuses=statuses().assign(ValidTo=MARCH))
    later = statuses().assign(ValidFrom=MARCH + pd.Timedelta(days=1))
    still_open = statuses().assign(ValidTo=pd.NaT, ValidToKnownAt=pd.NaT)
    for pair in [
        (statuses(), later),
        (still_open, still_open),
        (still_open.assign(ValidFrom=APRIL), still_open),
        (later, still_open),
    ]:
        with pytest.raises(ValueError, match='overlap'):
            prepare(cutoffs, sales, statuses=pd.concat(pair))


def test_status_does_not_reveal_an_end_before_it_is_known():
    _, sales = inputs()
    days = pd.to_datetime(['2024-02-15', '2024-03-15', '2024-04-01'])
    cutoffs = pd.DataFrame(
        {
            'EntityId': [0, 1, 2] * 3,
            'AsOf': days.repeat(3),
            'Complete': True,
        }
    )
    dates = ['ValidFrom', 'ValidTo', 'KnownAt', 'ValidToKnownAt']
    states = pd.DataFrame(
        [
            (0, 'Open', '2024-01-01', '2024-03-10', '2024-01-01', '2024-03-20'),
            (0, 'Closed', '2024-03-10', None, '2024-03-20', None),
            (1, 'Shut', '2023-12-01', '2024-01-01', '2024-03-01', '2024-03-01'),
            (1, 'Open', '2024-01-01', None, '2024-01-01', None),
            (2, 'Open', '2024-01-01', '2024-03-10', '2024-01-01', '2024-02-01'),
        ],
        columns=['EntityId', 'Status', *dates],
    )
    states[dates] = states[dates].apply(pd.to_datetime)
    history, audit = prepare(cutoffs, sales, statuses=states)
    status = history.Status.fillna('unknown').tolist()
    assert status[:3] == ['Open', 'Open', 'Open']
    assert status[3:6] == ['Open', 'Open', 'unknown']
    assert status[6:] == ['Closed', 'Open', 'unknown']
    assert audit.ValidTo.notna().tolist() == [False, False, True] + [False] * 6


def data():
    cutoffs, sales = inputs()
    future = pd.Timestamp('2024-05-10')
    cutoffs = pd.concat([cutoffs, cutoffs.iloc[:8].assign(AsOf=future)])
    sales = pd.concat(
        [
            sales,
            sales.iloc[:8].assign(
                id=range(16, 24), SoldAt=future, KnownAt=future, Amount=999
            ),
        ]
    )
    history, _ = prepare(
        cutoffs, sales, statuses=statuses(), scores=scores(), score_model='v1'
    )
    return {
        'Stores': pd.DataFrame({'id': range(8)}),
        'Sales': sales.drop(columns='KnownAt'),
        'History': history,
    }


def check_history(schema):
    request = PredictiveQuery(
        'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Stores.id', schema
    ).materialize(
        indices=list(range(8)),
        context_indices=list(range(8)),
        anchor_time=APRIL,
        context_anchor_time=MARCH,
        num_context_samples=8,
        num_neighbors=[1],
        data_coverage={'Sales': [['2024-01-01', '2024-05-01']]},
    )
    labels = labels_of(request)
    assert sorted(labels.entity) == list(range(8))
    assert labels.anchor.eq(MARCH).all() and labels.label.eq(30).all()
    assert set(related(request, 'context', 'Sales').Amount) == {50}
    assert set(related(request, 'predict', 'Sales').Amount) == {30}
    for side, date, spend in [('context', MARCH, 50), ('predict', APRIL, 80)]:
        rows = (
            related(request, side, 'History').set_index('EntityId').sort_index()
        )
        assert rows.index.tolist() == list(range(8))
        assert (
            pd.to_datetime(rows.AsOf, utc=True)
            .dt.tz_localize(None)
            .eq(date)
            .all()
        )
        assert rows.Spend.eq(spend).all()
        if side == 'context':
            assert rows.Score.isna().all()
            assert pd.isna(rows.Status.iloc[0])
            assert rows.Status.iloc[1:].eq('Closed').all()
        else:
            assert rows.Score.eq(0.8).all()
            assert rows.Status.isna().all()


@pytest.mark.parametrize('source', SOURCES)
def test_history_at_context_and_prediction_cutoffs(source, tmp_path):
    with described(source, data(), GRAPH, tmp_path) as schema:
        check_history(schema)
