# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Callers select the labelled examples independently of the rows to score."""

import os
import warnings
from contextlib import contextmanager, nullcontext

import pandas as pd
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

from sdm_client import (
    KumoRelational,
    KumoTabular,
    PredictiveQuery,
    Relationship,
    Schema,
    SDMClient,
)
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT Customers.Segment FOR EACH Customers.CustomerKey'
SCORED = [95, 80, 12]


def customers():
    data = pd.DataFrame(
        {
            'CustomerKey': range(120),
            'Segment': ['Gold', 'Silver'] * 60,
            'Age': [20 + i % 50 for i in range(120)],
        }
    )
    data.loc[[82, 84], 'Segment'] = None
    return data


@contextmanager
def described(source, scratch, data=None):
    data = customers() if data is None else data
    connection = (
        nullcontext(PartialPartnerSource({'Customers': arrow(data)}))
        if source == 'partial'
        else opened(source, {'Customers': data}, scratch)
    )
    with connection as db:
        options = dict(
            primary_keys={'Customers': 'CustomerKey'},
            time_columns={'Customers': None},
        )
        schema = (
            Schema.from_data({'Customers': data}, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        yield schema


@pytest.mark.parametrize('source', SOURCES)
def test_context_ids_are_selected_before_sampling_and_scored_ids_are_excluded(
    source, tmp_path
):
    with described(source, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=[76, 77, 80, 82, 83],
            num_context_samples=100,
            model=KumoRelational(),
            rows_per_call=2,
        )
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert dict(
            zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
        ) == {76: 'Gold', 77: 'Silver', 83: 'Silver'}
        assert 'TARGET' not in payload['predict']['instance_table']['columns']
        for half in ('context', 'predict'):
            assert (
                'Segment'
                not in payload[half]['related_tables']['Customers']['columns']
            )
    assert request.predict_rows == len(SCORED)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('selected', [[], SCORED, [82, 84]])
def test_no_usable_selected_context_is_explained(source, selected, tmp_path):
    with (
        described(source, tmp_path) as schema,
        pytest.raises(
            StructuredDataError, match='(?i)(context|label)'
        ) as error,
    ):
        PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED, context_indices=selected, model=KumoRelational()
        )
    assert error.value.code in ('INVALID_REQUEST', 'UNSUPPORTED_REQUEST')
    assert (
        error.value.details.get('context_rows') == 0
        or error.value.details.get('reason') == 'no_label'
    ), error.value.details


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_omitting_context_selection_keeps_the_existing_default(
    source, tmp_path
):
    with described(source, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        before = query.materialize(
            indices=SCORED, model=KumoRelational(), num_context_samples=8
        )
        after = query.materialize(
            indices=SCORED,
            context_indices=None,
            model=KumoRelational(),
            num_context_samples=8,
        )
    assert before.payloads == after.payloads


@pytest.mark.parametrize('model', [None, KumoTabular()])
def test_context_selection_keeps_single_table_tabular_dispatch(model):
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        indices=SCORED,
        context_indices=[76, 77, 80, 82, 83],
        model=model,
    )
    assert not request.is_relational
    assert dict(
        zip(
            request.context.instance_table.CustomerKey,
            request.context.instance_table.Segment,
            strict=True,
        )
    ) == {76: 'Gold', 77: 'Silver', 83: 'Silver'}
    assert request.predict.instance_table.CustomerKey.tolist() == SCORED
    assert 'Segment' not in request.predict.instance_table


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_small_allowlist_is_not_lost_in_a_large_table_sample(source, tmp_path):
    data = pd.DataFrame(
        {
            'CustomerKey': range(12000),
            'Segment': ['Gold', 'Silver'] * 6000,
        }
    )
    with described(source, tmp_path, data) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[11999],
            context_indices=[11000, 11001, 11002],
            model=KumoRelational(),
            max_pq_iterations=1,
            num_context_samples=100,
            random_seed=38,
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert set(context.__kumo_entity_ref_0) == {11000, 11001, 11002}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'target',
    [
        'Customers.Segment',
        "Customers.Segment = 'Gold'",
        "NOT Customers.Segment = 'Gold'",
        "Customers.Segment = 'Gold' OR Customers.Age > 60",
    ],
)
def test_explicit_population_is_selected_after_excluding_scored_rows(
    source, target, tmp_path
):
    data = pd.DataFrame(
        {
            'CustomerKey': range(2000),
            'Segment': ['Gold', 'Silver'] * 1000,
            'Age': [20 + i % 50 for i in range(2000)],
        }
    )
    with described(source, tmp_path, data) as schema:
        query = PredictiveQuery(
            f'PREDICT {target} FOR EACH Customers.CustomerKey', schema
        )
        options = dict(
            model=KumoRelational(),
            context_indices=list(range(2000)),
            num_context_samples=1000,
            max_pq_iterations=1,
            random_seed=38,
            rows_per_call=500,
        )
        first = query.materialize(indices=[1999], **options)
        picked = frame(first.payloads[0]['context']['instance_table'])
        scored = picked.__kumo_entity_ref_0.tolist() + [1999]
        request = query.materialize(indices=scored, **options)
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert len(context) == 999
        assert set(context.__kumo_entity_ref_0) == set(range(2000)) - set(
            scored
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partner', 'partial'])
@pytest.mark.parametrize('target', ['Score', 'Group'])
@pytest.mark.parametrize('rows_per_call', [3, 2])
def test_default_static_context_preserves_the_original_seeded_prefix(
    source, target, rows_per_call, tmp_path
):
    # Independently captured from the released 2.0.0 SDK. The requested
    # prefix is selected before scored rows are removed; it is not refilled.
    expected = {
        'frames': [
            (0, 16),
            (1, 15),
            (2, 18),
            (3, 19),
            (4, 9),
            (5, 7),
            (6, 17),
            (8, 6),
            (9, 10),
            (10, 3),
            (11, 0),
        ],
        'duckdb': [
            (0, 7),
            (1, 3),
            (2, 17),
            (3, 14),
            (4, 4),
            (5, 21),
            (6, 0),
            (7, 1),
            (9, 19),
            (10, 8),
            (11, 18),
        ],
        'partner': [
            (0, 14),
            (1, 11),
            (2, 2),
            (3, 4),
            (4, 10),
            (7, 8),
            (8, 17),
            (9, 3),
            (10, 19),
            (11, 16),
        ],
    }
    anchor = pd.Timestamp('2024-06-01')
    tables = {
        'Customers': pd.DataFrame(
            {
                'CustomerKey': range(24),
                'Group': ['a', 'b', 'c'] * 8,
                'Score': [float(i * 3) for i in range(24)],
            }
        ),
        'Sales': pd.DataFrame(
            [
                (
                    i * 16 + j,
                    i,
                    float((i + 1) * ((j % 3) + 1)),
                    anchor - pd.Timedelta(days=150 - j * 10),
                )
                for i in range(24)
                for j in range(16)
            ],
            columns=['SaleKey', 'CustomerKey', 'Amount', 'SoldAt'],
        ),
    }
    connection = (
        nullcontext(
            PartialPartnerSource({n: arrow(t) for n, t in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with connection as db:
        options = dict(
            primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
            time_columns={'Sales': 'SoldAt'},
            relationships=[
                Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
            ],
        )
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            f'PREDICT Customers.{target} FOR EACH Customers.CustomerKey', schema
        ).materialize(
            model=KumoRelational(),
            indices=[23, 20, 22],
            anchor_time=anchor,
            random_seed=42,
            num_context_samples=12,
            num_neighbors=[8, 8],
            rows_per_call=rows_per_call,
        )
    expected_rows = expected['partner' if source == 'partial' else source]
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert (
            list(
                zip(
                    context.instance_id,
                    context.__kumo_entity_ref_0,
                    strict=True,
                )
            )
            == expected_rows
        )
        assert set(context.__kumo_entity_ref_0).isdisjoint({23, 20, 22})
        assert context.TARGET.tolist() == [
            tables['Customers'].loc[key, target] for _, key in expected_rows
        ]


def test_explicit_context_still_obeys_sample_cap():
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        indices=SCORED,
        context_indices=list(range(60)),
        num_context_samples=7,
        model=KumoRelational(),
    )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert len(context) == 7
    assert set(context.__kumo_entity_ref_0) <= set(range(60)) - set(SCORED)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_duplicate_context_ids_are_one_example_and_invalid_ids_are_rejected(
    source, tmp_path
):
    with described(source, tmp_path) as schema:
        query = PredictiveQuery(QUERY, schema)
        request = query.materialize(
            indices=[95],
            context_indices=[76, 76, 77, 77],
            num_context_samples=100,
            model=KumoRelational(),
        )
        context = frame(request.payloads[0]['context']['instance_table'])
        assert set(context.__kumo_entity_ref_0) == {76, 77}
        assert len(context) == 2
        for ids in ([76, 999], [76, None], [76, 77.5]):
            with pytest.raises(StructuredDataError):
                query.materialize(
                    indices=[95], context_indices=ids, model=KumoRelational()
                )


def test_tabular_supplied_rows_use_the_explicit_context_selection():
    data = customers()
    schema = Schema.from_data(
        {'Customers': data}, primary_keys={'Customers': 'CustomerKey'}
    )
    request = PredictiveQuery(QUERY, schema).materialize(
        predict=data.iloc[SCORED].drop(columns='Segment'),
        context_indices=[76, 77, 80, 82, 83],
    )
    assert not request.is_relational
    assert set(request.context.instance_table.CustomerKey) == {76, 77, 83}


@pytest.mark.parametrize('selected', [[], SCORED, [82, 84]])
def test_tabular_empty_selection_is_refused(selected):
    schema = Schema.from_data(
        {'Customers': customers()}, primary_keys={'Customers': 'CustomerKey'}
    )
    with pytest.raises(StructuredDataError) as error:
        PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=selected,
        )
    assert error.value.details.get('context_rows') == 0


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_complete_tuple_context_keys_keep_both_identity_parts(source, tmp_path):
    data = pd.DataFrame(
        {
            'StoreKey': ['a', 'a', 'b', 'b', 'c', 'c'],
            'Month': [1, 2, 1, 2, 1, 2],
            'Target': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        }
    )
    connection = (
        nullcontext(PartialPartnerSource({'Budget': arrow(data)}))
        if source == 'partial'
        else opened(source, {'Budget': data}, tmp_path)
    )
    with connection as db:
        options = dict(primary_keys={'Budget': ('StoreKey', 'Month')})
        schema = (
            Schema.from_data({'Budget': data}, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        request = PredictiveQuery(
            'PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)',
            schema,
        ).materialize(
            indices=[('a', 2), ('b', 1)],
            context_indices=[('a', 1), ('a', 2), ('b', 2), ('a', 1)],
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert sorted(context.TARGET.tolist()) == [10.0, 40.0]


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_timestamp_context_ids_use_the_same_precision_as_scoring(
    source, tmp_path
):
    data = customers()
    data['CustomerKey'] = pd.date_range(
        '2024-01-01', periods=len(data), freq='us'
    )
    with described(source, tmp_path, data) as schema:
        with pytest.raises(StructuredDataError, match='ISO'):
            PredictiveQuery(QUERY, schema).materialize(
                indices=['01/17/2024'], model=KumoRelational()
            )
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=[data.CustomerKey.iloc[80]],
            context_indices=data.CustomerKey.iloc[
                [76, 77, 80, 82, 83]
            ].tolist(),
            model=KumoRelational(),
        )
    context = frame(request.payloads[0]['context']['instance_table'])
    assert len(context) == 3
    assert sorted(context.TARGET) == ['Gold', 'Silver', 'Silver']


@pytest.mark.live_nim
@pytest.mark.skipif(
    not os.environ.get('SDM_RELATIONAL_URL'), reason='set SDM_RELATIONAL_URL'
)
@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_selected_customer_context_predicts_each_requested_id(source, tmp_path):
    with described(source, tmp_path) as schema:
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=[76, 77, 80, 82, 83],
            model=KumoRelational(),
            rows_per_call=2,
        )
    with SDMClient(
        os.environ['SDM_RELATIONAL_URL'], timeout=600, max_retries=0
    ) as client:
        result = client.predict(request, model=KumoRelational())
    assert [item.id for item in result.items] == SCORED
    for item in result.items:
        assert item.prediction in {'Gold', 'Silver'}
        assert set(item.probabilities) == {'Gold', 'Silver'}
        assert all(0 <= p <= 1 for p in item.probabilities.values())
        assert sum(item.probabilities.values()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('same_anchor', [False, True])
@pytest.mark.parametrize('rows_per_call', [1, 2])
def test_selected_temporal_context_keeps_scored_entities_past_windows(
    source, same_anchor, rows_per_call, tmp_path
):
    from customer_journeys import ANCHOR, PREDICT_AT, SUM, purchases
    from customer_journeys import described as described_purchases

    with described_purchases(source, purchases(), tmp_path) as schema:
        request = PredictiveQuery(
            SUM + 'Customers.CustomerKey', schema
        ).materialize(
            indices=[19, 20],
            context_indices=[19, 20, 21],
            model=KumoRelational(),
            anchor_time=ANCHOR if same_anchor else PREDICT_AT,
            context_anchor_time=ANCHOR,
            num_context_samples=48,
            rows_per_call=rows_per_call,
        )
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        at = pd.to_datetime(context.__kumo_anchor_time, utc=True)
        assert set(context.__kumo_entity_ref_0) == {19, 20, 21}
        assert (at <= ANCHOR.tz_localize('UTC')).all()
        if same_anchor:
            same = context[at == ANCHOR.tz_localize('UTC')]
            assert set(same.__kumo_entity_ref_0) == {21}
            past = context[at < ANCHOR.tz_localize('UTC')]
            assert {19, 20} <= set(past.__kumo_entity_ref_0)


#: The segment of the row of key 76 each source returns first, by hand.
#: Frames, DuckDB, SQLite, Postgres and the custom source give rows in the
#: order written: row 76, Gold, before row 120, Diamond. The partner
#: sources shuffle, row i to place (i * 7919) % 104729: row 120 at 7719
#: comes before row 76 at 78199.
FIRST_OF_76 = {
    'frames': 'Gold',
    'duckdb': 'Gold',
    'sqlite': 'Gold',
    'postgres': 'Gold',
    'custom': 'Gold',
    'partner': 'Diamond',
    'partial': 'Diamond',
}

#: The second row of key 76 said dropped: 120 customers and that row.
DROPPED_76 = (
    '[FRAME_SCHEMA] The graph was built without some of the rows: '
    '[Customers: 1 of 121 rows dropped (1 with a repeated primary key)]'
)


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize(
    'case', ['missing', 'null', 'duplicate_source', 'repeated_selection']
)
def test_explicit_context_ids_are_resolved_before_example_filtering(
    source, case, tmp_path
):
    """Selected context ids are read before examples are filtered. An id
    the table lacks, or no id, is refused. An id selected twice is one
    example. An id two rows hold is one example, labelled from the first
    row the source returns. On a source, the run warns that the other row
    was dropped.

    Assumptions:
    - Customer k is Gold when k is even and Silver when odd.
    - For ``duplicate_source``, a second row of key 76, Diamond, is
      written last, and the schema counts that one repeat.
    """
    data = customers()
    if case == 'duplicate_source':
        data = pd.concat(
            [data, data.iloc[[76]].assign(Segment='Diamond')], ignore_index=True
        )
    selected = {
        'missing': [80, 82, 99999, 76, 77],
        'null': [80, 82, 76, None, 77],
        'duplicate_source': [76, 77],
        'repeated_selection': [76, 76, 77],
    }[case]
    with described(source, tmp_path, data) as schema:
        query = PredictiveQuery(QUERY, schema)
        if case in ('repeated_selection', 'duplicate_source'):
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter('always')
                request = query.materialize(
                    indices=SCORED,
                    context_indices=selected,
                    model=KumoRelational(),
                )
            context = frame(request.payloads[0]['context']['instance_table'])
            got = zip(context.__kumo_entity_ref_0, context.TARGET, strict=True)
            labels = {76: 'Gold', 77: 'Silver'}
            if case == 'duplicate_source':
                labels[76] = FIRST_OF_76[source]
            assert dict(got) == labels
            if case == 'duplicate_source' and source != 'frames':
                assert DROPPED_76 in [str(w.message) for w in said]
        else:
            with pytest.raises(StructuredDataError) as caught:
                query.materialize(
                    indices=SCORED,
                    context_indices=selected,
                    model=KumoRelational(),
                )
            assert caught.value.code == 'INVALID_REQUEST'
            assert caught.value.details.get('field') == 'context_indices'
            assert caught.value.details.get('reason') == 'not_in_table'


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_explicit_temporal_context_retries_untried_earlier_anchors(
    source, tmp_path
):
    n = 1200
    tables = {
        'Users': pd.DataFrame({'UserKey': range(n), 'Value': range(n)}),
        'Events': pd.DataFrame(
            {
                'EventKey': range(n + 1),
                'UserKey': list(range(n)) + [0],
                'Amount': [13.0] * (n + 1),
                'At': pd.to_datetime(['2024-03-20'] * n + ['2024-02-01']),
            }
        ),
    }
    connection = (
        nullcontext(
            PartialPartnerSource(
                {name: arrow(data) for name, data in tables.items()}
            )
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with connection as db:
        options = dict(
            primary_keys={'Users': 'UserKey', 'Events': 'EventKey'},
            time_columns={'Events': 'At'},
            relationships=[
                Relationship('Events', 'UserKey', 'Users', 'UserKey')
            ],
        )
        schema = (
            Schema.from_data(tables, **options)
            if db is None
            else Schema.from_source(db, **options)
        )
        query = PredictiveQuery(
            'PREDICT AVG(Events.Amount, 0, 30, days) FOR EACH Users.UserKey',
            schema,
        )
        kwargs = dict(
            indices=[14],
            context_anchor_time=pd.Timestamp('2024-04-05'),
            anchor_time=pd.Timestamp('2024-06-01'),
            num_context_samples=4,
            max_pq_iterations=1,
            model=KumoRelational(),
        )
        for allowed in [None, list(range(n))]:
            request = query.materialize(context_indices=allowed, **kwargs)
            context = frame(request.payloads[0]['context']['instance_table'])
            assert len(context) == 4
            assert context.TARGET.tolist() == [13.0] * 4
            assert (
                pd.to_datetime(context.__kumo_anchor_time, utc=True)
                < pd.Timestamp('2024-04-05', tz='UTC')
            ).all()


def test_seeded_context_selection_ignores_lookup_response_order():
    from test_groups_across_tables import FullSource

    class ReversedLookup(FullSource):
        def lookup(self, request):
            rows = super().lookup(request)
            return rows.take(list(reversed(range(len(rows)))))

    data = {'Customers': customers()}
    options = dict(
        primary_keys={'Customers': 'CustomerKey'},
        time_columns={'Customers': None},
    )

    def selected(schema):
        request = PredictiveQuery(QUERY, schema).materialize(
            indices=SCORED,
            context_indices=[31, 11, 8, 27, 14, 54, 29, 37],
            num_context_samples=4,
            random_seed=1,
            model=KumoRelational(),
        )
        return request.payloads[0]['context']['instance_table']['rows']

    expected = selected(Schema.from_data(data, **options))
    assert (
        selected(Schema.from_source(ReversedLookup(data), **options))
        == expected
    )
