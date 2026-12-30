# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A complete declared tuple identifies one budget; neither part does alone."""

import pickle
from contextlib import nullcontext
from copy import deepcopy
from decimal import Decimal

import pandas as pd
import pytest
from customer_journeys import PartialPartnerSource, frame
from generated_sources import arrow, opened
from query_fixtures import budgets

from sdm_client import (
    KumoRelational,
    KumoTabular,
    PredictionResult,
    PredictiveQuery,
    RelationalTask,
    Relationship,
    Request,
    Schema,
    SDMClient,
    StructuredDataError,
)
from sdm_client._rust.providers.duckdb import DuckDBProvider

ENTITY = 'Budget.(StoreKey, Month)'
QUERY = f'PREDICT Budget.Target FOR EACH {ENTITY}'


def answer(posted, _context):
    payload = posted.json()
    assert 'client_entity_key' not in payload
    table = payload['predict']['instance_table']
    ids = [r[table['columns'].index('instance_id')] for r in table['rows']]
    return {
        'object': 'prediction.response',
        'id': 'tuple-response',
        'model': 'kumo-relational',
        'metadata': {},
        'predictions': [
            {'id': str(ids[i]), 'row_index': i, 'prediction': float(i)}
            for i in reversed(range(len(ids)))
        ],
    }


@pytest.mark.parametrize(
    'source', ['frames', 'duckdb', 'sqlite', 'postgres', 'partial']
)
def test_labels_and_scored_ids_identify_the_whole_budget(
    source, tmp_path, requests_mock
):
    data = budgets()
    tables = {'Budget': data}
    opened_db = (
        nullcontext(PartialPartnerSource({'Budget': arrow(data)}))
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with opened_db as db:
        keys = {'Budget': ('StoreKey', 'Month')}
        schema = (
            Schema.from_source(db, primary_keys=keys)
            if db is not None
            else Schema.from_data(tables, primary_keys=keys)
        )
        query = PredictiveQuery(QUERY, schema)
        got = query.labels(100)
        assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == {
            (store, month): target
            for store, month, target in data.itertuples(index=False, name=None)
        }
        selected = [('S8', 0), ('S0', 2)]
        request = query.materialize(indices=selected, num_context_samples=16)

        requests_mock.post('http://localhost/v1/predictions', json=answer)
        with SDMClient('http://localhost', max_retries=0) as client:
            rebuilt = Request.materialized(
                payloads=deepcopy(request._envelopes),
                schema=schema,
                query=request.query,
                indices=[],
            )
            result = client.predict(
                pickle.loads(pickle.dumps(rebuilt))
                if source == 'frames'
                else rebuilt,
                model=KumoRelational(),
            )
        for part in (result, PredictionResult.merge([result])):
            assert {r.id: r.prediction for r in part.items} == dict(
                zip(selected, (0.0, 1.0), strict=True)
            )
            assert part.to_pandas().id.tolist() == selected
        assert (
            len(request.payloads[0]['predict']['instance_table']['rows']) == 2
        )
        for bad in [
            [('S1',)],
            [('S1', None)],
            [('S1', 0.5)],
            [('unknown', 1)],
            ['S1'],
        ]:
            with pytest.raises(StructuredDataError):
                query.materialize(indices=bad, num_context_samples=16)


@pytest.mark.parametrize(
    'name', ['(StoreKey)', '(StoreKey, StoreKey)', '(StoreKey, Bad)']
)
def test_a_tuple_entity_that_is_not_the_key_is_refused(name):
    """A tuple of one column, a column named twice, or a column outside the
    key names no budget, and is refused.

    Assumptions:
    - Budget is keyed by `('StoreKey', 'Month')`.
    """
    schema = Schema.from_data(
        {'Budget': budgets()}, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    with pytest.raises(StructuredDataError):
        PredictiveQuery(
            f'PREDICT Budget.Target FOR EACH Budget.{name}', schema
        ).labels(1)


def test_inline_tuple_ids_fail_as_invalid_pql_before_scoring():
    schema = Schema.from_data(
        {'Budget': budgets()}, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    with pytest.raises(StructuredDataError) as caught:
        PredictiveQuery(
            f"PREDICT Budget.Target FOR {ENTITY} IN (('S1', 1))", schema
        ).materialize(model=KumoRelational())
    assert caught.value.code == 'INVALID_REQUEST'
    assert 'indices' not in str(caught.value)


def test_a_tuple_entity_in_another_order_answers_in_the_declared_order():
    """`Budget.(Month, StoreKey)` names the key too: each budget's label is
    its target, and each ID lists the store, then the month.

    Assumptions:
    - Budget is keyed by `('StoreKey', 'Month')`; budget `(Si, j)` holds
      target `3i + j`.
    """
    schema = Schema.from_data(
        {'Budget': budgets()}, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    got = PredictiveQuery(
        'PREDICT Budget.Target FOR EACH Budget.(Month, StoreKey)', schema
    ).labels(100)
    assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == {
        (f'S{i}', j): float(i * 3 + j) for i in range(20) for j in range(3)
    }


@pytest.mark.parametrize(
    'source',
    ['frames', 'partial', 'duckdb', 'duckdb-upper', 'sqlite', 'postgres'],
)
def test_composite_sales_join_needs_both_parts_and_the_right_window(
    source, tmp_path, monkeypatch
):
    snowflake_reads = source == 'duckdb-upper'
    if snowflake_reads:
        source = 'duckdb'
        # Snowflake uppercases the batch alias and returns whole numbers
        # as int64 when every value in this particular read fits.
        read = DuckDBProvider.__call__
        line_types = set()

        def snowflake_batch(provider, step, keys=None):
            rows = read(provider, step, keys)
            if (
                'Line' in rows.column_names
                and step['request'].get('per_seed') == 1
            ):
                rows = rows.set_column(
                    rows.column_names.index('Line'),
                    'Line',
                    rows['Line'].cast('int64'),
                )
            if (
                'Line' in rows.column_names
                and '__kumo_batch__' in rows.column_names
            ):
                line_types.add(rows['Line'].type)
            return rows.rename_columns(
                [
                    name.upper() if name == '__kumo_batch__' else name
                    for name in rows.column_names
                ]
            )

        monkeypatch.setattr(DuckDBProvider, '__call__', snowflake_batch)

    budget = budgets()
    keys = {'Budget': ('StoreKey', 'Month'), 'Sales': ('SaleKey', 'Line')}
    anchor = pd.Timestamp('2024-06-01')
    sales = pd.DataFrame(
        [
            (sid, store, month, anchor + pd.Timedelta(days=day), amount)
            for sid, (store, month, day, amount) in enumerate(
                [
                    ('S2', 0, 1, 3.0),
                    ('S2', 0, 2, 7.0),
                    ('S2', 1, 1, 13.0),
                    ('S3', 0, 1, 17.0),
                    ('S2', 0, 4, 53.0),
                    ('S2', 0, -1, 61.0),
                    ('S2', None, 1, 71.0),
                    ('S3', 0, 1, 89.0),
                    ('S2', 0, 3, 101.0),
                ]
            )
        ],
        columns=['SaleKey', 'StoreKey', 'Month', 'Purchased', 'Amount'],
    )
    sales['Month'] = sales.Month.astype('Int64')
    # A complete link and a valid date cannot make up for a missing sale ID.
    sales['Line'] = pd.Series(1, index=sales.index, dtype='Int64')
    sales.loc[sales.Amount == 101, 'Line'] = pd.NA
    if snowflake_reads:
        # The large ID is returned only after dropping the newest sale.
        sales['Line'] = sales.Line.astype(object).where(
            sales.Line.notna(), None
        )
        sales.loc[sales.Amount == 7, 'Line'] = Decimal(10**24 + 5)
    # Missing dates use a separate filter on the same neighbor read.
    sales.loc[sales.Amount == 89, 'Purchased'] = pd.NaT
    tables = {'Budget': budget, 'Sales': sales}
    opened_db = (
        nullcontext(
            PartialPartnerSource({n: arrow(f) for n, f in tables.items()})
        )
        if source == 'partial'
        else opened(source, tables, tmp_path)
    )
    with opened_db as db:
        given = dict(
            primary_keys=keys,
            time_columns={'Sales': 'Purchased'},
            relationships=[
                Relationship(
                    'Sales',
                    {'StoreKey': 'StoreKey', 'Month': 'Month'},
                    'Budget',
                )
            ],
        )
        schema = (
            Schema.from_data(tables, **given)
            if db is None
            else Schema.from_source(db, **given)
        )
        q = PredictiveQuery(
            f'PREDICT SUM(Sales.Amount, 0, 3, days) FOR EACH {ENTITY}', schema
        )
        with pytest.warns(UserWarning, match='Sales.*(Line|no primary key)'):
            labels = q.labels(100, anchor_time=anchor)
        got = dict(zip(labels.ENTITY, labels.TARGET, strict=True))
        assert got == {
            (store, month): {
                ('S2', 0): 10.0,
                ('S2', 1): 13.0,
                ('S3', 0): 17.0,
            }.get((store, month), 0.0)
            for store, month in budget[['StoreKey', 'Month']].itertuples(
                index=False, name=None
            )
        }
        # The invalid sale is newest. It must not consume the only slot.
        request = q.materialize(
            indices=[('S2', 0)],
            anchor_time=anchor + pd.Timedelta(days=3),
            context_anchor_time=anchor,
            num_neighbors=[1],
        )
        history = request.payloads[0]['predict']['related_tables']['Sales']
        assert frame(history).Amount.tolist() == [7.0]
        if snowflake_reads:
            assert len(line_types) == 2
            assert frame(history).Line.tolist() == [str(10**24 + 5)]


@pytest.mark.parametrize('composite', [False, True])
def test_repeated_parent_keeps_its_value_across_narrower_lookups(composite):
    from test_groups_across_tables import FullSource

    amounts = []

    class Source(FullSource):
        def lookup(self, request):
            rows = super().lookup(request)
            if 'amount' not in rows.column_names:
                return rows
            # A lookup may return either duplicate. As in SQLite, the fee
            # reads as integers until a batch includes a fractional value.
            if not amounts:
                self.tables['parents'] = self.tables['parents'].sort_by(
                    [('amount', 'ascending')]
                )
                column, dtype = 'fee', 'int64'
            else:
                column, dtype = ('amount' if composite else 'id'), 'int8'
            rows = rows.set_column(
                rows.column_names.index(column),
                column,
                rows[column].cast(dtype),
            )
            amounts.append(max(rows['amount'].to_pylist()))
            return rows

    source = Source(
        {
            'parents': pd.DataFrame(
                {
                    'id': [*range(600), 5],
                    'branch': 0,
                    'amount': [777 if i == 5 else 1 for i in range(600)] + [7],
                    'fee': [2.5 if i == 4 else 1.0 for i in range(600)] + [1.0],
                }
            ),
            'orders': pd.DataFrame(
                {'key': range(6), 'buyer': range(6), 'area': 0}
            ),
        }
    )
    schema = Schema.from_source(
        source,
        primary_keys={
            'parents': ('id', 'branch') if composite else 'id',
            'orders': 'key',
        },
        relationships=[
            Relationship('orders', {'buyer': 'id', 'area': 'branch'}, 'parents')
            if composite
            else Relationship('orders', 'buyer', 'parents', 'id')
        ],
    )
    request = schema.materialize_examples(
        RelationalTask('regression', 'orders'),
        pd.DataFrame({'ENTITY': [0, 5], 'TARGET': [1.0, 2.0]}),
        pd.DataFrame({'ENTITY': [1, 4]}),
        rows_per_call=1,
        num_neighbors=[2],
    )
    assert amounts == [777, 7]
    for payload in request.payloads:
        parents = frame(payload['context']['related_tables']['parents'])
        assert sorted(parents.amount.tolist()) == [1, 777]
    scored = frame(request.payloads[1]['predict']['related_tables']['parents'])
    assert scored.fee.tolist() == [2.5]


@pytest.mark.parametrize('source', ['sqlite', 'custom'])
def test_neighbor_retry_with_only_missing_attributes(source, tmp_path):
    import pyarrow as pa
    from test_groups_across_tables import FullSource

    missing = []

    class Source(FullSource):
        def neighbors(self, request):
            rows = super().neighbors(request)
            for name in ('fee', 'note'):
                if rows[name].null_count == rows.num_rows:
                    missing.append(name)
                    rows = rows.set_column(
                        rows.column_names.index(name),
                        name,
                        pa.nulls(rows.num_rows),
                    )
            return rows

    # SQLite infers integers for fees on the first read and notes on
    # the retry. A duplicate elsewhere enables comparison across reads.
    orders = pd.DataFrame(
        [
            (i, j, 'gift' if i != 5 else None)
            for i in range(60)
            for j in range(2)
        ]
        + [(5, None, None), (45, 1, 'gift')],
        columns=['buyer', 'number', 'note'],
    )
    orders['number'] = orders.number.astype('Int64')
    day = pd.Timestamp('2024-01-04')
    orders['date'] = day - pd.to_timedelta(
        3 - orders.number.fillna(2), unit='D'
    )
    orders.loc[(orders.buyer == 5) & (orders.number == 0), 'fee'] = 5.5
    tables = {
        'buyers': pd.DataFrame({'id': range(60), 'age': range(20, 80)}),
        'orders': orders,
    }
    opened_db = (
        nullcontext(Source(tables))
        if source == 'custom'
        else opened(source, tables, tmp_path)
    )
    with opened_db as db:
        schema = Schema.from_source(
            db,
            time_columns={'orders': 'date'},
            primary_keys={'buyers': 'id', 'orders': ('buyer', 'number')},
            relationships=[Relationship('orders', 'buyer', 'buyers', 'id')],
        )
        request = schema.materialize_examples(
            RelationalTask('regression', 'buyers'),
            pd.DataFrame(
                {'ENTITY': [0, 1], 'TARGET': [1, 2], 'ANCHOR_TIMESTAMP': day}
            ),
            pd.DataFrame({'ENTITY': [4, 5], 'ANCHOR_TIMESTAMP': day}),
            num_neighbors=[2],
        )
    if source == 'custom':
        assert missing == ['fee', 'note']
    rows = frame(request.payloads[0]['predict']['related_tables']['orders'])
    assert sorted(zip(rows.buyer, rows.number, strict=True)) == [
        (4, 0),
        (4, 1),
        (5, 0),
        (5, 1),
    ]
    assert rows.loc[rows.buyer == 4, 'note'].tolist() == ['gift', 'gift']
    assert rows.loc[rows.buyer == 5, 'note'].isna().all()
    assert rows.fee.dropna().tolist() == [5.5]


def rare_repeat(target: float) -> pd.DataFrame:
    """600 budgets, store `Si` holding target `i` each month, then budget
    `('S0', 0)` again with `target`."""
    budget = pd.DataFrame(
        [(f'S{i}', m, float(i)) for i in range(300) for m in range(2)],
        columns=['StoreKey', 'Month', 'Target'],
    )
    again = budget.iloc[:1].assign(Target=target)
    return pd.concat([budget, again], ignore_index=True)


#: Each budget's target, by hand: store `Si` holds `i` each month.
RARE_LABELS = {(f'S{i}', m): float(i) for i in range(300) for m in range(2)}


def test_a_repeated_tuple_key_in_frames_keeps_its_first_row_and_says_so():
    """Frames keep the first row of a repeated key and report the row
    dropped; that budget is scored like any other.

    Assumptions:
    - `('S0', 0)` is held twice: first with target 0, last with 99.
    """
    schema = Schema.from_data(
        {'Budget': rare_repeat(99.0)},
        primary_keys={'Budget': ('StoreKey', 'Month')},
    )
    query = PredictiveQuery(QUERY, schema)
    with pytest.warns(UserWarning) as caught:
        got = query.labels(1000)
    assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == RARE_LABELS
    said = [str(w.message) for w in caught]
    assert any(
        'Budget: 1 of 601 rows dropped (1 with a repeated primary key)' in s
        for s in said
    ), said
    request = query.materialize(
        indices=[('S0', 0)], model=KumoRelational(), num_context_samples=8
    )
    assert len(request.payloads[0]['predict']['instance_table']['rows']) == 1


def test_a_repeated_tuple_key_in_a_source_is_one_example_and_scored():
    """A source's repeated key, with keys unchecked, is one context example,
    and scoring it answers with the row the source gives. Other budgets are
    scored.

    Assumptions:
    - `('S0', 0)` is held twice, with the same target; the source does
      not enforce the key and keys are not checked, so nothing is counted.
    """
    schema = Schema.from_source(
        PartialPartnerSource({'Budget': arrow(rare_repeat(0.0))}),
        check_keys=False,
        primary_keys={'Budget': ('StoreKey', 'Month')},
    )
    query = PredictiveQuery(QUERY, schema)
    got = query.labels(1000)
    assert dict(zip(got.ENTITY, got.TARGET, strict=True)) == RARE_LABELS
    repeated = query.materialize(
        indices=[('S0', 0)], model=KumoRelational(), num_context_samples=8
    )
    budget = frame(repeated.payloads[0]['predict']['related_tables']['Budget'])
    assert list(zip(budget.StoreKey, budget.Month, strict=True)) == [('S0', 0)]
    request = query.materialize(
        indices=[('S1', 1)], model=KumoRelational(), num_context_samples=8
    )
    assert len(request.payloads[0]['predict']['instance_table']['rows']) == 1


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_missing_tuple_parts_are_excluded_and_timed_ids_keep_nanos(
    source, requests_mock
):
    """A row missing part of the key is no budget, and timed ids keep their
    zone and nanoseconds. On the partner source a key held twice is scored.

    Assumptions:
    - Row 0 has no StoreKey; each Month is a zoned time with nanoseconds.
    - The partner source's keys are unchecked, so nothing is counted.
    """
    data = budgets()
    zone = 'America/New_York'
    base = pd.Timestamp('2024-11-03T05:30:00.123456789Z').tz_convert(zone)
    data['Month'] = [base + pd.Timedelta(hours=v) for v in data.Month]
    data.loc[0, 'StoreKey'] = None
    given = {
        'primary_keys': {'Budget': ('StoreKey', 'Month')},
        'time_columns': {'Budget': 'Month'},
    }
    db = PartialPartnerSource({'Budget': arrow(data)})
    schema = (
        Schema.from_source(db, check_keys=False, **given)
        if source == 'partial'
        else Schema.from_data({'Budget': data}, **given)
    )
    q = PredictiveQuery(QUERY, schema)
    anchor = base + pd.Timedelta(days=1)
    with pytest.warns(UserWarning, match='no value|missing|[Nn]ull'):
        labels = q.labels(100, anchor_time=anchor)
    expected = set(
        data.dropna()[['StoreKey', 'Month']].itertuples(index=False, name=None)
    )
    assert set(labels.ENTITY) == expected
    assert {str(t.tz) for _, t in labels.ENTITY} == {zone}
    assert all(t.nanosecond == 789 for _, t in labels.ENTITY)
    select = [('S2', base), ('S2', base + pd.Timedelta(hours=1))]
    request = q.materialize(
        indices=select,
        model=KumoRelational(),
        anchor_time=anchor,
        num_context_samples=12,
    )
    requests_mock.post('http://localhost/v1/predictions', json=answer)
    sessions = 'http://localhost/v1/sessions'
    requests_mock.post(sessions, json={'session_id': 'pair'})
    requests_mock.post(sessions + '/pair/predictions', json=answer)
    requests_mock.delete(sessions + '/pair', status_code=204)
    with SDMClient('http://localhost') as client:
        with client.fit(request, model=KumoRelational()) as fitted:
            result = fitted.predict(request)
        assert {item.id: item.prediction for item in result.items} == dict(
            zip(select, [0.0, 1.0], strict=True)
        )
        assert set(result.to_pandas().id.tolist()) == set(select)
        assert {str(item.id[1].tz) for item in result.items} == {zone}
    with pytest.raises(StructuredDataError):
        q.materialize(
            indices=[('S2', base - pd.Timedelta(nanoseconds=1))],
            model=KumoRelational(),
            anchor_time=anchor,
            num_context_samples=12,
        )
    if source == 'partial':
        # A key the source holds twice is scored as the row the source
        # gives; the others still are.
        db.tables['Budget'] = arrow(
            pd.concat([data, data.iloc[[1]]], ignore_index=True)
        )
        twice = tuple(data.iloc[1][['StoreKey', 'Month']])
        scored = q.materialize(
            indices=[twice],
            model=KumoRelational(),
            anchor_time=anchor,
            num_context_samples=12,
        )
        assert len(scored.payloads[0]['predict']['instance_table']['rows']) == 1
        again = q.materialize(
            indices=select,
            model=KumoRelational(),
            anchor_time=anchor,
            num_context_samples=12,
        )
        assert len(again.payloads[0]['predict']['instance_table']['rows']) == 2


@pytest.mark.parametrize(
    ('source', 'dtype'),
    [
        ('frames', 'uint64'),
        ('frames', 'UInt64'),
        ('frames', 'uint64[pyarrow]'),
        ('partial', 'uint64'),
    ],
)
def test_wide_and_decimal_tuple_keys_survive_scoring(
    requests_mock, source, dtype
):
    data = budgets()
    data['StoreKey'] = [f'S\\x\x1f{i}' for i in range(len(data))]
    data['Wide'] = pd.Series([2**63 + i for i in range(len(data))], dtype=dtype)
    data['Month'] = [Decimal('0.001') * i for i in range(len(data))]
    cols = ['StoreKey', 'Wide', 'Month']
    keys = {'Budget': tuple(cols)}
    schema = (
        Schema.from_data({'Budget': data}, primary_keys=keys)
        if source == 'frames'
        else Schema.from_source(
            PartialPartnerSource({'Budget': arrow(data)}), primary_keys=keys
        )
    )
    q = PredictiveQuery(
        'PREDICT Budget.Target FOR EACH Budget.(StoreKey, Wide, Month)', schema
    )
    selected = list(
        data[cols].iloc[[11, 19]].itertuples(index=False, name=None)
    )
    with pytest.raises(StructuredDataError):
        q.materialize(indices=selected, model=KumoTabular())
    request = q.materialize(indices=selected, num_context_samples=12)
    requests_mock.post('http://localhost/v1/predictions', json=answer)
    with SDMClient('http://localhost') as client:
        result = client.predict(request, model=KumoRelational())
    assert {item.id: item.prediction for item in result.items} == dict(
        zip(selected, [0.0, 1.0], strict=True)
    )
    assert set(result.to_pandas().id.tolist()) == set(selected)


def test_merge_preserves_composite_and_scalar_id_types(requests_mock):
    data = budgets()
    data['RowKey'] = range(len(data))
    data['Wide'] = pd.Series([2**63 + i for i in data.RowKey], dtype='uint64')
    data['Rate'] = [Decimal('0.001') * i for i in data.RowKey]
    pair = (2**63 + 13, Decimal('0.013'))

    def request(keys, entity, selected):
        schema = Schema.from_data(
            {'Budget': data}, primary_keys={'Budget': keys}
        )
        return PredictiveQuery(
            f'PREDICT Budget.Target FOR EACH Budget.{entity}', schema
        ).materialize(
            indices=selected, model=KumoRelational(), num_context_samples=12
        )

    requests_mock.post('http://localhost/v1/predictions', json=answer)
    with SDMClient('http://localhost') as client:
        result = PredictionResult.merge(
            [
                client.predict(
                    request(('Wide', 'Rate'), '(Wide, Rate)', [pair]),
                    model=KumoRelational(),
                ),
                client.predict(
                    request('RowKey', 'RowKey', [27]), model=KumoRelational()
                ),
            ]
        )
    for ids in (
        [item.id for item in result.items],
        result.to_pandas().id.tolist(),
    ):
        assert ids == [pair, 27]
        assert type(ids[0]) is tuple and type(ids[0][0]) is int
        assert type(ids[0][1]) is Decimal and type(ids[1]) is int


@pytest.mark.parametrize(
    'numbers',
    [
        pd.Series([0, 1, 2, 3, 4, 2**63 + 5], dtype='uint64'),
        [Decimal(i) for i in (0, 1, 2, 3, 4, 2**63 + 5)],
        [Decimal(f'9007199254740992.{i}') for i in range(6)],
    ],
    ids=['uint64', 'wide-decimal', 'fractional-decimal'],
)
def test_related_composite_ids_keep_one_type_across_batches(numbers):
    customers = pd.DataFrame({'id': range(6), 'score': range(20, 26)})
    orders = pd.DataFrame({'buyer': customers.id, 'number': numbers})
    schema = Schema.from_source(
        PartialPartnerSource(
            {'customers': arrow(customers), 'orders': arrow(orders)}
        ),
        primary_keys={'customers': 'id', 'orders': ('buyer', 'number')},
        relationships=[Relationship('orders', 'buyer', 'customers', 'id')],
    )
    query = PredictiveQuery(
        'PREDICT customers.score FOR EACH customers.id', schema
    )
    supplied = schema.materialize_examples(
        RelationalTask('regression', 'customers'),
        pd.DataFrame({'ENTITY': [0, 1], 'TARGET': [2, 3]}),
        pd.DataFrame({'ENTITY': [4, 5]}),
        rows_per_call=1,
    )
    for request in (
        supplied,
        query.materialize(
            indices=[4, 5], context_indices=[0, 1, 2, 3], rows_per_call=1
        ),
    ):
        # A fitted session pins the first batch's schema for all later IDs.
        for payload, buyer in zip(request.payloads, [4, 5], strict=True):
            spec = payload['schema']['related_tables']['orders']['columns']
            assert spec['number'] == {'dtype': 'string', 'stype': 'ID'}
            rows = frame(payload['predict']['related_tables']['orders'])
            assert rows.buyer.tolist() == [buyer]
            assert rows.number.tolist() == [str(orders.at[buyer, 'number'])]


def test_tuple_entity_keeps_the_wire_limit_for_an_unrelated_unsigned_feature():
    data = budgets()
    data['Unrelated'] = pd.Series(
        [2**63 + i for i in range(len(data))], dtype='uint64'
    )
    source = PartialPartnerSource({'Budget': arrow(data)})
    schema = Schema.from_source(
        source, primary_keys={'Budget': ('StoreKey', 'Month')}
    )
    with pytest.raises(
        StructuredDataError, match='Unrelated.*outside the range int64'
    ):
        PredictiveQuery(QUERY, schema).materialize(
            indices=[('S1', 1)], num_context_samples=8
        )


@pytest.mark.parametrize('role', ['primary_key', 'numerical', 'categorical'])
def test_tuple_link_does_not_retype_scoring_ids_or_features_per_batch(role):
    entity_key = 'buyer' if role == 'primary_key' else 'id'
    customers = pd.DataFrame(
        {
            'id': range(4),
            'buyer': pd.Series([0, 1, 2, 2**63], dtype='uint64'),
            'region': range(4),
        }
    )
    orders = customers[['buyer', 'region']]
    schema = Schema.from_source(
        PartialPartnerSource(
            {'customers': arrow(customers), 'orders': arrow(orders)}
        ),
        primary_keys={'customers': entity_key, 'orders': ('buyer', 'region')},
        relationships=[
            Relationship(
                'customers', {'buyer': 'buyer', 'region': 'region'}, 'orders'
            )
        ],
    )
    if entity_key != 'buyer':
        schema['customers']['buyer'].stype = role
    ids = customers[entity_key]
    with pytest.raises(StructuredDataError, match='outside the range int64'):
        schema.materialize_examples(
            RelationalTask('regression', 'customers'),
            pd.DataFrame({'ENTITY': ids[:2], 'TARGET': [2, 3]}),
            pd.DataFrame({'ENTITY': ids.iloc[[2, 3, 2]]}),
            rows_per_call=2,
        )


def test_supplied_examples_require_a_single_column_entity_key():
    schema = Schema.from_source(
        PartialPartnerSource({'Budget': arrow(budgets())}),
        primary_keys={'Budget': ('StoreKey', 'Month')},
    )
    with pytest.raises(StructuredDataError, match='single-column') as caught:
        schema.materialize_examples(
            RelationalTask('regression', 'Budget'),
            pd.DataFrame({'ENTITY': ['S1', 'S2'], 'TARGET': [2, 3]}),
            pd.DataFrame({'ENTITY': ['S3']}),
        )
    assert caught.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('key', ['number', ('buyer', 'number')])
def test_same_time_neighbors_keep_the_smaller_decimal_key(key):
    """Each pair rounds to one float, including the negative and whole keys."""
    base = Decimal('9007199254740992')
    orders = pd.DataFrame(
        {
            'buyer': [0, 0, 1, 1, 2, 2, 3],
            'number': [
                base + Decimal('.3'),
                base + Decimal('.2'),
                -base - Decimal('.21'),
                -base - Decimal('.2'),
                base + Decimal('.1'),
                base,
                Decimal(4),
            ],
            'amount': range(7),
            'stamp': pd.to_datetime(['2024-05-04'] * 6 + ['2024-06-02']),
        }
    )
    schema = Schema.from_data(
        {'buyers': pd.DataFrame({'id': range(4)}), 'orders': orders},
        primary_keys={'buyers': 'id', 'orders': key},
        time_columns={'buyers': None, 'orders': 'stamp'},
        relationships=[Relationship('orders', 'buyer', 'buyers', 'id')],
    )
    request = PredictiveQuery(
        'PREDICT SUM(orders.amount, 0, 7, days) FOR EACH buyers.id', schema
    ).materialize(
        indices=[0, 1, 2],
        anchor_time=pd.Timestamp('2024-06-01'),
        num_neighbors=[1],
        num_context_samples=4,
        random_seed=3,
    )
    rows = frame(request.payloads[0]['predict']['related_tables']['orders'])
    assert rows.set_index('buyer').amount.to_dict() == {0: 1, 1: 2, 2: 5}
