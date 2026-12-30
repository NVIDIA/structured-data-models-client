# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Confirmed recording periods bound examples, independently of sales dates."""

import warnings

import pandas as pd
import pytest
from customer_journeys import SOURCES, frame
from test_linked_dates import described

from sdm_client import KumoRelational, PredictiveQuery, Relationship
from sdm_client.errors import StructuredDataError

QUERY = 'PREDICT SUM(Sales.Amount, 0, 30, days) FOR EACH Customers.CustomerKey'
FORECAST = pd.Timestamp('2024-07-11')
COVERAGE = {'Sales': [['2024-01-01', '2024-07-01']]}
LATEST = pd.Timestamp('2024-06-01') - pd.Timedelta(1, 'ns')
WINDOW = pd.Timedelta(days=30)


def sales_data(zero_june=False):
    dates = [
        ('2024-01-01', 1.0),
        ('2024-05-01', 2.0),
        ('2024-05-30', 3.0),
        ('2024-06-01', 2.0),
        ('2024-06-15', 3.0),
        ('2024-06-30T12:00:00', 5.0),
        ('2024-07-01', 100.0),
        ('2024-07-05', 200.0),
    ]
    rows = [
        (customer, pd.Timestamp(at), (customer + 1) * amount)
        for customer in range(24)
        for at, amount in dates
        if not (zero_june and pd.Timestamp(at).month == 6)
    ]
    sales = pd.DataFrame(rows, columns=['CustomerKey', 'PurchasedAt', 'Amount'])
    sales.insert(0, 'SaleKey', range(len(sales)))
    return {
        'Customers': pd.DataFrame({'CustomerKey': range(24)}),
        'Sales': sales,
    }


def schema_options():
    return dict(
        primary_keys={'Customers': 'CustomerKey', 'Sales': 'SaleKey'},
        relationships=[
            Relationship('Sales', 'CustomerKey', 'Customers', 'CustomerKey')
        ],
        time_columns={'Sales': 'PurchasedAt'},
    )


def materialize(schema, **options):
    return PredictiveQuery(QUERY, schema).materialize(
        model=KumoRelational(),
        indices=[0, 1],
        anchor_time=FORECAST,
        num_context_samples=24,
        **options,
    )


def check_examples(
    request,
    sales,
    expected_anchor=None,
    coverage=None,
    window=WINDOW,
    forecast=FORECAST,
    count=24,
):
    seen = 0
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        assert len(context)
        for row in context.to_dict('records'):
            at = pd.Timestamp(row['__kumo_anchor_time']).tz_localize(None)
            if expected_anchor is not None:
                assert at == expected_anchor.floor('us')
            label_at = expected_anchor if expected_anchor is not None else at
            end = label_at + window
            matching = sales[
                (sales.CustomerKey == row['__kumo_entity_ref_0'])
                & (sales.PurchasedAt > label_at)
                & (sales.PurchasedAt <= end)
            ]
            assert row['TARGET'] == pytest.approx(matching.Amount.sum())
            if coverage is not None:
                assert any(
                    label_at + pd.Timedelta(1, 'ns') >= pd.Timestamp(start)
                    and end < pd.Timestamp(stop)
                    for start, stop in coverage['Sales']
                )
            seen += 1
        for side in ('context', 'predict'):
            instances = frame(payload[side]['instance_table']).set_index(
                'instance_id'
            )
            if side == 'predict':
                assert set(
                    pd.to_datetime(instances.__kumo_anchor_time).dt.tz_localize(
                        None
                    )
                ) == {forecast}
            related = payload[side]['related_tables']
            if 'Sales' in related:
                history = frame(related['Sales'])
                for row in history.to_dict('records'):
                    cutoff = pd.Timestamp(
                        instances.loc[row['instance_id'], '__kumo_anchor_time']
                    ).tz_localize(None)
                    assert (
                        pd.Timestamp(row['PurchasedAt']).tz_localize(None)
                        <= cutoff
                    )
    assert seen == count


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('zero_june', [False, True])
def test_confirmed_period_moves_examples_and_inputs_but_not_forecast(
    source, zero_june, tmp_path
):
    data = sales_data(zero_june)
    with described(source, data, schema_options(), tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = materialize(schema, data_coverage=COVERAGE)
    moved = [
        str(w.message)
        for w in caught
        if 'CONTEXT_COVERAGE_ADJUSTED' in str(w.message)
    ]
    assert len(moved) == 1
    assert '2024-06-11' in moved[0] and '2024-05-31' in moved[0]
    assert 'Temporal(' not in moved[0]
    check_examples(request, data['Sales'], LATEST, COVERAGE)
    labels = frame(request.payloads[0]['context']['instance_table']).TARGET
    assert (labels == 0).all() if zero_june else (labels > 0).all()


@pytest.mark.parametrize('source', SOURCES)
def test_known_gap_is_not_treated_as_zero_sales(source, tmp_path):
    data = sales_data()
    coverage = {
        'Sales': [
            ['2024-01-01', '2024-06-10'],
            ['2024-06-20', '2024-07-01'],
        ]
    }
    with described(source, data, schema_options(), tmp_path) as schema:
        request = materialize(schema, data_coverage=coverage)
    latest = pd.Timestamp('2024-06-10') - pd.Timedelta(days=30, nanoseconds=1)
    check_examples(request, data['Sales'], latest, coverage)


@pytest.mark.parametrize('source', SOURCES)
def test_explicit_context_dates_are_preserved_or_refused(source, tmp_path):
    data = sales_data()
    with described(source, data, schema_options(), tmp_path) as schema:
        valid = pd.Timestamp('2024-05-31')
        request = materialize(
            schema, context_anchor_time=valid, data_coverage=COVERAGE
        )
        check_examples(request, data['Sales'], valid, COVERAGE)
        with pytest.raises(
            StructuredDataError, match='(?i)complete|coverage'
        ) as error:
            materialize(
                schema,
                context_anchor_time=pd.Timestamp('2024-06-01'),
                data_coverage=COVERAGE,
            )
        assert error.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('source', SOURCES)
def test_no_complete_period_stops_instead_of_using_partial_answers(
    source, tmp_path
):
    with described(source, sales_data(), schema_options(), tmp_path) as schema:
        with pytest.raises(
            StructuredDataError, match='(?i)complete|coverage'
        ) as error:
            materialize(
                schema, data_coverage={'Sales': [['2024-06-20', '2024-07-01']]}
            )
        assert error.value.code == 'INVALID_REQUEST'


def test_finite_coverage_cannot_confirm_an_all_history_filter(tmp_path):
    with described(
        'frames', sales_data(), schema_options(), tmp_path
    ) as schema:
        query = PredictiveQuery(
            QUERY + ' WHERE COUNT(Sales.*, -INF, 0, days) > 0', schema
        )
        with pytest.raises(
            StructuredDataError, match='no complete answer period'
        ):
            query.materialize(
                indices=[0], anchor_time=FORECAST, data_coverage=COVERAGE
            )


@pytest.mark.parametrize('source', SOURCES)
def test_unknown_coverage_warns_and_keeps_existing_example_dates(
    source, tmp_path
):
    data = sales_data()
    with described(source, data, schema_options(), tmp_path) as schema:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            request = materialize(schema)
    check_examples(request, data['Sales'], FORECAST - pd.Timedelta(days=30))
    assert any(
        'coverage' in str(w.message).lower()
        and 'unknown' in str(w.message).lower()
        for w in caught
    )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('confirmed', [False, True])
def test_calendar_steps_follow_confirmation_or_keep_existing_behavior(
    source, confirmed, tmp_path
):
    data = sales_data()
    query = QUERY.replace('0, 30, days', '0, 1, months')
    with described(source, data, schema_options(), tmp_path) as schema:
        request = PredictiveQuery(query, schema).materialize(
            model=KumoRelational(),
            indices=[0, 1],
            anchor_time=FORECAST,
            context_anchor_time=pd.Timestamp('2024-05-31'),
            num_context_samples=72,
            **({'data_coverage': COVERAGE} if confirmed else {}),
        )
    check_examples(
        request,
        data['Sales'],
        coverage=COVERAGE if confirmed else None,
        window=pd.DateOffset(months=1),
        count=72,
    )
    anchors = frame(
        request.payloads[0]['context']['instance_table']
    ).__kumo_anchor_time
    assert set(pd.to_datetime(anchors).dt.tz_localize(None)) == {
        pd.Timestamp('2024-05-31'),
        pd.Timestamp('2024-04-30'),
        pd.Timestamp('2024-03-31' if confirmed else '2024-03-30'),
    }


@pytest.mark.parametrize(
    'coverage',
    [
        {'MissingTable': [['2024-01-01', '2024-07-01']]},
        {'Sales': [['2024-07-01', '2024-01-01']]},
        {'Sales': [['not-a-date', '2024-07-01']]},
    ],
)
def test_invalid_confirmation_is_refused_before_sampling(coverage, tmp_path):
    with described(
        'frames', sales_data(), schema_options(), tmp_path
    ) as schema:
        with pytest.raises(
            StructuredDataError, match='(?i)data_coverage|coverage'
        ) as error:
            materialize(schema, data_coverage=coverage)
        assert error.value.code == 'INVALID_REQUEST'


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_windowed_condition_also_needs_confirmed_records(source, tmp_path):
    data = sales_data()
    data['Visits'] = pd.DataFrame(
        {
            'VisitKey': range(24),
            'CustomerKey': range(24),
            'VisitedAt': pd.Timestamp('2024-04-20'),
        }
    )
    options = schema_options()
    options['primary_keys']['Visits'] = 'VisitKey'
    options['time_columns']['Visits'] = 'VisitedAt'
    options['relationships'].append(
        Relationship(
            'Visits',
            'CustomerKey',
            'Customers',
            'CustomerKey',
        )
    )
    coverage = {**COVERAGE, 'Visits': [['2024-04-01', '2024-05-15']]}
    query = QUERY + ' WHERE COUNT(Visits.*, -30, 0, days) >= 0'
    with described(source, data, options, tmp_path) as schema:
        request = PredictiveQuery(query, schema).materialize(
            model=KumoRelational(),
            indices=[0, 1],
            anchor_time=FORECAST,
            num_context_samples=24,
            data_coverage=coverage,
        )

        # An unknown target table must still have observations in range.
        def partial(intervals):
            return PredictiveQuery(query, schema).materialize(
                indices=[0, 1],
                anchor_time=FORECAST,
                num_context_samples=1000,
                data_coverage={'Visits': intervals},
            )

        old = ['2023-06-01', '2023-08-01']
        recorded = partial([old, ['2024-05-01', '2024-07-15']])
        anchors = frame(
            recorded.payloads[0]['context']['instance_table']
        ).__kumo_anchor_time
        assert set(pd.to_datetime(anchors).dt.tz_localize(None)) == {
            FORECAST - WINDOW
        }
        with pytest.raises(StructuredDataError, match='coverage'):
            partial([old])
    latest = pd.Timestamp('2024-05-15') - pd.Timedelta(1, 'ns')
    check_examples(request, data['Sales'], latest, coverage)


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_forecast_parts_keep_dates_and_use_complete_answers(source, tmp_path):
    data = sales_data()
    query = QUERY.replace(' FOR EACH', ' FORECAST 2 TIMEFRAMES FOR EACH')
    with described(source, data, schema_options(), tmp_path) as schema:
        request = PredictiveQuery(query, schema).materialize(
            model=KumoRelational(),
            indices=[0, 1],
            anchor_time=FORECAST,
            num_context_samples=24,
            data_coverage=COVERAGE,
        )
    assert len(request.payloads) == 2
    for step, payload in enumerate(request.payloads):
        context = frame(payload['context']['instance_table'])
        expected = LATEST - pd.Timedelta(days=30 * step)
        assert set(
            pd.to_datetime(context.__kumo_anchor_time).dt.tz_localize(None)
        ) == {expected.floor('us')}
        assert (
            context.TARGET == (context.__kumo_entity_ref_0 + 1) * 10.0
        ).all()
        scored = frame(payload['predict']['instance_table'])
        assert set(
            pd.to_datetime(scored.__kumo_anchor_time).dt.tz_localize(None)
        ) == {FORECAST}


@pytest.mark.parametrize('precision', [0, 3])
def test_postgres_timestamp_precision_keeps_cutoff_in_utc(precision):
    import uuid

    from generated_sources import postgres_dsn

    from sdm_client import PostgresSource, Schema

    psycopg = pytest.importorskip('psycopg')
    data = sales_data()
    namespace = 'sdm_coverage_' + uuid.uuid4().hex
    with psycopg.connect(postgres_dsn(), autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA {namespace}')
        try:
            connection.execute("SET TIME ZONE 'America/New_York'")
            connection.execute(
                f'CREATE TABLE {namespace}."Customers" ("CustomerKey" BIGINT)'
            )
            connection.execute(
                f'CREATE TABLE {namespace}."Sales" ("SaleKey" BIGINT, "CustomerKey" BIGINT, '
                f'"PurchasedAt" TIMESTAMP({precision}) WITH TIME ZONE, "Amount" DOUBLE PRECISION)'
            )
            with connection.cursor() as cursor:
                cursor.executemany(
                    f'INSERT INTO {namespace}."Customers" VALUES (%s)',
                    [(customer,) for customer in range(24)],
                )
                cursor.executemany(
                    f'INSERT INTO {namespace}."Sales" VALUES (%s,%s,%s,%s)',
                    [
                        (
                            int(r.SaleKey),
                            int(r.CustomerKey),
                            r.PurchasedAt.tz_localize('UTC').to_pydatetime(),
                            float(r.Amount),
                        )
                        for r in data['Sales'].itertuples()
                    ],
                )
            schema = Schema.from_source(
                PostgresSource(connection, schema=namespace), **schema_options()
            )
            request = materialize(schema, data_coverage=COVERAGE)
            check_examples(request, data['Sales'], LATEST, COVERAGE)
            assert connection.execute('SHOW TIME ZONE').fetchone() == (
                'America/New_York',
            )
        finally:
            connection.execute(f'DROP SCHEMA {namespace} CASCADE')


@pytest.mark.parametrize('source', SOURCES)
def test_context_refills_earlier_complete_windows(source, tmp_path):
    latest = pd.Timestamp('2024-03-01')
    days = pd.Timedelta(days=1)
    expected = {
        (customer, latest - offset * days)
        for customer in range(20)
        for offset in range(2, 52)
    }
    sales = pd.DataFrame(
        [(customer, at + days / 2, 1.0) for customer, at in sorted(expected)],
        columns=['CustomerKey', 'PurchasedAt', 'Amount'],
    )
    sales.insert(0, 'SaleKey', range(len(sales)))
    data = {
        'Customers': pd.DataFrame({'CustomerKey': range(20)}),
        'Sales': sales,
    }
    with described(source, data, schema_options(), tmp_path) as schema:
        request = PredictiveQuery(
            'PREDICT MAX(Sales.Amount, 0, 1, days) FOR EACH Customers.CustomerKey',
            schema,
        ).materialize(
            indices=[0],
            model=KumoRelational(),
            anchor_time=latest + 2 * days,
            context_anchor_time=latest,
            num_context_samples=1000,
            max_pq_iterations=1,
            data_coverage={'Sales': [['2024-01-01', '2024-03-03']]},
        )
    [part] = request.context_report.parts
    assert (part.kept, part.stopped) == (1000, 'full')
    for payload in request.payloads:
        context = frame(payload['context']['instance_table'])
        dates = pd.to_datetime(context.__kumo_anchor_time).dt.tz_localize(None)
        assert len(context) == 1000
        assert (
            set(zip(context.__kumo_entity_ref_0, dates, strict=True))
            == expected
        )
        assert (context.TARGET == 1.0).all()


@pytest.mark.parametrize('source', SOURCES)
@pytest.mark.parametrize('has_label', [False, True])
def test_refill_stops_at_the_end_of_confirmed_history(
    source, has_label, tmp_path
):
    data = sales_data()
    data['Sales'] = data['Sales'].iloc[:1].copy()
    data['Sales']['PurchasedAt'] = pd.Timestamp(
        '2024-02-29 12:00' if has_label else '2023-12-01'
    )
    with described(source, data, schema_options(), tmp_path) as schema:
        query = PredictiveQuery(
            'PREDICT MAX(Sales.Amount, 0, 1, days) FOR EACH Customers.CustomerKey',
            schema,
        )
        options = dict(
            indices=[0],
            model=KumoRelational(),
            anchor_time=pd.Timestamp('2024-03-03'),
            context_anchor_time=pd.Timestamp('2024-03-01'),
            num_context_samples=1000,
            max_pq_iterations=1,
            data_coverage={'Sales': [['2024-02-28', '2024-03-03']]},
        )
        if not has_label:
            with pytest.raises(StructuredDataError) as error:
                query.materialize(**options)
            assert error.value.details.get('reason') == 'no_label'
            return
        result = query.materialize(**options)
    [part] = result.context_report.parts
    assert (part.kept, part.stopped) == (1, 'source_exhausted')
    context = frame(result.payloads[0]['context']['instance_table'])
    assert context.__kumo_entity_ref_0.tolist() == [0]
    assert pd.Timestamp(context.__kumo_anchor_time[0]).tz_localize(
        None
    ) == pd.Timestamp('2024-02-29')


@pytest.mark.parametrize('source', SOURCES)
def test_context_refill_stops_at_its_time_limit(source, tmp_path):
    data = sales_data()
    with described(source, data, schema_options(), tmp_path) as schema:
        result = PredictiveQuery(QUERY, schema).materialize(
            model=KumoRelational(),
            indices=[0],
            anchor_time=FORECAST,
            data_coverage=COVERAGE,
            num_context_samples=1000,
            max_pq_iterations=1,
            context_time_limit=0,
        )
    [part] = result.context_report.parts
    assert (part.draws, part.kept, part.stopped) == (1, 24, 'time_limit')
    check_examples(result, data['Sales'], LATEST, COVERAGE)
