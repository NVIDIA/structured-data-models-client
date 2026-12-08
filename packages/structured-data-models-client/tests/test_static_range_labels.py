# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit promotion outcomes, without a prepared target column or range link."""

import pickle
from contextlib import contextmanager
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from customer_journeys import SOURCES, PartialPartnerSource, frame
from generated_sources import arrow, opened

import sdm_client
from sdm_client import RelationalTask, Relationship, Schema
from sdm_client.errors import StructuredDataError
from sdm_client.provider import Fallback, OptionalRequest, Scan


class ReversedPartialSource(PartialPartnerSource):
    def answer(self, request, expected):
        answer = super().answer(request, expected)
        if isinstance(request, Scan):
            answer = answer.take(list(reversed(range(len(answer)))))
            return pa.Table.from_batches(answer.to_batches(max_chunksize=1))
        return answer


def tables():
    return {
        'Promotions': pd.DataFrame(
            {
                'PromotionKey': [1, 2, 3],
                'ProductKey': [10, 20, 10],
                'Start': pd.to_datetime(
                    ['2024-03-01', '2024-03-01', '2024-04-01']
                ),
                'End': pd.to_datetime(
                    ['2024-03-07', '2024-03-07', '2024-04-07']
                ),
            }
        ),
        'Products': pd.DataFrame({'ProductKey': [10, 20]}),
        'Sales': pd.DataFrame(
            {
                'SaleKey': [101, 102, 103, 104, 105],
                'ProductKey': [10] * 5,
                'Amount': [5, 5, 10, 7, 999],
                'SoldAt': pd.to_datetime(
                    [
                        '2024-03-01 12:00',
                        '2024-03-03 12:00',
                        '2024-03-07 23:59',
                        '2024-03-08 00:00',
                        '2024-04-02 00:00',
                    ]
                ),
            }
        ),
    }


def target(**changes):
    return replace(
        sdm_client.StaticRangeTarget(
            entity_table='Promotions',
            event_table='Sales',
            amount_column='Amount',
            entity_product_key='ProductKey',
            event_product_key='ProductKey',
            event_time_column='SoldAt',
            start_column='Start',
            end_column='End',
            bounds='both',
            overlap='each',
            timezone='UTC',
            observed_start=pd.Timestamp('2024-02-01'),
            observed_end=pd.Timestamp('2024-03-31 23:59:59'),
        ),
        **changes,
    )


@contextmanager
def described(
    source,
    data,
    scratch,
    *,
    dates=True,
    native_time_bounds=True,
    timestamp_formats=None,
):
    options = dict(
        primary_keys={
            'Promotions': 'PromotionKey',
            'Products': 'ProductKey',
            'Sales': 'SaleKey',
        },
        time_columns={'Promotions': None, 'Sales': 'SoldAt'},
        timestamp_formats=timestamp_formats,
        relationships=[
            Relationship('Promotions', 'ProductKey', 'Products', 'ProductKey'),
            Relationship('Sales', 'ProductKey', 'Products', 'ProductKey'),
        ],
    )
    # Calendar dates include the entire final day, unlike timestamp bounds.
    data = {name: value.copy() for name, value in data.items()}
    if dates:
        for column in ('Start', 'End'):
            data['Promotions'][column] = data['Promotions'][column].dt.date
    if source == 'partial':
        db = ReversedPartialSource({n: arrow(f) for n, f in data.items()})
        if not native_time_bounds:
            # This fixture's optimized TimeBounds only combines homogeneous
            # native types. Mixed text/native clocks use its scan fallback.
            capabilities = db.capabilities()
            db.capabilities = lambda: replace(
                capabilities, optional=frozenset({OptionalRequest.PREVIEW})
            )
        yield Schema.from_source(db, **options)
        assert 'scan' in db.asked
        return
    with opened(source, data, scratch) as db:
        yield (
            Schema.from_data(data, **options)
            if db is None
            else Schema.from_source(db, **options)
        )


@pytest.mark.parametrize('source', SOURCES)
def test_static_ranges_feed_static_predictions_without_future_sales(
    source, tmp_path
):
    with described(source, tables(), tmp_path) as schema:
        with pytest.warns(UserWarning, match='(?i)incomplete'):
            labels = schema.static_range_labels(target())
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 20.0, 2: 0.0}
        assert set(labels.ANCHOR_TIMESTAMP) == {
            pd.Timestamp('2024-03-01') - pd.Timedelta(1, 'ns')
        }
        assert 'TotalSales' not in schema['Promotions'].columns
        predict = pd.DataFrame(
            {'ENTITY': [3], 'ANCHOR_TIMESTAMP': [pd.Timestamp('2024-04-01')]}
        )
        for neighbors in ([1, 1], [32, 32]):
            request = schema.materialize_examples(
                RelationalTask('regression', 'Promotions'),
                labels,
                predict,
                num_neighbors=neighbors,
            )
            payload = request.payloads[0]
            context = frame(payload['context']['instance_table'])
            assert context.set_index(
                '__kumo_entity_ref_0'
            ).TARGET.to_dict() == {
                1: 20.0,
                2: 0.0,
            }
            sales = payload['context']['related_tables'].get('Sales')
            assert sales is None or not sales['rows']
            scored_sales = payload['predict']['related_tables'].get('Sales')
            if scored_sales and scored_sales['rows']:
                assert 999 not in frame(scored_sales).Amount.tolist()
            assert payload['inference']['use_prediction_time'] is False
            if source == 'frames':
                assert (
                    pickle.loads(pickle.dumps(request)).payloads
                    == request.payloads
                )
            # Source owners retain open connections, while labels and model
            # payloads are detached values suitable for persistence.
            pd.testing.assert_frame_equal(
                pickle.loads(pickle.dumps(labels)), labels
            )
            assert (
                pickle.loads(pickle.dumps(request.payloads)) == request.payloads
            )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'kind',
    [
        'offset_bounds',
        'calendar_bounds',
        'offset_events',
        'offset_events_utc',
        'formatted_events',
        'dayfirst_events',
        'dayfirst_bounds',
    ],
)
def test_timestamp_text_keeps_range_meaning_and_outcomes_out_of_inputs(
    source, kind, tmp_path
):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    if kind in ('calendar_bounds', 'dayfirst_bounds'):
        data['Promotions']['Start'] = '2024-03-01'
        data['Promotions']['End'] = '2024-03-07'
        zone = 'UTC'
        total = 20.0
        start = pd.Timestamp('2024-03-01', tz='UTC')
        if kind == 'dayfirst_bounds':
            data['Promotions']['Start'] = '01/03/2024'
            data['Promotions']['End'] = '07/03/2024'
    else:
        data['Promotions']['Start'] = '2024-03-01T00:00:00-08:00'
        data['Promotions']['End'] = '2024-03-01T02:00:00-08:00'
        data['Sales'] = data['Sales'].iloc[:2].copy()
        data['Sales']['SoldAt'] = pd.to_datetime(
            ['2024-03-01T08:30:00Z', '2024-03-01T16:30:00Z']
        )
        data['Sales']['Amount'] = [5, 9]
        if kind in (
            'offset_events',
            'offset_events_utc',
            'formatted_events',
            'dayfirst_events',
        ):
            data['Sales']['SoldAt'] = [
                '2024-03-01T00:30:00-08:00',
                '2024-03-01T08:30:00-08:00',
            ]
        if kind == 'dayfirst_events':
            data['Sales']['SoldAt'] = [
                '01/03/2024 00:30:00 -0800',
                '01/03/2024 08:30:00 -0800',
            ]
        zone = 'UTC' if kind == 'offset_events_utc' else 'America/Los_Angeles'
        total = 5.0
        start = pd.Timestamp('2024-03-01T08:00:00Z')
    original = {name: frame.copy(deep=True) for name, frame in data.items()}
    with described(
        source, data, tmp_path, dates=False, native_time_bounds=False
    ) as schema:
        for name in ('Start', 'End'):
            schema['Promotions'][name].stype = 'timestamp'
            if kind == 'dayfirst_bounds':
                schema['Promotions'][name].timestamp_format = '%d/%m/%Y'
        schema['Sales']['SoldAt'].stype = 'timestamp'
        if kind == 'formatted_events':
            schema['Sales']['SoldAt'].timestamp_format = '%Y-%m-%dT%H:%M:%S%:z'
        if kind == 'dayfirst_events':
            schema['Sales']['SoldAt'].timestamp_format = '%d/%m/%Y %H:%M:%S %z'
        if kind.startswith('offset_events') and source != 'frames':
            # An unparsed source clock may compare stored text to a UTC
            # cutoff. Refuse it instead of returning labels that can leak.
            with pytest.raises(StructuredDataError, match='timestamp_format'):
                schema.static_range_labels(target(timezone=zone))
            return
        labels = schema.static_range_labels(target(timezone=zone))
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: total, 2: 0.0}
        assert set(pd.to_datetime(labels.ANCHOR_TIMESTAMP, utc=True)) == {
            start - pd.Timedelta(1, 'ns')
        }
        request = schema.materialize_examples(
            RelationalTask('regression', 'Promotions'),
            labels,
            pd.DataFrame(
                {'ENTITY': [2], 'ANCHOR_TIMESTAMP': [start.tz_localize(None)]}
            ),
            num_neighbors=[32, 32],
        )
        for half in ('context', 'predict'):
            sales = request.payloads[0][half]['related_tables'].get('Sales')
            assert sales is None or not sales['rows']
        for name in data:
            pd.testing.assert_frame_equal(data[name], original[name])


def test_one_frame_text_column_can_mix_calendar_days_and_offset_instants(
    tmp_path,
):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    data['Promotions']['ProductKey'] = 10
    for column in ('Start', 'End'):
        data['Promotions'][column] = [
            '2024-03-07',
            '2024-03-07T00:00:00-08:00',
        ]
    data['Sales'] = data['Sales'].iloc[:2].copy()
    data['Sales']['SoldAt'] = pd.to_datetime(
        ['2024-03-07T00:00:00Z', '2024-03-07T08:00:00Z']
    )
    data['Sales']['Amount'] = [5, 9]
    with described(
        'frames', data, tmp_path, dates=False, native_time_bounds=False
    ) as schema:
        for column in ('Start', 'End'):
            schema['Promotions'][column].stype = 'timestamp'
        labels = schema.static_range_labels(target()).set_index('ENTITY')
    assert labels.TARGET.to_dict() == {1: 14.0, 2: 9.0}
    assert labels.ANCHOR_TIMESTAMP.to_dict() == {
        1: pd.Timestamp('2024-03-06 23:59:59.999999999'),
        2: pd.Timestamp('2024-03-07 07:59:59.999999999'),
    }


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns'])
def test_configured_epoch_periods_keep_absolute_instants_and_cutoffs(
    source, unit, tmp_path
):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    divisor = {'s': 10**9, 'ms': 10**6, 'us': 10**3, 'ns': 1}[unit]
    for column, instant in (
        ('Start', '2024-03-01T08:00:00Z'),
        ('End', '2024-03-01T10:00:00Z'),
    ):
        data['Promotions'][column] = pd.Timestamp(instant).value // divisor
    data['Sales'] = data['Sales'].iloc[:2].copy()
    data['Sales']['SoldAt'] = pd.to_datetime(
        ['2024-03-01T08:30:00Z', '2024-03-01T16:30:00Z']
    )
    data['Sales']['Amount'] = [5, 9]
    with described(
        source,
        data,
        tmp_path,
        dates=False,
        timestamp_formats={'Promotions': {'Start': unit, 'End': unit}},
    ) as schema:
        labels = schema.static_range_labels(
            target(timezone='America/Los_Angeles')
        )
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 5.0, 2: 0.0}
        assert set(labels.ANCHOR_TIMESTAMP) == {
            pd.Timestamp('2024-03-01 07:59:59.999999999')
        }
        request = schema.materialize_examples(
            RelationalTask('regression', 'Promotions'),
            labels,
            pd.DataFrame(
                {
                    'ENTITY': [2],
                    'ANCHOR_TIMESTAMP': [pd.Timestamp('2024-03-01 08:00')],
                }
            ),
            num_neighbors=[32, 32],
        )
        for half in ('context', 'predict'):
            sales = request.payloads[0][half]['related_tables'].get('Sales')
            assert sales is None or not sales['rows']


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_overlapping_periods_require_the_explicit_counting_rule(
    source, tmp_path
):
    data = tables()
    data['Promotions'].loc[3] = [
        4,
        10,
        pd.Timestamp('2024-03-07'),
        pd.Timestamp('2024-03-09'),
    ]
    with described(source, data, tmp_path) as schema:
        with pytest.warns(UserWarning, match='(?i)incomplete'):
            labels = schema.static_range_labels(target())
        assert labels.set_index('ENTITY').TARGET.to_dict() == {
            1: 20.0,
            2: 0.0,
            4: 17.0,
        }
        with pytest.raises(StructuredDataError, match='(?i)overlap'):
            schema.static_range_labels(target(overlap='reject'))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_extra_graph_paths_cannot_multiply_static_event_amounts(
    source, tmp_path
):
    data = tables()
    data['Sales']['AlternateProductKey'] = data['Sales'].ProductKey
    with described(source, data, tmp_path) as schema:
        schema = schema.with_relationship(
            Relationship(
                'Sales', 'AlternateProductKey', 'Products', 'ProductKey'
            )
        )
        with pytest.warns(UserWarning, match='(?i)incomplete'):
            labels = schema.static_range_labels(target())
    # Equal amounts from independent SaleKeys both count, while a second
    # schema route does not count either event twice.
    assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 20.0, 2: 0.0}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_missing_amount_is_unknown_not_zero(source, tmp_path):
    data = tables()
    data['Sales']['Amount'] = data['Sales'].Amount.astype('Int64')
    data['Sales'].loc[0, 'Amount'] = pd.NA
    with described(source, data, tmp_path) as schema:
        with pytest.warns(UserWarning, match='(?i)missing'):
            labels = schema.static_range_labels(target())
        assert labels.set_index('ENTITY').TARGET.to_dict() == {2: 0.0}


@pytest.mark.parametrize(
    'field,value',
    [('timezone', 'Invalid/Zone'), ('bounds', 'maybe'), ('overlap', 'guess')],
)
def test_invalid_range_policy_fails_before_returning_labels(
    field, value, tmp_path
):
    with described('frames', tables(), tmp_path) as schema:
        with pytest.raises(StructuredDataError) as error:
            schema.static_range_labels(target(**{field: value}))
        assert error.value.code != 'INTERNAL_ERROR'


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'bounds,want',
    [('both', 25.0), ('left', 18.0), ('right', 20.0), ('neither', 13.0)],
)
def test_timestamp_edges_and_exact_start_sales_do_not_leak(
    source, bounds, want, tmp_path
):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    data['Promotions']['End'] = pd.Timestamp('2024-03-08')
    data['Sales'].loc[0, 'SoldAt'] = pd.Timestamp('2024-03-01')
    data['Sales'].loc[2, 'Amount'] = 8
    with described(source, data, tmp_path, dates=False) as schema:
        labels = schema.static_range_labels(target(bounds=bounds))
        # 5 at the start, 5+8 inside, and 7 at the end.
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: want, 2: 0.0}
        predict = pd.DataFrame(
            {'ENTITY': [2], 'ANCHOR_TIMESTAMP': [pd.Timestamp('2024-04-01')]}
        )
        request = schema.materialize_examples(
            RelationalTask('regression', 'Promotions'), labels, predict
        )
        sales = request.payloads[0]['context']['related_tables'].get('Sales')
        if sales and sales['rows']:
            assert bounds in ('right', 'neither')
            assert set(pd.to_datetime(frame(sales).SoldAt, utc=True)) == {
                pd.Timestamp('2024-03-01', tz='UTC')
            }


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_integer_totals_sum_before_model_precision_conversion(source, tmp_path):
    data = tables()
    data['Sales'].loc[:2, 'Amount'] = [16_777_217, -16_777_216, 1]
    with described(source, data, tmp_path) as schema:
        with pytest.warns(UserWarning, match='(?i)incomplete'):
            labels = schema.static_range_labels(target())
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 2.0, 2: 0.0}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'bad', ['missing_product', 'reversed_dates', 'mismatched_key_type']
)
def test_invalid_range_data_cannot_return_misleading_totals(
    source, bad, tmp_path
):
    data = tables()
    if bad == 'missing_product':
        data['Sales']['ProductKey'] = data['Sales'].ProductKey.astype('Int64')
        data['Sales'].loc[0, 'ProductKey'] = pd.NA
    elif bad == 'reversed_dates':
        data['Promotions'].loc[0, 'End'] = pd.Timestamp('2024-02-28')
    else:
        data['Promotions']['ProductKey'] = data['Promotions'].ProductKey.astype(
            str
        )
    with pytest.raises(StructuredDataError) as error:
        with described(source, data, tmp_path) as schema:
            schema.static_range_labels(target())
    assert error.value.code != 'INTERNAL_ERROR'


def test_custom_source_read_limit_refuses_partial_totals(tmp_path):
    with described('partial', tables(), tmp_path) as schema:
        original = schema.source.capabilities()
        schema.source.capabilities = lambda: replace(
            original, fallback=Fallback(max_rows=4, max_bytes=2**20)
        )
        with pytest.raises(StructuredDataError) as error:
            schema.static_range_labels(target())
        assert error.value.code != 'INTERNAL_ERROR'
        assert (
            'limit' in str(error.value).lower()
            or 'budget' in str(error.value).lower()
        )


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_calendar_day_uses_timezone_across_spring_dst(source, tmp_path):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    data['Promotions']['Start'] = pd.Timestamp('2024-03-10')
    data['Promotions']['End'] = pd.Timestamp('2024-03-10')
    data['Sales'] = data['Sales'].iloc[:4].copy()
    data['Sales']['SoldAt'] = pd.to_datetime(
        [
            '2024-03-10 07:59Z',
            '2024-03-10 08:00Z',
            '2024-03-11 06:59Z',
            '2024-03-11 07:00Z',
        ]
    )
    data['Sales']['Amount'] = [100, 5, 10, 1000]
    with described(source, data, tmp_path) as schema:
        labels = schema.static_range_labels(
            target(timezone='America/Los_Angeles')
        )
    assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 15.0, 2: 0.0}
    assert set(labels.ANCHOR_TIMESTAMP) == {
        pd.Timestamp('2024-03-10 08:00') - pd.Timedelta(1, 'ns')
    }


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_naive_local_event_clock_does_not_leak_outcomes(source, tmp_path):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    data['Promotions']['End'] = pd.Timestamp('2024-03-08')
    data['Sales'].loc[0, 'SoldAt'] = pd.Timestamp('2024-03-01 01:00')
    with described(source, data, tmp_path, dates=False) as schema:
        with pytest.raises(StructuredDataError, match='timezone-aware'):
            schema.static_range_labels(target(timezone='America/Los_Angeles'))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
def test_zoned_events_and_naive_periods_preserve_the_start_cutoff(
    source, tmp_path
):
    data = tables()
    data['Promotions'] = data['Promotions'].iloc[:2].copy()
    data['Sales'] = data['Sales'].iloc[:3].copy()
    data['Sales']['SoldAt'] = pd.to_datetime(
        ['2024-03-01 07:59Z', '2024-03-01 08:00Z', '2024-03-01 08:01Z']
    )
    data['Sales']['Amount'] = [2, 5, 7]
    with described(source, data, tmp_path, dates=False) as schema:
        labels = schema.static_range_labels(
            target(timezone='America/Los_Angeles')
        )
        assert labels.set_index('ENTITY').TARGET.to_dict() == {1: 12.0, 2: 0.0}
        predict = pd.DataFrame(
            {'ENTITY': [2], 'ANCHOR_TIMESTAMP': [pd.Timestamp('2024-04-01')]}
        )
        request = schema.materialize_examples(
            RelationalTask('regression', 'Promotions'),
            labels,
            predict,
            num_neighbors=[32, 32],
        )
        sales = request.payloads[0]['context']['related_tables'].get('Sales')
        assert sales and set(frame(sales).Amount) == {2}


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('wall', ['2024-03-10 02:30', '2024-11-03 01:30'])
def test_ambiguous_or_nonexistent_wall_times_are_rejected(
    source, wall, tmp_path
):
    data = tables()
    data['Sales'].loc[0, 'SoldAt'] = pd.Timestamp(wall)
    with described(source, data, tmp_path) as schema:
        with pytest.raises(StructuredDataError, match='ambiguous|nonexistent'):
            schema.static_range_labels(target(timezone='America/Los_Angeles'))


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize('composite', [False, True])
def test_exact_product_and_entity_keys_survive_range_extraction(
    source, composite, tmp_path
):
    data = tables()
    large = 2**53 + 1
    data['Promotions']['PromotionKey'] = [large + i for i in range(3)]
    data['Promotions']['Revision'] = ['A', 'A', 'B']
    for name in ('Promotions', 'Products', 'Sales'):
        data[name]['ProductKey'] = data[name].ProductKey.map(
            {10: large, 20: large + 1}
        )
    with described(source, data, tmp_path) as schema:
        if composite:
            schema['Promotions'].primary_key = ['ProductKey', 'Revision']
            schema['Sales'].primary_key = ['SaleKey', 'ProductKey']
        with pytest.warns(UserWarning, match='(?i)incomplete'):
            labels = schema.static_range_labels(target())
    wanted = (
        {(large, 'A'): 20.0, (large + 1, 'A'): 0.0}
        if composite
        else {large: 20.0, large + 1: 0.0}
    )
    assert labels.set_index('ENTITY').TARGET.to_dict() == wanted


@pytest.mark.parametrize('source', ['frames', 'duckdb', 'partial'])
@pytest.mark.parametrize(
    'bad',
    [
        'duplicate_entity',
        'duplicate_event',
        'missing_entity',
        'missing_event',
        'missing_start',
        'missing_end',
        'missing_event_time',
    ],
)
def test_invalid_ids_and_times_cannot_silently_reduce_totals(
    source, bad, tmp_path
):
    data = tables()
    if bad.endswith('entity') or bad.endswith('event'):
        name, key = (
            ('Promotions', 'PromotionKey')
            if bad.endswith('entity')
            else ('Sales', 'SaleKey')
        )
        data[name][key] = data[name][key].astype('Int64')
        data[name].loc[0, key] = (
            data[name].loc[1, key] if bad.startswith('duplicate') else pd.NA
        )
    else:
        name, column = {
            'missing_start': ('Promotions', 'Start'),
            'missing_end': ('Promotions', 'End'),
            'missing_event_time': ('Sales', 'SoldAt'),
        }[bad]
        data[name].loc[0, column] = pd.NaT
    with pytest.raises(StructuredDataError) as error:
        with described(source, data, tmp_path) as schema:
            schema.static_range_labels(target())
    assert error.value.code != 'INTERNAL_ERROR'


@pytest.mark.parametrize('source', ['frames', 'partial'])
def test_range_extraction_refuses_insufficient_host_memory(
    source, tmp_path, monkeypatch
):
    from sdm_client._rust import facts

    with described(source, tables(), tmp_path) as schema:
        monkeypatch.setattr(
            facts, 'memory', lambda: {'available': 1, 'read_from': 'meminfo'}
        )
        with pytest.raises(StructuredDataError) as error:
            schema.static_range_labels(target())
        assert error.value.code != 'INTERNAL_ERROR'
        assert error.value.details['rule'] == 'static_range_limit'
        assert error.value.details['limit'] == 'max_bytes'
